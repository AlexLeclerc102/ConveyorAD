"""Turning :class:`~conveyorad.index.Frame` objects into batched tensors.

Two things make this more than a two-liner.

**Decode cost.** Every frame is a 2456x1842 JPEG. A full pass over a training pool is
hundreds of megapixels of JPEG decoding, and the methods here run for hundreds of epochs
over a few hundred images, so the same decode happens again and again. :class:`FrameDataset`
therefore caches the cropped-and-resized array on disk, keyed by the frame's identity and by
the preprocessing that produced it.

**The crop.** In Phase 1 the input is not the frame, it is the object window (see
:mod:`conveyorad.methods.crop`). Everything downstream — the ground-truth mask used by the
supervised path, the object mask used to weight the anomaly map — has to be expressed in the
same crop coordinates, so it is all done here rather than in each method.
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from conveyorad.baselines import frame_key
from conveyorad.index import Frame
from conveyorad.methods.crop import Crop, load_object_mask

#: ImageNet statistics. Every backbone in use here (WideResNet-50-2, the PDN teachers,
#: DINOv2) was trained with them, so they are not a tunable.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_CACHE_DIR = Path("outputs/cache")


def cache_tag(*, image_size: int, crop: Crop | None) -> str:
    """A short stable name for one preprocessing configuration.

    Anything that changes the pixels has to change the tag, or a cache written for a 256 px
    crop would be silently reused for a 392 px one.
    """
    parts = [f"size{image_size}"]
    if crop is None:
        parts.append("full")
    else:
        sides = ",".join(f"{k}={v}" for k, v in sorted(crop.sides.items()))
        parts.append("crop" + hashlib.blake2b(sides.encode(), digest_size=4).hexdigest())
        if crop.mask_background:
            parts.append("bgmask")
    return "-".join(parts)


def _fresh(cached: Path, *sources: Path | None) -> bool:
    """Whether ``cached`` exists and is newer than every source file it was built from.

    The cache is keyed by frame, not by content, so without this a mask repaired in the
    dataset would keep serving the crop computed from the old one.
    """
    if not cached.exists():
        return False
    built = cached.stat().st_mtime
    return all(s is None or not s.exists() or s.stat().st_mtime <= built for s in sources)


def load_rgb(frame: Frame) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(frame.image).convert("RGB"))


def load_anomaly_mask(frame: Frame) -> np.ndarray | None:
    """The ground-truth defect mask, or None for a frame that ships none (i.e. normal)."""
    from PIL import Image

    if frame.anomaly_mask is None or not frame.anomaly_mask.exists():
        return None
    arr = np.asarray(Image.open(frame.anomaly_mask))
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    return arr > 0


def _resize(arr: np.ndarray, size: int, *, nearest: bool = False) -> np.ndarray:
    from PIL import Image

    if arr.shape[:2] == (size, size):
        return arr
    resample = Image.NEAREST if nearest else Image.BILINEAR
    if arr.dtype == bool:
        out = Image.fromarray(arr.astype(np.uint8) * 255).resize((size, size), resample)
        return np.asarray(out) > 127
    return np.asarray(Image.fromarray(arr).resize((size, size), resample))


@dataclass
class Preprocessor:
    """Frame -> ``(H, W, 3) uint8`` model input, with the on-disk cache.

    ``crop=None`` is the Phase 2 path: the whole frame, squashed to a square. ``crop`` set
    is Phase 1: the calibrated object window, which is already square, so the resize is a
    pure downscale with no aspect distortion.
    """

    image_size: int
    crop: Crop | None = None
    cache_dir: Path | None = DEFAULT_CACHE_DIR

    def __post_init__(self) -> None:
        self.tag = cache_tag(image_size=self.image_size, crop=self.crop)

    def _cache_path(self, frame: Frame) -> Path | None:
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir) / self.tag / f"{frame_key(frame)}.npy"

    def image(self, frame: Frame, mask: np.ndarray | None = None) -> np.ndarray:
        path = self._cache_path(frame)
        # The crop is centred on the object mask, so a repaired `_bg.png` stales it too.
        if path is not None and _fresh(path, frame.image, frame.object_mask):
            try:
                return np.load(path)
            except (ValueError, OSError):  # truncated by an interrupted run; just redo it
                path.unlink(missing_ok=True)

        rgb = load_rgb(frame)
        if self.crop is not None:
            rgb = self.crop.apply(rgb, frame, mask)
        out = _resize(rgb, self.image_size)

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            # np.save appends '.npy' unless the name already ends in it, so the
            # temporary has to as well or the rename below chases a file that is not there.
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npy")
            np.save(tmp, out)
            tmp.replace(path)
        return out

    def _object_mask_cache_path(self, frame: Frame) -> Path | None:
        # Deliberately not under ``self.tag``: the native-resolution mask is the raw
        # ground truth, identical for every image_size and every crop, so all
        # preprocessing configurations share one copy of it.
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir) / "objmask" / f"{frame_key(frame)}.npz"

    def object_mask(self, frame: Frame) -> np.ndarray:
        """:func:`~conveyorad.methods.crop.load_object_mask`, with the on-disk cache.

        The mask PNG is 2456x1842 and costs ~11 ms to decode, once per frame on every
        pass. Profiling the evaluation loop put that at 47 % of its time -- more than five
        times the model's own GPU work -- so the decoded mask is cached bit-packed: 565 KB
        per frame against the 4.5 MB a bool array would cost, and far quicker to read back
        than to decode.
        """
        path = self._object_mask_cache_path(frame)
        if path is not None and _fresh(path, frame.object_mask):
            try:
                with np.load(path) as doc:
                    packed, shape = doc["packed"], tuple(int(v) for v in doc["shape"])
            # A half-written npz reads as a broken zip, which is not an OSError.
            except (zipfile.BadZipFile, ValueError, OSError, KeyError):
                path.unlink(missing_ok=True)
            else:
                flat = np.unpackbits(packed, count=int(np.prod(shape)))
                return flat.astype(bool).reshape(shape)

        mask = load_object_mask(frame)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
            np.savez(tmp, packed=np.packbits(mask), shape=np.asarray(mask.shape))
            tmp.replace(path)
        return mask

    def mask(self, arr: np.ndarray | None, frame: Frame, obj: np.ndarray | None = None):
        """Bring a native-resolution boolean mask into model-input coordinates."""
        if arr is None:
            return np.zeros((self.image_size, self.image_size), dtype=bool)
        if self.crop is not None:
            arr = self.crop.apply(arr, frame, obj)
        return _resize(arr, self.image_size, nearest=False)


def normalize(images: np.ndarray) -> torch.Tensor:  # noqa: F821
    """``(N, H, W, 3) uint8`` -> ``(N, 3, H, W)`` float tensor, ImageNet-normalised."""
    import torch

    array = np.ascontiguousarray(images)
    if not array.flags.writeable:  # PIL and np.load hand back read-only views
        array = array.copy()
    tensor = torch.from_numpy(array).float().div_(255.0)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.permute(0, 3, 1, 2)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tensor - mean) / std


class FrameDataset:
    """A ``torch.utils.data.Dataset`` over frames, yielding model-space tensors.

    Declared lazily (torch is an optional dependency of this package) via
    :func:`frame_dataset`. Items are dicts so the optional pieces — ground-truth mask for
    the supervised path, object mask for map weighting — can be switched off without
    changing the collate signature.
    """

    def __init__(
        self,
        frames: Sequence[Frame],
        preprocessor: Preprocessor,
        *,
        with_masks: bool = False,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.frames = list(frames)
        self.pre = preprocessor
        self.with_masks = with_masks
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict:
        import torch

        frame = self.frames[i]
        # ``obj`` only feeds ``Preprocessor.image``/``mask`` via ``Crop.apply``, which both
        # skip it when ``crop`` is None (Phase 2) — so it's pointless (and, on a dataset
        # with no object mask on disk, an outright crash) to load it outside Phase 1.
        obj = self.pre.object_mask(frame) if self.pre.crop is not None else None
        image = self.pre.image(frame, obj)

        item: dict = {"index": i}
        if self.augment:
            image, flip = _augment(image, seed=self.seed, index=i)
        else:
            flip = False
        item["image"] = normalize(image)[0]

        if self.with_masks:
            gt = self.pre.mask(load_anomaly_mask(frame), frame, obj)
            om = self.pre.mask(obj, frame, obj)
            if flip:
                gt, om = gt[:, ::-1], om[:, ::-1]
            item["mask"] = torch.from_numpy(np.ascontiguousarray(gt)).float()
            item["object_mask"] = torch.from_numpy(np.ascontiguousarray(om)).float()
            item["label"] = torch.tensor(float(gt.any()))
        return item


def _augment(image: np.ndarray, *, seed: int, index: int) -> tuple[np.ndarray, bool]:
    """Horizontal flip plus mild photometric jitter.

    Off by default — none of the four reference methods augments on MVTec, and turning it on
    silently would make the numbers not theirs. It exists because the training pools here
    are tiny (165 / 200 / 160 normal frames per camera on ``one_class_nominal``), which
    README, Multi-view protocols already flags as something that will matter.
    """
    rng = np.random.default_rng((seed, index))
    flip = bool(rng.integers(2))
    out = image[:, ::-1] if flip else image
    gain = rng.uniform(0.9, 1.1)
    bias = rng.uniform(-8, 8)
    return np.clip(out.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8), flip


def frame_dataset(*args, **kwargs) -> torch.utils.data.Dataset:  # noqa: F821
    """Adapt :class:`FrameDataset` to torch's Dataset ABC without importing torch at import."""
    import torch.utils.data as tud

    class _TorchFrameDataset(FrameDataset, tud.Dataset):
        pass

    return _TorchFrameDataset(*args, **kwargs)
