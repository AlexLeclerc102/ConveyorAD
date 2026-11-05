"""The common shape of a reference method.

The harness deliberately has no base class — a predictor is any callable
``Frame -> FramePrediction`` — and nothing here changes that. :class:`Method` is a
convenience for the four implementations, which all share the same skeleton: preprocess a
batch of frames, run a network, get a map in model-input space, turn it into one score, and
put the map back into native coordinates for scoring. Anything a method does differently
lives in the method's own module.

The one piece of real machinery is :class:`SequentialBatchPredictor`, which bridges a
batched model to a harness that asks for one frame at a time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from conveyorad.baselines import frame_key
from conveyorad.evaluate import FramePrediction
from conveyorad.index import Frame
from conveyorad.methods.crop import Crop, calibrate
from conveyorad.methods.data import Preprocessor


@dataclass(frozen=True)
class MethodConfig:
    """Settings every method has. Subclasses add their own fields.

    ``phase`` is carried here rather than passed to :meth:`Method.predict` because it
    changes the *input*, not just the scoring: Phase 1 trains on the object crop, Phase 2 on
    the whole frame, so a model belongs to one phase and cannot be reused for the other.
    """

    phase: int = 1
    image_size: int = 256
    batch_size: int = 8
    device: str = "auto"
    seed: int = 0
    augment: bool = False
    mask_background: bool = False
    cache_dir: str | None = "outputs/cache"

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: dict) -> MethodConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in doc.items() if k in known})


class Method(ABC):
    """A trainable (or fittable) anomaly detector over ConveyorAD frames."""

    name: ClassVar[str]
    config_class: ClassVar[type[MethodConfig]] = MethodConfig

    #: Whether this method can *consume* the defect labels of a ``supervised_*`` split.
    #:
    #: False for everything but SuperSimpleNet, whose segmentation head trains on a mask.
    #: It exists because :meth:`fit` receives a bare list of frames with the labels already
    #: discarded, so a one-class method handed a supervised split builds its model of
    #: normality out of defective frames and reports a number as if nothing happened. The
    #: runner refuses that combination rather than leaving prose as the only warning.
    supports_supervision: ClassVar[bool] = False

    def __init__(self, config: MethodConfig | None = None) -> None:
        self.config = config or self.config_class()
        self.crop: Crop | None = None
        self._device = None
        #: Wall-clock seconds :meth:`fit` took, set by the caller — not measured here
        #: because ``fit`` is abstract and a subclass has no reason to time itself.
        #: Persisted through :meth:`save`/:meth:`load` so a reused checkpoint still reports
        #: the training time that produced it.
        self.train_seconds: float | None = None

    # -- geometry ---------------------------------------------------------------

    @property
    def device(self):
        from conveyorad.methods.nets import pick_device

        if self._device is None:
            self._device = pick_device(self.config.device)
        return self._device

    def preprocessor(self) -> Preprocessor:
        return Preprocessor(
            image_size=self.config.image_size,
            crop=self.crop,
            cache_dir=Path(self.config.cache_dir) if self.config.cache_dir else None,
        )

    def calibrate_crop(self, frames: Sequence[Frame]) -> None:
        """Size the Phase 1 object window from the training frames.

        Called at the top of :meth:`fit`. Phase 2 leaves ``self.crop`` as None, which sends
        the preprocessor down the whole-frame path.
        """
        if self.config.phase == 1:
            self.crop = calibrate(frames, mask_background=self.config.mask_background)

    # -- the method's own work --------------------------------------------------

    @abstractmethod
    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        """Fit on ``frames``, all assumed to be usable training inputs.

        Takes plain frames rather than a :class:`~conveyorad.splits.Split` so a method is
        indifferent to whether it is being trained per camera or jointly — that choice
        belongs to the caller, which simply passes a different list.
        """

    @abstractmethod
    def _forward(self, images, object_mask=None):
        """``(N, 3, S, S)`` normalised batch -> ``(maps (N, 1, S, S), scores (N,) or None)``.

        ``maps`` is in model-input space. A method that computes its image score with a
        dedicated head (SuperSimpleNet) returns it as ``scores``; one that pools the map
        (EfficientAD, Dinomaly) returns None and implements :meth:`score_from_map`, which
        is applied *after* the object mask, so Phase 1's mask helps the image score and not
        only the pixel metrics.

        ``object_mask`` is that mask in model-input space, ``(N, 1, S, S)``, or None in
        Phase 2. It is passed in rather than applied afterwards because a method whose score
        is not a simple pooling of the returned map — PatchCore's reweighted maximum, which
        needs the *patch* scores — cannot otherwise honour it, and would then let a
        distractor on the belt own the maximum.
        """

    def score_from_map(self, maps):
        """Default image score: the map's maximum. Overridden where the method differs."""
        import torch

        return torch.amax(maps.flatten(1), dim=1)

    # -- inference --------------------------------------------------------------

    def predict(
        self,
        frames: Sequence[Frame],
        *,
        with_maps: bool = True,
        object_masks: Sequence[np.ndarray] | None = None,
    ) -> list[FramePrediction]:
        """Score a batch of frames, returning native-resolution maps.

        ``object_masks`` — one boolean native-resolution mask per frame — replaces the
        reference masks this would otherwise read from disk. A Phase 2 pipeline passes its
        predicted masks here: the crop is centred on them and the map suppressed outside
        them, exactly as Phase 1 does with the reference. The preprocessing cache is
        bypassed for the image whenever a crop is involved, because the cached input was
        cut around the reference mask and would silently undo the prediction.
        """
        import torch

        from conveyorad.methods.data import normalize

        if not frames:
            return []
        if object_masks is not None and len(object_masks) != len(frames):
            raise ValueError(f"{len(object_masks)} object masks for {len(frames)} frames")
        pre = self.preprocessor()
        if object_masks is not None and pre.crop is not None:
            pre = replace(pre, cache_dir=None)
        # A whole-frame model never touches the object mask, and a dataset used for a
        # reproduction check (MVTec) does not ship one at all, so it is only read when needed.
        needs_mask = self.config.phase == 1 or self.crop is not None
        images, object_masks_model, native_masks = [], [], []
        for i, frame in enumerate(frames):
            if not needs_mask:
                obj = None
            elif object_masks is not None:
                obj = np.asarray(object_masks[i], dtype=bool)
            else:
                obj = pre.object_mask(frame)
            images.append(pre.image(frame, obj))
            native_masks.append(obj)
            if needs_mask:
                object_masks_model.append(pre.mask(obj, frame, obj))

        batch = normalize(np.stack(images)).to(self.device)
        weights = None
        if self.config.phase == 1 and object_masks_model:
            weights = (
                torch.from_numpy(np.stack(object_masks_model)).float().unsqueeze(1).to(self.device)
            )

        self.eval()
        with torch.no_grad():
            maps, scores = self._forward(batch, weights)

        masked = maps if weights is None else _mask_map(maps, weights.to(maps.device))
        if scores is None:
            scores = self.score_from_map(masked)

        out: list[FramePrediction] = []
        maps_np = masked.squeeze(1).float().cpu().numpy()
        for i, frame in enumerate(frames):
            amap = None
            if with_maps:
                amap = maps_np[i]
                if self.crop is not None:
                    # The decoded mask is passed through so paste_back does not decode the
                    # same 4.5 Mpx PNG a second time; it dominates the evaluation loop.
                    amap = self.crop.paste_back(amap, frame, native_masks[i])
            out.append(FramePrediction(score=float(scores[i]), anomaly_map=amap))
        return out

    def predictor(self, frames: Iterable[Frame], *, with_maps: bool = True):
        """A :class:`~conveyorad.evaluate.Predictor` over ``frames``, batched."""
        return SequentialBatchPredictor(self, frames, with_maps=with_maps)

    def benchmark_inference(
        self,
        frames: Sequence[Frame],
        *,
        with_maps: bool = True,
        n_frames: int = 32,
        n_warmup: int = 1,
    ) -> float:
        """Mean wall-clock seconds of :meth:`predict` per frame, on ``self.device``.

        One frame at a time, matching how the harness itself calls a method through
        :class:`SequentialBatchPredictor` — a batched throughput number would understate the
        per-frame latency a line actually sees. ``n_warmup`` frames run first and are
        discarded, since the first call on a fresh device pays for kernel selection / CUDA
        context setup that a real deployment only pays once.
        """
        import time

        import torch

        sample = list(frames[: max(n_frames, n_warmup)])
        if not sample:
            raise ValueError("benchmark_inference needs at least one frame")
        for frame in sample[:n_warmup]:
            self.predict([frame], with_maps=with_maps)
        timed = sample[n_warmup : n_warmup + n_frames] or sample[:1]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.time()
        for frame in timed:
            self.predict([frame], with_maps=with_maps)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.time() - started) / len(timed)

    # -- torch plumbing, overridable --------------------------------------------

    #: Modules that are frozen pretrained backbones, rebuilt identically by ``__init__``.
    #: Their weights are left out of the checkpoint — Dinomaly's DINOv2 encoder alone is
    #: ~350 MB, which would be written three times over for one per-camera run and carries
    #: no information the constructor cannot reproduce. SuperSimpleNet's authors drop the
    #: backbone from their checkpoints for the same reason.
    frozen_modules: ClassVar[tuple[str, ...]] = ()

    def modules(self) -> dict:
        """Named ``nn.Module``s to move, save and restore. Methods with none return {}."""
        return {}

    def eval(self) -> None:
        for module in self.modules().values():
            module.eval()

    def to_device(self) -> None:
        for module in self.modules().values():
            module.to(self.device)

    # -- persistence ------------------------------------------------------------

    def state(self) -> dict:
        """Method-specific tensors and scalars beyond the modules' state dicts."""
        return {}

    def load_state(self, state: dict) -> None:  # noqa: B027  a no-op default, not abstract
        """Inverse of :meth:`state`, called before the module state dicts are restored."""

    def save(self, path: str | Path) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "method": self.name,
                "config": self.config.as_dict(),
                "crop": self.crop.as_dict() if self.crop is not None else None,
                "train_seconds": self.train_seconds,
                "modules": {
                    k: v.state_dict()
                    for k, v in self.modules().items()
                    if k not in self.frozen_modules
                },
                "state": self.state(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> Method:
        import torch

        doc = torch.load(Path(path), map_location="cpu", weights_only=False)
        config_doc = dict(doc["config"])
        if device is not None:
            config_doc["device"] = device
        method = cls(cls.config_class.from_dict(config_doc))
        method.crop = Crop.from_dict(doc["crop"]) if doc["crop"] is not None else None
        method.train_seconds = doc.get("train_seconds")
        method.load_state(doc.get("state", {}))
        modules = method.modules()
        for key, sd in doc.get("modules", {}).items():
            modules[key].load_state_dict(sd)
        missing = set(modules) - set(doc.get("modules", {})) - set(cls.frozen_modules)
        if missing:
            raise KeyError(f"checkpoint {path} is missing module state for {sorted(missing)}")
        method.to_device()
        method.eval()
        return method


def _mask_map(maps, weights):
    """Suppress everything outside the object without inventing a value that beats it.

    Multiplying by a 0/1 mask looks right and is wrong: an anomaly map is on an arbitrary
    scale and may be **negative** — EfficientAD's is, because its two branches are shifted
    by a quantile taken from the validation set. Zeroing the background would then place it
    *above* every object pixel, so the maximum would come from the belt and every normal
    frame would score exactly 0.0. Ties like that do not merely lower an AUROC, they make it
    meaningless.

    Filling with the per-image minimum over the object instead is scale-free and preserves
    the one property that matters: nothing outside the object can outrank anything inside.

    An image whose mask has no pixel left at model resolution is returned untouched, and
    that is decided **per image**. It used to be decided per batch: scored alone such an
    image was left unmasked, while beside other frames its whole map was flattened to its
    own minimum, so its score depended on which frames it was batched with.
    """
    import torch

    inside = weights > 0.5
    has_object = inside.any(dim=(1, 2, 3), keepdim=True)
    if not bool(has_object.any()):
        return maps
    filled = torch.where(inside, maps, torch.full_like(maps, float("inf")))
    floor = filled.amin(dim=(1, 2, 3), keepdim=True)
    masked = torch.where(inside, maps, floor.expand_as(maps))
    return torch.where(has_object, masked, maps)


class SequentialBatchPredictor:
    """Serves a batched :class:`Method` through the harness's one-frame-at-a-time protocol.

    :func:`conveyorad.evaluate.evaluate` asks for one frame at a time, which would run a GPU
    at batch size 1 for 2 422 frames. It does, however, visit frames in a fixed order that
    the caller already knows, so on a cache miss this scores the next ``batch_size`` frames
    from that ordering and serves the rest from a small dict. Sequential prefetch, memory
    bounded by the batch, and no guessing about what the harness will ask for next.

    A frame the ordering does not contain (which should not happen, but a mismatched
    ``cameras=`` argument would do it) is scored on its own rather than raising. The
    ordering must be the harness's own — :func:`conveyorad.evaluate.stream_frames` — or
    every call misses and rescores a whole batch.

    Prefetching means holding frames the harness has not asked for yet. For the four
    reference methods that is harmless: each frame's score is independent of the others in
    its batch (every network is in eval mode). The harness cannot verify that of an
    arbitrary model, so this declares ``sees_future`` and Phase 2 refuses it.
    """

    sees_future = True

    def __init__(self, method: Method, frames: Iterable[Frame], *, with_maps: bool = True) -> None:
        self.method = method
        self.order = list(frames)
        self.with_maps = with_maps
        self._position = {frame_key(f): i for i, f in enumerate(self.order)}
        self._cache: dict[str, FramePrediction] = {}

    def __call__(self, frame: Frame) -> FramePrediction:
        key = frame_key(frame)
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        start = self._position.get(key)
        if start is None:
            return self.method.predict([frame], with_maps=self.with_maps)[0]

        batch = self.order[start : start + self.method.config.batch_size]
        self._cache.clear()  # the harness never looks back; keep only the live batch
        predictions = self.method.predict(batch, with_maps=self.with_maps)
        for f, prediction in zip(batch, predictions, strict=True):
            self._cache[frame_key(f)] = prediction
        return self._cache[key]
