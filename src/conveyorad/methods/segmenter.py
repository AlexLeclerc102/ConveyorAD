"""A small trained object segmenter: the Phase 2 segmentation baseline.

LR-ASPP on a MobileNetV3-Large backbone (torchvision), about 3.2 M parameters, predicting
one foreground logit per pixel on a downscaled whole frame. Chosen to be the cheap end of
the accuracy/cost range README, Protocol asks every Phase 2 result to report — a foundation-model
pipeline (Grounding DINO + SAM 2) is the other end.

What it is trained on is fixed by the protocol, not by this module:
:meth:`conveyorad.splits.Split.segmentation_frames` gives the split's **train** partition with
its object masks — OK passages only on the one-class splits, OK + NOK on the supervised
ones. Validation frames pick the checkpoint by pooled IoU.

Three choices worth knowing:

* **Input is the whole frame at 640x480**, the native 4:3 aspect. The part covers
  2.5-10 % of the frame, so this still puts 30-100 px across it — plenty to place a crop,
  which is all Phase 2 asks of the mask. JPEG decode uses libjpeg's DCT scaling
  (``Image.draft``), which decodes at 1/4 resolution directly and is several times faster
  than decoding 4.5 Mpx and resizing; that is part of the measured cost, not a trick.
* **Brightness augmentation is strong** (gain 0.35-1.3). ``one_class_nominal`` trains on
  nominal lighting only and is tested under ``closed_shutter``; a segmenter that loses the
  part in the dark takes the anomaly model down with it.
* **Object present** is a threshold on the predicted foreground fraction, not ``mask.any()``,
  because a few stray pixels on an empty belt are not a part. The default sits well below
  the smallest real object (a part entering the field of view) and well above speckle.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from conveyorad.index import Frame
from conveyorad.methods.data import IMAGENET_MEAN, IMAGENET_STD
from conveyorad.segmentation import Segmentation, load_reference_mask


@dataclass(frozen=True)
class SegmenterConfig:
    input_width: int = 640
    input_height: int = 480
    epochs: int = 40
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    threshold: float = 0.5
    #: Fraction of the frame the predicted mask must cover to count as "object present".
    #: The smallest real object mask in the dataset covers ~0.1 % of the frame.
    min_object_fraction: float = 2e-4
    augment: bool = True
    pretrained_backbone: bool = True
    device: str = "auto"
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: dict) -> SegmenterConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in doc.items() if k in known})


def _decode_small(frame: Frame, width: int, height: int) -> tuple[np.ndarray, tuple[int, int]]:
    """``(RGB uint8 at width x height, native (height, width))`` with DCT-scaled decode."""
    from PIL import Image

    with Image.open(frame.image) as image:
        native = (image.size[1], image.size[0])
        image.draft("RGB", (width, height))
        rgb = image.convert("RGB").resize((width, height), Image.BILINEAR)
    return np.asarray(rgb), native


def _small_mask(frame: Frame, width: int, height: int) -> np.ndarray:
    from PIL import Image

    mask = load_reference_mask(frame).astype(np.float32)
    resized = Image.fromarray(mask).resize((width, height), Image.BOX)
    return np.asarray(resized, dtype=np.float32) >= 0.5


class ObjectSegmenter:
    """Satisfies :class:`conveyorad.segmentation.Segmenter`."""

    name = "lraspp_mobilenet_v3"

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self.net = self._build(pretrained=self.config.pretrained_backbone)
        self._device = None
        self.train_seconds: float | None = None
        self.history: list[dict] = []

    # -- plumbing ---------------------------------------------------------------

    @staticmethod
    def _build(*, pretrained: bool):
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large

        return lraspp_mobilenet_v3_large(
            weights=None,
            weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None,
            num_classes=1,
        )

    @property
    def device(self):
        from conveyorad.methods.nets import pick_device

        if self._device is None:
            self._device = pick_device(self.config.device)
            self.net.to(self._device)
        return self._device

    @property
    def batch_size(self) -> int:
        return self.config.batch_size

    def parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _normalise(self, images: np.ndarray):
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
        tensor = tensor.permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        return (tensor - mean) / std

    # -- training ---------------------------------------------------------------

    def _load(self, frames: Sequence[Frame]) -> tuple[np.ndarray, np.ndarray]:
        width, height = self.config.input_width, self.config.input_height
        images = np.stack([_decode_small(f, width, height)[0] for f in frames])
        masks = np.stack([_small_mask(f, width, height) for f in frames])
        return images, masks

    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        """Train on ``frames`` — see :meth:`Split.segmentation_frames` for which ones."""
        import torch
        import torch.nn.functional as F

        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        started = time.time()
        images, masks = self._load(frames)
        val = self._load(val_frames) if val_frames else None

        net = self.net.to(self.device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = max(1, cfg.epochs * int(np.ceil(len(images) / cfg.batch_size)))
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=cfg.lr, total_steps=steps)
        best, best_state = -1.0, None

        for epoch in range(cfg.epochs):
            net.train()
            order = rng.permutation(len(images))
            losses = []
            for start in range(0, len(order), cfg.batch_size):
                idx = order[start : start + cfg.batch_size]
                batch, target = images[idx], masks[idx]
                if cfg.augment:
                    flip = rng.random(len(idx)) < 0.5
                    batch = np.where(flip[:, None, None, None], batch[:, :, ::-1], batch)
                    target = np.where(flip[:, None, None], target[:, :, ::-1], target)
                    gain = rng.uniform(0.35, 1.3, (len(idx), 1, 1, 1))
                    batch = np.clip(batch.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                x = self._normalise(batch)
                y = torch.from_numpy(np.ascontiguousarray(target)).float().unsqueeze(1)
                y = y.to(self.device)
                logits = net(x)["out"]
                probs = torch.sigmoid(logits)
                dice = 1 - (2 * (probs * y).sum((1, 2, 3)) + 1) / (
                    probs.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1
                )
                loss = F.binary_cross_entropy_with_logits(logits, y) + dice.mean()
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                schedule.step()
                losses.append(float(loss.detach()))

            record = {"epoch": epoch, "loss": float(np.mean(losses))}
            if val is not None:
                record["val_iou"] = self._small_iou(*val)
                if record["val_iou"] > best:
                    best = record["val_iou"]
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            self.history.append(record)
            metrics = " ".join(f"{k} {v:.4f}" for k, v in record.items() if k != "epoch")
            print(f"  epoch {epoch + 1}/{cfg.epochs} {metrics}")

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.train_seconds = time.time() - started

    def _small_iou(self, images: np.ndarray, masks: np.ndarray) -> float:
        """Pooled IoU at input resolution — for checkpoint selection only."""
        import torch

        self.net.eval()
        inter = union = 0
        step = self.config.batch_size
        with torch.no_grad():
            for start in range(0, len(images), step):
                logits = self.net(self._normalise(images[start : start + step]))["out"]
                pred = (torch.sigmoid(logits[:, 0]) >= self.config.threshold).cpu().numpy()
                truth = masks[start : start + step]
                inter += int((pred & truth).sum())
                union += int((pred | truth).sum())
        return inter / union if union else 1.0

    # -- inference --------------------------------------------------------------

    def predict_batch(self, frames: Sequence[Frame]) -> list[Segmentation]:
        """JPEG on disk -> native-resolution mask and object-present flag."""
        import torch
        import torch.nn.functional as F

        if not frames:
            return []
        width, height = self.config.input_width, self.config.input_height
        decoded = [_decode_small(f, width, height) for f in frames]
        natives = {native for _, native in decoded}
        if len(natives) > 1:
            raise ValueError(f"frames have mixed native sizes {sorted(natives)}")
        native = natives.pop()
        self.net.eval()
        with torch.no_grad():
            logits = self.net(self._normalise(np.stack([d[0] for d in decoded])))["out"]
            logits = F.interpolate(logits, size=native, mode="bilinear", align_corners=False)
            threshold = float(np.log(self.config.threshold / (1 - self.config.threshold)))
            masks = (logits[:, 0] >= threshold).cpu().numpy()
        minimum = self.config.min_object_fraction * native[0] * native[1]
        return [Segmentation(mask=m, present=bool(np.count_nonzero(m) >= minimum)) for m in masks]

    def __call__(self, frame: Frame) -> Segmentation:
        return self.predict_batch([frame])[0]

    # -- persistence ------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "segmenter": self.name,
                "config": self.config.as_dict(),
                "state_dict": self.net.state_dict(),
                "train_seconds": self.train_seconds,
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> ObjectSegmenter:
        import torch

        doc = torch.load(Path(path), map_location="cpu", weights_only=False)
        config = dict(doc["config"], pretrained_backbone=False)  # the weights come from the file
        if device is not None:
            config["device"] = device
        segmenter = cls(SegmenterConfig.from_dict(config))
        segmenter.net.load_state_dict(doc["state_dict"])
        segmenter.train_seconds = doc.get("train_seconds")
        segmenter.history = doc.get("history", [])
        segmenter.net.to(segmenter.device).eval()
        return segmenter
