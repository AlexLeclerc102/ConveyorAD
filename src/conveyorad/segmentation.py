"""The segmentation stage of a Phase 2 pipeline, and how it is scored.

Phase 2 (README §7) gives the pipeline no object mask: it predicts one, and says for every
frame whether the part is there at all. This module holds the numpy-only pieces of that
contract — what a segmenter returns, the ground-truth segmenter the harness is checked with,
and the IoU / object-present accounting that goes into ``result.json`` — so the harness can
score a segmenter without importing torch. The trained baseline lives in
:mod:`conveyorad.methods.segmenter`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from conveyorad.index import Frame


@dataclass(frozen=True)
class Segmentation:
    """One frame's object mask, at native resolution, and the object-present decision.

    ``present`` is a separate output rather than ``mask.any()`` because a real segmenter
    emits speckle on an empty belt: the decision is the pipeline's own threshold on its own
    output, and the harness scores the decision it was given.
    """

    mask: np.ndarray
    present: bool


class Segmenter(Protocol):
    """Anything that turns a frame into a :class:`Segmentation`, from the image alone."""

    def __call__(self, frame: Frame) -> Segmentation: ...


def reference_mask_path(frame: Frame) -> Path:
    """Where ``{frame}_bg.png`` lives, derived from the image path.

    Derived rather than read off :attr:`Frame.object_mask`, because in Phase 2 the harness
    hands the pipeline a frame with that field cleared. Only ground-truth baselines may call
    this; a pipeline that does is reading the answer.
    """
    return frame.image.with_name(f"{frame.stem}_bg.png")


def load_reference_mask(frame: Frame) -> np.ndarray:
    from PIL import Image

    arr = np.asarray(Image.open(reference_mask_path(frame)))
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    return arr > 0


@dataclass
class OracleSegmenter:
    """Returns the reference object mask: a Phase 2 pipeline with a perfect segmenter.

    Deliberately reads ground truth. It exists so the harness can be checked — Phase 2 with
    this segmenter must reproduce Phase 1 exactly on every frame Phase 1 scores — and so the
    Phase 1 → Phase 2 gap of a real segmenter can be attributed to segmentation.
    """

    def __call__(self, frame: Frame) -> Segmentation:
        mask = load_reference_mask(frame)
        return Segmentation(mask=mask, present=bool(mask.any()))


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a boolean mask to ``(height, width)``."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == shape:
        return mask
    from PIL import Image

    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (shape[1], shape[0]), Image.NEAREST
    )
    return np.asarray(resized) > 127


@dataclass(frozen=True)
class FrameSegmentation:
    """One frame's predicted mask compared with the reference, reduced to counts."""

    intersection: int
    union: int
    object_in_view: bool
    predicted_present: bool

    @property
    def iou(self) -> float | None:
        return self.intersection / self.union if self.union else None


def compare_masks(
    predicted: np.ndarray, reference: np.ndarray, predicted_present: bool
) -> FrameSegmentation:
    """Counts for one frame; the prediction is resized to the reference if it differs."""
    predicted = resize_mask(predicted, reference.shape)
    return FrameSegmentation(
        intersection=int(np.count_nonzero(predicted & reference)),
        union=int(np.count_nonzero(predicted | reference)),
        object_in_view=bool(reference.any()),
        predicted_present=bool(predicted_present),
    )


@dataclass
class SegmentationMetrics:
    """Object segmentation and object-present decisions over one group of frames.

    ``iou`` pools intersections and unions over the group, so a large object weighs more
    than a sliver entering the field of view — the number a crop's placement actually
    depends on. ``mean_iou`` averages per frame and does the opposite; both are reported.
    Frames where both masks are empty have no IoU and are left out of both.

    The object-present counts treat "object present" as the positive class. The test set
    has only 14 frames without an object (README §6), so these are reported and not ranked.
    """

    n_frames: int = 0
    intersection: int = 0
    union: int = 0
    iou_sum: float = 0.0
    n_iou_frames: int = 0
    present: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    )

    def add(self, frame: FrameSegmentation) -> None:
        self.n_frames += 1
        self.intersection += frame.intersection
        self.union += frame.union
        if frame.iou is not None:
            self.iou_sum += frame.iou
            self.n_iou_frames += 1
        if frame.object_in_view:
            key = "tp" if frame.predicted_present else "fn"
        else:
            key = "fp" if frame.predicted_present else "tn"
        self.present[key] += 1

    @property
    def iou(self) -> float | None:
        return self.intersection / self.union if self.union else None

    @property
    def mean_iou(self) -> float | None:
        return self.iou_sum / self.n_iou_frames if self.n_iou_frames else None

    def as_dict(self) -> dict:
        return {
            "n_frames": self.n_frames,
            "iou": self.iou,
            "mean_iou": self.mean_iou,
            "n_iou_frames": self.n_iou_frames,
            "object_present": dict(self.present),
        }
