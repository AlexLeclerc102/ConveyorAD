"""The segmentation stage of a Phase 2 pipeline, and how it is scored.

Phase 2 (README §7) gives the pipeline no object mask: it predicts one, and says for every
frame whether the part is there at all. This module holds the numpy-only pieces of that
contract — what a segmenter returns, the ground-truth segmenter the harness is checked with,
and the IoU / object-present accounting that goes into ``result.json`` — so the harness can
score a segmenter without importing torch. The trained baseline lives in
:mod:`conveyorad.methods.segmenter`.
"""

from __future__ import annotations

import json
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


# ------------------------------------------------------------------ per-frame dump
#
# ``segmentation.json`` sums a segmenter's test pass into counts, which says *how many*
# frames it got wrong and not *which*. The dump below keeps one record and one predicted
# mask per frame, so the results explorer can list the misses and show them next to the
# other two cameras at the same PTP instant.


def frames_dirname(partition: str) -> str:
    """Where a segmenter's per-frame dump of ``partition`` lives, next to its checkpoint."""
    return f"frames-{partition}"


SEGMENTATION_RECORDS_FILE = "segmentation.jsonl"

#: ``(width, height)`` the predicted masks are stored at: the segmenter's own input size,
#: so storing them there loses nothing the model resolved. About 2 KB a frame as a 1-bit PNG.
STORED_MASK_SIZE = (640, 480)


class SegmentationWriter:
    """One JSON record and one predicted mask per frame, under ``out_dir``::

        segmentation.jsonl
        masks/{passage}/{camera}/{stem}.png

    Everything is measured at native resolution against the reference mask, exactly as
    :func:`compare_masks` does, so the records add up to ``segmentation.json``.
    """

    def __init__(self, out_dir: str | Path, *, dataset_root: str | Path | None = None) -> None:
        self.out_dir = Path(out_dir)
        (self.out_dir / "masks").mkdir(parents=True, exist_ok=True)
        self.dataset_root = Path(dataset_root).expanduser().resolve() if dataset_root else None
        self._fh = (self.out_dir / SEGMENTATION_RECORDS_FILE).open("w")
        self.n_records = 0

    def add(
        self, passage, camera: str, frame: Frame, prediction: Segmentation, reference: np.ndarray
    ) -> dict:
        from PIL import Image

        predicted = resize_mask(prediction.mask, reference.shape)
        intersection = int(np.count_nonzero(predicted & reference))
        union = int(np.count_nonzero(predicted | reference))
        reference_px = int(np.count_nonzero(reference))
        predicted_px = int(np.count_nonzero(predicted))

        # The crop is centred on the predicted mask, so how far its centre sits from the
        # reference's decides what the anomaly model sees — more than the IoU does.
        shift = None
        if reference_px and predicted_px:
            ref_yx = np.argwhere(reference).mean(axis=0)
            pred_yx = np.argwhere(predicted).mean(axis=0)
            shift = float(np.hypot(*(ref_yx - pred_yx)) / np.sqrt(reference_px))

        relative = Path("masks") / passage.key.replace("/", "__") / camera / f"{frame.stem}.png"
        path = self.out_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        small = Image.fromarray(predicted.astype(np.uint8) * 255).resize(
            STORED_MASK_SIZE, Image.BOX
        )
        Image.fromarray(np.asarray(small) >= 128).save(path, optimize=True)

        record = {
            "id": f"{passage.key}/{camera}/{frame.stem}",
            "passage": passage.key,
            "passage_label": passage.label,
            "condition": passage.passage_type,
            "part_id": passage.part_id or "-",
            "passage_id": passage.passage_id,
            "camera": camera,
            "stem": frame.stem,
            "frame_index": frame.frame_index,
            "image": self._relative(frame.image),
            "object_in_view": bool(reference_px),
            "predicted_present": bool(prediction.present),
            "iou": intersection / union if union else None,
            "intersection": intersection,
            "union": union,
            "reference_px": reference_px,
            "predicted_px": predicted_px,
            "missed_px": reference_px - intersection,
            "extra_px": predicted_px - intersection,
            "centroid_shift_rel": shift,
            "mask": str(relative),
        }
        self._fh.write(json.dumps(record) + "\n")
        self.n_records += 1
        return record

    def _relative(self, path: Path) -> str:
        if self.dataset_root is None:
            return str(path)
        try:
            return str(Path(path).resolve().relative_to(self.dataset_root))
        except ValueError:
            return str(path)

    def close(self) -> Path:
        self._fh.close()
        return self.out_dir


def read_segmentation_records(directory: str | Path) -> list[dict]:
    with (Path(directory) / SEGMENTATION_RECORDS_FILE).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]
