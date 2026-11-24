"""Where a frame's score comes from: the method's own, or its map on the object.

Every method returns an image-level ``score`` next to its ``anomaly_map``, and the harness
pools that score into views and passages. The score is each method's own reduction of
its map (a max, a classification head, a memory-bank distance...), and it is not always
the best number the map carries. Measured offline over the per-camera dumps (Phase 8
step 5, ``scripts/geometry/geometric_fusion.py``, control ``mask-topq``), replacing it by
**the mean of the top 1 % of the map inside the object mask** lifts the calibration-free
``fused`` passage AUROC from 0.74 to 0.97 for SuperSimpleNet (one_class_nominal), 0.79 to
0.99 (one_class_all_conditions), PatchCore 0.92 to 0.96 / 0.97, EfficientAD 0.94 to 0.99.
Dinomaly was already at 1.000 and stays there. The one regression is supervised
SuperSimpleNet, whose own score comes from a classification head trained on the defects
(supervised_all 1.000 -> 0.94), so this is a per-method choice, not a new default.

``object-top1`` needs no geometry and no calibration: only the map and the object mask the
protocol already has — the reference mask in Phase 1, the segmenter's in Phase 2.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

#: ``method`` keeps each method's own score; ``object-top1`` is the top-1 % map mean.
FRAME_SCORES = ("method", "object-top1")
DEFAULT_FRAME_SCORE = "method"
OBJECT_TOP_FRACTION = 0.01


def object_topq(anomaly_map: np.ndarray, object_mask: np.ndarray | None, q: float) -> float:
    """Mean of the highest ``q`` fraction of the map's values inside ``object_mask``.

    The mask is resized to the map if their shapes differ (any overlap counts). An empty
    mask, or none, falls back to the whole map rather than failing a frame.
    """
    values = np.asarray(anomaly_map, dtype=np.float64)
    if object_mask is not None:
        mask = np.asarray(object_mask, dtype=bool)
        if mask.shape != values.shape:
            from PIL import Image

            resized = Image.fromarray(mask.astype(np.float32)).resize(
                (values.shape[1], values.shape[0]), Image.BOX
            )
            mask = np.asarray(resized) > 0
        if mask.any():
            values = values[mask]
    values = values.ravel()
    k = max(1, int(np.ceil(q * values.size)))
    return float(np.partition(values, -k)[-k:].mean())


def rescore(prediction, frame, kind: str, q: float = OBJECT_TOP_FRACTION):
    """``prediction`` with its score replaced according to ``kind``.

    Phase 2 predictions carry their own object mask; Phase 1 ones do not, and the reference
    mask is read from the frame, as the methods' own crop does.
    """
    if kind == "method" or prediction.score is None:
        return prediction
    if kind != "object-top1":
        raise ValueError(f"frame score must be one of {FRAME_SCORES}, got {kind!r}")
    if prediction.anomaly_map is None:
        raise ValueError("frame score 'object-top1' needs anomaly maps (drop --no-maps)")
    mask = prediction.object_mask
    if mask is None:
        from conveyorad.methods.crop import load_object_mask

        mask = load_object_mask(frame)
    return replace(prediction, score=object_topq(prediction.anomaly_map, mask, q))


class RescoredPredictor:
    """A :class:`~conveyorad.evaluate.Predictor` whose frame score is :func:`rescore`'d."""

    def __init__(self, inner, kind: str, q: float = OBJECT_TOP_FRACTION):
        if kind not in FRAME_SCORES:
            raise ValueError(f"frame score must be one of {FRAME_SCORES}, got {kind!r}")
        self.inner, self.kind, self.q = inner, kind, q

    @property
    def sees_future(self) -> bool:
        return getattr(self.inner, "sees_future", False)

    def __call__(self, frame):
        from conveyorad.evaluate import FramePrediction

        prediction = self.inner(frame)
        if not isinstance(prediction, FramePrediction):
            raise ValueError("frame score 'object-top1' needs a FramePrediction with a map")
        return rescore(prediction, frame, self.kind, self.q)
