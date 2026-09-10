"""Combining three per-camera models into one passage-level decision.

The per-camera protocol answers "can this camera tell?", and at that unit a passage the
camera never sees the defect in is a **negative** — that is the ``view`` unit of
:meth:`conveyorad.splits.Split.views`. The question an inspection line actually asks is
different: "is this part defective?", where a defect visible to *any* camera makes the
passage defective. Every NOK test passage is seen by at least one camera, so at that unit
the ceiling is a genuine 1.000, unlike the 0.975 / 0.950 / 0.975 of a single camera.

Getting there needs one predictor that spans all three cameras. Two ways: train a joint
model (``--protocol joint``), or keep the three per-camera models and fuse their scores.
This module is the second — the calibration-free multi-view fusion of README §7.4, which is
the deployable arrangement anyway, since no camera calibration was ever recorded.

**Equal-weight score pooling reaches the ceiling, for a method that is camera-robust in the
first place.** Swept offline over all four methods and 40 (frame pooler x camera rule x
calibration) configurations on ``one_class_nominal``, the best configuration is ``mean``
frame pooling, ``mean`` across cameras, **no calibration** — and under it Dinomaly fuses to
a passage AUROC of **1.000** against the real 1.000 ceiling, from 0.970 / 1.000 / 0.980 per
camera. EfficientAD reaches 0.940, PatchCore 0.920, SuperSimpleNet 0.740.

That falsifies the claim this module used to make (and README section 9 with it), that
recovering the gap to 1.000 needs weighted or feature-level fusion rather than pooling. The
old measurement was PatchCore-only, and PatchCore is one of the two methods whose camera_2
is near chance; **fusion is dominated by its weakest member exactly when there is one.**
Dinomaly has no weak camera and needs nothing cleverer than a mean. The open problem is
narrower than it looked: make fusion work when one camera is unreliable.

**Scores from independent models are not comparable, but equalising them is not obviously
right either.** Measured on PatchCore's OK-only validation frames, the three memory banks
give means of 1.66 / 1.69 / 1.71 — reassuringly close — but standard deviations of
0.132 / 0.068 / 0.059, so a raw pool lets camera_0 speak twice as loudly as camera_2, for
no reason connected to what either saw. Correcting that with a z-score nonetheless **lowers**
the fused passage AUROC, 0.920 to 0.870 for PatchCore under ``mean``/``mean``, because the
three cameras are not equally informative: camera_2 is at chance on its own, and equalising
the scales hands it an equal vote. The raw scale happens to down-weight it, since a narrow
spread contributes little to a pool.

So ``none`` is the default on measurement, not on principle — the effect is second-order
(0.05 either way) and method-dependent, where the pooler choice is worth 0.125, and another
method's scales could correlate with reliability the other way. Calibration is a per-method
choice, not a protocol one. It is fitted on **normal validation frames only**: the one-class
splits ship an OK-only validation set precisely so an operating point can be set without
touching a defect. See README section 9.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from conveyorad.evaluate import FramePrediction
from conveyorad.index import Frame

#: ``zscore`` subtracts the normal mean and divides by the normal spread, so that "how
#: unusual is this, in units of this camera's own noise" means the same thing on all three.
#: It is the scale-free choice, and it is not the default, because it does not score best
#: here — see the sweep above. ``percentile`` maps a score to its rank among the normal
#: validation scores, which is scale-free but saturates once a score is beyond every normal
#: one — and defects routinely are. ``none`` pools raw scores and wins on this data.
CalibrationKind = Literal["zscore", "percentile", "none"]

#: Raw pooling, on the 40-configuration sweep above. Every configuration with ``max`` in it
#: sits at the bottom of that table, and ``max``/``max``/``zscore`` — what the defaults used
#: to be — was the worst of the forty, 0.125 mean passage AUROC below this one.
DEFAULT_CALIBRATION: CalibrationKind = "none"


def camera_of(frame: Frame) -> str:
    return frame.image.parent.name


@dataclass
class CameraCalibration:
    """Per-camera affine (or rank) transform onto a shared scale."""

    kind: CalibrationKind = DEFAULT_CALIBRATION
    center: dict[str, float] = field(default_factory=dict)
    scale: dict[str, float] = field(default_factory=dict)
    normal_scores: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @classmethod
    def fit(
        cls,
        scores_by_camera: dict[str, Sequence[float]],
        kind: CalibrationKind = DEFAULT_CALIBRATION,
    ):
        """Fit from **normal** frames only — passing anything else leaks the test set."""
        calibration = cls(kind=kind)
        for camera, scores in scores_by_camera.items():
            values = np.asarray(list(scores), dtype=float)
            if values.size == 0:
                raise ValueError(f"no calibration scores for {camera}")
            calibration.center[camera] = float(values.mean())
            # A degenerate spread would turn the transform into a division by zero; falling
            # back to 1.0 leaves that camera on its raw scale, which is the honest default.
            spread = float(values.std())
            calibration.scale[camera] = spread if spread > 1e-12 else 1.0
            calibration.normal_scores[camera] = np.sort(values)
        return calibration

    def apply(self, camera: str, score: float) -> float:
        if self.kind == "none":
            return score
        if self.kind == "percentile":
            reference = self.normal_scores[camera]
            return float(np.searchsorted(reference, score) / max(1, reference.size))
        return (score - self.center[camera]) / self.scale[camera]

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "center": self.center,
            "scale": self.scale,
            "normal_scores": {k: v.tolist() for k, v in self.normal_scores.items()},
        }


@dataclass
class FusedPredictor:
    """Routes each frame to its own camera's model and rescales the result.

    Satisfies :class:`conveyorad.evaluate.Predictor`, so a single ``evaluate(split, ...)``
    call with no ``cameras=`` restriction produces frame, view **and** three-camera passage
    metrics in one pass — the harness already pools a passage's frames across cameras.
    """

    predictors: dict[str, object]
    calibration: CameraCalibration

    def __call__(self, frame: Frame) -> FramePrediction:
        camera = camera_of(frame)
        try:
            predictor = self.predictors[camera]
        except KeyError:  # pragma: no cover - guarded by the caller
            raise KeyError(f"no model for {camera}; have {sorted(self.predictors)}") from None

        prediction = predictor(frame)
        if not isinstance(prediction, FramePrediction):
            prediction = FramePrediction(score=float(prediction))

        score = self.calibration.apply(camera, prediction.score)
        amap = prediction.anomaly_map
        if amap is not None and self.calibration.kind == "zscore":
            # The same transform has to reach the map. Pixel metrics are accumulated over
            # every camera at once, so leaving three different map scales in the pool would
            # distort the pixel AUROC exactly the way raw score pooling distorts the
            # passage AUROC. Percentile calibration has no affine form, so it is left alone
            # and its pixel numbers stay per-camera comparisons only.
            amap = (amap - self.calibration.center[camera]) / self.calibration.scale[camera]
        return FramePrediction(score=float(score), anomaly_map=amap)


def calibrate_from_normal_frames(
    methods: dict[str, object],
    frames_by_camera: dict[str, Sequence[Frame]],
    *,
    kind: CalibrationKind = DEFAULT_CALIBRATION,
    batch_size: int = 8,
) -> CameraCalibration:
    """Score each camera's normal validation frames and fit the transform."""
    scores: dict[str, list[float]] = {}
    for camera, frames in frames_by_camera.items():
        method = methods[camera]
        collected: list[float] = []
        for start in range(0, len(frames), batch_size):
            chunk = list(frames[start : start + batch_size])
            collected += [p.score for p in method.predict(chunk, with_maps=False)]
        scores[camera] = collected
    return CameraCalibration.fit(scores, kind=kind)


def build_fused_predictor(
    methods: dict[str, object],
    test_frames_by_camera: dict[str, Iterable[Frame]],
    calibration: CameraCalibration,
    *,
    with_maps: bool = True,
) -> FusedPredictor:
    """Wrap each camera's model in its own batched predictor, then fuse."""
    return FusedPredictor(
        predictors={
            camera: methods[camera].predictor(list(frames), with_maps=with_maps)
            for camera, frames in test_frames_by_camera.items()
        },
        calibration=calibration,
    )
