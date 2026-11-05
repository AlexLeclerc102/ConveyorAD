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

**Reliability weighting was the last unmeasured claim of this module, and it does not
survive contact with the one split it can actually be tested on.**
:func:`reliability_weights` turns each camera's *labelled* validation AUROC into a weight —
the "validation-measured separability" this section always meant — but almost no split ships
one. The one-class splits' validation is OK-only by construction (§7.4), so there are no
defects to measure separability against without touching the test set. Only the supervised
splits carry real validation labels, and only SuperSimpleNet has a supervised path (§7); so
``supersimplenet`` / ``supervised_all`` is the *only* configuration where this function's
input is not a leak. Measured there (``scripts/reliability_fusion.py``, pooling all three
cameras' test frames into one ROC — the honest fused baseline, not a mean of three separate
ones): validation AUROC is 0.997-1.000 on every camera, so the weights it produces are
0.997-1.002 — indistinguishable from equal. There is no weak camera to down-weight on this
split, so reliability weighting collapses to the z-scored baseline, which is **worse** than
unweighted pooling at both units it was aimed at (frame 0.840 vs 0.879, pixel 0.876 vs
0.896) — the same z-scoring-hurts-PatchCore effect two paragraphs up, for the same reason.

The methods that *do* have a weak camera (PatchCore and EfficientAD, both near chance on
camera_2) have no supervised split, so their reliability cannot be measured this way without
scoring the weight against the same test defects the fusion is then graded on. That is the
honest shape of the open problem: the only measurable case has nothing to fix, and the case
with something to fix is not measurable — not "insufficient tuning," a mismatch between what
this dataset's splits can supply and what the method needs to be told.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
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

    @property
    def sees_future(self) -> bool:
        """Whether any camera's predictor prefetches; see :class:`conveyorad.evaluate.Predictor`."""
        return any(getattr(p, "sees_future", False) for p in self.predictors.values())

    def __call__(self, frame: Frame) -> FramePrediction:
        camera = camera_of(frame)
        try:
            predictor = self.predictors[camera]
        except KeyError:  # pragma: no cover - guarded by the caller
            raise KeyError(f"no model for {camera}; have {sorted(self.predictors)}") from None

        prediction = predictor(frame)
        if not isinstance(prediction, FramePrediction):
            prediction = FramePrediction(score=float(prediction))
        if prediction.score is None:  # Phase 2, no object: nothing to calibrate
            return prediction

        score = self.calibration.apply(camera, prediction.score)
        amap = prediction.anomaly_map
        if amap is not None and self.calibration.kind == "zscore":
            # The same transform has to reach the map. Pixel metrics are accumulated over
            # every camera at once, so leaving three different map scales in the pool would
            # distort the pixel AUROC exactly the way raw score pooling distorts the
            # passage AUROC. Percentile calibration has no affine form, so it is left alone
            # and its pixel numbers stay per-camera comparisons only.
            amap = (amap - self.calibration.center[camera]) / self.calibration.scale[camera]
        # ``replace`` rather than a fresh prediction, so a Phase 2 pipeline's object mask and
        # object-present decision survive the calibration.
        return replace(prediction, score=float(score), anomaly_map=amap)


def reliability_weights(
    val_scores: dict[str, Sequence[float]],
    val_labels: dict[str, Sequence[int]],
) -> dict[str, float]:
    """Per-camera weight from validation-measured separability (README §7.4).

    ``val_scores``/``val_labels`` must carry **real** labels — only the supervised splits
    ship a validation set with defects, since the one-class splits' validation is OK-only by
    design (:func:`calibrate_from_normal_frames`). Separability is that camera's own
    validation frame AUROC; a camera at or below chance gets weight 0 rather than a negative
    one. Weights are normalised to mean 1 so a fully-reliable set of cameras reproduces
    unweighted pooling exactly, rather than silently rescaling the fused score.
    """
    from conveyorad.metrics import roc_auc

    raw = {}
    for camera, scores in val_scores.items():
        auroc = roc_auc(np.asarray(list(scores), dtype=float), np.asarray(list(val_labels[camera])))
        raw[camera] = max(0.0, (auroc if auroc is not None else 0.5) - 0.5)
    mean = float(np.mean(list(raw.values())))
    if mean <= 0:
        return dict.fromkeys(raw, 1.0)
    return {c: v / mean for c, v in raw.items()}


def calibrate_from_normal_frames(
    methods: dict[str, object],
    frames_by_camera: dict[str, Sequence[Frame]],
    *,
    kind: CalibrationKind = DEFAULT_CALIBRATION,
    batch_size: int = 8,
    segmenter=None,
    frame_score: str = "method",
) -> CameraCalibration:
    """Score each camera's normal validation frames and fit the transform.

    With a ``segmenter`` (Phase 2) the frames go through the same segmenter-plus-crop
    pipeline as the test frames, blind, so the operating point is set on the scores the run
    will actually produce rather than on reference-mask crops it will never see.

    ``frame_score`` (:mod:`conveyorad.frame_score`) has to match the test predictor's, or
    the transform is fitted on one scale and applied to another; a map-based score makes
    the validation pass compute maps.
    """
    from conveyorad.evaluate import blind
    from conveyorad.frame_score import rescore

    scores: dict[str, list[float]] = {}
    for camera, frames in frames_by_camera.items():
        method = methods[camera]
        predict = method.predict
        if segmenter is not None:
            from conveyorad.methods.pipeline import Pipeline

            pipeline = Pipeline(
                {camera: method}, segmenter=segmenter, with_maps=frame_score != "method"
            )
            frames = [blind(f) for f in frames]

            def predict(chunk, with_maps=False, pipeline=pipeline):
                return pipeline.predict_batch(chunk)

        collected: list[float] = []
        for start in range(0, len(frames), batch_size):
            chunk = list(frames[start : start + batch_size])
            # A Phase 2 frame with no object is unscored and says nothing about the scale.
            predictions = predict(chunk, with_maps=frame_score != "method")
            predictions = [
                rescore(p, f, frame_score) for p, f in zip(predictions, chunk, strict=True)
            ]
            collected += [p.score for p in predictions if p.score is not None]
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
