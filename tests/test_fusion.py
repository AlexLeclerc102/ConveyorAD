"""Combining three per-camera models into one passage decision.

The arithmetic here decides whether a multi-view number means anything: three
independently fitted models produce scores on three different scales, and pooling them raw
silently hands every passage to whichever camera has the widest spread.
"""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.evaluate import FramePrediction
from conveyorad.methods.fusion import (
    CameraCalibration,
    FusedPredictor,
    camera_of,
    reliability_weights,
)

CAMERAS = ("camera_0", "camera_1", "camera_2")


@pytest.fixture
def normal_scores():
    rng = np.random.default_rng(0)
    # The spreads PatchCore actually produces on this dataset's validation frames.
    return {
        "camera_0": rng.normal(1.66, 0.132, 200),
        "camera_1": rng.normal(1.69, 0.068, 200),
        "camera_2": rng.normal(1.71, 0.059, 200),
    }


def test_zscore_puts_the_cameras_on_one_scale(normal_scores):
    calibration = CameraCalibration.fit(normal_scores, kind="zscore")
    for camera, scores in normal_scores.items():
        transformed = np.array([calibration.apply(camera, s) for s in scores])
        assert transformed.mean() == pytest.approx(0.0, abs=1e-9)
        assert transformed.std() == pytest.approx(1.0, abs=1e-9)


def test_raw_pooling_ranks_the_wide_camera_above_a_stronger_detection(normal_scores):
    """What the two calibrations do differently, stated as a test.

    camera_0's normal scores spread 2.2x wider than camera_2's. On raw scores a *milder*
    anomaly on camera_0 (1.5 of its own standard deviations) outranks a *stronger* one on
    camera_2 (2.0 of its); z-scoring reverses that.

    Which behaviour is *better* is an empirical question, and on this dataset raw pooling
    actually scores higher (paper, per-camera results) because camera_2 is near chance and
    its narrow spread usefully silences it. So this pins the arithmetic, not a preference.
    """
    mild_on_wide = normal_scores["camera_0"].mean() + 1.5 * normal_scores["camera_0"].std()
    strong_on_narrow = normal_scores["camera_2"].mean() + 2.0 * normal_scores["camera_2"].std()

    raw = CameraCalibration.fit(normal_scores, kind="none")
    assert raw.apply("camera_0", mild_on_wide) > raw.apply("camera_2", strong_on_narrow)

    zscored = CameraCalibration.fit(normal_scores, kind="zscore")
    assert zscored.apply("camera_0", mild_on_wide) < zscored.apply("camera_2", strong_on_narrow)

    # And equal evidence now scores equally, whichever camera saw it.
    two_sigma = {c: s.mean() + 2 * s.std() for c, s in normal_scores.items()}
    calibrated = [zscored.apply(c, two_sigma[c]) for c in CAMERAS]
    assert max(calibrated) - min(calibrated) < 1e-9


def test_percentile_calibration_is_monotonic_and_bounded(normal_scores):
    calibration = CameraCalibration.fit(normal_scores, kind="percentile")
    values = [calibration.apply("camera_0", s) for s in (1.0, 1.66, 1.9, 5.0)]
    assert values == sorted(values)
    assert values[0] == 0.0 and values[-1] == 1.0


def test_a_degenerate_spread_does_not_divide_by_zero():
    calibration = CameraCalibration.fit({"camera_0": [2.0] * 10}, kind="zscore")
    assert calibration.scale["camera_0"] == 1.0
    assert calibration.apply("camera_0", 3.0) == pytest.approx(1.0)


def test_fitting_on_an_empty_camera_is_an_error():
    with pytest.raises(ValueError, match="no calibration scores"):
        CameraCalibration.fit({"camera_0": []})


def test_reliability_weights_zero_a_chance_camera():
    """A camera whose validation frames it cannot separate should get no vote at all.

    README: this is the input a reliability-weighted fusion needs, and it is only
    measurable where validation carries real defect labels (the supervised splits).
    """
    rng = np.random.default_rng(0)
    perfect = np.r_[rng.normal(0, 1, 50), rng.normal(10, 1, 50)]  # cleanly separable
    chance = rng.normal(0, 1, 100)  # same distribution regardless of label
    labels = np.r_[np.zeros(50, int), np.ones(50, int)]

    weights = reliability_weights(
        {"camera_0": perfect, "camera_1": chance},
        {"camera_0": labels, "camera_1": labels},
    )
    assert weights["camera_1"] == 0.0
    assert weights["camera_0"] > 0.0


def test_reliability_weights_are_equal_when_cameras_are_equally_separable():
    """Three equally reliable cameras reduce weighting to plain equal-vote pooling."""

    def separable(seed):
        r = np.random.default_rng(seed)
        return np.r_[r.normal(0, 1, 50), r.normal(10, 1, 50)]

    labels = np.r_[np.zeros(50, int), np.ones(50, int)]
    scores = {c: separable(i) for i, c in enumerate(CAMERAS)}
    weights = reliability_weights(scores, dict.fromkeys(CAMERAS, labels))
    for w in weights.values():
        assert w == pytest.approx(1.0, abs=0.05)


def test_the_fused_predictor_routes_each_frame_to_its_own_camera(toy_split):
    """A frame must be scored by the model fitted on the camera that produced it."""
    frames = [f for f, _ in toy_split.frames("test", require_object=True)]
    by_camera = {c: [f for f in frames if camera_of(f) == c] for c in CAMERAS}
    assert all(by_camera.values())

    seen: dict[str, int] = dict.fromkeys(CAMERAS, 0)

    def make(camera, value):
        def predictor(frame):
            assert camera_of(frame) == camera, "frame routed to the wrong camera's model"
            seen[camera] += 1
            return FramePrediction(score=value, anomaly_map=np.full((4, 4), value, np.float32))

        return predictor

    calibration = CameraCalibration.fit(
        {c: np.random.default_rng(i).normal(1.0, 0.1, 50) for i, c in enumerate(CAMERAS)}
    )
    fused = FusedPredictor(
        predictors={c: make(c, 1.0 + 0.5 * i) for i, c in enumerate(CAMERAS)},
        calibration=calibration,
    )
    for frame in frames:
        fused(frame)
    assert all(seen[c] == len(by_camera[c]) for c in CAMERAS)


def test_the_map_is_rescaled_with_the_score(toy_split):
    """Pixel metrics pool every camera at once, so the maps need the same transform.

    Leaving three map scales in one pixel accumulator distorts the pixel AUROC in exactly
    the way raw score pooling distorts the passage AUROC.
    """
    frame = next(f for f, _ in toy_split.frames("test", require_object=True))
    camera = camera_of(frame)
    calibration = CameraCalibration.fit({camera: np.array([1.0, 2.0, 3.0])}, kind="zscore")

    fused = FusedPredictor(
        predictors={
            camera: lambda f: FramePrediction(
                score=4.0, anomaly_map=np.full((4, 4), 4.0, np.float32)
            )
        },
        calibration=calibration,
    )
    prediction = fused(frame)
    expected = (4.0 - calibration.center[camera]) / calibration.scale[camera]
    assert prediction.score == pytest.approx(expected)
    np.testing.assert_allclose(prediction.anomaly_map, expected, rtol=1e-6)


def test_an_unknown_camera_is_reported_not_guessed(toy_split):
    frame = next(f for f, _ in toy_split.frames("test", require_object=True))
    fused = FusedPredictor(predictors={}, calibration=CameraCalibration())
    with pytest.raises(KeyError, match="no model for"):
        fused(frame)
