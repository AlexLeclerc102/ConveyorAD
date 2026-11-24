"""The map-based frame score (``--frame-score object-top1``).

It replaces each method's own image score by the mean of the hottest 1 % of its map inside
the object, so the two things that must hold are that it reads the map *inside the
object only*, and that it leaves the default path, and unscored Phase 2 frames, untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conveyorad.evaluate import FramePrediction
from conveyorad.frame_score import RescoredPredictor, object_topq, rescore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_benchmark


def test_top_fraction_is_the_mean_of_the_hottest_pixels():
    amap = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert object_topq(amap, None, 0.05) == pytest.approx(np.mean([95, 96, 97, 98, 99]))
    assert object_topq(amap, None, 1e-6) == 99.0  # at least one pixel


def test_only_the_object_counts():
    """A hot spot off the part (a distractor, glare on the belt) must not reach the score."""
    amap = np.zeros((20, 20), np.float32)
    amap[0, 0] = 100.0  # off the object
    amap[10:12, 10:12] = 3.0
    mask = np.zeros((20, 20), bool)
    mask[8:14, 8:14] = True
    assert object_topq(amap, mask, 0.01) == pytest.approx(3.0)


def test_a_mask_at_another_resolution_is_resized():
    amap = np.zeros((10, 10), np.float32)
    amap[:, 5:] = 1.0
    mask = np.zeros((40, 40), bool)
    mask[:, 20:] = True
    assert object_topq(amap, mask, 0.5) == pytest.approx(1.0)


def test_an_empty_mask_falls_back_to_the_whole_map():
    amap = np.full((4, 4), 2.0, np.float32)
    assert object_topq(amap, np.zeros((4, 4), bool), 0.1) == pytest.approx(2.0)


def test_the_default_and_unscored_frames_are_left_alone():
    p = FramePrediction(score=0.3, anomaly_map=np.ones((4, 4), np.float32))
    assert rescore(p, None, "method") is p
    unscored = FramePrediction(score=None, object_mask=np.ones((4, 4), bool))
    assert rescore(unscored, None, "object-top1") is unscored


def test_phase_2_uses_the_pipeline_mask_and_keeps_it():
    amap = np.zeros((8, 8), np.float32)
    amap[0, :] = 9.0  # outside the predicted object
    amap[4, 4] = 1.0
    mask = np.zeros((8, 8), bool)
    mask[3:6, 3:6] = True
    p = FramePrediction(score=0.0, anomaly_map=amap, object_mask=mask, object_present=True)
    out = rescore(p, None, "object-top1")
    assert out.score == pytest.approx(1.0)
    assert out.object_mask is mask and out.object_present


def test_phase_1_reads_the_reference_mask(toy_split):
    from conveyorad.methods.crop import load_object_mask

    frame = next(f for f, _ in toy_split.frames("test", require_object=True))
    reference = load_object_mask(frame)
    amap = np.where(reference, 1.0, 50.0).astype(np.float32)  # hot only off the object
    out = rescore(FramePrediction(score=0.0, anomaly_map=amap), frame, "object-top1")
    assert out.score == pytest.approx(1.0)


def test_a_map_less_prediction_is_an_error_not_a_silent_default():
    with pytest.raises(ValueError, match="needs anomaly maps"):
        rescore(FramePrediction(score=1.0), None, "object-top1")
    wrapped = RescoredPredictor(lambda frame: 1.0, "object-top1")
    with pytest.raises(ValueError, match="FramePrediction"):
        wrapped(None)
    with pytest.raises(ValueError, match="frame score must be one of"):
        RescoredPredictor(lambda frame: 1.0, "max")


def test_results_of_a_non_default_score_never_overwrite_the_default_ones():
    assert run_benchmark.protocol_dir("fused", SimpleNamespace(frame_score="method")) == "fused"
    assert (
        run_benchmark.protocol_dir("fused", SimpleNamespace(frame_score="object-top1"))
        == "fused-object-top1"
    )
    assert run_benchmark.protocol_dir("joint", SimpleNamespace()) == "joint"
