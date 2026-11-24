"""``scripts/operating_point.py``: the margin and the bracket on the validation threshold."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import operating_point as op


def test_threshold_bounds_bracket_every_possible_split_of_the_frames():
    # Two passes, two cameras. Whatever way the (shuffled) scores are dealt to the two
    # passes, the higher pass mean lies inside the bounds.
    rng = np.random.default_rng(0)
    counts = {"a": {"camera_0": 5, "camera_1": 7}, "b": {"camera_0": 6, "camera_1": 4}}
    scores = {"camera_0": rng.normal(size=11).tolist(), "camera_1": rng.normal(size=11).tolist()}
    low, high = op.threshold_bounds(scores, counts)
    for _ in range(500):
        pass_a, pass_b = [], []
        for camera, values in scores.items():
            dealt = rng.permutation(values)
            n = counts["a"][camera]
            pass_a += dealt[:n].tolist()
            pass_b += dealt[n:].tolist()
        assert low - 1e-12 <= max(np.mean(pass_a), np.mean(pass_b)) <= high + 1e-12


def test_threshold_bounds_are_attained():
    # one camera, sorted scores: the upper bound is the mean of the top frames of the
    # shorter pass; the lower bound is the mean of everything.
    counts = {"a": {"camera_0": 2}, "b": {"camera_0": 3}}
    low, high = op.threshold_bounds({"camera_0": [1.0, 2.0, 3.0, 4.0, 5.0]}, counts)
    assert low == pytest.approx(3.0)
    assert high == pytest.approx(4.5)


def test_threshold_bounds_refuse_a_frame_count_that_does_not_match():
    with pytest.raises(ValueError):
        op.threshold_bounds({"camera_0": [1.0, 2.0]}, {"a": {"camera_0": 3}})


def test_fold_summary_margin_and_counts():
    test = {
        "ok1": (1.0, 0),
        "ok2": (2.0, 0),
        "ok3": (3.0, 0),
        "nok1": (4.0, 1),
        "nok2": (6.0, 1),
        "nok3": (8.0, 1),
    }
    out = op.fold_summary(test, (1.5, 2.5))
    # gap 4 - 3 = 1, medians 6 and 2
    assert out["margin"] == pytest.approx(0.25)
    assert out["false_alarms_min"] == ["ok3"]  # above the upper bound: certain
    assert out["false_alarms_max"] == ["ok2", "ok3"]
    assert out["missed_min"] == [] and out["missed_max"] == []
    assert out["missed_at_test_zero_fa"] == 0


def test_fold_summary_negative_margin_when_the_groups_overlap():
    test = {"ok1": (1.0, 0), "ok2": (5.0, 0), "nok1": (4.0, 1), "nok2": (9.0, 1)}
    out = op.fold_summary(test, (4.5, 6.0))
    assert out["margin"] < 0
    assert out["missed_min"] == ["nok1"]  # at or below the lower bound: certain
    assert out["missed_at_test_zero_fa"] == 1
