"""Pair bookkeeping of ``scripts/placement_floor.py``: which passages count as one object."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import placement_floor as pf


def key(label, cond, part, stamp):
    return f"connector/{label}/{cond}/{part}/exp_20250812_{stamp}"


def test_pairs_follow_parts_conditions_and_the_connector_table():
    scores = {
        key("NOK", "nominal", "2", "153602"): 1.0,
        key("NOK", "nominal", "2", "153620"): 1.5,
        key("NOK", "nominal", "2", "153636"): 1.25,
        key("NOK", "closed_shutter", "2", "154632"): 9.0,  # alone in its condition
        key("NOK", "nominal", "3", "153807"): 7.0,  # alone in its part
        key("OK", "nominal", "-", "151834"): 0.0,  # ok2, not turned
        key("OK", "nominal", "-", "151850"): 0.25,
        key("OK", "nominal", "-", "152310"): 0.0,  # ok4, turned
        key("OK", "nominal", "-", "152333"): 0.5,
        key("OK", "with_background_objects", "-", "152527"): 0.0,  # ok7, two conditions
        key("OK", "inc_speed", "-", "155644"): 2.0,
        key("OK", "nominal", "-", "151743"): 3.0,  # ok1 with one pass only: no pair
    }
    gaps = pf.pair_gaps(scores)
    assert sorted(gaps[pf.CATEGORIES[0]]) == pytest.approx([0.25, 0.25, 0.5])
    assert gaps[pf.CATEGORIES[1]] == pytest.approx([0.25])
    assert gaps[pf.CATEGORIES[2]] == pytest.approx([0.5])
    assert gaps[pf.CATEGORIES[3]] == pytest.approx([2.0])
    assert pf.CATEGORIES[0] not in pf.pair_gaps(scores, ok_only=True)
