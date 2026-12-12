"""``scripts/pooling_visibility.py``: unit composition, position matching, fold pooling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pooling_visibility as pv
from pooling_sweep import POOLERS

from conveyorad.metrics import fold_pooled_auroc, roc_auc

MEAN_MAX = {"mean": POOLERS["mean"], "max": POOLERS["max"]}


def view(scores, visible, passage_y):
    return {
        "score": np.asarray(scores, dtype=float),
        "y": np.asarray(visible, dtype=bool),
        "passage_y": passage_y,
    }


def planted(rng, n_views, *, shift, n_visible=12, n_hidden=12):
    """Normal frames ~ N(0, 1); a visible defect adds ``shift``; hidden frames add nothing."""
    views = {}
    for i in range(n_views):
        views[(f"ok{i}", "camera_0")] = view(rng.normal(size=24), np.zeros(24), 0)
        scores = rng.normal(size=n_visible + n_hidden)
        visible = np.r_[np.zeros(n_hidden // 2), np.ones(n_visible), np.zeros(n_hidden // 2)]
        views[(f"nok{i}", "camera_0")] = view(scores + shift * visible, visible, 1)
    return views


@pytest.mark.parametrize("n", [6, 7, 20, 41])
def test_matched_indices_are_distinct_ordered_and_inside_the_view(n):
    rng = np.random.default_rng(n)
    for _ in range(200):
        positions = np.sort(rng.random(6))
        idx = pv.matched_indices(positions, n)
        assert np.all(np.diff(idx) > 0)
        assert idx[0] >= 0 and idx[-1] <= n - 1


def test_matched_indices_keep_edge_positions_at_the_edges():
    assert pv.matched_indices(np.array([0.0, 0.5, 1.0]), 21).tolist() == [0, 10, 20]
    # three frames at the very end of a view map to its three last frames
    assert pv.matched_indices(np.array([1.0, 1.0, 1.0]), 10).tolist() == [7, 8, 9]
    with pytest.raises(ValueError):
        pv.matched_indices(np.linspace(0, 1, 5), 4)


def test_only_views_with_enough_frames_of_each_kind_are_defective_units():
    assert pv.eligible(view(np.zeros(12), [1] * 6 + [0] * 6, 1), 6)
    assert not pv.eligible(view(np.zeros(12), [1] * 7 + [0] * 5, 1), 6)
    assert not pv.eligible(view(np.zeros(12), [0] * 12, 1), 6)  # never shows the defect
    assert not pv.eligible(view(np.zeros(12), [0] * 12, 0), 6)  # a normal view


def test_units_contain_exactly_k_visible_frames():
    # visible frames score 1, hidden 0, so a unit's mean is k / L exactly; normal frames
    # score -1, so every comparison is won and the win matrix is all ones.
    views = {
        ("nok", "camera_0"): view([0] * 8 + [1] * 8, [0] * 8 + [1] * 8, 1),
        ("ok", "camera_0"): view([-1.0] * 20, [0] * 20, 0),
    }
    seen = []
    poolers = {"mean": lambda s: seen.append(float(s.mean())) or float(s.mean())}
    out = pv.fold_wins(views, length=4, draws=3, poolers=poolers)
    assert np.all(out["wins"]["mean"] == 1.0)
    positives = [s for s in seen if s >= 0][: 5 * 3]  # k = 0..4, three draws each
    assert positives == [k / 4 for k in range(5) for _ in range(3)]


def test_no_visible_frame_and_no_part_effect_is_chance():
    # 120 views a side: the AUROC of two identical populations is within ~0.04 of 0.5
    views = planted(np.random.default_rng(0), 120, shift=3.0)
    out = pv.pooled([pv.fold_wins(views, length=6, draws=5, poolers=MEAN_MAX)], {}, n_boot=0)
    assert out["auroc"]["mean"][0] == pytest.approx(0.5, abs=0.1)
    assert out["auroc"]["max"][0] == pytest.approx(0.5, abs=0.1)


def test_max_wins_when_one_frame_shows_a_strong_defect():
    views = planted(np.random.default_rng(1), 40, shift=3.0)
    out = pv.pooled([pv.fold_wins(views, length=12, draws=40, poolers=MEAN_MAX)], {}, n_boot=200)
    assert out["auroc"]["max"][1] > out["auroc"]["mean"][1] + 0.08
    assert out["mean_minus_max_ci"][1][1] < 0
    assert "max ahead at k = 1" in pv.crossover(out, 12)


def test_mean_wins_when_every_frame_shows_a_weak_defect():
    views = planted(np.random.default_rng(2), 40, shift=1.0)
    out = pv.pooled([pv.fold_wins(views, length=8, draws=40, poolers=MEAN_MAX)], {}, n_boot=0)
    assert out["auroc"]["mean"][8] > out["auroc"]["max"][8] + 0.05


def test_recorded_row_is_the_ordinary_auroc_of_the_whole_views():
    views = planted(np.random.default_rng(3), 15, shift=1.0)
    fold = pv.fold_wins(views, length=6, draws=2, poolers=MEAN_MAX)
    out = pv.pooled([fold], {}, n_boot=0)
    keys = fold["neg"] + fold["pos"]
    for name, pool in MEAN_MAX.items():
        scores = [pool(views[k]["score"]) for k in keys]
        labels = [views[k]["passage_y"] for k in keys]
        assert out["recorded"][name] == pytest.approx(roc_auc(scores, labels))


def test_folds_are_pooled_like_fold_pooled_auroc():
    # Two "models" with different score offsets: the defective views are scored by both,
    # each normal view by one. Pairs must stay inside a fold and each view weigh the same.
    rng = np.random.default_rng(4)
    base = planted(rng, 12, shift=1.0)
    nok = {k: v for k, v in base.items() if v["passage_y"]}
    ok = sorted(k for k, v in base.items() if not v["passage_y"])
    folds_views = []
    for part, offset in ((ok[:4], 0.0), (ok[4:], 50.0)):
        table = {k: view(v["score"] + offset, v["y"], 1) for k, v in nok.items()}
        table.update({k: view(base[k]["score"] + offset, base[k]["y"], 0) for k in part})
        folds_views.append(table)
    folds = [pv.fold_wins(v, length=6, draws=2, poolers=MEAN_MAX) for v in folds_views]
    out = pv.pooled(folds, {}, n_boot=0)
    reference = fold_pooled_auroc(
        [
            {str(k): (float(v["score"].mean()), v["passage_y"], k[0]) for k, v in table.items()}
            for table in folds_views
        ],
        n=0,
    )
    assert out["recorded"]["mean"] == pytest.approx(reference["auroc"])
    assert out["n_normal"] == 12 and out["n_defective"] == 12
