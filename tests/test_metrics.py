"""Metric primitives, checked against brute-force definitions."""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.metrics import (
    PixelAccumulator,
    ScoreHistogram,
    average_precision,
    bootstrap_auroc_ci,
    connected_components,
    fold_pooled_auroc,
    roc_auc,
)


def brute_auc(scores, labels) -> float:
    """P(pos > neg) + 0.5 P(pos == neg), computed over every pair."""
    pos = np.asarray(scores)[np.asarray(labels).astype(bool)]
    neg = np.asarray(scores)[~np.asarray(labels).astype(bool)]
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (pos.size * neg.size))


def brute_ap(scores, labels) -> float:
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    y = np.asarray(labels).astype(bool)[order]
    s = np.asarray(scores)[order]
    total = 0.0
    prev_recall = 0.0
    n_pos = y.sum()
    for i in range(y.size):
        if i + 1 < y.size and s[i + 1] == s[i]:
            continue  # only the end of a tie group is an operating point
        tp = y[: i + 1].sum()
        precision = tp / (i + 1)
        recall = tp / n_pos
        total += (recall - prev_recall) * precision
        prev_recall = recall
    return float(total)


@pytest.mark.parametrize("seed", range(5))
def test_roc_auc_matches_pairwise_definition(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 6, size=200).astype(float)  # heavy ties on purpose
    labels = rng.integers(0, 2, size=200)
    assert roc_auc(scores, labels) == pytest.approx(brute_auc(scores, labels))


@pytest.mark.parametrize("seed", range(5))
def test_average_precision_matches_definition(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 6, size=120).astype(float)
    labels = rng.integers(0, 2, size=120)
    assert average_precision(scores, labels) == pytest.approx(brute_ap(scores, labels))


def test_perfect_and_constant_scores():
    labels = [0, 0, 0, 1, 1, 1]
    assert roc_auc([0, 1, 2, 3, 4, 5], labels) == 1.0
    assert roc_auc([5, 4, 3, 2, 1, 0], labels) == 0.0
    assert roc_auc([1] * 6, labels) == 0.5
    assert average_precision([1] * 6, labels) == pytest.approx(0.5)


def test_single_class_returns_none():
    assert roc_auc([1.0, 2.0], [0, 0]) is None
    assert average_precision([1.0, 2.0], [1, 1]) is None


def test_histogram_expands_range_without_losing_counts():
    hist = ScoreHistogram(n_bins=1024)
    hist.add(np.array([0.0, 1.0]))
    hist.add(np.array([-50.0, 90.0]))  # forces several doublings
    assert hist.total == 4
    assert hist.counts.sum() == 4
    assert hist.lo <= -50.0 < 90.0 < hist.hi


def test_histogram_cdf_tracks_the_empirical_one():
    rng = np.random.default_rng(0)
    values = rng.normal(size=200_000)
    hist = ScoreHistogram(n_bins=1 << 14)
    for chunk in np.array_split(values, 20):
        hist.add(chunk)
    probes = np.linspace(-3, 3, 41)
    exact = (values[:, None] < probes[None, :]).sum(axis=0)
    assert np.max(np.abs(hist.count_below(probes) - exact)) / values.size < 1e-3


def test_histogram_threshold_at_fpr_inverts_the_survival_function():
    rng = np.random.default_rng(1)
    values = rng.uniform(0, 1, size=100_000)
    hist = ScoreHistogram(n_bins=1 << 14)
    hist.add(values)
    targets = np.array([0.01, 0.1, 0.3])
    thresholds = hist.threshold_at_fpr(targets)
    realised = (values[:, None] >= thresholds[None, :]).mean(axis=0)
    assert np.allclose(realised, targets, atol=2e-3)


def test_connected_components_separates_and_joins():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:3, 1:3] = True  # square, 4 px
    mask[6, 6] = True  # diagonal chain, 8-connected -> one region of 2
    mask[7, 7] = True
    regions = connected_components(mask)
    assert sorted(r.size for r in regions) == [2, 4]
    flat = np.concatenate(regions)
    assert set(flat.tolist()) == set(np.flatnonzero(mask.ravel()).tolist())


def test_connected_components_on_empty_mask():
    assert connected_components(np.zeros((4, 4), dtype=bool)) == []


def test_pixel_accumulator_perfect_prediction():
    truth = np.zeros((64, 64), dtype=bool)
    truth[10:20, 10:20] = True
    truth[40:44, 40:44] = True
    acc = PixelAccumulator(n_bins=1 << 12)
    acc.add(truth.astype(np.float32), truth)
    acc.add(np.zeros((64, 64), np.float32), np.zeros((64, 64), bool))
    result = acc.compute()
    assert result.n_regions == 2
    assert result.auroc == pytest.approx(1.0, abs=1e-3)
    assert result.ap == pytest.approx(1.0, abs=1e-3)
    assert result.pro == pytest.approx(1.0, abs=1e-3)


def test_pixel_accumulator_random_prediction_is_chance():
    rng = np.random.default_rng(3)
    acc = PixelAccumulator(n_bins=1 << 12)
    for _ in range(8):
        truth = np.zeros((64, 64), dtype=bool)
        truth[20:30, 20:30] = True
        acc.add(rng.random((64, 64), dtype=np.float32), truth)
    result = acc.compute()
    assert result.auroc == pytest.approx(0.5, abs=0.02)
    assert result.pro == pytest.approx(0.15, abs=0.02)  # mean FPR over [0, 0.3]


def test_pixel_accumulator_respects_the_valid_mask():
    """Phase 1 scores only object pixels, so a false alarm off the object is invisible."""
    truth = np.zeros((32, 32), dtype=bool)
    truth[4:8, 4:8] = True
    valid = np.zeros((32, 32), dtype=bool)
    valid[:16, :16] = True
    scores = np.zeros((32, 32), dtype=np.float32)
    scores[truth] = 1.0
    scores[24:28, 24:28] = 5.0  # a big false positive outside the object

    masked = PixelAccumulator(n_bins=1 << 12)
    masked.add(scores, truth, valid)
    assert masked.compute().auroc == pytest.approx(1.0, abs=1e-3)

    unmasked = PixelAccumulator(n_bins=1 << 12)
    unmasked.add(scores, truth)
    assert unmasked.compute().auroc < 1.0


def test_pixel_accumulator_without_positives():
    acc = PixelAccumulator(n_bins=1 << 12)
    acc.add(np.zeros((8, 8), np.float32), np.zeros((8, 8), bool))
    result = acc.compute()
    assert result.auroc is None and result.pro is None


def test_pixel_accumulator_matches_exact_metrics():
    """The histogram is an approximation; check it against holding every pixel.

    This is the assumption the whole pixel path rests on — negatives are summarised, not
    stored — so it is checked against the exact ranked metrics on data small enough to
    keep, with the frame-to-frame score-scale drift a real method would produce.
    """
    rng = np.random.default_rng(7)
    acc = PixelAccumulator(n_bins=1 << 16)
    all_scores, all_truth = [], []
    for i in range(12):
        truth = np.zeros((96, 96), dtype=bool)
        truth[20:34, 30 + i : 44 + i] = True
        scores = rng.normal(loc=i * 0.3, scale=1.0, size=(96, 96)).astype(np.float32)
        scores[truth] += 1.5  # informative, but far from perfect
        acc.add(scores, truth)
        all_scores.append(scores.ravel())
        all_truth.append(truth.ravel())

    result = acc.compute()
    scores = np.concatenate(all_scores).astype(np.float64)
    labels = np.concatenate(all_truth)
    assert result.n_positive == int(labels.sum())
    assert result.auroc == pytest.approx(roc_auc(scores, labels), abs=1e-4)
    assert result.ap == pytest.approx(average_precision(scores, labels), abs=1e-3)
    assert 0.0 < result.pro < 1.0


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(20, int), np.ones(20, int)]
    scores = np.r_[rng.normal(0, 1, 20), rng.normal(1.2, 1, 20)]

    lo, hi = bootstrap_auroc_ci(scores, labels, n=500)
    point = roc_auc(scores, labels)
    assert 0.0 <= lo < point < hi <= 1.0


def test_bootstrap_is_deterministic_for_a_seed():
    labels = np.r_[np.zeros(15, int), np.ones(15, int)]
    scores = np.linspace(0, 1, 30)
    assert bootstrap_auroc_ci(scores, labels, n=200, seed=3) == bootstrap_auroc_ci(
        scores, labels, n=200, seed=3
    )


def test_clustering_widens_the_interval():
    """The point of the cluster argument: repeated members are not extra evidence.

    Ten passages of eight near-identical frames carry ten passages' worth of information,
    not eighty. Resampling frames independently would report an interval about sqrt(8)
    narrower than the data supports, which is the failure this guards.
    """
    rng = np.random.default_rng(1)
    scores, labels, clusters = [], [], []
    for passage in range(10):
        level = rng.normal(0.6 * (passage % 2), 0.7)
        scores += list(level + rng.normal(0, 0.02, 8))
        labels += [passage % 2] * 8
        clusters += [f"p{passage}"] * 8

    naive = bootstrap_auroc_ci(scores, labels, n=800)
    clustered = bootstrap_auroc_ci(scores, labels, clusters, n=800)
    assert (clustered[1] - clustered[0]) > 2 * (naive[1] - naive[0])


def test_bootstrap_returns_none_when_auroc_does():
    assert bootstrap_auroc_ci([0.1, 0.2, 0.3], [1, 1, 1], n=100) is None
    assert bootstrap_auroc_ci([0.1, 0.2], [0, 1], n=0) is None


# -- cross-validation folds ------------------------------------------------------------


def _fold(**units):
    """``key=(score, label)`` -> the ``{key: (score, label, cluster)}`` the metric takes."""
    return {k: (s, lab, k) for k, (s, lab) in units.items()}


def test_fold_pooled_auroc_with_one_fold_is_roc_auc():
    rng = np.random.default_rng(3)
    scores, labels = rng.normal(size=30), rng.integers(0, 2, 30)
    fold = {
        f"u{i}": (float(s), int(lab), f"u{i}")
        for i, (s, lab) in enumerate(zip(scores, labels, strict=True))
    }
    out = fold_pooled_auroc([fold], n=0)
    assert out["auroc"] == pytest.approx(roc_auc(scores, labels))
    assert out["per_fold"] == [pytest.approx(roc_auc(scores, labels))]


def test_fold_pooled_auroc_never_compares_across_folds():
    # Fold 1's scores are offset by +100. Pooling raw scores would rank fold 0's NOK below
    # fold 1's OK; within-fold pairing sees two perfectly separated folds.
    f0 = _fold(ok_a=(0.0, 0), nok=(1.0, 1))
    f1 = _fold(ok_b=(100.0, 0), nok=(101.0, 1))
    out = fold_pooled_auroc([f0, f1], n=0)
    assert out["auroc"] == pytest.approx(1.0)
    assert (out["n_normal"], out["n_anomalous"]) == (2, 1)


def test_fold_pooled_auroc_weights_every_distinct_unit_equally():
    # "fixed" is in both folds' test sets, each rotated OK in one. The NOK beats the fixed
    # OK in both folds and loses to "ok_b" in fold 1 only. Three distinct OK units of equal
    # weight, one of them misranked -> 2/3; counting "fixed" twice would give 3/4.
    f0 = _fold(fixed=(0.0, 0), ok_a=(0.0, 0), nok=(1.0, 1))
    f1 = _fold(fixed=(0.0, 0), ok_b=(2.0, 0), nok=(1.0, 1))
    out = fold_pooled_auroc([f0, f1], n=0)
    assert out["auroc"] == pytest.approx(2 / 3)
    assert out["per_fold"] == [pytest.approx(1.0), pytest.approx(0.5)]


def test_fold_pooled_auroc_interval_and_degenerate_input():
    rng = np.random.default_rng(0)
    folds = [
        {
            f"{f}-{i}": (float(rng.normal() + lab), lab, f"{f}-{i}")
            for i, lab in enumerate([0] * 4 + [1] * 8)
        }
        for f in range(3)
    ]
    out = fold_pooled_auroc(folds, n=300)
    lo, hi = out["auroc_ci"]
    assert lo <= out["auroc"] <= hi
    assert fold_pooled_auroc([_fold(a=(0.0, 0), b=(1.0, 0))]) is None
