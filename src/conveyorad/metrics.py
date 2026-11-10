"""Metric primitives for the ConveyorAD benchmark.

Pure NumPy — no scikit-learn, no SciPy — so the harness stays installable next to any
method's own pinned dependency set.

Two regimes are needed, and they are very different in scale:

* **Image / view / passage level.** A few thousand scores. Held exactly in memory and
  ranked (:func:`roc_auc`, :func:`average_precision`).
* **Pixel level.** The test set has 1.1e10 pixels — 4.7e8 even when Phase 1 restricts
  scoring to the object mask — so nothing can hold every pixel score. But the *positive*
  pixels number only ~1.4e6 (a defect covers ~600 px of a 4.5 Mpx frame), which is the
  asymmetry :class:`PixelAccumulator` exploits: positives are kept exactly, negatives go
  into a streaming histogram whose range grows to fit the data. Every pixel metric is then
  computed from the exact positives against a histogram-interpolated negative CDF.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: ``np.trapezoid`` is NumPy >= 2; the project supports 1.24 upwards.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # noqa: NPY201

#: Upper limit of the false-positive rate that PRO integrates over, per the MVTec AD
#: convention. The curve is normalised by this, so a perfect map still scores 1.0.
PRO_FPR_LIMIT = 0.3


# ---------------------------------------------------------------------------------
# exact, ranked metrics — for the units small enough to hold in memory
# ---------------------------------------------------------------------------------


def roc_auc(scores, labels) -> float | None:
    """Area under the ROC curve. ``None`` when one class is absent.

    Ties are handled by mid-ranks, so a constant score gives exactly 0.5.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = _mid_ranks(scores[order])
    rank_sum = ranks[labels[order]].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _mid_ranks(sorted_scores: np.ndarray) -> np.ndarray:
    """1-based ranks of already-sorted values, averaged within each group of ties."""
    n = sorted_scores.size
    is_new = np.r_[True, sorted_scores[1:] != sorted_scores[:-1]]
    group = np.cumsum(is_new) - 1
    starts = np.flatnonzero(is_new)
    ends = np.r_[starts[1:], n] - 1
    return ((starts + ends + 2) / 2.0)[group]  # mean of the run's 1-based ranks


#: Resamples behind an interval. 2 000 is well past where the percentile endpoints stop
#: moving at this sample size, and the whole thing costs milliseconds on 25 units.
BOOTSTRAP_DRAWS = 2000


def bootstrap_auroc_ci(
    scores,
    labels,
    clusters=None,
    *,
    n: int = BOOTSTRAP_DRAWS,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for :func:`roc_auc`, resampling whole clusters.

    **Why any interval at all.** The test set is 5 OK and 20 NOK passages, so a passage
    AUROC is a rank statistic over 100 pairs: its resolution is 0.01 and a 0.05 difference
    is five swapped pairs. A table of three-decimal AUROCs implies a precision the data
    does not have, and the honest fix is to publish the width alongside the number.

    **Why clusters.** ``clusters`` labels which observations are one draw from the
    population — the passage, not the frame. The 33 frames of one passage are 33 views of
    one physical part under one condition; resampling them independently would treat them
    as 33 trials and shrink the interval by roughly the square root of that, which is how a
    frame-level AUROC comes to look ten times better determined than it is. Passing
    ``None`` makes every observation its own cluster, which is correct only when the units
    already are independent (a view- or passage-level score).

    **What it still overstates.** The right unit is arguably the physical *part* — 25
    passages are about six objects — but the test split has three object groups, too few to
    resample. So passages are the finest defensible unit and these intervals are optimistic
    to that extent. Say so wherever they are published.

    Returns ``None`` when the statistic is undefined (one class absent, no draws, ``n`` of
    zero), matching :func:`roc_auc`.
    """
    if n <= 0:
        return None
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if roc_auc(scores, labels) is None:
        return None

    if clusters is None:
        members = [np.array([i]) for i in range(scores.size)]
    else:
        order: dict[object, list[int]] = {}
        for i, key in enumerate(clusters):
            order.setdefault(key, []).append(i)
        members = [np.asarray(v) for v in order.values()]

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        picked = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[j] for j in picked])
        value = roc_auc(scores[idx], labels[idx])
        if value is not None:
            draws.append(value)
    if not draws:
        return None
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return float(np.percentile(draws, lo)), float(np.percentile(draws, hi))


def fold_pooled_auroc(
    folds,
    *,
    n: int = BOOTSTRAP_DRAWS,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict | None:
    """AUROC over the units of several cross-validation folds, never comparing two models.

    ``folds`` holds one mapping per fold, ``{unit key: (score, label, cluster)}`` — the
    test units that fold's model scored. A unit can sit in the test set of one fold only
    (a rotated OK passage) or of every fold (the fixed test set).

    **Why not pool the scores.** Each fold is a different model, so its scores share no
    scale with the next fold's; ranking an OK passage scored by fold 0 against a NOK
    passage scored by fold 1 would measure the folds' offsets, not the detector. So pairs
    are formed *within* a fold only, and the folds' pair counts are summed.

    **Why weights.** Summing raw pair counts would count a fixed-test unit once per fold
    and a rotated one once in total. Each (fold, unit) is weighted by one over the number
    of folds whose test set holds that unit, so every distinct unit carries the same total
    weight, and a pair's weight is the product of its two units'. With one fold this is
    exactly :func:`roc_auc`.

    The interval resamples clusters (passages) as :func:`bootstrap_auroc_ci` does, with
    the same caveat: the physical part, not the passage, is the independent unit.

    Returns ``{"auroc", "auroc_ci", "n_normal", "n_anomalous", "per_fold"}`` — distinct
    units per class, and each fold's own AUROC — or ``None`` when no fold has both classes.
    """
    folds = [dict(f) for f in folds]
    seen: dict[str, int] = {}
    for fold in folds:
        for key in fold:
            seen[key] = seen.get(key, 0) + 1
    clusters = sorted({c for fold in folds for _, _, c in fold.values()})
    cluster_index = {c: i for i, c in enumerate(clusters)}

    prepared = []
    for fold in folds:
        keys = list(fold)
        scores = np.asarray([fold[k][0] for k in keys], dtype=np.float64)
        labels = np.asarray([fold[k][1] for k in keys]).astype(bool)
        weight = np.asarray([1.0 / seen[k] for k in keys])
        cl = np.asarray([cluster_index[fold[k][2]] for k in keys], dtype=int)
        neg, pos = ~labels, labels
        if not neg.any() or not pos.any():
            prepared.append(None)
            continue
        s_neg, s_pos = scores[neg][:, None], scores[pos][None, :]
        wins = (s_pos > s_neg) + 0.5 * (s_pos == s_neg)
        prepared.append((wins, weight[neg], weight[pos], cl[neg], cl[pos], scores, labels))
    if all(p is None for p in prepared):
        return None

    def statistic(multiplicity: np.ndarray) -> float | None:
        num = den = 0.0
        for item in prepared:
            if item is None:
                continue
            wins, w_neg, w_pos, c_neg, c_pos, _, _ = item
            a = w_neg * multiplicity[c_neg]
            b = w_pos * multiplicity[c_pos]
            num += float(a @ wins @ b)
            den += float(a.sum() * b.sum())
        return num / den if den > 0 else None

    point = statistic(np.ones(len(clusters)))
    ci = None
    if n > 0:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n):
            picked = rng.integers(0, len(clusters), len(clusters))
            value = statistic(np.bincount(picked, minlength=len(clusters)).astype(float))
            if value is not None:
                draws.append(value)
        if draws:
            lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
            ci = (float(np.percentile(draws, lo)), float(np.percentile(draws, hi)))

    labels_by_key = {k: bool(v[1]) for fold in folds for k, v in fold.items()}
    return {
        "auroc": point,
        "auroc_ci": ci,
        "n_normal": sum(not v for v in labels_by_key.values()),
        "n_anomalous": sum(labels_by_key.values()),
        "per_fold": [None if p is None else roc_auc(p[5], p[6]) for p in prepared],
    }


def average_precision(scores, labels) -> float | None:
    """Average precision, the step-wise sum ``sum_k (R_k - R_{k-1}) * P_k``.

    This is the interpolation-free definition used by ``sklearn.metrics.
    average_precision_score``, not the 11-point or trapezoidal PR area.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == labels.size:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    s = scores[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    # Only the last index of each run of tied scores is a valid operating point.
    keep = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[keep], fp[keep]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ---------------------------------------------------------------------------------
# streaming histogram — for the negative pixels, which cannot be stored
# ---------------------------------------------------------------------------------


class ScoreHistogram:
    """Counts of a stream of scores, over a range that grows to fit what arrives.

    The range is unknown up front because a method's anomaly maps are on an arbitrary
    scale, and the harness only gets one pass over them. So the first batch sets the
    range, and any later value outside it doubles the range: adjacent bins are merged
    pairwise (exact — no count is lost) and the freed bins extend both ends. Doubling
    means at most a handful of rebins, and with 2**16 bins the residual quantisation is
    far below the precision any of these metrics is read at.
    """

    def __init__(self, n_bins: int = 1 << 16) -> None:
        if n_bins < 4 or n_bins & (n_bins - 1):
            raise ValueError("n_bins must be a power of two >= 4")
        self.n_bins = n_bins
        self.counts = np.zeros(n_bins, dtype=np.int64)
        self.lo: float | None = None
        self.hi: float | None = None
        self.total = 0

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).ravel()
        if values.size == 0:
            return
        vmin, vmax = float(values.min()), float(values.max())
        if self.lo is None:
            span = vmax - vmin
            pad = span * 0.5 if span > 0 else max(abs(vmax), 1.0)
            self.lo, self.hi = vmin - pad, vmax + pad
        while vmin < self.lo or vmax >= self.hi:
            self._double()
        idx = ((values - self.lo) / (self.hi - self.lo) * self.n_bins).astype(np.int64)
        np.clip(idx, 0, self.n_bins - 1, out=idx)
        self.counts += np.bincount(idx, minlength=self.n_bins)
        self.total += values.size

    def _double(self) -> None:
        merged = self.counts.reshape(-1, 2).sum(axis=1)  # n_bins/2 bins, same range
        quarter = self.n_bins // 4
        self.counts = np.concatenate(
            [np.zeros(quarter, np.int64), merged, np.zeros(quarter, np.int64)]
        )
        half_span = (self.hi - self.lo) / 2
        self.lo -= half_span
        self.hi += half_span

    @property
    def edges(self) -> np.ndarray:
        return np.linspace(self.lo, self.hi, self.n_bins + 1)

    def count_below(self, thresholds: np.ndarray) -> np.ndarray:
        """Estimated number of stored values strictly below each threshold.

        Values inside a bin are assumed uniformly spread, which makes the estimate
        continuous in the threshold — important because the thresholds are the exact
        positive scores, which would otherwise all snap to bin boundaries.
        """
        thresholds = np.asarray(thresholds, dtype=np.float64)
        if self.total == 0:
            return np.zeros(thresholds.shape)
        cum = np.concatenate([[0.0], np.cumsum(self.counts, dtype=np.float64)])
        pos = (thresholds - self.lo) / (self.hi - self.lo) * self.n_bins
        pos = np.clip(pos, 0.0, float(self.n_bins))
        return np.interp(pos, np.arange(self.n_bins + 1, dtype=np.float64), cum)

    def count_at_or_above(self, thresholds: np.ndarray) -> np.ndarray:
        return self.total - self.count_below(thresholds)

    def threshold_at_fpr(self, fprs: np.ndarray) -> np.ndarray:
        """Score threshold whose survival function equals each target rate."""
        fprs = np.asarray(fprs, dtype=np.float64)
        if self.total == 0:
            return np.full(fprs.shape, np.inf)
        # survival[i] = fraction of values >= edges[i]; decreasing, so flip to interpolate.
        survival = (
            1.0 - np.concatenate([[0.0], np.cumsum(self.counts, dtype=np.float64)]) / self.total
        )
        edges = self.edges
        return np.interp(fprs, survival[::-1], edges[::-1])


# ---------------------------------------------------------------------------------
# connected components — PRO needs the ground-truth regions, not just the pixels
# ---------------------------------------------------------------------------------


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """8-connected components of a boolean mask, as flat indices into ``mask``.

    Run-length based: a defect touches a few dozen rows out of 1 842, so this scans only
    the rows that contain anything and unions overlapping runs between adjacent rows. That
    keeps PRO independent of SciPy/OpenCV without paying for a full-image labelling.
    """
    mask = np.asarray(mask, dtype=bool)
    _height, width = mask.shape
    runs: list[tuple[int, int, int]] = []  # (row, col_start, col_end_exclusive)
    runs_by_row: dict[int, list[int]] = {}
    for row in np.flatnonzero(mask.any(axis=1)).tolist():
        line = mask[row]
        edges = np.flatnonzero(np.diff(np.concatenate(([False], line, [False])).astype(np.int8)))
        ids = []
        for start, end in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True):
            ids.append(len(runs))
            runs.append((row, start, end))
        runs_by_row[row] = ids

    parent = list(range(len(runs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for row, ids in runs_by_row.items():
        above = runs_by_row.get(row - 1)
        if not above:
            continue
        for i in ids:
            _, a0, a1 = runs[i]
            for j in above:
                _, b0, b1 = runs[j]
                if b0 <= a1 and a0 <= b1:  # <= gives 8-connectivity (diagonal touch)
                    union(i, j)

    grouped: dict[int, list[tuple[int, int, int]]] = {}
    for i, run in enumerate(runs):
        grouped.setdefault(find(i), []).append(run)
    return [
        np.concatenate([np.arange(r * width + c0, r * width + c1) for r, c0, c1 in group])
        for group in grouped.values()
    ]


# ---------------------------------------------------------------------------------
# pixel-level accumulation
# ---------------------------------------------------------------------------------


@dataclass
class PixelMetrics:
    """Pixel-level result for one group of frames."""

    n_positive: int
    n_negative: int
    n_regions: int
    auroc: float | None
    ap: float | None
    pro: float | None

    def as_dict(self) -> dict:
        return {
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_regions": self.n_regions,
            "auroc": self.auroc,
            "ap": self.ap,
            "pro": self.pro,
        }


@dataclass
class PixelAccumulator:
    """Streams pixel scores into everything the pixel metrics need.

    Positives are kept exactly (they are few); negatives only as a histogram (they are
    ~300x more numerous). Each ground-truth region additionally keeps its own sorted score
    array, which is what makes PRO computable in one pass.
    """

    n_bins: int = 1 << 16
    max_region_pixels: int = 1 << 22
    negatives: ScoreHistogram = field(init=False)
    _positives: list[np.ndarray] = field(default_factory=list, repr=False)
    _regions: list[np.ndarray] = field(default_factory=list, repr=False)
    _region_pixels: int = 0

    def __post_init__(self) -> None:
        self.negatives = ScoreHistogram(self.n_bins)

    def add(self, scores: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None) -> None:
        """Add one frame.

        ``scores`` and ``truth`` are full-frame arrays; ``valid`` restricts scoring to a
        region of interest (the harness passes the object mask united with the defect, see
        :func:`conveyorad.evaluate.pixel_region`; ``None`` scores the whole frame).
        Regions for PRO are taken from ``truth`` *before* masking, then intersected, so a
        defect is never silently split into two regions by the valid mask.
        """
        scores = np.asarray(scores, dtype=np.float32)
        truth = np.asarray(truth, dtype=bool)
        if scores.shape != truth.shape:
            raise ValueError(f"score map {scores.shape} does not match mask {truth.shape}")
        if valid is None:
            keep = np.ones(truth.shape, dtype=bool)
        else:
            keep = np.asarray(valid, dtype=bool)
            if keep.shape != truth.shape:
                raise ValueError(f"valid mask {keep.shape} does not match {truth.shape}")

        flat_scores = scores.ravel()
        pos = truth & keep
        neg = (~truth) & keep
        if pos.any():
            self._positives.append(flat_scores[pos.ravel()])
        self.negatives.add(flat_scores[neg.ravel()])

        if truth.any() and self._region_pixels < self.max_region_pixels:
            keep_flat = keep.ravel()
            for idx in connected_components(truth):
                idx = idx[keep_flat[idx]]
                if idx.size:
                    self._regions.append(np.sort(flat_scores[idx]))
                    self._region_pixels += int(idx.size)

    @property
    def n_positive(self) -> int:
        return int(sum(p.size for p in self._positives))

    def compute(self) -> PixelMetrics:
        n_pos = self.n_positive
        n_neg = self.negatives.total
        if n_pos == 0 or n_neg == 0:
            return PixelMetrics(n_pos, n_neg, len(self._regions), None, None, None)

        positives = np.concatenate(self._positives).astype(np.float64)
        positives.sort()

        # AUROC = P(positive > negative), with ties counted as half.
        below = self.negatives.count_below(positives)
        auroc = float(below.mean() / n_neg)

        # AP over the distinct positive scores as thresholds: TP is exact, FP interpolated.
        thresholds = np.unique(positives)[::-1]
        tp = n_pos - np.searchsorted(positives, thresholds, side="left")
        fp = np.clip(self.negatives.count_at_or_above(thresholds), 0.0, n_neg)
        precision = tp / np.maximum(tp + fp, 1e-12)
        recall = tp / n_pos
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

        return PixelMetrics(n_pos, n_neg, len(self._regions), auroc, ap, self._pro())

    def _pro(self, n_points: int = 301) -> float | None:
        """Per-region overlap averaged over regions, integrated to :data:`PRO_FPR_LIMIT`.

        The curve is sampled at fixed FPR targets rather than at fixed thresholds: the
        thresholds that realise them are read off the negative histogram, which is exactly
        what that histogram is for.
        """
        if not self._regions or self.negatives.total == 0:
            return None
        fprs = np.linspace(0.0, PRO_FPR_LIMIT, n_points)
        thresholds = self.negatives.threshold_at_fpr(fprs)
        overlap = np.zeros(n_points)
        for region in self._regions:
            hit = region.size - np.searchsorted(region, thresholds, side="left")
            overlap += hit / region.size
        overlap /= len(self._regions)
        return float(_trapezoid(overlap, fprs) / PRO_FPR_LIMIT)
