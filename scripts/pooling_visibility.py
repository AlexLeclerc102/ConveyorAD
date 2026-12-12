"""Mean or max over a view's frames: how the answer depends on how long the defect is seen.

    uv run python scripts/pooling_visibility.py                       # base splits, dumps on disk
    uv run python scripts/pooling_visibility.py --cv                  # the connector-grouped folds
    uv run python scripts/pooling_visibility.py --method dinomaly --length 8 --draws 500
    uv run python scripts/pooling_visibility.py --cv --out outputs/pooling_visibility_cv

``scripts/pooling_sweep.py`` found that ``mean`` beats ``max`` as the frame pooler. In this
dataset a defective view shows its defect in most of its frames, which is the regime a mean
is built for. This script varies that share and measures both poolers along it, so the
finding comes with the range it holds over.

**The experiment.** Units of ``L`` frames are assembled from the stored per-frame scores of
one view (one camera, one model, one passage). A defective unit takes ``k`` frames in which
the defect is annotated and ``L - k`` frames of the same view in which it is not, for every
``k`` from 0 to ``L``. Visibility is ``k / L``. Each is compared with normal units of the same
length. ``k = 0`` is a unit of a defective part that never shows its defect: whatever
separates it from a normal unit is not the defect.

**Why the normal frames are matched by position.** In a view that sees the defect, the
frames that do not show it are not a random sample: about nine in ten are the first or last
fifth of the view, where the part is entering or leaving the field. Lowering ``k`` therefore
moves a defective unit towards the edges of its view. A normal unit drawn at random would
differ from it by position as well as by defect. So for every (normal view, defective unit)
pair the normal frames are taken at the same relative positions in their own view as the
defective unit's frames are in theirs. ``--negatives random`` gives the unmatched version,
to show how much the matching changes.

**Which views.** A defective view enters only if it has at least ``L`` frames of each kind,
so the same views are compared at every ``k``; the count is printed. Views of a defective
passage that never show the defect (part 7's stripe facing away) have no ``k > 0`` and are
left out. The view is the unit, not the passage: pooling the three cameras would tie ``k``
to which camera the frames come from, since the hidden frames come mostly from the camera
the defect faces away from, and the three models share no score scale.

**Statistic.** AUROC over (normal view, defective unit) pairs, averaged over ``--draws``
random compositions. A pair is formed between two views of the same camera and the same
fold only, since each (fold, camera) is its own model; every distinct view is weighted
equally, as in :func:`conveyorad.metrics.fold_pooled_auroc`. The interval
resamples clusters: a normal connector (both its passes) or a defective passage. The same
draws and the same resamples serve every pooler, so the interval on ``mean - max`` is paired.

Needs per-frame dumps: ``scripts/dump_predictions.py --protocol per-camera --no-maps`` for
each run (the fold runs keep only their checkpoints).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pooling_sweep import METHODS, POOLERS, dump_dir

from conveyorad.index import CAMERAS
from conveyorad.metrics import BOOTSTRAP_DRAWS
from conveyorad.predictions import read_records
from conveyorad.splits import SPLITS_DIR

DEFAULT_SPLITS = ("one_class_nominal", "one_class_all_conditions")
DEFAULT_POOLERS = ("mean", "max")

# ----------------------------------------------------------------------------- views


def build_views(records) -> dict[tuple[str, str], dict]:
    """``{(passage, camera): view}`` with the scored frames in time order.

    A view carries ``score`` and ``y`` (defect annotated in the frame) per frame, and
    ``passage_y`` (the OK/NOK folder).
    """
    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        if r["score"] is not None:
            grouped.setdefault((r["passage"], r["camera"]), []).append(r)
    views = {}
    for key, rs in grouped.items():
        rs.sort(key=lambda r: r["frame_index"])
        views[key] = {
            "score": np.array([r["score"] for r in rs], dtype=np.float64),
            "y": np.array([r["y"] for r in rs], dtype=bool),
            "passage_y": int(rs[0]["passage_y"]),
        }
    return views


def eligible(view: dict, length: int) -> bool:
    """A defective view with at least ``length`` frames showing the defect and as many not."""
    return bool(view["passage_y"] and view["y"].sum() >= length and (~view["y"]).sum() >= length)


def matched_indices(positions: np.ndarray, n: int) -> np.ndarray:
    """Distinct frame indices of an ``n``-frame view nearest to sorted relative positions.

    ``positions`` are in [0, 1], ascending. Each is rounded to a frame; collisions are
    pushed to the next free frame, then pulled back inside the view, so the result is
    strictly increasing. Needs ``len(positions) <= n``.
    """
    m = len(positions)
    if m > n:
        raise ValueError(f"cannot place {m} distinct frames in a view of {n}")
    idx = np.rint(np.asarray(positions) * (n - 1)).astype(int)
    for t in range(1, m):
        idx[t] = max(idx[t], idx[t - 1] + 1)
    for t in range(m - 1, -1, -1):
        idx[t] = min(idx[t], n - (m - t))
    return idx


def compare(a: float, b: float) -> float:
    """1 if the defective score ``a`` ranks above the normal score ``b``, 0.5 on a tie."""
    return 1.0 if a > b else (0.5 if a == b else 0.0)


# ----------------------------------------------------------------------------- one fold


def fold_wins(
    views: dict[tuple[str, str], dict],
    *,
    length: int,
    draws: int,
    poolers: dict,
    negatives: str = "matched",
    seed: int = 0,
) -> dict | None:
    """Mean win matrices of one model's views (one camera, one fold), for every ``k`` and pooler.

    Returns ``{"neg", "pos"`` (view keys), ``"wins"``: ``{pooler: array[k, neg, pos]}``,
    ``"recorded"``: ``{pooler: array[neg, pos]}``}`` or ``None`` without both classes.
    ``wins[p][k, i, j]`` is the share of draws in which defective view ``j``, composed
    with ``k`` visible frames, outranks normal view ``i``. ``recorded`` is the same
    comparison on the whole views, as recorded.
    """
    neg = sorted(k for k, v in views.items() if not v["passage_y"])
    pos = sorted(k for k, v in views.items() if eligible(v, length))
    if not neg or not pos:
        return None
    short = [k for k in neg if len(views[k]["score"]) < length]
    if short:
        raise ValueError(f"normal view shorter than --length {length}: {short[0]}")

    rng = np.random.default_rng(seed)
    wins = {p: np.zeros((length + 1, len(neg), len(pos))) for p in poolers}
    for j, pk in enumerate(pos):
        v = views[pk]
        n = len(v["score"])
        visible, hidden = np.flatnonzero(v["y"]), np.flatnonzero(~v["y"])
        for k in range(length + 1):
            for _ in range(draws):
                chosen = np.sort(
                    np.concatenate(
                        [
                            rng.choice(visible, k, replace=False),
                            rng.choice(hidden, length - k, replace=False),
                        ]
                    )
                )
                pos_pooled = {p: pool(v["score"][chosen]) for p, pool in poolers.items()}
                by_length: dict[int, np.ndarray] = {}  # views of one length share indices
                for i, nk in enumerate(neg):
                    s = views[nk]["score"]
                    if negatives == "random":
                        idx = rng.choice(len(s), length, replace=False)
                    else:
                        if len(s) not in by_length:
                            by_length[len(s)] = matched_indices(chosen / (n - 1), len(s))
                        idx = by_length[len(s)]
                    neg_scores = s[idx]
                    for p, pool in poolers.items():
                        wins[p][k, i, j] += compare(pos_pooled[p], pool(neg_scores))
    for p in poolers:
        wins[p] /= draws

    recorded = {
        p: np.array(
            [
                [compare(pool(views[pk]["score"]), pool(views[nk]["score"])) for pk in pos]
                for nk in neg
            ]
        )
        for p, pool in poolers.items()
    }
    return {"neg": neg, "pos": pos, "wins": wins, "recorded": recorded}


# ----------------------------------------------------------------------------- pooling folds


def pooled(
    folds: list[dict],
    connectors: dict[str, str],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """AUROC per pooler and ``k`` over the folds, with paired cluster-bootstrap intervals.

    Same weighting as :func:`conveyorad.metrics.fold_pooled_auroc`: a view's weight in a
    fold is one over the number of folds that scored it, and a pair's weight is the product
    of its two views'. The statistic is linear in the win matrices, so averaging those over
    the random compositions first and bootstrapping once is exact.
    """
    seen: dict[tuple[str, str], int] = {}
    for f in folds:
        for key in f["neg"] + f["pos"]:
            seen[key] = seen.get(key, 0) + 1

    def cluster(key: tuple[str, str]) -> str:
        return connectors.get(key[0], key[0])

    names = sorted({cluster(k) for f in folds for k in f["neg"] + f["pos"]})
    index = {c: i for i, c in enumerate(names)}
    prepared = [
        (
            np.array([1.0 / seen[k] for k in f["neg"]]),
            np.array([1.0 / seen[k] for k in f["pos"]]),
            np.array([index[cluster(k)] for k in f["neg"]]),
            np.array([index[cluster(k)] for k in f["pos"]]),
        )
        for f in folds
    ]

    def statistic(matrices: list[np.ndarray], mult: np.ndarray) -> np.ndarray:
        """``matrices[f]`` is ``[..., neg, pos]``; the leading axes are kept."""
        num, den = 0.0, 0.0
        for w, (w_neg, w_pos, c_neg, c_pos) in zip(matrices, prepared, strict=True):
            a, b = w_neg * mult[c_neg], w_pos * mult[c_pos]
            num = num + np.einsum("i,...ij,j->...", a, w, b)
            den += a.sum() * b.sum()
        return num / den if den > 0 else np.full(np.shape(num), np.nan)

    poolers = list(folds[0]["wins"])
    ones = np.ones(len(names))
    point = {p: statistic([f["wins"][p] for f in folds], ones) for p in poolers}
    recorded = {p: float(statistic([f["recorded"][p] for f in folds], ones)) for p in poolers}

    rng = np.random.default_rng(seed)
    boot = {p: [] for p in poolers}
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        mult = mult.astype(float)
        for p in poolers:
            boot[p].append(statistic([f["wins"][p] for f in folds], mult))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)

    def interval(samples: np.ndarray) -> list[list[float]] | None:
        if not len(samples):
            return None
        return np.nanpercentile(samples, [lo, hi], axis=0).T.tolist()

    out = {
        "auroc": {p: point[p].tolist() for p in poolers},
        "auroc_ci": {p: interval(np.array(boot[p])) for p in poolers},
        "recorded": recorded,
        "n_normal": len({k for f in folds for k in f["neg"]}),
        "n_defective": len({k for f in folds for k in f["pos"]}),
    }
    if {"mean", "max"} <= set(poolers):
        diff = point["mean"] - point["max"]
        out["mean_minus_max"] = diff.tolist()
        out["mean_minus_max_ci"] = interval(np.array(boot["mean"]) - np.array(boot["max"]))
    return out


# ----------------------------------------------------------------------------- loading


def fold_splits(base: str, cv: bool, splits_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Split names to read for ``base``, and the passage -> OK connector table (CV only)."""
    if not cv:
        return [base], {}
    doc = json.loads((splits_dir / f"{base}_fold0.json").read_text())["cv"]
    return [f"{base}_fold{k}" for k in range(doc["n_folds"])], doc.get("ok_connectors", {})


def load_views(run_dir: Path, method: str, split: str, cameras) -> list[dict] | None:
    """One view table per camera for a run, or ``None`` if a dump is missing.

    Kept apart because each camera has its own model: a pair is only ever formed between
    two views of the same camera.
    """
    tables = []
    for camera in cameras:
        path = dump_dir(run_dir, method, split, camera)
        if not (path / "predictions.jsonl").exists():
            return None
        tables.append(build_views(read_records(path)))
    return tables


# ----------------------------------------------------------------------------- report


def crossover(result: dict, length: int) -> str:
    """Where ``max`` is ahead of ``mean``, in words."""
    diff = result.get("mean_minus_max")
    if diff is None:
        return ""
    ahead = [k for k in range(1, length + 1) if diff[k] < 0]
    if not ahead:
        return "mean >= max at every visibility tested"
    ci = result["mean_minus_max_ci"]
    clear = [k for k in ahead if ci and ci[k][1] < 0]
    text = "max ahead at k = " + ", ".join(str(k) for k in ahead)
    return text + (
        f"; interval excludes 0 at k = {', '.join(str(k) for k in clear)}"
        if clear
        else "; no interval excludes 0"
    )


def table(result: dict, length: int) -> str:
    poolers = list(result["auroc"])
    head = "| k | visibility | " + " | ".join(poolers) + " |"
    rule = "|---:|---:|" + "---|" * len(poolers)
    if "mean_minus_max" in result:
        head += " mean − max |"
        rule += "---|"

    def cell(value: float, ci) -> str:
        return f"{value:.3f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")

    lines = [head, rule]
    for k in range(length + 1):
        row = [str(k), f"{k / length:.2f}"]
        for p in poolers:
            ci = result["auroc_ci"][p]
            row.append(cell(result["auroc"][p][k], ci[k] if ci else None))
        if "mean_minus_max" in result:
            ci = result["mean_minus_max_ci"]
            d = result["mean_minus_max"][k]
            row.append(f"{d:+.3f}" + (f" [{ci[k][0]:+.2f}, {ci[k][1]:+.2f}]" if ci else ""))
        lines.append("| " + " | ".join(row) + " |")
    recorded = ", ".join(f"{p} {result['recorded'][p]:.3f}" for p in poolers)
    lines.append("")
    lines.append(f"Whole views as recorded, same views: {recorded}.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--method", action="append", choices=METHODS, help="repeatable; default all")
    ap.add_argument("--split", action="append", help="base split; repeatable")
    ap.add_argument("--cv", action="store_true", help="read {split}_fold{k} and pool the folds")
    ap.add_argument("--camera", action="append", choices=CAMERAS, help="default: all three")
    ap.add_argument("--length", type=int, action="append", help="frames per unit; repeatable")
    ap.add_argument("--draws", type=int, default=200, help="random compositions per view and k")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--pooler", action="append", choices=sorted(POOLERS), help="default mean, max")
    ap.add_argument("--negatives", choices=("matched", "random"), default="matched")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits-dir", default=str(SPLITS_DIR))
    ap.add_argument("--out", default=None, help="write <out>.md and <out>.json")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    methods = args.method or list(METHODS)
    splits = args.split or list(DEFAULT_SPLITS)
    lengths = args.length or [6]
    cameras = args.camera or list(CAMERAS)
    poolers = {p: POOLERS[p] for p in (args.pooler or DEFAULT_POOLERS)}

    sections, payload, missing = [], [], []
    for base in splits:
        names, connectors = fold_splits(base, args.cv, Path(args.splits_dir))
        for method in methods:
            loaded = [load_views(run_dir, method, name, cameras) for name in names]
            if any(v is None for v in loaded):
                missing += [(method, n) for n, v in zip(names, loaded, strict=True) if v is None]
                continue
            # one entry per (fold, camera): each is one model, and pairs stay inside it
            loaded = [table for tables in loaded for table in tables]
            for length in lengths:
                folds = [
                    fold_wins(
                        v,
                        length=length,
                        draws=args.draws,
                        poolers=poolers,
                        negatives=args.negatives,
                        seed=args.seed + i,
                    )
                    for i, v in enumerate(loaded)
                ]
                folds = [f for f in folds if f is not None]
                if not folds:
                    continue
                result = pooled(folds, connectors, n_boot=args.bootstrap, seed=args.seed)
                title = (
                    f"### {method} — {base}{' (CV)' if args.cv else ''}, L = {length}, "
                    f"{result['n_defective']} defective views, {result['n_normal']} normal views, "
                    f"{args.negatives} normal frames"
                )
                sections.append(
                    f"{title}\n\n{table(result, length)}\n\n{crossover(result, length)}"
                )
                payload.append(
                    {
                        "method": method,
                        "split": base,
                        "cv": args.cv,
                        "length": length,
                        "draws": args.draws,
                        "negatives": args.negatives,
                        **result,
                    }
                )

    text = "\n\n".join(sections)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(f"{args.out}.md").write_text(text + "\n")
        Path(f"{args.out}.json").write_text(json.dumps(payload, indent=1))
    for method, name in missing:
        print(
            f"\nno per-camera dump for {method} / {name} — run:\n  uv run python "
            f"scripts/dump_predictions.py --method {method} --split {name} "
            "--protocol per-camera --no-maps",
            file=sys.stderr,
        )
    return 0 if sections else 1


if __name__ == "__main__":
    raise SystemExit(main())
