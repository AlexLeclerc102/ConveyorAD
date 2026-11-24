"""How much of the part 7 -> part 8 step is the ink dots, and how much is placement?

    uv run python scripts/placement_floor.py one_class_nominal
    uv run python scripts/placement_floor.py one_class_nominal --cv    # the grouped-CV folds

The identity-controlled defect estimate of README section 9 compares part 7 with part 8 --
the same physical connector, plus two ink dots. But parts are placed on the belt by hand,
so those are two *passages*, differing in position and rotation as well as in the dots.

**First table** (unchanged since 2026-09): both parts were recorded twice under
``nominal``, so the nuisance is measurable on them -- two passages of the same part in the
same defect state differ by placement alone. Printed next to the defect and identity steps,
for every method x camera, from the per-frame dumps; ``diagnose_identity.py`` prints the
same floor for a single run.

**Second table: every same-object pair.** Two passages of one physical object in one state
differ by placement only, and the dataset has many more of them than parts 7 and 8:

* NOK: every pair of test passages of the same part under the same condition (parts 2 and
  3 have four and five nominal passages);
* OK: the two passes of each connector (``conveyorad.index.OK_CONNECTORS``) when both were
  scored by a model that never trained on them. Split by whether the connector was turned
  180 degrees between passes (``OK_CONNECTOR_TURNED``) -- the side cameras then see the
  other face, so the gap there is placement *and* face -- and by whether both passes share
  a condition.

NOK parts were usually turned between passes too (side-camera faces alternate for parts
2, 4, 7 and 8, TASKS.md 2026-11-10), so the NOK pairs mix turned and not-turned draws, as
the part 7 and part 8 floors of the first table already did.

For each run the defect step is then placed in the distribution of same-condition gaps:
``frac >= step`` is the share of same-object pairs that differ by at least as much as part
7 and part 8 do. Near 1 means the step is ordinary placement noise. Scores are not
comparable across methods, so every comparison stays inside one run.

**Sources.** By default, the base split's per-camera dumps (``predictions/`` and
``predictions-val/``): passage score = mean frame score. The base splits score only one
complete OK connector under one condition (``ok4``, val + test), so the OK rows are thin.
``--cv`` reads the grouped-CV folds' per-camera ``result.json`` instead, which carry
``unit_scores`` (view score, mean pooling -- the same mean over the same frames): each OK
connector comes from the fold that tests it, and NOK gaps and the defect step are averaged
over the folds. The CV source has no per-frame labels, so its part 8 score averages all
frames rather than only those showing the dots.

The comparison is somewhat harsh: each step averages two passages a side, so its own noise
is about a factor sqrt(2) below the raw gap between two passages. What it cannot be fixed by
is more runs -- every method and camera scores the same four passages, so a placement draw
that flatters part 8 flatters it for all of them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import OK_CONNECTOR_TURNED, OK_CONNECTORS
from conveyorad.predictions import read_records

METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")
CAMERAS = ("camera_0", "camera_1", "camera_2")
STAMP_TO_CONNECTOR = {s: c for c, pair in OK_CONNECTORS.items() for s in pair}

#: Pair categories of the second table, in print order.
CATEGORIES = (
    "NOK same part, same condition",
    "OK connector, same condition, not turned",
    "OK connector, same condition, turned",
    "OK connector, across conditions",
)
SAME_CONDITION = CATEGORIES[:3]


def stamp(key: str) -> str:
    return key.rsplit("_", 1)[-1]


def meta_of(key: str) -> tuple[str, str, str]:
    """``(label, part_id or '-', condition)`` from a passage key."""
    parts = key.split("/")
    return parts[1], parts[3], parts[2]


# -- sources: {passage key: score} for one model ----------------------------------------


def dump_scores(run_dir: Path, partitions=("predictions",)) -> tuple[dict, dict, dict]:
    """Per passage over the given dumps: mean frame score, visible-only mean, frame count."""
    frames: dict[str, list[float]] = defaultdict(list)
    visible: dict[str, list[float]] = defaultdict(list)
    for sub in partitions:
        d = run_dir / sub
        if not (d / "predictions.jsonl").exists():
            continue
        for r in read_records(d):
            frames[r["passage"]].append(r["score"])
            if r["y"]:
                visible[r["passage"]].append(r["score"])
    return (
        {k: float(np.mean(v)) for k, v in frames.items()},
        {k: float(np.mean(v)) for k, v in visible.items()},
        {k: len(v) for k, v in frames.items()},
    )


def cv_scores(result_path: Path) -> dict[str, float] | None:
    r = json.loads(result_path.read_text())
    views = (r.get("unit_scores") or {}).get("view", {}).get("mean")
    if views is None:
        return None
    return {k.split("|")[0]: s for k, (s, _) in views.items()}


# -- the two tables -----------------------------------------------------------------------


def steps(scores: dict, p8_scores: dict, weights: dict | None = None) -> dict | None:
    """The first table's numbers for one model, or None without two passages per part.

    ``weights`` (frames per passage) makes the OK mean a mean over frames, as the table
    has always computed it; without them each OK passage counts once.
    """
    p7 = sorted(k for k in scores if meta_of(k)[1] == "7" and meta_of(k)[2] == "nominal")
    p8 = sorted(k for k in scores if meta_of(k)[1] == "8" and meta_of(k)[2] == "nominal")
    ok = [k for k in scores if meta_of(k)[0] == "OK" and meta_of(k)[2] == "nominal"]
    if len(p7) != 2 or len(p8) != 2 or not all(k in p8_scores for k in p8):
        return None
    a7, b7 = (scores[k] for k in p7)
    a8, b8 = (p8_scores[k] for k in p8)
    return {
        "p7": (a7, b7),
        "p8": (a8, b8),
        "defect": float(np.mean([a8, b8]) - np.mean([a7, b7])),
        "identity": float(
            np.mean([a7, b7])
            - np.average([scores[k] for k in ok], weights=[(weights or {}).get(k, 1) for k in ok])
        ),
        "ok_spread": float(np.std([scores[k] for k in ok])) if len(ok) > 1 else None,
    }


def pair_gaps(scores: dict[str, float], *, ok_only: bool = False) -> dict[str, list[float]]:
    """``{category: [|gap|, ...]}`` over every same-object pair this model scored."""
    out: dict[str, list[float]] = defaultdict(list)
    if not ok_only:
        # Sorted, so that the pairs come in the same order from every fold (collect_cv
        # averages them position by position).
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for k in sorted(scores):
            label, part, cond = meta_of(k)
            if label == "NOK":
                groups[(part, cond)].append(k)
        for keys in groups.values():
            for a, b in itertools.combinations(sorted(keys), 2):
                out[CATEGORIES[0]].append(abs(scores[a] - scores[b]))
    by_conn: dict[str, list[str]] = defaultdict(list)
    for k in scores:
        if meta_of(k)[0] == "OK" and stamp(k) in STAMP_TO_CONNECTOR:
            by_conn[STAMP_TO_CONNECTOR[stamp(k)]].append(k)
    for conn, keys in by_conn.items():
        if len(keys) != 2:
            continue
        a, b = keys
        if meta_of(a)[2] != meta_of(b)[2]:
            cat = CATEGORIES[3]
        else:
            cat = CATEGORIES[2] if OK_CONNECTOR_TURNED[conn] else CATEGORIES[1]
        out[cat].append(abs(scores[a] - scores[b]))
    return out


def collect_base(split: str, runs: Path):
    for m in METHODS:
        for cam in CAMERAS:
            d = runs / m / split / "per-camera" / cam
            if not (d / "predictions" / "predictions.jsonl").exists():
                continue
            # The steps (first table) on test only, as published; the pairs also use the
            # validation dump, which holds the other pass of a test OK connector.
            test, visible, counts = dump_scores(d)
            both, _, _ = dump_scores(d, ("predictions", "predictions-val"))
            yield m, cam, steps(test, visible, counts), pair_gaps(both)


def collect_cv(split: str, runs: Path):
    """Per run: steps and NOK gaps averaged over folds; each OK pair from its own fold."""
    for m in METHODS:
        for cam in CAMERAS:
            paths = sorted(runs.glob(f"{m}/{split}_fold*/per-camera/{cam}/result.json"))
            folds = [s for s in (cv_scores(p) for p in paths) if s is not None]
            if not folds:
                continue
            per_fold = [steps(s, s) for s in folds]
            per_fold = [s for s in per_fold if s is not None]
            if not per_fold:
                continue
            mean_steps = {
                "p7": tuple(np.mean([s["p7"][i] for s in per_fold]) for i in (0, 1)),
                "p8": tuple(np.mean([s["p8"][i] for s in per_fold]) for i in (0, 1)),
                "defect": float(np.mean([s["defect"] for s in per_fold])),
                "identity": float(np.mean([s["identity"] for s in per_fold])),
                "ok_spread": None,
            }
            gaps: dict[str, list[float]] = defaultdict(list)
            nok = [pair_gaps(s)[CATEGORIES[0]] for s in folds]
            gaps[CATEGORIES[0]] = list(np.mean(nok, axis=0)) if nok and nok[0] else []
            for s in folds:  # a connector is complete only in the fold that tests it
                for cat, v in pair_gaps(s, ok_only=True).items():
                    gaps[cat] += v
            yield m, cam, mean_steps, gaps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("split", nargs="?", default="one_class_nominal")
    ap.add_argument("--cv", action="store_true", help="read the {split}_fold* runs")
    ap.add_argument("--runs", default="outputs/runs")
    args = ap.parse_args()

    source = collect_cv if args.cv else collect_base
    rows = list(source(args.split, Path(args.runs)))
    if not rows:
        print(f"no per-camera runs for {args.split}{' folds' if args.cv else ''}")
        return 1

    print(f"## {args.split} — {'grouped-CV folds' if args.cv else 'base split'}\n")
    print(
        f"{'method':15} {'cam':9} {'p7 A':>7} {'p7 B':>7} {'|d|':>7} "
        f"{'p8 A':>7} {'p8 B':>7} {'|d|':>7} {'defect':>8} {'identity':>9}"
    )
    agg = defaultdict(list)
    for m, cam, st, _ in rows:
        if st is None:
            print(f"{m:15} {cam:9} — part 7 / part 8 not both scored twice, skipped")
            continue
        (a7, b7), (a8, b8) = st["p7"], st["p8"]
        print(
            f"{m:15} {cam:9} {a7:7.4f} {b7:7.4f} {abs(a7 - b7):7.4f} "
            f"{a8:7.4f} {b8:7.4f} {abs(a8 - b8):7.4f} {st['defect']:+8.4f} {st['identity']:+9.4f}"
        )
        agg["p7"].append(abs(a7 - b7))
        agg["p8"].append(abs(a8 - b8))
        agg["defect"].append(st["defect"])
        agg["identity"].append(st["identity"])
        if st["ok_spread"] is not None:
            agg["ok_spread"].append(st["ok_spread"])
    print()
    for k in ("p7", "p8", "defect", "identity", "ok_spread"):
        v = np.array(agg[k])
        if v.size:
            print(
                f"{k:10} mean |value| = {np.mean(np.abs(v)):.4f}   range "
                f"[{v.min():+.4f}, {v.max():+.4f}]   n={v.size}"
            )

    print("\n### Same-object passage pairs (|score gap|, per run)\n")
    print(
        f"{'method':15} {'cam':9} {'|defect|':>8} "
        + " ".join(f"{c.split(',')[0][:3] + str(i):>14}" for i, c in enumerate(CATEGORIES))
        + f" {'frac >= step':>13}"
    )
    fracs = []
    pooled: dict[str, list[float]] = defaultdict(list)
    ratios: dict[str, list[float]] = defaultdict(list)
    for m, cam, st, gaps in rows:
        if st is None:
            continue
        step = abs(st["defect"])
        cells = []
        for cat in CATEGORIES:
            v = gaps.get(cat, [])
            pooled[cat].append(len(v))
            if v:
                ratios[cat] += [g / step for g in v] if step > 0 else []
            cells.append(f"{np.median(v):.4f} (n={len(v):2d})" if v else f"{'–':>14}")
        same = [g for cat in SAME_CONDITION for g in gaps.get(cat, [])]
        frac = float(np.mean([g >= step for g in same])) if same else float("nan")
        fracs.append(frac)
        cols = " ".join(f"{c:>14}" for c in cells)
        print(f"{m:15} {cam:9} {step:8.4f} {cols} {frac:13.2f}")

    print("\nColumns 0-3 (median gap, pairs per run):")
    for i, cat in enumerate(CATEGORIES):
        print(f"  {i}: {cat}  — {sum(pooled[cat])} pairs over {len(pooled[cat])} runs")
    print(
        f"\nfrac >= step (same-condition pairs at least as far apart as the defect step): "
        f"median {np.nanmedian(fracs):.2f}, range [{np.nanmin(fracs):.2f}, {np.nanmax(fracs):.2f}]"
        f" over {len(fracs)} runs"
    )
    print("gap / |defect step|, pooled over runs (median [IQR]):")
    for cat in CATEGORIES:
        r = np.array(ratios[cat])
        if r.size:
            q1, q2, q3 = np.percentile(r, [25, 50, 75])
            print(f"  {cat:42} {q2:5.2f} [{q1:.2f}, {q3:.2f}]  n={r.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
