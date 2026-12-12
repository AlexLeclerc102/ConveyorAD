"""Frame poolers and camera fusion on the connector-grouped CV folds.

    uv run python scripts/pooling_sweep_cv.py
    uv run python scripts/pooling_sweep_cv.py --split one_class_all_conditions

The fold version of the two comparisons ``scripts/pooling_sweep.py`` makes on a fixed split,
read from the per-camera dumps of the folds (``scripts/run_pooling_visibility.sh`` writes
them) and combined with :func:`conveyorad.metrics.fold_pooled_auroc`, so no score of one
fold is ranked against another fold's:

* **frames -> view**: ``mean``, ``max`` and a 10 % trimmed mean of a view's frame scores,
  view AUROC, for each method x camera. Wins of ``mean`` over ``max`` are counted over the
  12 runs of a split.
* **cameras -> passage**: the three views' pooled scores averaged, or their maximum,
  passage AUROC per method (the calibration-free fused rule, without and with ``max``).

Frames are the dump's (part present); a view is defective if any of its frames shows the
defect, a passage if it is in the NOK folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.metrics import fold_pooled_auroc

METHODS = ["dinomaly", "efficientad", "patchcore", "supersimplenet"]
CAMERAS = ["camera_0", "camera_1", "camera_2"]
FOLDS = 4


def trimmed(x: np.ndarray, cut: float = 0.1) -> float:
    x = np.sort(x)
    k = int(len(x) * cut)
    return float(x[k : len(x) - k].mean()) if len(x) > 2 * k else float(x.mean())


POOLERS = {"mean": np.mean, "max": np.max, "trim10": trimmed}


def views(
    run_dir: Path, method: str, split: str, camera: str
) -> dict[str, tuple[np.ndarray, int, int]]:
    """``{passage: (frame scores, view label, passage label)}`` for one fold run."""
    path = run_dir / method / split / "per-camera" / camera / "predictions" / "predictions.jsonl"
    frames = defaultdict(list)
    labels = defaultdict(int)
    plabel = {}
    for line in path.open():
        r = json.loads(line)
        frames[r["passage"]].append(r["score"])
        labels[r["passage"]] |= int(r["y"])
        plabel[r["passage"]] = int(r["passage_y"])
    return {p: (np.asarray(s), labels[p], plabel[p]) for p, s in frames.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--split", action="append", help="base split; default both one-class")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)

    for base in args.split or ["one_class_nominal", "one_class_all_conditions"]:
        print(f"\n### {base} (CV, {FOLDS} folds)\n")
        print("| method | camera | " + " | ".join(POOLERS) + " | mean - max |")
        print("|---|---|" + "---|" * (len(POOLERS) + 1))
        diffs = []
        fused = defaultdict(lambda: defaultdict(list))  # method -> rule -> folds
        for method in METHODS:
            per_fold_views = [
                {cam: views(run_dir, method, f"{base}_fold{k}", cam) for cam in CAMERAS}
                for k in range(FOLDS)
            ]
            for cam in CAMERAS:
                row = {}
                for name, pool in POOLERS.items():
                    folds = [
                        {f"{p}|{cam}": (float(pool(s)), y, p) for p, (s, y, _) in fv[cam].items()}
                        for fv in per_fold_views
                    ]
                    row[name] = fold_pooled_auroc(folds, n=0)["auroc"]
                diffs.append(row["mean"] - row["max"])
                cells = " | ".join(f"{row[n]:.3f}" for n in POOLERS)
                print(f"| {method} | {cam} | {cells} | {row['mean'] - row['max']:+.3f} |")
            for rule, combine in (("cameras mean", np.mean), ("cameras max", np.max)):
                folds = []
                for fv in per_fold_views:
                    passages = set.intersection(*(set(fv[c]) for c in CAMERAS))
                    folds.append(
                        {
                            p: (
                                float(combine([np.mean(fv[c][p][0]) for c in CAMERAS])),
                                fv[CAMERAS[0]][p][2],
                                p,
                            )
                            for p in passages
                        }
                    )
                fused[method][rule] = fold_pooled_auroc(folds, n=0)["auroc"]
        d = np.array(diffs)
        print(
            f"\nmean - max over {len(d)} runs: average {d.mean():+.3f}; "
            f"{(d > 0).sum()} wins, {(d < 0).sum()} losses, {(d == 0).sum()} ties"
        )
        print("\n| method | passage AUROC, cameras mean | cameras max | difference |")
        print("|---|---|---|---|")
        for method in METHODS:
            a, b = fused[method]["cameras mean"], fused[method]["cameras max"]
            print(f"| {method} | {a:.3f} | {b:.3f} | {a - b:+.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
