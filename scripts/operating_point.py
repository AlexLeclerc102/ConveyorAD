"""What the passage score does at a threshold fixed before the test set is seen.

    uv run python scripts/operating_point.py
    uv run python scripts/operating_point.py --method dinomaly --split one_class_nominal
    uv run python scripts/operating_point.py --out outputs/operating_point_cv

The cross-validated passage AUROC of the fused protocol is 1.000 for the strongest method
(``scripts/cv_summary.py``), and a rank statistic at its ceiling says nothing more. Two
things it leaves open are read here from the same fold runs, with no model pass:

* **Margin.** Per fold, ``(lowest defective score - highest normal score)`` over the fold's
  test passages, divided by ``(median defective - median normal)``. Positive exactly when
  the fold's AUROC is 1; 1 would mean the two groups are each a single point. It says how
  much room a threshold has, in units of the distance between the two groups.
* **A threshold set on validation.** Each fold has a normal validation connector its model
  did not train on. The threshold is the higher of its two passage scores -- the loosest
  threshold with no false alarm on validation -- and it is applied unchanged to the fold's
  test passages. Reported as counts: normal test passages above it (each of the 14 is
  tested in one fold) and defective passages at or below it (20 per fold, so out of 80).
  One connector is a small calibration set, which is the point: this is what transfers
  from one known-good part to the others.

**The threshold is exact when the run has ``val_passage_scores.json``**
(``scripts/validation_passage_scores.py``, which rescored the validation frames with their
passage and checked them against the run's own). Without it, it is bracketed: a fused run
keeps its validation frame scores in ``calibration.json`` per camera but *sorted*, so the
two validation passes cannot be told apart. That file still fixes an interval for the
higher of the two passage scores: at least the mean of all validation frames (the two
passes pooled), at most the score a pass would have if it held the highest frames of every
camera. Counts are then given at both ends; the upper end is the lenient one.

The margin needs no validation score and is exact. Only runs with ``calibration: none``
are read, since that is the scale ``unit_scores`` is on, and only the mean pooler, for which
the bounds above hold.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS, default_data_root
from conveyorad.splits import SPLITS_DIR, load_split

RUNS = ("fused", "fused-object-top1")


def passage_of(frame) -> str:
    """``.../{passage}/{camera}/{stem}.jpg`` -> the passage directory."""
    return str(Path(frame.image).parent.parent)


def validation_frame_counts(split) -> dict[str, dict[str, int]]:
    """``{passage directory: {camera: number of scored validation frames}}``."""
    counts: dict[str, dict[str, int]] = {}
    for camera in CAMERAS:
        for frame, _ in split.frames("val", camera=camera, require_object=True):
            per_camera = counts.setdefault(passage_of(frame), {})
            per_camera[camera] = per_camera.get(camera, 0) + 1
    return counts


def threshold_bounds(
    normal_scores: dict[str, list[float]], counts: dict[str, dict[str, int]]
) -> tuple[float, float]:
    """Lower and upper bound on the highest mean-pooled validation passage score.

    ``normal_scores`` holds each camera's validation frame scores in any order;
    ``counts`` says how many of them each passage owns per camera. The highest passage
    mean is at least the mean of everything, and no passage can beat the mean of the top
    frames it could own in each camera.
    """
    for camera, scores in normal_scores.items():
        owned = sum(c.get(camera, 0) for c in counts.values())
        if owned != len(scores):
            raise ValueError(f"{camera}: {len(scores)} validation scores for {owned} frames")
    everything = np.concatenate([np.asarray(v, dtype=float) for v in normal_scores.values()])
    upper = []
    for per_camera in counts.values():
        top = [
            np.sort(np.asarray(normal_scores[camera], dtype=float))[-n:]
            for camera, n in per_camera.items()
            if n
        ]
        upper.append(float(np.concatenate(top).mean()))
    return float(everything.mean()), max(upper)


def exact_threshold(per_passage: dict[str, dict[str, list[float]]]) -> float:
    """The highest mean-pooled validation passage score, frames of all cameras pooled."""
    return max(
        float(np.mean([s for scores in cameras.values() for s in scores]))
        for cameras in per_passage.values()
    )


def fold_summary(test: dict[str, tuple[float, int]], bounds: tuple[float, float]) -> dict:
    """Margin, and validation-threshold counts at both ends of the threshold's interval.

    ``test`` maps a passage to ``(score, label)``; ``bounds`` is :func:`threshold_bounds`.
    """
    normal = {k: s for k, (s, y) in test.items() if not y}
    defective = {k: s for k, (s, y) in test.items() if y}
    gap = min(defective.values()) - max(normal.values())
    spread = statistics.median(defective.values()) - statistics.median(normal.values())
    low, high = bounds
    return {
        "margin": gap / spread if spread > 0 else float("nan"),
        "threshold_bounds": [low, high],
        # at the upper bound: a floor on the false alarms, a ceiling on the misses
        "false_alarms_min": sorted(k for k, s in normal.items() if s > high),
        "missed_max": sorted(k for k, s in defective.items() if s <= high),
        # at the lower bound: the other way round
        "false_alarms_max": sorted(k for k, s in normal.items() if s > low),
        "missed_min": sorted(k for k, s in defective.items() if s <= low),
        "n_normal": len(normal),
        "n_defective": len(defective),
        # the loosest threshold with no false alarm on *test*, for comparison
        "missed_at_test_zero_fa": sum(s <= max(normal.values()) for s in defective.values()),
    }


def short(passage: str) -> str:
    """``connector/OK/nominal/-/exp_20250812_151743`` -> ``nominal 151743``."""
    parts = passage.split("/")
    part = "" if parts[-2] == "-" else f" part {parts[-2]}"
    return f"{parts[-3]}{part} {parts[-1][-6:]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--method", action="append", help="repeatable; default: every method found")
    ap.add_argument("--split", action="append", help="base split; default: every CV split")
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--splits-dir", default=str(SPLITS_DIR))
    ap.add_argument("--out", default=None, help="write <out>.md and <out>.json")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    bases = {}
    for path in sorted(Path(args.splits_dir).glob("*_fold0.json")):
        fold0 = json.loads(path.read_text())
        cv = fold0.get("cv")
        if not cv or (args.split and cv["base"] not in args.split):
            continue
        # A supervised split's validation holds defective passages too, and the fused
        # run's calibration.json pools every validation frame: the bracket would then
        # bound a threshold set partly on defects, not on the normal connector.
        if fold0.get("val_contains_defects"):
            print(f"skipped {cv['base']}: its validation holds defects", file=sys.stderr)
            continue
        bases[cv["base"]] = cv["n_folds"]
    methods = args.method or sorted(p.name for p in run_dir.iterdir() if p.is_dir())

    header = (
        "| method | split | run | folds separated | margin per fold | false alarms "
        "| missed | missed at zero test FA |"
    )
    note = (
        "False alarms and misses at the validation threshold. A range means the threshold "
        "is only known to an interval for that run (see the module docstring); the first "
        "figure of a range is certain."
    )

    def span(lo: int, hi: int) -> str:
        return f"{lo}" if lo == hi else f"{lo}–{hi}"

    lines = [header, "|---|---|---|---:|---|---:|---:|---:|"]
    details, payload = [], []
    counts = {}
    for method in methods:
        for base, n_folds in bases.items():
            for run in RUNS:
                folds = []
                for k in range(n_folds):
                    name = f"{base}_fold{k}"
                    directory = run_dir / method / name / run
                    result_path = directory / "result.json"
                    calibration_path = directory / "calibration.json"
                    if not (result_path.exists() and calibration_path.exists()):
                        break
                    result = json.loads(result_path.read_text())
                    calibration = json.loads(calibration_path.read_text())
                    pooling = result["pooling"]
                    scores = (result.get("unit_scores") or {}).get("passage", {}).get(pooling)
                    if scores is None or calibration.get("kind") != "none" or pooling != "mean":
                        break
                    if name not in counts:
                        counts[name] = validation_frame_counts(load_split(name, root=args.root))
                    exact_path = directory / "val_passage_scores.json"
                    if exact_path.exists():
                        t = exact_threshold(json.loads(exact_path.read_text()))
                        bounds = (t, t)
                    else:
                        bounds = threshold_bounds(calibration["normal_scores"], counts[name])
                    test = {key: (s, y) for key, (s, y) in scores.items()}
                    folds.append(fold_summary(test, bounds))
                if len(folds) != n_folds:
                    continue

                total = {
                    field: sum(len(f[field]) for f in folds)
                    for field in (
                        "false_alarms_min",
                        "false_alarms_max",
                        "missed_min",
                        "missed_max",
                    )
                }
                n_normal = sum(f["n_normal"] for f in folds)
                n_defective = sum(f["n_defective"] for f in folds)
                margins = " / ".join(f"{f['margin']:+.2f}" for f in folds)
                lines.append(
                    f"| {method} | {base} | {run} "
                    f"| {sum(f['margin'] > 0 for f in folds)} / {n_folds} "
                    f"| {margins} "
                    f"| {span(total['false_alarms_min'], total['false_alarms_max'])} / {n_normal} "
                    f"| {span(total['missed_min'], total['missed_max'])} / {n_defective} "
                    f"| {sum(f['missed_at_test_zero_fa'] for f in folds)} / {n_defective} |"
                )
                certain = [
                    f"fold {k}: "
                    + ", ".join(
                        [f"false alarm {short(p)}" for p in f["false_alarms_min"]]
                        + [f"missed {short(p)}" for p in f["missed_min"]]
                    )
                    for k, f in enumerate(folds)
                    if f["false_alarms_min"] or f["missed_min"]
                ]
                if certain:
                    details.append(f"* {method} / {base} / {run}, certain: " + "; ".join(certain))
                payload.append({"method": method, "split": base, "run": run, "folds": folds})

    if not payload:
        print("no complete cross-validated fused run found", file=sys.stderr)
        return 1
    text = "\n".join(lines) + "\n\n" + note + "\n\n" + "\n".join(details)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(f"{args.out}.md").write_text(text + "\n")
        Path(f"{args.out}.json").write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
