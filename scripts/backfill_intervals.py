"""Add bootstrap intervals to a ``result.json`` written before the harness computed them.

    uv run python scripts/backfill_intervals.py            # every run under outputs/runs
    uv run python scripts/backfill_intervals.py --dry-run

:func:`conveyorad.evaluate.evaluate` now attaches a 95% passage-clustered bootstrap
interval to every AUROC it reports, so any *new* run carries them. The runs already on disk
do not, and re-running them means reloading four methods' checkpoints and replaying a GPU
pass per camera — about 40 minutes for the ten-run grid, to recompute numbers that have not
changed.

An interval needs only the pooled scores and their labels, and the per-frame dump beside
each ``result.json`` holds exactly that. So this rebuilds the three units from the dump the
way the harness builds them, **checks every point estimate it can against the stored one**,
and writes the intervals in beside them. A mismatch anywhere aborts that run untouched:
disagreement between a dump and its result means one of the two is stale, and an interval
computed from the wrong scores is worse than no interval at all.

What is *not* backfilled: pixel AUROC and PRO. Those come from a streaming histogram over
1.1e10 pixels rather than from stored scores (:class:`conveyorad.metrics.PixelAccumulator`),
so there is nothing here to resample — and the honest resampling unit for them is the
passage too, which the histogram has already thrown away.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.evaluate import POOLERS
from conveyorad.metrics import BOOTSTRAP_DRAWS, bootstrap_auroc_ci, roc_auc
from conveyorad.predictions import (
    passage_units,
    pooled_arrays,
    predictions_dirname,
    read_records,
    view_units,
)

#: How far a recomputed point estimate may sit from the stored one before the run is
#: refused. The dump stores scores as float64 JSON, so this is round-trip noise, not
#: tolerance for a real disagreement.
ATOL = 1e-9


def frame_groups(records: list[dict]) -> dict[tuple[str, str], tuple[np.ndarray, ...]]:
    """Every frame-level AUROC in a ``result.json``, keyed by (section, group name).

    ``unseen_defect`` frames are dropped exactly as the harness drops them: they are the
    appearance-normal frames of a defective passage, excluded from *frame* metrics under
    ``--exclude-unseen-defects`` but still pooled into their view and passage.
    """
    kept = [r for r in records if not r["unseen_defect"]]
    out: dict[tuple[str, str], list[dict]] = {("frame", "all"): kept}
    for r in kept:
        out.setdefault(("frame_by_condition", r["condition"]), []).append(r)
        out.setdefault(("frame_by_camera", r["camera"]), []).append(r)

    arrays = {}
    for key, rows in out.items():
        arrays[key] = (
            np.array([r["score"] for r in rows], dtype=np.float64),
            np.array([r["y"] for r in rows], dtype=int),
            [r["passage"] for r in rows],
        )

    # Defect class: this class's positives against *all* negatives, per the harness.
    negatives = [r for r in kept if not r["y"]]
    classes = {c for r in kept for c in r["defect_classes"]}
    for cls in sorted(classes):
        positives = [r for r in kept if cls in r["defect_classes"]]
        rows = negatives + positives
        arrays[("frame_by_defect_class", cls)] = (
            np.array([r["score"] for r in rows], dtype=np.float64),
            np.array([0] * len(negatives) + [1] * len(positives), dtype=int),
            [r["passage"] for r in rows],
        )
    return arrays


def coarse_groups(records: list[dict], unit: str) -> dict[tuple[str, str, str], tuple]:
    """Every view- or passage-level AUROC, keyed by (unit, pooler, group name)."""
    units = view_units if unit == "view" else passage_units
    condition_of = {r["passage"]: r["condition"] for r in records}
    out = {}
    for pooler_name, pooler in POOLERS.items():
        scores, labels = units(records)
        pooled, y, clusters = pooled_arrays(scores, labels, pooler)
        out[(unit, pooler_name, "all")] = (pooled, y, clusters)
        by_condition: dict[str, list[int]] = {}
        for i, passage in enumerate(clusters):
            by_condition.setdefault(condition_of[passage], []).append(i)
        for condition, idx in by_condition.items():
            out[(unit, pooler_name, condition)] = (
                pooled[idx],
                y[idx],
                [clusters[i] for i in idx],
            )
    return out


def stored(result: dict, key: tuple) -> dict | None:
    node = result
    for part in key:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, dict) and "auroc" in node else None


def backfill(run_dir: Path, draws: int, seed: int, dry_run: bool) -> tuple[int, list[str]]:
    result_path = run_dir / "result.json"
    dump = run_dir / predictions_dirname("test")
    result = json.loads(result_path.read_text())
    records = list(read_records(dump))

    groups: dict[tuple, tuple] = dict(frame_groups(records))
    groups.update(coarse_groups(records, "view"))
    groups.update(coarse_groups(records, "passage"))

    problems, written = [], 0
    updates: list[tuple[dict, tuple[float, float] | None]] = []
    for key, (scores, labels, clusters) in sorted(groups.items(), key=str):
        node = stored(result, key)
        if node is None:
            continue  # a group the harness skipped, e.g. single-class under a condition
        recomputed = roc_auc(scores, labels)
        if (recomputed is None) != (node["auroc"] is None):
            problems.append(f"{'/'.join(key)}: evaluable here={recomputed is not None}")
            continue
        if recomputed is not None and abs(recomputed - node["auroc"]) > ATOL:
            problems.append(f"{'/'.join(key)}: dump {recomputed:.6f} vs result {node['auroc']:.6f}")
            continue
        updates.append((node, bootstrap_auroc_ci(scores, labels, clusters, n=draws, seed=seed)))

    if problems:
        return 0, problems
    for node, interval in updates:
        node["auroc_ci"] = list(interval) if interval else None
        written += 1
    if not dry_run:
        result_path.write_text(json.dumps(result, indent=2) + "\n")
    return written, []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="verify and report, write nothing")
    args = ap.parse_args()

    root = Path(args.run_dir)
    runs = sorted(p.parent for p in root.glob("**/result.json"))
    failures = 0
    for run in runs:
        if not (run / predictions_dirname("test") / "predictions.jsonl").exists():
            print(f"skip  {run.relative_to(root)} — no test dump")
            continue
        written, problems = backfill(run, args.bootstrap, args.seed, args.dry_run)
        if problems:
            failures += 1
            print(f"FAIL  {run.relative_to(root)}")
            for line in problems[:5]:
                print(f"        {line}")
        else:
            print(f"ok    {run.relative_to(root)} — {written} intervals")
    if failures:
        print(f"\n{failures} run(s) refused: dump and result.json disagree", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
