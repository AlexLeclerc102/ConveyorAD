"""Combine the folds of a cross-validated split into one number per run.

    uv run python scripts/cv_summary.py                       # every CV run under outputs/runs
    uv run python scripts/cv_summary.py --root outputs/runs_phase2 --method dinomaly
    uv run python scripts/cv_summary.py --split one_class_nominal --unit view

The ``{split}_fold{k}`` splits (``scripts/build_splits.py``) hold the seven OK connectors
out of training in turn, so the folds together score all 14 OK passages instead of the
base split's 5, each by a model that never saw that connector. Each fold is a separate
model, so the folds are combined with :func:`conveyorad.metrics.fold_pooled_auroc`, which
pairs OK and NOK units *within* a fold and weights every distinct unit equally -- never
ranking one fold's score against another's. Needs the ``unit_scores`` that ``result.json``
carries since the CV variant was added; a run written before that is reported as such and
skipped.

The interval resamples an OK *connector* (both its passes) as one draw, since the two
passes are the same physical object; NOK passages are resampled one by one as elsewhere,
because the test set has only three NOK object groups, too few to resample.

Columns: the pooled AUROC with its passage-bootstrap interval, the per-fold AUROCs, the
frame AUROC as mean +/- sd over folds (frame level has thousands of units per fold, so it
needs no pooling), and the base split's own number on the same run for comparison.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.metrics import fold_pooled_auroc
from conveyorad.splits import SPLITS_DIR

#: Same convention as results_table.py: per-camera headlines ``view``, the multi-view
#: protocols ``passage``.
HEADLINE_UNIT = {"per-camera": "view", "fused": "passage", "joint": "passage"}


def fmt(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def cv_bases(splits_dir: Path) -> dict[str, tuple[int, dict[str, str]]]:
    """``{base split: (number of folds, OK connector table)}`` for every CV split."""
    out = {}
    for path in sorted(splits_dir.glob("*_fold0.json")):
        cv = json.loads(path.read_text()).get("cv")
        if cv:
            out[cv["base"]] = (cv["n_folds"], cv.get("ok_connectors", {}))
    return out


def unit_for(rel: Path, override: str | None) -> str:
    if override:
        return override
    protocol = rel.parts[0].removesuffix("-object-top1")
    return HEADLINE_UNIT.get(protocol, "passage")


def summarise(results: list[dict], unit: str, connectors: dict[str, str]) -> dict | None:
    pooling = results[0]["pooling"]
    folds = []
    for r in results:
        scores = (r.get("unit_scores") or {}).get(unit, {}).get(pooling)
        if scores is None:
            return None
        # A view's key is "{passage}|{camera}". Its cluster is its OK connector, or its
        # passage on the NOK side.
        fold = {}
        for k, (score, label) in scores.items():
            passage = k.split("|")[0]
            fold[k] = (score, label, connectors.get(passage, passage))
        folds.append(fold)
    return fold_pooled_auroc(folds)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", default="outputs/runs", help="a phase's results root")
    ap.add_argument("--method", default=None)
    ap.add_argument("--split", default=None, help="base split name, e.g. one_class_nominal")
    ap.add_argument(
        "--unit",
        choices=("view", "passage"),
        default=None,
        help="default: view for per-camera, passage for fused / joint",
    )
    ap.add_argument("--splits-dir", default=str(SPLITS_DIR))
    args = ap.parse_args()

    root = Path(args.root)
    bases = cv_bases(Path(args.splits_dir))
    if args.split:
        bases = {k: v for k, v in bases.items() if k == args.split}
    methods = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if args.method:
        methods = [m for m in methods if m == args.method]

    print(
        "| method | split | run | unit | CV AUROC [95% CI] | OK / NOK | per fold "
        "| base split | frame AUROC (folds) |"
    )
    print("|---|---|---|---|---|---|---|---:|---|")
    found = False
    for method in methods:
        for base, (n_folds, connectors) in bases.items():
            fold0 = root / method / f"{base}_fold0"
            if not fold0.is_dir():
                continue
            for path in sorted(fold0.rglob("result.json")):
                rel = path.parent.relative_to(fold0)
                paths = [
                    root / method / f"{base}_fold{k}" / rel / "result.json" for k in range(n_folds)
                ]
                missing = [p for p in paths if not p.exists()]
                if missing:
                    print(f"| {method} | {base} | {rel} | | {len(missing)} fold(s) missing |||||")
                    continue
                results = [json.loads(p.read_text()) for p in paths]
                unit = unit_for(rel, args.unit)
                cv = summarise(results, unit, connectors)
                base_path = root / method / base / rel / "result.json"
                base_val = None
                if base_path.exists():
                    b = json.loads(base_path.read_text())
                    base_val = b[unit][b["pooling"]]["all"]["auroc"]
                frames = [r["frame"]["all"]["auroc"] for r in results]
                frame_str = f"{statistics.mean(frames):.3f} ± {statistics.stdev(frames):.3f}"
                if cv is None:
                    print(
                        f"| {method} | {base} | {rel} | {unit} | no unit_scores (old run) "
                        f"| | | {fmt(base_val)} | {frame_str} |"
                    )
                    continue
                found = True
                ci = cv["auroc_ci"]
                ci_str = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
                per_fold = " / ".join(fmt(x) for x in cv["per_fold"])
                print(
                    f"| {method} | {base} | {rel} | {unit} | {fmt(cv['auroc'])}{ci_str} "
                    f"| {cv['n_normal']} / {cv['n_anomalous']} | {per_fold} "
                    f"| {fmt(base_val)} | {frame_str} |"
                )
    if not found:
        print("\n(no complete cross-validated run found)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
