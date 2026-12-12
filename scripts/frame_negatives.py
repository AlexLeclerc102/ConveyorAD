"""Frame AUROC against normal parts only, and which normal passages make a fold hard.

    uv run python scripts/frame_negatives.py
    uv run python scripts/frame_negatives.py --exclude-border     # needs the object masks
    uv run python scripts/frame_negatives.py --method patchcore --split one_class_nominal

Two results of the paper's appendix, read from the per-camera CV runs (Phase 1, each
method's own frame score), with no GPU pass:

* **Frame AUROC, all vs OK parts.** *all* is the harness's frame AUROC: every frame without
  a visible defect is a negative, including the frames of defective passages in which the
  defect is out of view. *OK parts* keeps only the frames of normal passages as negatives.
  Per camera, the AUROC of each fold's dump, averaged over the folds; then the mean of the
  three cameras. ``--exclude-border`` also drops the frames whose object mask touches the
  image border (the part is cut), which needs the dataset's ``{frame}_bg.png``.
* **Hard folds.** Per method and camera, the view AUROC of each fold (mean pooling, from
  ``result.json``), and for each normal view of the fold the share of defective views it
  scores above. A fold is low because one or two normal views outrank most defective ones;
  this names them, with their condition and connector.

The dumps are those ``scripts/dump_predictions.py`` writes next to each run
(``{run}/predictions/predictions.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import OK_CONNECTORS, default_data_root
from conveyorad.metrics import roc_auc
from conveyorad.predictions import read_records

METHODS = ("dinomaly", "efficientad", "patchcore", "supersimplenet")
SPLITS = ("one_class_nominal", "one_class_all_conditions")
CAMERAS = ("camera_0", "camera_1", "camera_2")
FOLDS = range(4)

CONNECTOR_OF = {stamp: name for name, stamps in OK_CONNECTORS.items() for stamp in stamps}


def run_dir(runs: Path, method: str, split: str, fold: int, camera: str) -> Path:
    return runs / method / f"{split}_fold{fold}" / "per-camera" / camera


def cut_by_border(root: Path, image: str, cache: dict) -> bool:
    """Whether the frame's object mask touches the image border (the part is cut)."""
    if image not in cache:
        from PIL import Image

        path = root / image.replace(".jpg", "_bg.png")
        mask = np.asarray(Image.open(path)) > 0
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        cache[image] = bool(
            ys.size and (ys.min() == 0 or xs.min() == 0 or ys.max() >= h - 1 or xs.max() >= w - 1)
        )
    return cache[image]


def frame_aurocs(records: list[dict]) -> tuple[float | None, float | None]:
    """(all, OK parts) frame AUROC of one dump."""
    rows = [r for r in records if r["score"] is not None]
    scores = np.array([r["score"] for r in rows], dtype=np.float64)
    y = np.array([r["y"] for r in rows], dtype=int)
    ok_parts = np.array([r["y"] == 1 or r["passage_y"] == 0 for r in rows])
    return roc_auc(scores, y), roc_auc(scores[ok_parts], y[ok_parts])


def frame_table(args) -> None:
    border_cache: dict[str, bool] = {}
    root = Path(args.root)
    print("## Frame AUROC, per-camera protocol, mean of the three cameras\n")
    header = "| method | " + " | ".join(f"{s} all | {s} OK parts" for s in args.split) + " |"
    print(header)
    print("|---|" + "---:|" * (2 * len(args.split)))
    for method in args.method:
        cells = []
        for split in args.split:
            per_camera = []
            for camera in CAMERAS:
                folds = []
                for fold in FOLDS:
                    dump = run_dir(args.runs, method, split, fold, camera) / "predictions"
                    if not (dump / "predictions.jsonl").exists():
                        continue
                    records = list(read_records(dump))
                    if args.exclude_border:
                        records = [
                            r for r in records if not cut_by_border(root, r["image"], border_cache)
                        ]
                    folds.append(frame_aurocs(records))
                if len(folds) == len(FOLDS):
                    per_camera.append(np.mean(folds, axis=0))
            if len(per_camera) == len(CAMERAS):
                a, b = np.mean(per_camera, axis=0)
                cells += [f"{a:.3f}", f"{b:.3f}"]
            else:
                cells += ["–", "–"]
        print(f"| {method} | " + " | ".join(cells) + " |")
    if args.exclude_border:
        cut = sum(border_cache.values())
        print(f"\n{cut} of {len(border_cache)} frames are cut by the image border and left out.")


def view_scores(result_path: Path) -> dict[str, tuple[float, int]]:
    units = json.loads(result_path.read_text())["unit_scores"]["view"]["mean"]
    return {key: (float(s), int(y)) for key, (s, y) in units.items()}


def describe(view_key: str) -> str:
    passage = view_key.split("|")[0]
    condition, stamp = passage.split("/")[2], passage.rsplit("_", 1)[-1]
    return f"{CONNECTOR_OF.get(stamp, '?')} {condition}"


def hard_folds(args) -> None:
    for split in args.split:
        print(f"\n## Hard folds, {split}: view AUROC per fold; normal views ranked by the")
        print("## share of defective views they score above\n")
        for method in args.method:
            for camera in CAMERAS:
                line = []
                for fold in FOLDS:
                    path = run_dir(args.runs, method, split, fold, camera) / "result.json"
                    if not path.exists():
                        continue
                    units = view_scores(path)
                    pos = np.array([s for s, y in units.values() if y == 1])
                    neg = {k: s for k, (s, y) in units.items() if y == 0 and "/OK/" in k}
                    auroc = roc_auc(
                        np.array([s for s, _ in units.values()]),
                        np.array([y for _, y in units.values()]),
                    )
                    above = sorted(
                        ((float((pos < s).mean()), describe(k)) for k, s in neg.items()),
                        reverse=True,
                    )
                    worst = ", ".join(f"{name} {share:.0%}" for share, name in above[:2])
                    line.append(f"fold{fold} {auroc:.3f} [{worst}]")
                if line:
                    print(f"- {method} {camera}: " + "; ".join(line))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    ap.add_argument("--root", default=default_data_root(), help="dataset, for --exclude-border")
    ap.add_argument("--method", nargs="+", default=list(METHODS))
    ap.add_argument("--split", nargs="+", default=list(SPLITS))
    ap.add_argument("--exclude-border", action="store_true")
    ap.add_argument("--no-folds", action="store_true", help="skip the hard-fold listing")
    args = ap.parse_args()
    frame_table(args)
    if not args.no_folds:
        hard_folds(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
