"""Score the validation frames of each fused CV run per passage, for the exact threshold.

    uv run python scripts/validation_passage_scores.py
    uv run python scripts/validation_passage_scores.py --method dinomaly --split one_class_nominal

A fused run's ``calibration.json`` keeps each camera's validation frame scores *sorted*
(``CameraCalibration.fit``), so ``scripts/operating_point.py`` could only bracket the
validation threshold (the higher of the validation connector's two passage scores). This
reloads the per-camera checkpoints of every fold, scores the same validation frames in the
same way as ``calibrate_from_normal_frames``, with both frame scores in one pass, and writes
next to each run's ``calibration.json``:

    val_passage_scores.json   {passage directory: {camera: [frame scores]}}

Each camera's scores, sorted, are checked against the run's ``calibration.json`` before
anything is written, so the file is the run's own validation scores with their passage
attached, not a fresh approximation. Nothing else in the run directory is touched.
Only runs with ``calibration: none`` (the scale ``unit_scores`` is on) are handled.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.frame_score import rescore
from conveyorad.index import CAMERAS, default_data_root
from conveyorad.methods import get_method
from conveyorad.splits import SPLITS_DIR, load_split

#: frame score -> fused run directory, as ``run_benchmark.protocol_dir`` names them.
RUNS = {"method": "fused", "object-top1": "fused-object-top1"}
BATCH = 8


def passage_of(frame) -> str:
    """``.../{passage}/{camera}/{stem}.jpg`` -> the passage directory."""
    return str(Path(frame.image).parent.parent)


def score_fold(cls, checkpoint_root: Path, split, device: str, runs: dict[str, Path]):
    """``{frame score: {passage: {camera: [scores]}}}`` for the frame scores in ``runs``."""
    with_maps = any(kind != "method" for kind in runs)
    out = {kind: {} for kind in runs}
    for camera in CAMERAS:
        method = cls.load(checkpoint_root / "per-camera" / camera / "model.pt", device=device)
        frames = [f for f, _ in split.frames("val", camera=camera, require_object=True)]
        for start in range(0, len(frames), BATCH):
            chunk = frames[start : start + BATCH]
            predictions = method.predict(chunk, with_maps=with_maps)
            for prediction, frame in zip(predictions, chunk, strict=True):
                for kind in runs:
                    score = rescore(prediction, frame, kind).score
                    if score is not None:
                        per_passage = out[kind].setdefault(passage_of(frame), {})
                        per_passage.setdefault(camera, []).append(float(score))
        del method
    return out


def check(scores: dict[str, dict[str, list[float]]], calibration: dict, where: Path) -> float:
    """Largest gap to the run's sorted validation scores; raises when they differ."""
    worst = 0.0
    for camera in CAMERAS:
        mine = np.sort([s for cams in scores.values() for s in cams.get(camera, [])])
        theirs = np.asarray(calibration["normal_scores"][camera], dtype=float)
        if mine.shape != theirs.shape:
            raise SystemExit(f"{where} {camera}: {mine.size} scores, run has {theirs.size}")
        gap = float(np.max(np.abs(mine - theirs) / np.maximum(1.0, np.abs(theirs))))
        if gap > 1e-3:
            raise SystemExit(f"{where} {camera}: scores differ from the run's (rel. {gap:.2e})")
        worst = max(worst, gap)
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--method", action="append", help="repeatable; default: every method found")
    ap.add_argument(
        "--split", action="append", help="base split; default: every one-class CV split"
    )
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="rescore runs that already have the file")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    bases = {}
    for path in sorted(SPLITS_DIR.glob("*_fold0.json")):
        fold0 = json.loads(path.read_text())
        cv = fold0.get("cv")
        if cv and not fold0.get("val_contains_defects"):
            if not args.split or cv["base"] in args.split:
                bases[cv["base"]] = cv["n_folds"]
    methods = args.method or sorted(p.name for p in run_dir.iterdir() if p.is_dir())

    for name in methods:
        cls = get_method(name)
        for base, n_folds in bases.items():
            for k in range(n_folds):
                split_name = f"{base}_fold{k}"
                root = run_dir / name / split_name
                runs = {}
                for kind, run in RUNS.items():
                    directory = root / run
                    calibration_path = directory / "calibration.json"
                    if not calibration_path.exists():
                        continue
                    if json.loads(calibration_path.read_text()).get("kind") != "none":
                        continue
                    if (directory / "val_passage_scores.json").exists() and not args.force:
                        continue
                    runs[kind] = directory
                if not runs:
                    continue
                print(
                    f"{name} / {split_name}: {', '.join(d.name for d in runs.values())}", flush=True
                )
                split = load_split(split_name, root=args.root)
                scored = score_fold(cls, root, split, args.device, runs)
                for kind, directory in runs.items():
                    calibration = json.loads((directory / "calibration.json").read_text())
                    gap = check(scored[kind], calibration, directory)
                    (directory / "val_passage_scores.json").write_text(
                        json.dumps(scored[kind], indent=1)
                    )
                    print(
                        f"  {directory.name}: {len(scored[kind])} passages, max rel. gap {gap:.1e}"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
