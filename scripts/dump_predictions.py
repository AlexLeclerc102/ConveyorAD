"""Write the per-frame predictions of a run, so failures can be looked at.

    uv run python scripts/dump_predictions.py --method patchcore --protocol fused
    uv run python scripts/dump_predictions.py --method patchcore --protocol per-camera
    uv run python scripts/dump_predictions.py --baseline oracle --noise 0.5
    uv run python scripts/dump_predictions.py --method dinomaly --protocol per-camera \
        --phase 2 --segmenter outputs/segmenters/one_class_nominal/ok/segmenter.pt

``scripts/run_benchmark.py`` fits the models and writes ``result.json``; this reloads those
same checkpoints, replays the test pass with a
:class:`~conveyorad.predictions.PredictionWriter` attached, and leaves a
``predictions/`` directory next to the result. Nothing is refitted, so the numbers are the
ones already reported — see :mod:`conveyorad.predictions` for what is written and why the
maps are stored lossily.

**Phase 2** puts the segmenter in front of the same Phase 1 checkpoints, through the same
:class:`~conveyorad.methods.pipeline.Pipeline` ``run_benchmark.py --phase 2`` scores, and
writes under ``outputs/runs_phase2`` beside that run's ``result.json``. Each record then
also carries ``object_present`` and ``object_iou``; a frame the segmenter found empty has
no score and no map.

``app/results_explorer.py`` reads these dumps. A run without one still appears in its
leaderboard; only the frame-level pages need it.

``--baseline`` dumps ``oracle``/``chance`` instead of a method, which needs no torch and no
checkpoint — the quickest way to get something in front of the explorer. Phase 1 only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_benchmark import DEFAULT_OUT, predictor_for, train_frames  # noqa: E402

from conveyorad.evaluate import DEFAULT_POOLING, evaluate  # noqa: E402
from conveyorad.index import CAMERAS, default_data_root  # noqa: E402
from conveyorad.methods.fusion import DEFAULT_CALIBRATION  # noqa: E402
from conveyorad.predictions import PredictionWriter, predictions_dirname  # noqa: E402
from conveyorad.splits import available_splits, load_split  # noqa: E402


def limit(split, partition: str, n: int | None):
    """Keep only the first ``n`` passages of a partition — a smoke-test convenience.

    The resulting metrics are not the benchmark's; the point is a dump small enough to
    iterate on the explorer with.
    """
    if n:
        split.partitions[partition] = split.partitions[partition][:n]
    return split


def dump(
    split,
    predictor,
    out_dir: Path,
    *,
    cameras=None,
    args,
    meta: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = out_dir / predictions_dirname(args.partition)
    writer = PredictionWriter(
        predictions_dir,
        map_size=args.map_size,
        store_maps=not args.no_maps,
        dataset_root=Path(args.root).expanduser(),
        meta=meta,
    )
    started = time.time()
    result = evaluate(
        split,
        predictor,
        phase=args.phase,
        partition=args.partition,
        cameras=cameras,
        pooling=args.pooling,
        recorder=writer,
    )
    writer.close(
        elapsed_s=round(time.time() - started, 1),
        headline=result.headline,
        n_frames=result.n_frames,
    )
    # Only the test pass may claim the run's `result.json`; a val dump writing one would
    # put a two-passage number where the benchmark's is expected.
    result_path = out_dir / "result.json"
    if args.write_result or (args.partition == "test" and not result_path.exists()):
        if result_path.exists():
            # evaluate() recomputes the metrics only; the training time and pipeline cost
            # run_benchmark.py recorded are not re-measured here, so keep them.
            previous = json.loads(result_path.read_text())
            for field in ("train_seconds", "cost", "inference_seconds_per_frame"):
                if not getattr(result, field, None) and previous.get(field) is not None:
                    setattr(result, field, previous[field])
        result_path.write_text(result.to_json())
        (out_dir / "result.md").write_text(result.to_markdown())
    print(result.to_markdown())
    print(f"\nwrote {predictions_dir} ({writer.n_records} frames, {writer.n_maps} maps)\n")


def output_root(args) -> Path:
    """Where the dump goes: beside the run of the same phase unless ``--out`` says otherwise.

    Phase 1 writes next to its own checkpoints, as it always has. Phase 2 reuses those
    checkpoints but its results live under ``outputs/runs_phase2``, so its dump must too, or
    it would land beside — and be read as — the Phase 1 run.
    """
    if args.out:
        return Path(args.out)
    return Path(args.run_dir) if args.phase == 1 else Path(DEFAULT_OUT[2])


def run(args) -> int:
    if args.phase == 2 and args.baseline:
        raise SystemExit("--baseline dumps are Phase 1 only")
    if args.phase == 2 and not args.segmenter:
        raise SystemExit(
            "--phase 2 needs --segmenter: a checkpoint from scripts/train_segmenter.py, or "
            "'oracle' for the reference masks"
        )
    if args.phase == 1 and args.segmenter:
        raise SystemExit("--segmenter is Phase 2 only; pass --phase 2")
    split = limit(load_split(args.split, root=args.root), args.partition, args.max_passages)
    out_root = output_root(args)
    base_meta = {
        "split": args.split,
        "partition": args.partition,
        "phase": args.phase,
        "pooling": args.pooling,
        "protocol": args.protocol,
    }
    if args.phase == 2:
        base_meta["segmenter"] = args.segmenter

    if args.baseline:
        from conveyorad.baselines import BASELINES

        factory = BASELINES[args.baseline]
        kwargs = {"with_maps": not args.no_maps}
        if args.baseline == "oracle":
            kwargs["noise"] = args.noise
        elif args.baseline not in ("chance",):
            kwargs = {}
        out_dir = out_root / args.baseline / args.split / "fused"
        dump(
            split,
            factory(**kwargs),
            out_dir,
            args=args,
            meta={**base_meta, "method": args.baseline, "unit": "fused", "protocol": "baseline"},
        )
        return 0

    from conveyorad.methods import get_method
    from conveyorad.methods.pipeline import ANY_CAMERA, load_segmenter

    cls = get_method(args.method)
    checkpoints = Path(args.run_dir) / args.method / args.split
    root = out_root / args.method / args.split
    segmenter = load_segmenter(args.segmenter, device=args.device) if args.phase == 2 else None

    def load(camera: str):
        path = checkpoints / "per-camera" / camera / "model.pt"
        if not path.exists():
            raise SystemExit(
                f"no checkpoint at {path} — fit it first with scripts/run_benchmark.py"
            )
        print(f"  loading {path}")
        return cls.load(path, device=args.device)

    if args.protocol == "per-camera":
        for camera in CAMERAS:
            print(f"\n=== {args.method} / {args.split} / {camera} / phase {args.phase} ===")
            method = load(camera)
            dump(
                split,
                predictor_for({camera: method}, args, split, segmenter=segmenter, cameras=[camera]),
                root / "per-camera" / camera,
                cameras=[camera],
                args=args,
                meta={**base_meta, "method": args.method, "unit": camera},
            )
        return 0

    if args.protocol == "joint":
        path = checkpoints / "joint" / "model.pt"
        if not path.exists():
            raise SystemExit(f"no checkpoint at {path}")
        method = cls.load(path, device=args.device)
        dump(
            split,
            predictor_for({ANY_CAMERA: method}, args, split, segmenter=segmenter, cameras=None),
            root / "joint",
            args=args,
            meta={**base_meta, "method": args.method, "unit": "joint"},
        )
        return 0

    # fused: the three per-camera models plus the calibration the run was scored with.
    from conveyorad.methods.fusion import (
        CameraCalibration,
        FusedPredictor,
        build_fused_predictor,
        calibrate_from_normal_frames,
    )

    methods = {camera: load(camera) for camera in CAMERAS}
    calibration_path = root / "fused" / "calibration.json"
    if calibration_path.exists() and not args.recalibrate:
        # Refitting would silently change the operating point away from the reported run.
        doc = json.loads(calibration_path.read_text())
        import numpy as np

        calibration = CameraCalibration(
            kind=doc["kind"],
            center=doc["center"],
            scale=doc["scale"],
            normal_scores={k: np.asarray(v) for k, v in doc.get("normal_scores", {}).items()},
        )
        print(f"using the run's own calibration ({calibration.kind})")
    else:
        # In Phase 2 the validation frames go through the segmenter too, as in run_benchmark.
        print(f"calibrating ({args.calibration}) on normal validation frames")
        calibration = calibrate_from_normal_frames(
            methods,
            {c: train_frames(split, "val", c) for c in CAMERAS},
            kind=args.calibration,
            segmenter=segmenter,
        )

    if args.phase == 2:
        predictor = FusedPredictor(
            predictors={
                c: predictor_for({c: methods[c]}, args, split, segmenter=segmenter, cameras=[c])
                for c in CAMERAS
            },
            calibration=calibration,
        )
    else:
        predictor = build_fused_predictor(
            methods,
            {c: train_frames(split, args.partition, c) for c in CAMERAS},
            calibration,
            with_maps=not args.no_maps,
        )
    dump(
        split,
        predictor,
        root / "fused",
        args=args,
        meta={
            **base_meta,
            "method": args.method,
            "unit": "fused",
            "calibration": calibration.kind,
        },
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default=None, help="a fitted reference method")
    parser.add_argument(
        "--baseline",
        default=None,
        choices=("oracle", "chance", "mean_intensity"),
        help="dump a baseline instead; needs no checkpoint",
    )
    parser.add_argument("--noise", type=float, default=0.0, help="oracle only")
    parser.add_argument("--split", default="one_class_nominal", choices=available_splits())
    parser.add_argument("--partition", default="test", choices=("train", "val", "test"))
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument(
        "--run-dir",
        default="outputs/runs",
        help="where the Phase 1 checkpoints are; Phase 2 reuses them",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="where to write; default the --run-dir (Phase 1) or outputs/runs_phase2 (Phase 2)",
    )
    parser.add_argument("--protocol", default="fused", choices=("per-camera", "joint", "fused"))
    parser.add_argument(
        "--calibration",
        default=DEFAULT_CALIBRATION,
        choices=("zscore", "percentile", "none"),
        help="fused only: how per-camera scores are put on a common scale",
    )
    parser.add_argument(
        "--recalibrate", action="store_true", help="refit rather than reuse calibration.json"
    )
    parser.add_argument("--phase", type=int, default=1, choices=(1, 2))
    parser.add_argument(
        "--segmenter",
        default=None,
        help="Phase 2: a scripts/train_segmenter.py checkpoint, or 'oracle' (reference masks)",
    )
    parser.add_argument("--pooling", default=DEFAULT_POOLING)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--map-size", type=int, default=320, help="long side the stored maps are downscaled to"
    )
    parser.add_argument("--no-maps", action="store_true", help="scores only, no heatmaps")
    parser.add_argument(
        "--max-passages", type=int, default=None, help="smoke test: first N passages only"
    )
    parser.add_argument(
        "--write-result", action="store_true", help="overwrite result.json/result.md too"
    )
    args = parser.parse_args()
    if bool(args.method) == bool(args.baseline):
        raise SystemExit("pass exactly one of --method / --baseline")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
