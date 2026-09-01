"""Train a reference method and score it with the harness.

    uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal
    uv run python scripts/run_benchmark.py --method patchcore --protocol joint
    uv run python scripts/run_benchmark.py --method dinomaly --set image_size=392 --device cuda
    uv run python scripts/run_benchmark.py --method supersimplenet --split supervised_all \
        --set supervised=true

Three protocols, as README section 7.4 sets out. ``per-camera`` fits one model per camera and
reports the three separately — the default, because the views differ enough in scale and
angle that a single model is the harder variant. ``joint`` fits one model on all three, which
triples a very small training pool and is the only way a method sees more than ~175 images.
``fused`` keeps the three per-camera models and combines their scores, which is the only
arrangement that answers the passage-level question honestly: a single camera cannot see
part 7's stripe in two test passages, so its passage ceiling is 0.950-0.975, while all three
together see every defect and the ceiling is a real 1.000.

Checkpoints and results land under ``outputs/runs/{method}/{split}/{protocol}/{unit}/``.
Re-running reuses a checkpoint that is already there unless ``--refit`` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.evaluate import evaluate  # noqa: E402
from conveyorad.index import CAMERAS  # noqa: E402
from conveyorad.methods import available_methods, get_method  # noqa: E402
from conveyorad.splits import available_splits, load_split  # noqa: E402

#: Passage-level AUROC a *perfect* single-camera detector reaches, from README section 8.
#: Part 7's ink stripe faces away from some camera for a whole NOK test passage, so these
#: are ceilings, not targets, and a per-camera table that omits them reads as a failure.
ORACLE_PASSAGE_CEILING = {"camera_0": 0.975, "camera_1": 0.950, "camera_2": 0.975}

#: With all three cameras every NOK test passage has visible evidence somewhere, so unlike
#: the per-camera ceilings above this one is not reduced by anything in the data.
FUSED_PASSAGE_CEILING = 1.000


def parse_overrides(pairs: list[str]) -> dict:
    """``--set key=value`` into typed kwargs, using JSON rules with a string fallback."""
    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def train_frames(split, partition: str, camera: str | None, phase: int) -> list:
    """Training inputs: Phase 1 needs the object present, since it defines the crop."""
    return [
        f
        for f, _ in split.frames(partition, camera=camera, require_object=(phase == 1))
    ]


def fit_or_load(cls, config_kwargs, *, frames, val_frames, path: Path, refit: bool, device: str):
    if path.exists() and not refit:
        print(f"  loading {path}")
        return cls.load(path, device=device)
    method = cls(cls.config_class(**config_kwargs))
    print(f"  fitting on {len(frames)} frames")
    started = time.time()
    method.fit(frames, val_frames=val_frames or None)
    print(f"  fitted in {time.time() - started:.1f}s")
    method.save(path)
    return method


def run(args) -> int:
    cls = get_method(args.method)
    split = load_split(args.split, root=args.root)
    overrides = parse_overrides(args.set)
    base_kwargs = {"phase": args.phase, "device": args.device, "seed": args.seed, **overrides}
    if args.cache_dir is not None:
        base_kwargs["cache_dir"] = args.cache_dir or None

    root = Path(args.out) / args.method / args.split
    results: dict[str, object] = {}

    if args.protocol in ("per-camera", "both"):
        print(f"\n=== {args.method} / {args.split} / per-camera / phase {args.phase} ===")
        methods = {}
        for camera in CAMERAS:
            print(f"[{camera}]")
            methods[camera] = fit_or_load(
                cls,
                base_kwargs,
                frames=train_frames(split, "train", camera, args.phase),
                val_frames=train_frames(split, "val", camera, args.phase),
                path=root / "per-camera" / camera / "model.pt",
                refit=args.refit,
                device=args.device,
            )

        def factory(camera: str):
            method = methods[camera]
            ordered = train_frames(split, args.partition, camera, args.phase)
            return method.predictor(ordered, with_maps=not args.no_maps)

        per_camera = {}
        for camera in CAMERAS:
            result = evaluate(
                split,
                factory(camera),
                phase=args.phase,
                partition=args.partition,
                cameras=[camera],
                pooling=args.pooling,
            )
            out_dir = root / "per-camera" / camera
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "result.json").write_text(result.to_json())
            (out_dir / "result.md").write_text(result.to_markdown())
            per_camera[camera] = result
            print()
            print(result.to_markdown())
        results["per-camera"] = per_camera
        print()
        print(summarise_per_camera(per_camera, args.pooling))

    if args.protocol in ("fused", "both"):
        print(f"\n=== {args.method} / {args.split} / fused (3 cameras) / phase {args.phase} ===")
        from conveyorad.methods.fusion import (
            build_fused_predictor,
            calibrate_from_normal_frames,
        )

        methods = {}
        for camera in CAMERAS:
            print(f"[{camera}]")
            methods[camera] = fit_or_load(
                cls,
                base_kwargs,
                frames=train_frames(split, "train", camera, args.phase),
                val_frames=train_frames(split, "val", camera, args.phase),
                path=root / "per-camera" / camera / "model.pt",
                refit=args.refit,
                device=args.device,
            )

        # Calibrated on the OK-only validation set. The three memory banks / decoders are
        # fitted independently, so their scores share no scale; pooling them raw would let
        # whichever camera happens to have the widest spread decide every passage.
        print(f"calibrating ({args.calibration}) on normal validation frames")
        calibration = calibrate_from_normal_frames(
            methods,
            {c: train_frames(split, "val", c, args.phase) for c in CAMERAS},
            kind=args.calibration,
        )
        for camera in CAMERAS:
            print(
                f"  {camera}: centre {calibration.center[camera]:.4f} "
                f"scale {calibration.scale[camera]:.4f}"
            )

        predictor = build_fused_predictor(
            methods,
            {c: train_frames(split, args.partition, c, args.phase) for c in CAMERAS},
            calibration,
            with_maps=not args.no_maps,
        )
        result = evaluate(
            split,
            predictor,
            phase=args.phase,
            partition=args.partition,
            pooling=args.pooling,
        )
        out_dir = root / "fused"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(result.to_json())
        (out_dir / "result.md").write_text(result.to_markdown())
        (out_dir / "calibration.json").write_text(json.dumps(calibration.as_dict(), indent=2))
        results["fused"] = result
        print()
        print(result.to_markdown())
        passage = result.passage[args.pooling]["all"].auroc
        print(
            f"\npassage AUROC {passage:.3f} against a ceiling of "
            f"{FUSED_PASSAGE_CEILING:.3f} (all three cameras see every defect)"
        )

    if args.protocol in ("joint", "both"):
        print(f"\n=== {args.method} / {args.split} / joint / phase {args.phase} ===")
        method = fit_or_load(
            cls,
            base_kwargs,
            frames=train_frames(split, "train", None, args.phase),
            val_frames=train_frames(split, "val", None, args.phase),
            path=root / "joint" / "model.pt",
            refit=args.refit,
            device=args.device,
        )
        ordered = train_frames(split, args.partition, None, args.phase)
        result = evaluate(
            split,
            method.predictor(ordered, with_maps=not args.no_maps),
            phase=args.phase,
            partition=args.partition,
            pooling=args.pooling,
        )
        out_dir = root / "joint"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(result.to_json())
        (out_dir / "result.md").write_text(result.to_markdown())
        results["joint"] = result
        print()
        print(result.to_markdown())

    return 0


def summarise_per_camera(results: dict, pooling: str) -> str:
    """One row per camera, against the ceiling a perfect detector would hit there."""
    lines = [
        "| camera | frame AUROC | pixel AUROC | PRO | passage AUROC | oracle ceiling |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "–" if x is None else f"{x:.3f}"

    for camera, result in results.items():
        head = result.headline
        lines.append(
            f"| {camera} | {fmt(head['frame_auroc'])} | {fmt(head['pixel_auroc'])} |"
            f" {fmt(head['pro'])} | {fmt(head['passage_auroc'])} |"
            f" {ORACLE_PASSAGE_CEILING[camera]:.3f} |"
        )
    mean = {
        key: sum(r.headline[key] for r in results.values() if r.headline[key] is not None)
        / max(1, sum(1 for r in results.values() if r.headline[key] is not None))
        for key in ("frame_auroc", "pixel_auroc", "pro", "passage_auroc")
    }
    lines.append(
        f"| **mean** | {fmt(mean['frame_auroc'])} | {fmt(mean['pixel_auroc'])} |"
        f" {fmt(mean['pro'])} | {fmt(mean['passage_auroc'])} | 0.967 |"
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=available_methods())
    parser.add_argument("--split", default="one_class_nominal", choices=available_splits())
    parser.add_argument("--partition", default="test", choices=("train", "val", "test"))
    parser.add_argument("--root", default="~/buawei/conveyorad_data")
    parser.add_argument(
        "--protocol",
        default="per-camera",
        choices=("per-camera", "joint", "fused", "both"),
        help="'fused' combines the three per-camera models into one passage decision",
    )
    parser.add_argument(
        "--calibration",
        default="zscore",
        choices=("zscore", "percentile", "none"),
        help="fused only: how per-camera scores are put on a common scale",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=(1, 2),
        help="1 = the object crop is given; 2 (full frame) is not wired up yet",
    )
    parser.add_argument("--pooling", default="max")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/runs")
    parser.add_argument("--cache-dir", default=None, help="'' disables the preprocessing cache")
    parser.add_argument("--refit", action="store_true", help="ignore an existing checkpoint")
    parser.add_argument("--no-maps", action="store_true", help="image level only, much faster")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="method config override"
    )
    args = parser.parse_args()

    if args.phase == 2:
        raise SystemExit(
            "Phase 2 needs full-frame models, which are not trained yet: the Phase 1 crop "
            "changes the input distribution, so a Phase 1 checkpoint cannot be reused. "
            "See the crop module's docstring."
        )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
