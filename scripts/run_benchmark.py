"""Train a reference method and score it with the harness, in either phase.

    uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal
    uv run python scripts/run_benchmark.py --method patchcore --protocol joint
    uv run python scripts/run_benchmark.py --method dinomaly --set image_size=392 --device cuda
    uv run python scripts/run_benchmark.py --method supersimplenet --split supervised_all \
        --set supervised=true
    uv run python scripts/run_benchmark.py --method dinomaly --phase 2 \
        --segmenter outputs/segmenters/one_class_nominal/ok/segmenter.pt

Three protocols, as README section 7.4 sets out. ``per-camera`` fits one model per camera and
reports the three separately — the default, because the views differ enough in scale and
angle that a single model is the harder variant. ``joint`` fits one model on all three, which
triples a very small training pool and is the only way a method sees more than ~175 images.
``fused`` keeps the three per-camera models and combines their scores, which is the only
arrangement that answers the passage-level question honestly: a single camera cannot see
part 7's stripe in two test passages, so its passage ceiling is 0.950-0.975, while all three
together see every defect and the ceiling is a real 1.000.

**Phase 2** (README §7) puts a segmenter in front of the same anomaly checkpoint: the crop is
centred on the *predicted* mask with the checkpoint's own per-camera window, so the Phase 1
checkpoints under ``--checkpoints`` are reused as they are — an anomaly model is only fit if
none exists, and then on the reference masks of the training frames, which training may use.
The segmenter is a checkpoint from ``scripts/train_segmenter.py``, or ``oracle`` for the
reference masks (the run that attributes the Phase 1 -> Phase 2 gap). Frames are scored one
at a time with no prefetch, as the streaming rule requires; results go under
``outputs/runs_phase2`` by default so they never overwrite Phase 1's.

Checkpoints land under ``{checkpoints}/{method}/{split}/{protocol}/{unit}/`` and results under
``{out}/{method}/{split}/{protocol}/{unit}/``; in Phase 1 both default to ``outputs/runs``.
Re-running reuses a checkpoint that is already there unless ``--refit`` is passed.

Every ``result.json`` carries training time and the **whole-pipeline cost** of README §7 —
peak GPU and host memory, batch-1 latency (mean, p95) from JPEG decode to score and map,
throughput, parameters, device, and whether it meets the 22 ms/frame budget — measured after
evaluation on every available device, each in a fresh process that reloads the checkpoints.
``--no-time-inference`` skips it; ``scripts/backfill_cost.py`` adds it to older runs.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.cost import DEFAULT_TIMED_FRAMES, DEFAULT_WARMUP_FRAMES, budget_fields
from conveyorad.evaluate import DEFAULT_POOLING, evaluate, stream_frames
from conveyorad.frame_score import DEFAULT_FRAME_SCORE, FRAME_SCORES
from conveyorad.index import CAMERAS, default_data_root
from conveyorad.methods import available_methods, get_method
from conveyorad.methods.fusion import DEFAULT_CALIBRATION
from conveyorad.splits import available_splits, load_split

#: Passage-level AUROC a *perfect* single-camera detector reaches, from README section 8.
#: Part 7's ink stripe faces away from some camera for a whole NOK test passage, so these
#: are ceilings, not targets, and a per-camera table that omits them reads as a failure.
ORACLE_PASSAGE_CEILING = {"camera_0": 0.975, "camera_1": 0.950, "camera_2": 0.975}

#: With all three cameras every NOK test passage has visible evidence somewhere, so unlike
#: the per-camera ceilings above this one is not reduced by anything in the data.
FUSED_PASSAGE_CEILING = 1.000

#: Where each phase writes results unless ``--out`` says otherwise.
DEFAULT_OUT = {1: "outputs/runs", 2: "outputs/runs_phase2"}


def measure_inference_timing(
    method: str,
    checkpoints: dict[str, Path],
    split,
    partition: str,
    cameras: list[str] | None,
    *,
    with_maps: bool,
    phase: int = 1,
    segmenter: str | None = None,
    devices: list[str] | None = None,
    n_frames: int = DEFAULT_TIMED_FRAMES,
) -> dict:
    """The whole-pipeline cost of README §7, on every available device.

    Not just the network: the timed call is :class:`~conveyorad.methods.pipeline.Pipeline`
    on a frame on disk, so JPEG decode, the segmenter (Phase 2), the crop, the model and the
    paste back to native resolution are all inside it, with the preprocessing cache off.
    Each device gets a fresh process that reloads the checkpoints — see
    :mod:`conveyorad.cost` for why — so this costs one load per device and no retraining.
    """
    from conveyorad.cost import measure_cost, timing_sample
    from conveyorad.methods.pipeline import load_pipeline

    sample = timing_sample(
        split,
        partition,
        cameras,
        DEFAULT_WARMUP_FRAMES + n_frames,
        # Both phases time frames with an object in view: a Phase 2 frame found empty skips
        # the anomaly model, so timing one would understate what the pipeline costs.
        require_object=True,
        blind_frames=phase == 2,
    )
    builder = functools.partial(
        load_pipeline,
        method=method,
        checkpoints={camera: str(path) for camera, path in checkpoints.items()},
        segmenter=segmenter,
        with_maps=with_maps,
    )
    return {**budget_fields(), **measure_cost(builder, sample, devices=devices, n_frames=n_frames)}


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


def train_frames(split, partition: str, camera: str | None, phase: int = 1) -> list:
    """Anomaly-model training inputs: frames with the object present, since it defines the crop.

    Both phases: a Phase 2 pipeline's anomaly model is a Phase 1 checkpoint, trained on the
    reference masks of the training frames. ``phase`` is accepted for older callers and no
    longer changes anything.
    """
    del phase
    return [f for f, _ in split.frames(partition, camera=camera, require_object=True)]


def fit_or_load(cls, config_kwargs, *, frames, val_frames, path: Path, refit: bool, device: str):
    if path.exists() and not refit:
        print(f"  loading {path}")
        return cls.load(path, device=device)
    method = cls(cls.config_class(**config_kwargs))
    print(f"  fitting on {len(frames)} frames")
    started = time.time()
    method.fit(frames, val_frames=val_frames or None)
    method.train_seconds = time.time() - started
    print(f"  fitted in {method.train_seconds:.1f}s")
    method.save(path)
    return method


def check_supervision(cls, split, overrides: dict, allow_unlabelled_defects: bool) -> None:
    """Refuse to train a model of normality on a training set containing defects.

    ``train_frames`` hands ``fit`` a bare list of frames — the label is dropped, because
    three of the four methods have nowhere to put it. So a one-class method pointed at a
    ``supervised_*`` split does not error and does not ignore the defective passages: it
    builds its memory bank / teacher target / reconstruction target out of them. On
    ``supervised_nominal`` that is 212 of camera_0's 427 training frames. The run finishes
    and writes a ``result.json`` indistinguishable from a clean one.

    Training on unlabelled data that contains defects is a real setting — it is roughly
    Real-IAD's *fully unsupervised* one — so this is a guard, not a prohibition:
    ``--allow-unlabelled-defects`` opts in and says so in the output. What it must not be
    is the silent default.
    """
    if not any(p.label == "NOK" for p in split.partitions["train"]):
        return
    if cls.supports_supervision and overrides.get("supervised"):
        return
    if allow_unlabelled_defects:
        print(
            f"! {split.name} has defects in train and {cls.name} cannot consume the labels."
            "\n! Proceeding as a NOISY ONE-CLASS run: defective frames are being learned"
            " as normal.\n"
        )
        return
    hint = (
        "        --set supervised=true    (it can consume the labels)"
        if cls.supports_supervision
        else f"        {cls.name} cannot consume defect labels at all — only supersimplenet can"
    )
    raise SystemExit(
        f"{split.name!r} contains defective passages in its training partition, and\n"
        f"{cls.name!r} would train on them as if they were normal.\n\n"
        f"  either:\n{hint}\n"
        "        --allow-unlabelled-defects    (deliberate noisy one-class run)\n"
        "  or use a one-class split: one_class_nominal / one_class_all_conditions"
    )


def predictor_for(methods: dict, args, split, *, segmenter, cameras: list[str] | None):
    """The harness-facing predictor over ``methods`` (camera -> model, or ANY_CAMERA).

    Phase 1 prefetches batches in the harness's own streaming order, which is allowed there
    and much faster. Phase 2 scores one frame at a time through a :class:`Pipeline`.
    """
    from conveyorad.frame_score import RescoredPredictor
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    frame_score = getattr(args, "frame_score", "method")
    with_maps = not args.no_maps
    if frame_score != "method" and not with_maps:
        raise SystemExit(f"--frame-score {frame_score} reads the anomaly maps; drop --no-maps")
    if args.phase == 2:
        predictor = Pipeline(methods, segmenter=segmenter, with_maps=with_maps)
    elif ANY_CAMERA in methods:
        order = stream_frames(split, args.partition, cameras, require_object=True)
        predictor = methods[ANY_CAMERA].predictor(order, with_maps=with_maps)
    else:
        (camera, method), *rest = methods.items()
        assert not rest, "a Phase 1 per-camera predictor wraps exactly one model"
        order = stream_frames(split, args.partition, [camera], require_object=True)
        predictor = method.predictor(order, with_maps=with_maps)
    return predictor if frame_score == "method" else RescoredPredictor(predictor, frame_score)


def protocol_dir(name: str, args) -> str:
    """Result directory of a protocol; a non-default frame score never overwrites it."""
    frame_score = getattr(args, "frame_score", "method")
    return name if frame_score == "method" else f"{name}-{frame_score}"


def finish(result, args, split, out_dir: Path, *, method_name: str, checkpoints, cameras):
    """Attach provenance and cost, then write ``result.json`` / ``result.md``."""
    if args.phase == 2:
        result.pipeline = {
            "segmenter": args.segmenter,
            "anomaly_checkpoints": {c: str(p) for c, p in checkpoints.items()},
        }
    if not args.no_time_inference:
        result.cost = measure_inference_timing(
            method_name,
            checkpoints,
            split,
            args.partition,
            cameras,
            with_maps=not args.no_maps,
            phase=args.phase,
            segmenter=args.segmenter if args.phase == 2 else None,
            devices=args.cost_devices,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(result.to_json())
    (out_dir / "result.md").write_text(result.to_markdown())


def run(args) -> int:
    from conveyorad.methods.pipeline import ANY_CAMERA, load_segmenter

    cls = get_method(args.method)
    split = load_split(args.split, root=args.root)
    overrides = parse_overrides(args.set)
    check_supervision(cls, split, overrides, args.allow_unlabelled_defects)
    # The anomaly model's own ``phase`` is its input geometry, and in both benchmark phases
    # that is the Phase 1 object crop; the benchmark phase only changes where the mask comes
    # from at inference.
    base_kwargs = {"phase": 1, "device": args.device, "seed": args.seed, **overrides}
    if args.cache_dir is not None:
        base_kwargs["cache_dir"] = args.cache_dir or None

    checkpoint_root = Path(args.checkpoints) / args.method / args.split
    root = Path(args.out or DEFAULT_OUT[args.phase]) / args.method / args.split
    segmenter = load_segmenter(args.segmenter, device=args.device) if args.phase == 2 else None
    results: dict[str, object] = {}

    def fit(camera: str | None, path: Path):
        return fit_or_load(
            cls,
            base_kwargs,
            frames=train_frames(split, "train", camera),
            val_frames=train_frames(split, "val", camera),
            path=path,
            refit=args.refit,
            device=args.device,
        )

    def per_camera_models() -> dict:
        methods = {}
        for camera in CAMERAS:
            print(f"[{camera}]")
            methods[camera] = fit(camera, checkpoint_root / "per-camera" / camera / "model.pt")
        return methods

    if args.protocol in ("per-camera", "both"):
        print(f"\n=== {args.method} / {args.split} / per-camera / phase {args.phase} ===")
        methods = per_camera_models()
        per_camera = {}
        for camera in CAMERAS:
            predictor = predictor_for(
                {camera: methods[camera]}, args, split, segmenter=segmenter, cameras=[camera]
            )
            result = evaluate(
                split,
                predictor,
                phase=args.phase,
                partition=args.partition,
                cameras=[camera],
                pooling=args.pooling,
            )
            result.train_seconds = methods[camera].train_seconds
            finish(
                result,
                args,
                split,
                root / protocol_dir("per-camera", args) / camera,
                method_name=args.method,
                checkpoints={camera: checkpoint_root / "per-camera" / camera / "model.pt"},
                cameras=[camera],
            )
            per_camera[camera] = result
            print()
            print(result.to_markdown())
        results["per-camera"] = per_camera
        print()
        print(summarise_per_camera(per_camera, args.pooling))

    if args.protocol in ("fused", "both"):
        print(f"\n=== {args.method} / {args.split} / fused (3 cameras) / phase {args.phase} ===")
        from conveyorad.methods.fusion import FusedPredictor, calibrate_from_normal_frames

        methods = per_camera_models()
        # Calibrated on the OK-only validation set. The three memory banks / decoders are
        # fitted independently, so their scores share no scale; pooling them raw would let
        # whichever camera happens to have the widest spread decide every passage. In Phase 2
        # the validation frames go through the segmenter too.
        print(f"calibrating ({args.calibration}) on normal validation frames")
        calibration = calibrate_from_normal_frames(
            methods,
            {c: train_frames(split, "val", c) for c in CAMERAS},
            kind=args.calibration,
            segmenter=segmenter,
            frame_score=args.frame_score,
        )
        for camera in CAMERAS:
            print(
                f"  {camera}: centre {calibration.center[camera]:.4f} "
                f"scale {calibration.scale[camera]:.4f}"
            )

        predictor = FusedPredictor(
            predictors={
                c: predictor_for({c: methods[c]}, args, split, segmenter=segmenter, cameras=[c])
                for c in CAMERAS
            },
            calibration=calibration,
        )
        result = evaluate(
            split,
            predictor,
            phase=args.phase,
            partition=args.partition,
            pooling=args.pooling,
        )
        result.train_seconds = {c: methods[c].train_seconds for c in CAMERAS}
        out_dir = root / protocol_dir("fused", args)
        finish(
            result,
            args,
            split,
            out_dir,
            method_name=args.method,
            checkpoints={c: checkpoint_root / "per-camera" / c / "model.pt" for c in CAMERAS},
            cameras=None,
        )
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
        path = checkpoint_root / "joint" / "model.pt"
        method = fit(None, path)
        result = evaluate(
            split,
            predictor_for({ANY_CAMERA: method}, args, split, segmenter=segmenter, cameras=None),
            phase=args.phase,
            partition=args.partition,
            pooling=args.pooling,
        )
        result.train_seconds = method.train_seconds
        finish(
            result,
            args,
            split,
            root / protocol_dir("joint", args),
            method_name=args.method,
            checkpoints={ANY_CAMERA: path},
            cameras=None,
        )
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
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument(
        "--protocol",
        default="per-camera",
        choices=("per-camera", "joint", "fused", "both"),
        help="'fused' combines the three per-camera models into one passage decision",
    )
    parser.add_argument(
        "--calibration",
        default=DEFAULT_CALIBRATION,
        choices=("zscore", "percentile", "none"),
        help="fused only: how per-camera scores are put on a common scale",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=(1, 2),
        help="1 = the reference object mask is given; 2 = --segmenter predicts it",
    )
    parser.add_argument(
        "--segmenter",
        default=None,
        help="Phase 2: a scripts/train_segmenter.py checkpoint, or 'oracle' (reference masks)",
    )
    parser.add_argument(
        "--checkpoints",
        default="outputs/runs",
        help="root of the anomaly checkpoints; Phase 2 reuses Phase 1's from here",
    )
    parser.add_argument("--pooling", default=DEFAULT_POOLING)
    parser.add_argument(
        "--frame-score",
        choices=FRAME_SCORES,
        default=DEFAULT_FRAME_SCORE,
        help="method: each method's own frame score; object-top1: mean of the top 1%% of "
        "the map inside the object mask (src/conveyorad/frame_score.py). Results go to "
        "<protocol>-object-top1/, next to the default ones; checkpoints are shared.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", default=None, help="results root; default outputs/runs (Phase 1) or _phase2"
    )
    parser.add_argument("--cache-dir", default=None, help="'' disables the preprocessing cache")
    parser.add_argument("--refit", action="store_true", help="ignore an existing checkpoint")
    parser.add_argument(
        "--allow-unlabelled-defects",
        action="store_true",
        help="run a one-class method on a split whose training set contains defects, "
        "learning them as normal (a deliberate noisy-training setting)",
    )
    parser.add_argument("--no-maps", action="store_true", help="image level only, much faster")
    parser.add_argument(
        "--no-time-inference",
        action="store_true",
        help="skip the whole-pipeline cost measurement (reloads checkpoints per device)",
    )
    parser.add_argument(
        "--cost-devices",
        nargs="*",
        default=None,
        help="devices to measure cost on; default cuda (if available) and cpu",
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="method config override"
    )
    args = parser.parse_args()

    if args.phase == 2 and not args.segmenter:
        raise SystemExit(
            "--phase 2 needs --segmenter: a checkpoint from scripts/train_segmenter.py, or "
            "'oracle' to run the pipeline on the reference masks."
        )
    if args.phase == 1 and args.segmenter:
        raise SystemExit("--segmenter is Phase 2 only: Phase 1 is given the reference mask")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
