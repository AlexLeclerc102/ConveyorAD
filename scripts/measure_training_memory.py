"""Peak GPU and host memory of training, from short runs — no checkpoint is written.

    uv run python scripts/measure_training_memory.py --device cuda          # the whole grid
    uv run python scripts/measure_training_memory.py --method dinomaly --split one_class_nominal
    uv run python scripts/measure_training_memory.py --method segmenter --full   # no shortening

The inference cost of every result is in ``result.json`` (README, Protocol); this is the other half,
for someone deciding whether a method trains on their card at all. Memory does not need the
full schedule: every training loop here has fixed shapes, so its peak is reached in the first
steps and in the passes the loop makes once. :data:`conveyorad.cost.TRAINING_MEMORY_BUDGETS`
says how far each method runs and why; ``--full`` runs the configured schedule instead, to
check a shortened number against it.

The default grid mirrors Phase 1: the four methods on the one-class splits, SuperSimpleNet with
``supervised=true`` on the supervised ones, per camera, plus the segmenter on every split.
Each fit runs in a fresh ``spawn`` process, so peak RSS is that fit's alone. It uses the same
configuration and the same on-disk preprocessing cache as ``run_benchmark.py`` training.

Writes ``{out}/{method}/{split}/{unit}.json`` and rebuilds ``{out}/summary.md`` from every
JSON present.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.cost import TRAINING_MEMORY_BUDGETS, track_training_memory
from conveyorad.index import CAMERAS, default_data_root
from conveyorad.splits import available_splits, load_split

SEGMENTER = "segmenter"
ANOMALY_METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")


@dataclass(frozen=True)
class Job:
    method: str
    split: str
    #: A camera, ``None`` for a joint model; the segmenter is always joint.
    camera: str | None
    device: str = "auto"
    overrides: dict = field(default_factory=dict)
    full: bool = False
    ok_only: bool = False
    root: str | None = None
    splits_dir: str | None = None


def _split(job: Job):
    kwargs = {"root": job.root or default_data_root()}
    if job.splits_dir:
        kwargs["splits_dir"] = job.splits_dir
    return load_split(job.split, **kwargs)


def measure(job: Job) -> dict:
    """Build the model ``run_benchmark.py`` / ``train_segmenter.py`` would, fit it, report."""
    split = _split(job)
    budget = {} if job.full else dict(TRAINING_MEMORY_BUDGETS[job.method])
    kwargs = {**budget, **job.overrides}  # an explicit --set wins over the shortening

    if job.method == SEGMENTER:
        from conveyorad.methods.segmenter import ObjectSegmenter, SegmenterConfig

        include_defective = False if job.ok_only else None
        train = split.segmentation_frames(
            "train", camera=job.camera, include_defective=include_defective
        )
        val = split.segmentation_frames(
            "val", camera=job.camera, include_defective=include_defective
        )
        unit = "ok+nok" if any("/NOK/" in str(f.image) for f in train) else "ok"
        model = ObjectSegmenter(SegmenterConfig(**{"device": job.device, **kwargs}))
    else:
        from conveyorad.methods import get_method

        cls = get_method(job.method)
        train = [f for f, _ in split.frames("train", camera=job.camera, require_object=True)]
        val = [f for f, _ in split.frames("val", camera=job.camera, require_object=True)]
        unit = job.camera or "joint"
        model = cls(cls.config_class(**{"phase": 1, "device": job.device, **kwargs}))

    with track_training_memory(job.device) as memory:
        model.fit(train, val_frames=val or None)
    return {
        "method": job.method,
        "split": job.split,
        "unit": unit,
        "train_frames": len(train),
        "shortened": bool(budget),
        # The length actually run: a --set epochs=... overrides the default shortening.
        "budget": {k: kwargs[k] for k in budget},
        "overrides": job.overrides,
        **memory,
    }


def run_isolated(job: Job) -> dict:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(measure, job).result()


def grid(methods, splits, *, protocol: str, base: dict) -> list[Job]:
    """Phase 1's grid over ``methods`` x ``splits``, skipping the pairs it never runs."""
    jobs = []
    for split_name in splits:
        split = _split(Job(method="", split=split_name, camera=None, **base))
        supervised = any(p.label == "NOK" for p in split.partitions["train"])
        for method in methods:
            if method == SEGMENTER:
                jobs.append(Job(method=method, split=split_name, camera=None, **base))
                continue
            job_base = base
            if supervised:
                if method != "supersimplenet":
                    print(f"skip {method} / {split_name}: one-class method, defects in train")
                    continue
                overrides = {"supervised": True, **base.get("overrides", {})}
                job_base = {**base, "overrides": overrides}
            cameras = CAMERAS if protocol == "per-camera" else (None,)
            jobs.extend(Job(method=method, split=split_name, camera=c, **job_base) for c in cameras)
    return jobs


def _mb(value) -> str:
    return "–" if value is None else f"{value / 2**20:.0f}"


def summary(out: Path) -> str:
    lines = [
        (
            "| method | split | unit | frames | run | GPU allocated MB | GPU reserved MB |"
            " host RSS MB | seconds | device |"
        ),
        "|---|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for path in sorted(out.glob("*/*/*.json")):
        r = json.loads(path.read_text())
        run = ", ".join(f"{k}={v}" for k, v in r["budget"].items()) if r["shortened"] else "full"
        lines.append(
            f"| {r['method']} | {r['split']} | {r['unit']} | {r['train_frames']} | {run} |"
            f" {_mb(r['peak_gpu_allocated_bytes'])} | {_mb(r['peak_gpu_reserved_bytes'])} |"
            f" {_mb(r['peak_rss_bytes'])} | {r['seconds']:.0f} | {r['device_name']} |"
        )
    return "\n".join(lines)


def main() -> int:
    from run_benchmark import parse_overrides

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", action="append", choices=(SEGMENTER, *ANOMALY_METHODS), default=None
    )
    parser.add_argument("--split", action="append", choices=available_splits(), default=None)
    parser.add_argument("--protocol", choices=("per-camera", "joint"), default="per-camera")
    parser.add_argument("--root", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--full", action="store_true", help="the configured schedule, unshortened")
    parser.add_argument("--ok-only", action="store_true", help="segmenter: OK passages only")
    parser.add_argument("--out", default="outputs/training_memory")
    args = parser.parse_args()

    base = {
        "device": args.device,
        "overrides": parse_overrides(args.set),
        "full": args.full,
        "ok_only": args.ok_only,
        "root": args.root,
    }
    jobs = grid(
        args.method or (*ANOMALY_METHODS, SEGMENTER),
        args.split or available_splits(),
        protocol=args.protocol,
        base=base,
    )
    out = Path(args.out)
    for i, job in enumerate(jobs, 1):
        name = f"{job.method} / {job.split} / {job.camera or 'joint'}"
        print(f"[{i}/{len(jobs)}] {name}", flush=True)
        record = run_isolated(job)
        path = out / job.method / job.split / f"{record['unit']}.json"
        if args.full:
            path = path.with_name(f"{record['unit']}.full.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**record, "job": asdict(job)}, indent=2))
        print(
            f"  GPU {_mb(record['peak_gpu_allocated_bytes'])} MB allocated,"
            f" {_mb(record['peak_gpu_reserved_bytes'])} MB reserved;"
            f" host {_mb(record['peak_rss_bytes'])} MB; {record['seconds']:.0f}s",
            flush=True,
        )
    (out / "summary.md").parent.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(summary(out))
    print()
    print(summary(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
