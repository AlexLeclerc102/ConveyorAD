"""Add the whole-pipeline cost to runs written before it was measured.

    uv run python scripts/backfill_cost.py
    uv run python scripts/backfill_cost.py --method dinomaly --devices cuda
    uv run python scripts/backfill_cost.py --force          # re-measure runs that have one

README §7 asks every result, in both phases, for peak GPU and host memory, batch-1 latency
(mean and p95, JPEG decode included), throughput, parameter count and device. Runs written
before that carry only ``inference_seconds_per_frame``, which timed ``Method.predict`` with
the preprocessing cache serving the input — decode excluded. This re-measures from the
checkpoints each run already has: no retraining, no re-evaluation, and every metric in the
``result.json`` is left exactly as it was; only ``cost`` is added, and a cost table appended
to ``result.md``.

Phase 1 runs only — a Phase 2 run measures its cost when it is written. A ``fused`` run is
costed as the three per-camera models behind one router; its score calibration is a single
affine operation and is left out.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.cost import DEFAULT_TIMED_FRAMES, DEFAULT_WARMUP_FRAMES, budget_fields
from conveyorad.evaluate import cost_markdown
from conveyorad.index import CAMERAS, default_data_root


def discover(root: Path, method: str | None, split: str | None) -> list[tuple[Path, dict]]:
    """``(result.json, {method, split, protocol, cameras, checkpoints})`` for every run."""
    runs = []
    for path in sorted(root.glob("*/*/*/**/result.json")):
        parts = path.relative_to(root).parts
        run_method, run_split, protocol = parts[0], parts[1], parts[2]
        if (method and run_method != method) or (split and run_split != split):
            continue
        base = root / run_method / run_split
        if protocol == "per-camera" and len(parts) == 5:
            camera = parts[3]
            info = {
                "cameras": [camera],
                "checkpoints": {camera: base / protocol / camera / "model.pt"},
            }
        elif protocol == "fused" and len(parts) == 4:
            info = {
                "cameras": list(CAMERAS),
                "checkpoints": {c: base / "per-camera" / c / "model.pt" for c in CAMERAS},
            }
        elif protocol == "joint" and len(parts) == 4:
            from conveyorad.methods.pipeline import ANY_CAMERA

            info = {
                "cameras": list(CAMERAS),
                "checkpoints": {ANY_CAMERA: base / "joint" / "model.pt"},
            }
        else:
            continue
        runs.append(
            (path, {"method": run_method, "split": run_split, "protocol": protocol, **info})
        )
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="outputs/runs")
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument("--method", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--devices", nargs="*", default=None, help="default: cuda (if any) and cpu")
    parser.add_argument("--frames", type=int, default=DEFAULT_TIMED_FRAMES)
    parser.add_argument("--force", action="store_true", help="re-measure runs that have a cost")
    parser.add_argument("--dry-run", action="store_true", help="list what would be measured")
    args = parser.parse_args()

    from conveyorad.cost import measure_cost, timing_sample
    from conveyorad.methods.pipeline import load_pipeline
    from conveyorad.splits import load_split

    runs = discover(Path(args.runs), args.method, args.split)
    splits: dict[str, object] = {}
    done = skipped = 0
    for path, info in runs:
        doc = json.loads(path.read_text())
        label = str(path.parent.relative_to(Path(args.runs)))
        if doc.get("phase") != 1:
            print(f"skip {label}: phase {doc.get('phase')} (only Phase 1 is backfilled)")
            skipped += 1
            continue
        if doc.get("cost") and not args.force:
            print(f"skip {label}: already has a cost")
            skipped += 1
            continue
        missing = [str(p) for p in info["checkpoints"].values() if not Path(p).exists()]
        if missing:
            print(f"skip {label}: missing checkpoint {missing[0]}")
            skipped += 1
            continue
        with_maps = bool(doc.get("pixel"))
        print(f"cost {label} (maps: {with_maps})")
        if args.dry_run:
            continue

        if info["split"] not in splits:
            splits[info["split"]] = load_split(info["split"], root=args.root)
        sample = timing_sample(
            splits[info["split"]],
            doc.get("partition", "test"),
            info["cameras"],
            DEFAULT_WARMUP_FRAMES + args.frames,
            require_object=True,
        )
        builder = functools.partial(
            load_pipeline,
            method=info["method"],
            checkpoints={k: str(v) for k, v in info["checkpoints"].items()},
            with_maps=with_maps,
        )
        cost = measure_cost(builder, sample, devices=args.devices, n_frames=args.frames)
        doc["cost"] = {**budget_fields(), **cost}
        path.write_text(json.dumps(doc, indent=2))

        markdown = path.with_name("result.md")
        if markdown.exists() and "**Pipeline cost**" not in markdown.read_text():
            markdown.write_text(
                markdown.read_text().rstrip()
                + "\n\n"
                + "\n".join(cost_markdown(doc["cost"]))
                + "\n"
            )
        for device, fields in cost.items():
            print(
                f"  {device}: {fields['latency_mean_s'] * 1000:.1f} ms mean,"
                f" {fields['latency_p95_s'] * 1000:.1f} ms p95, {fields['throughput_fps']:.1f} fps,"
                f" {fields['parameters'] / 1e6:.1f} M params"
            )
        done += 1
    print(f"\n{done} runs costed, {skipped} skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
