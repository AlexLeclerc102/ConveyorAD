"""Collate finished runs into the README's results table.

    uv run python scripts/results_table.py
    uv run python scripts/results_table.py --split supervised_all --protocol joint

Reads the ``result.json`` files ``run_benchmark.py`` leaves under ``outputs/runs`` and
prints Markdown. Per-camera rows are reported against the oracle ceilings of README section
8 rather than against 1.000, because part 7's stripe faces away from one camera for a whole
NOK test passage and no single-camera method can recover that.

**The per-camera headline reports ``view``, not ``passage``.** A mean of three per-camera
passage AUROCs averages three numbers with three *different* unattainable ceilings
(0.975 / 0.950 / 0.975), so it estimates the score of a randomly chosen single camera --
which is not a deployment anyone builds, and is inflated by the object-novelty shortcut of
README section 8 besides. ``view`` asks the same single-camera question with the label that
camera can justify, and a mean over cameras is legitimate at that unit. ``passage`` stays
the headline for ``fused`` and ``joint``, where one predictor spans the cameras and the
ceiling is a real 1.000. The per-camera passage column is still printed in the per-camera
breakdown below, next to the ceiling that bounds it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS

ORACLE_PASSAGE_CEILING = {"camera_0": 0.975, "camera_1": 0.950, "camera_2": 0.975}
#: All three cameras together see every NOK test passage's defect, so nothing in the data
#: reduces this one.
FUSED_PASSAGE_CEILING = 1.000
HEADLINE = ("frame_auroc", "pixel_auroc", "pro")
#: The coarse unit each protocol is allowed to headline; see the module docstring.
HEADLINE_UNIT = {"per-camera": "view", "fused": "passage", "joint": "passage"}
PROTOCOLS = ("per-camera", "fused", "joint")


def fmt(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def interval(node: dict | None) -> str:
    """``[lo, hi]`` at two decimals, or empty when the run predates intervals.

    Two decimals on the bounds and three on the point estimate is deliberate: the bounds
    are ±0.1-wide on 25 passages, so a third decimal on them is noise dressed as precision.
    """
    ci = (node or {}).get("auroc_ci")
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def coarse_node(result: dict, unit: str) -> dict | None:
    """The ``all`` group at ``view`` or ``passage``, under the pooler the run reported."""
    return result[unit].get(result["pooling"], {}).get("all")


def coarse_auroc(result: dict, unit: str) -> float | None:
    """AUROC at ``view`` or ``passage``, under the pooler the run actually reported.

    ``headline`` in a ``result.json`` carries only the passage number, but every pooler is
    scored at both units on every run, so the view number needs no rescoring — just the
    right key.
    """
    group = coarse_node(result, unit)
    return group["auroc"] if group else None


def load_runs(root: Path, split: str) -> dict:
    runs: dict[str, dict[str, dict]] = {}
    for path in sorted(root.glob(f"*/{split}/*/**/result.json")):
        method = path.relative_to(root).parts[0]
        protocol = path.relative_to(root / method / split).parts[0]
        unit = path.parent.name if protocol == "per-camera" else "joint"
        runs.setdefault(method, {}).setdefault(protocol, {})[unit] = json.loads(path.read_text())
    return runs


def headline_table(runs: dict, protocol: str) -> str:
    """One row per method: the four numbers a results table needs."""
    unit = HEADLINE_UNIT[protocol]
    lines = [
        f"| Method | frame AUROC | pixel AUROC | PRO | {unit} AUROC |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, protocols in sorted(runs.items()):
        results = protocols.get(protocol)
        if not results:
            continue
        values = {}
        for key in HEADLINE:
            found = [r["headline"][key] for r in results.values() if r["headline"][key] is not None]
            values[key] = sum(found) / len(found) if found else None
        coarse = [a for a in (coarse_auroc(r, unit) for r in results.values()) if a is not None]
        label = f"{method} (mean of 3)" if protocol == "per-camera" else method
        # An interval belongs to one measurement. A mean of three per-camera runs is three
        # models on three sets of units, so the per-camera table carries the widths instead.
        only = next(iter(results.values())) if len(results) == 1 else None
        band = interval(coarse_node(only, unit)) if only else ""
        frame_band = interval(only["frame"]["all"]) if only else ""
        lines.append(
            f"| {label} | {fmt(values['frame_auroc'])}{frame_band} |"
            f" {fmt(values['pixel_auroc'])} |"
            f" {fmt(values['pro'])} | {fmt(sum(coarse) / len(coarse) if coarse else None)}{band} |"
        )
    return "\n".join(lines)


def per_camera_table(runs: dict) -> str:
    lines = [
        (
            "| Method | camera | frame AUROC | pixel AUROC | PRO | view AUROC |"
            " passage AUROC | ceiling |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, protocols in sorted(runs.items()):
        results = protocols.get("per-camera")
        if not results:
            continue
        for camera in CAMERAS:
            result = results.get(camera)
            if result is None:
                continue
            head = result["headline"]
            view, passage = coarse_node(result, "view"), coarse_node(result, "passage")
            lines.append(
                f"| {method} | {camera} | {fmt(head['frame_auroc'])}"
                f"{interval(result['frame']['all'])} |"
                f" {fmt(head['pixel_auroc'])} | {fmt(head['pro'])} |"
                f" {fmt(coarse_auroc(result, 'view'))}{interval(view)} |"
                f" {fmt(head['passage_auroc'])}{interval(passage)} |"
                f" {ORACLE_PASSAGE_CEILING[camera]:.3f} |"
            )
    return "\n".join(lines)


def load_training_memory(root: Path, split: str) -> dict[str, dict[str, dict]]:
    """``{method: {unit: record}}`` from ``measure_training_memory.py``; a full run wins.

    The segmenter's unit is its variant (``ok`` / ``ok+nok``), a method's its camera or
    ``joint``. A missing directory is simply no records.
    """
    out: dict[str, dict[str, dict]] = {}
    for path in sorted(root.glob(f"*/{split}/*.json")):
        record = json.loads(path.read_text())
        units = out.setdefault(record["method"], {})
        held = units.get(record["unit"])
        if held is not None and not held["shortened"] and record["shortened"]:
            continue
        units[record["unit"]] = record
    return out


def _training_row(label: str, seconds: list[float], records: list[dict]) -> str | None:
    if not seconds and not records:
        return None

    def peak(key: str) -> str:
        values = [r[key] for r in records if r.get(key) is not None]
        return f"{max(values) / 2**20:.0f} MB" if values else "–"

    run = "–"
    if records:
        # Describe the run the GPU peak came from, which is not always the first camera's.
        top = max(records, key=lambda r: r.get("peak_gpu_allocated_bytes") or 0)
        budget = ", ".join(f"{k}={v}" for k, v in top["budget"].items())
        run = f"{budget if top['shortened'] else 'full'}, {top['device_name']}"
    return (
        f"| {label} | {f'{sum(seconds) / len(seconds):.1f}s' if seconds else '–'} |"
        f" {peak('peak_gpu_allocated_bytes')} | {peak('peak_gpu_reserved_bytes')} |"
        f" {peak('peak_rss_bytes')} | {run} |"
    )


def training_table(runs: dict, protocol: str, memory: dict) -> str:
    """Training time and peak training memory (README §7, "Cost of training"), per model.

    Time is a mean over the protocol's models, as in the headline's "mean of 3"; memory is
    the largest of them — per-camera and fused take the three cameras' models, joint its one
    — from ``memory`` (:func:`load_training_memory`), since the runs themselves reuse
    checkpoints and measure nothing while training. A Phase 2 table adds a row per segmenter
    the runs used; the oracle has no training.
    """
    rows: list[str | None] = []
    segmenters: set[str] = set()
    units = ("joint",) if protocol == "joint" else CAMERAS
    for method, protocols in sorted(runs.items()):
        results = protocols.get(protocol)
        if not results:
            continue
        seconds: list[float] = []
        for r in results.values():
            train = r.get("train_seconds")
            if isinstance(train, dict):
                seconds.extend(v for v in train.values() if v is not None)
            elif train is not None:
                seconds.append(train)
            segmenter = (r.get("pipeline") or {}).get("segmenter")
            if segmenter and segmenter != "oracle":
                segmenters.add(segmenter)
        records = [memory.get(method, {}).get(u) for u in units]
        rows.append(_training_row(method, seconds, [r for r in records if r]))

    for checkpoint in map(Path, sorted(segmenters)):
        variant = checkpoint.parent.name
        report = checkpoint.parent / "segmentation.json"
        train = json.loads(report.read_text()).get("train_seconds") if report.exists() else None
        record = memory.get("segmenter", {}).get(variant)
        rows.append(
            _training_row(
                f"segmenter ({variant})",
                [train] if train is not None else [],
                [record] if record else [],
            )
        )

    kept = [r for r in rows if r]
    if not kept:
        return ""
    header = [
        (
            "| Model | train time | peak GPU allocated | peak GPU reserved | peak host RSS |"
            " memory run |"
        ),
        "|---|---:|---:|---:|---:|---|",
    ]
    return "\n".join([*header, *kept])


#: 3 cameras x 15 fps on one device, when a run predates storing the budget with its cost.
REALTIME_SECONDS_PER_FRAME = 1.0 / 45.0


def cost_table(runs: dict, protocol: str) -> str:
    """The whole-pipeline cost of README §7, one row per method and device.

    Per-camera rows average latency and throughput over the three cameras' pipelines (each
    is one model on one camera's frames) and take the largest peak memory; the budget flag
    is judged on that mean latency. Latency is only comparable between rows on the same
    ``device``.
    """
    lines = [
        (
            "| Method | device | latency mean | p95 | throughput | peak GPU | peak RSS |"
            " params | ≤ budget |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    any_row = False
    for method, protocols in sorted(runs.items()):
        results = protocols.get(protocol)
        if not results:
            continue
        by_device: dict[str, list[dict]] = {}
        budget = REALTIME_SECONDS_PER_FRAME
        for r in results.values():
            cost = r.get("cost") or {}
            budget = cost.get("realtime_seconds_per_frame", budget)
            for device, fields in cost.items():
                if isinstance(fields, dict):
                    by_device.setdefault(device, []).append(fields)
        for device, entries in sorted(by_device.items()):
            any_row = True

            def mean(key: str, entries: list = entries) -> float:
                return sum(e[key] for e in entries) / len(entries)

            def peak_mb(key: str, entries: list = entries) -> str:
                values = [e[key] for e in entries if e.get(key) is not None]
                return f"{max(values) / 2**20:.0f} MB" if values else "–"

            latency = mean("latency_mean_s")
            params = [e["parameters"] for e in entries if e.get("parameters") is not None]
            lines.append(
                f"| {method} | {entries[0].get('device_name', device)} |"
                f" {latency * 1000:.1f} ms | {mean('latency_p95_s') * 1000:.1f} ms |"
                f" {mean('throughput_fps'):.1f} fps | {peak_mb('peak_gpu_bytes')} |"
                f" {peak_mb('peak_rss_bytes')} |"
                f" {f'{max(params) / 1e6:.1f} M' if params else '–'} |"
                f" {'yes' if latency <= budget else 'no'} |"
            )
    return "\n".join(lines) if any_row else ""


def segmentation_table(runs: dict, protocol: str) -> str:
    """Phase 2: object IoU per condition, and object-present decisions summed over runs."""
    conditions: list[str] = []
    for protocols in runs.values():
        for result in protocols.get(protocol, {}).values():
            for condition in result.get("segmentation_by_condition", {}):
                if condition not in conditions:
                    conditions.append(condition)
    conditions.sort()
    if not conditions:
        return ""
    lines = [
        "| Method | IoU | " + " | ".join(conditions) + " | present TP / FP / FN / TN |",
        "|---|---:|" + "---:|" * len(conditions) + "---|",
    ]
    for method, protocols in sorted(runs.items()):
        results = [r for r in (protocols.get(protocol) or {}).values() if r.get("segmentation")]
        if not results:
            continue

        def mean_iou(nodes: list) -> str:
            values = [n["iou"] for n in nodes if n and n.get("iou") is not None]
            return fmt(sum(values) / len(values) if values else None)

        cells = [
            mean_iou([r["segmentation_by_condition"].get(c) for r in results]) for c in conditions
        ]
        counts = {
            k: sum(r["segmentation"]["all"]["object_present"][k] for r in results)
            for k in ("tp", "fp", "fn", "tn")
        }
        lines.append(
            f"| {method} | {mean_iou([r['segmentation']['all'] for r in results])} | "
            + " | ".join(cells)
            + f" | {counts['tp']} / {counts['fp']} / {counts['fn']} / {counts['tn']} |"
        )
    return "\n".join(lines)


def condition_table(runs: dict, protocol: str) -> str:
    """Frame AUROC per condition — the breakdown the dataset exists to produce."""
    conditions: list[str] = []
    for protocols in runs.values():
        for result in protocols.get(protocol, {}).values():
            for condition in result["frame_by_condition"]:
                if condition not in conditions:
                    conditions.append(condition)
    conditions.sort()
    if not conditions:
        return ""

    lines = [
        "| Method | " + " | ".join(conditions) + " |",
        "|---" * (len(conditions) + 1) + "|",
    ]
    for method, protocols in sorted(runs.items()):
        results = protocols.get(protocol)
        if not results:
            continue
        cells = []
        for condition in conditions:
            values = [
                r["frame_by_condition"][condition]["auroc"]
                for r in results.values()
                if r["frame_by_condition"].get(condition, {}).get("auroc") is not None
            ]
            cells.append(fmt(sum(values) / len(values) if values else None))
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, default=1, choices=(1, 2))
    parser.add_argument(
        "--out", default=None, help="default outputs/runs (Phase 1) or outputs/runs_phase2"
    )
    parser.add_argument("--split", default="one_class_nominal")
    parser.add_argument(
        "--protocol",
        default="all",
        choices=(*PROTOCOLS, "all"),
    )
    parser.add_argument(
        "--training-memory",
        default="outputs/training_memory",
        help="where scripts/measure_training_memory.py wrote its records",
    )
    args = parser.parse_args()

    out = args.out or ("outputs/runs" if args.phase == 1 else "outputs/runs_phase2")
    runs = load_runs(Path(out), args.split)
    memory = load_training_memory(Path(args.training_memory), args.split)
    if not runs:
        print(f"no results under {out} for split {args.split!r}")
        return 1

    protocols = PROTOCOLS if args.protocol == "all" else (args.protocol,)
    for protocol in protocols:
        if not any(protocol in p for p in runs.values()):
            continue
        phases = sorted({r["phase"] for p in runs.values() for r in p.get(protocol, {}).values()})
        print(f"\n### {args.split} — Phase {'/'.join(map(str, phases))}, {protocol}\n")
        print(headline_table(runs, protocol))
        segmentation = segmentation_table(runs, protocol)
        if segmentation:
            print("\n**Object segmentation** (IoU against the reference mask)\n")
            print(segmentation)
        cost = cost_table(runs, protocol)
        if cost:
            print("\n**Pipeline cost** (batch 1, JPEG decode to score + map; budget 22 ms/frame)\n")
            print(cost)
        training = training_table(runs, protocol, memory)
        if training:
            print(
                "\n**Training cost** (time: mean over the models; memory: the largest model,"
                " from shortened runs of scripts/measure_training_memory.py)\n"
            )
            print(training)
        conditions = condition_table(runs, protocol)
        if conditions:
            print("\n**Frame AUROC per condition**\n")
            print(conditions)
        if protocol == "per-camera":
            print("\n**Per camera**, against the oracle ceiling of README §8\n")
            print(per_camera_table(runs))
            print(
                "\nAt the passage unit those ceilings assume a detector that fires only on"
                "\nvisible defect evidence; a method scoring an unfamiliar *part* as"
                "\nanomalous can exceed them. The `view` unit is the honest single-camera"
                "\npassage question — it labels a passage negative for a camera that never"
                "\nsees the defect, which is why it and not `passage` is the per-camera"
                "\nheadline above."
            )
        if protocol == "fused":
            print(f"\nPassage ceiling with all three cameras: {FUSED_PASSAGE_CEILING:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
