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


def timing_table(runs: dict, protocol: str) -> str:
    """Training time and per-device inference latency, one row per method.

    Training time is a mean over per-camera runs (or a dict-valued fused entry, also
    averaged) so the row lines up with the headline table's "mean of 3"; inference latency
    is reported per device since it does not average across cameras — a device is either
    available on the box or it isn't.
    """
    lines = [
        "| Method | train time | inference (GPU) | inference (CPU) |",
        "|---|---:|---:|---:|",
    ]
    any_row = False
    for method, protocols in sorted(runs.items()):
        results = protocols.get(protocol)
        if not results:
            continue
        train_values = []
        infer: dict[str, list[float]] = {}
        for r in results.values():
            train = r.get("train_seconds")
            if isinstance(train, dict):
                train_values.extend(v for v in train.values() if v is not None)
            elif train is not None:
                train_values.append(train)
            for device, seconds in (r.get("inference_seconds_per_frame") or {}).items():
                infer.setdefault(device, []).append(seconds)
        if not train_values and not infer:
            continue
        any_row = True
        train_str = f"{sum(train_values) / len(train_values):.1f}s" if train_values else "–"

        # ``infer`` is bound as a default: the closure outlives this iteration only if
        # something holds on to it, but a late-binding read here would silently report
        # the last method's timings for every row.
        def infer_str(device: str, infer: dict = infer) -> str:
            values = infer.get(device)
            return f"{sum(values) / len(values) * 1000:.1f} ms" if values else "–"

        lines.append(f"| {method} | {train_str} | {infer_str('cuda')} | {infer_str('cpu')} |")
    return "\n".join(lines) if any_row else ""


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
    parser.add_argument("--out", default="outputs/runs")
    parser.add_argument("--split", default="one_class_nominal")
    parser.add_argument(
        "--protocol",
        default="all",
        choices=(*PROTOCOLS, "all"),
    )
    args = parser.parse_args()

    runs = load_runs(Path(args.out), args.split)
    if not runs:
        print(f"no results under {args.out} for split {args.split!r}")
        return 1

    protocols = PROTOCOLS if args.protocol == "all" else (args.protocol,)
    for protocol in protocols:
        if not any(protocol in p for p in runs.values()):
            continue
        print(f"\n### {args.split} — Phase 1, {protocol}\n")
        print(headline_table(runs, protocol))
        timing = timing_table(runs, protocol)
        if timing:
            print("\n**Training time and inference latency**\n")
            print(timing)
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
