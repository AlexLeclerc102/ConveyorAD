"""How per-frame scores should become a view, a passage and a three-camera decision.

    uv run python scripts/pooling_sweep.py
    uv run python scripts/pooling_sweep.py --method dinomaly --bootstrap 2000
    uv run python scripts/pooling_sweep.py --out outputs/aggregation_sweep.md

``scripts/run_benchmark.py`` fixes one pooler per run and reports it; comparing poolers that
way costs a training campaign per candidate. It does not have to: the coarse units are pure
functions of the per-frame scores, and ``scripts/dump_predictions.py`` already stores those.
This reads the dumps and sweeps every aggregation offline, in seconds.

Three things it answers, in order:

* **frames -> view / passage.** ``max`` is the harness default on the a-priori argument that
  a passage is defective if *any* frame shows the defect. Measured over the runs on disk it
  is the *worst* of the three, because a distractor entering the belt for two frames owns
  the maximum of a whole passage. The sweep widens that comparison to the whole ``top-k``
  family and to trimmed means, so the choice rests on a curve rather than on three points.
* **cameras -> passage.** Equal-weight fusion is dominated by its weakest member. The sweep
  scores the calibration-free rules and, given ``--val-dir`` dumps, the z-scored ones, so
  the reliability-weighted baseline of README section 7.4 has something to beat.
* **how much of any of this is real.** The passage unit is 5 normal x 20 anomalous = 100
  pairs, so its resolution is 0.01 AUROC and a 0.05 difference is five swapped pairs.
  Every number therefore comes with a passage-level bootstrap interval, resampling whole
  **object groups is not possible here** — the test groups are three — so passages are
  resampled instead and the interval is optimistic to that extent.

The three units are rebuilt from the dump exactly as :mod:`conveyorad.evaluate` builds them
— frame label from the mask, view label from any frame of that camera, passage label from
the OK/NOK folder — and ``--verify`` re-checks that against each run's ``result.json``
before any sweep is reported. A mismatch means the dump and the result disagree and nothing
below it is worth reading.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS
from conveyorad.metrics import roc_auc
from conveyorad.predictions import predictions_dirname, read_records

METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")

#: The harness's three, plus the rest of the ``top-k`` family they are two ends of, plus
#: two rules that discard the tail rather than average it. ``top1`` is ``max`` and
#: ``mean`` is ``top-inf``; seeing them as one family is the point, because the question is
#: how much of the frame evidence to keep, not which of three names to pick.
POOLERS: dict[str, Callable[[np.ndarray], float]] = {
    "max": lambda s: float(s.max()),
    "top2": lambda s: float(np.sort(s)[-2:].mean()),
    "top3": lambda s: float(np.sort(s)[-3:].mean()),
    "top5": lambda s: float(np.sort(s)[-5:].mean()),
    "top10": lambda s: float(np.sort(s)[-10:].mean()),
    "mean": lambda s: float(s.mean()),
    "median": lambda s: float(np.median(s)),
    "p75": lambda s: float(np.percentile(s, 75)),
    "p90": lambda s: float(np.percentile(s, 90)),
    "trimmed10": lambda s: (
        float(np.sort(s)[max(1, len(s) // 10) : -max(1, len(s) // 10)].mean())
        if len(s) >= 20
        else float(s.mean())
    ),
}

#: How the three per-camera passage scores become one. Deliberately the same names as the
#: frame poolers: it is the same question one level up, and a rule that wins at both is
#: worth more than one that wins at either.
FUSIONS: dict[str, Callable[[np.ndarray], float]] = {
    "max": lambda s: float(s.max()),
    "mean": lambda s: float(s.mean()),
    "median": lambda s: float(np.median(s)),
    "min": lambda s: float(s.min()),
}


# --------------------------------------------------------------------------- loading


def dump_dir(run_dir: Path, method: str, split: str, camera: str, partition: str = "test") -> Path:
    return run_dir / method / split / "per-camera" / camera / predictions_dirname(partition)


def load_camera(path: Path, partition: str = "test") -> list[dict]:
    if not (path / "predictions.jsonl").exists():
        raise SystemExit(
            f"no dump at {path} — run:\n"
            f"  uv run python scripts/dump_predictions.py --method <m> --protocol per-camera"
            + ("" if partition == "test" else f" --partition {partition}")
        )
    return list(read_records(path))


def load_method(
    run_dir: Path, method: str, split: str, partition: str = "test"
) -> dict[str, list[dict]]:
    return {
        c: load_camera(dump_dir(run_dir, method, split, c, partition), partition) for c in CAMERAS
    }


# --------------------------------------------------------------------------- units


def frame_arrays(records: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Image level: the label is the frame's own mask, never the OK/NOK folder."""
    return (
        np.array([r["score"] for r in records], dtype=np.float64),
        np.array([r["y"] for r in records], dtype=int),
    )


def group_scores(
    records: Sequence[dict], key: Callable[[dict], object], label: Callable[[list[dict]], int]
) -> tuple[dict[object, np.ndarray], dict[object, int]]:
    grouped: dict[object, list[dict]] = defaultdict(list)
    for r in records:
        grouped[key(r)].append(r)
    scores = {k: np.array([r["score"] for r in v], dtype=np.float64) for k, v in grouped.items()}
    labels = {k: label(v) for k, v in grouped.items()}
    return scores, labels


def view_units(records: Sequence[dict]):
    """View level: does this camera ever see the defect during the passage?"""
    return group_scores(
        records,
        key=lambda r: (r["passage"], r["camera"]),
        label=lambda rs: int(any(r["y"] for r in rs)),
    )


def passage_units(records: Sequence[dict]):
    """Passage level: is this part defective? The label is the folder, not any mask."""
    return group_scores(
        records,
        key=lambda r: r["passage"],
        label=lambda rs: int(rs[0]["passage_y"]),
    )


def pooled_auroc(
    scores: dict[object, np.ndarray], labels: dict[object, int], pooler: Callable
) -> float | None:
    keys = sorted(scores, key=str)
    return roc_auc(
        np.array([pooler(scores[k]) for k in keys]),
        np.array([labels[k] for k in keys]),
    )


# --------------------------------------------------------------------------- bootstrap


def bootstrap_ci(
    scores: dict[object, np.ndarray],
    labels: dict[object, int],
    pooler: Callable,
    n: int,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Percentile interval over resampled units.

    Units, not frames: the frames of one passage are one observation of one physical part,
    and resampling them would treat 33 views of the same defect as 33 independent trials.
    """
    if n <= 0:
        return None
    keys = sorted(scores, key=str)
    pooled = np.array([pooler(scores[k]) for k in keys])
    y = np.array([labels[k] for k in keys])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(keys), len(keys))
        value = roc_auc(pooled[idx], y[idx])
        if value is not None:
            draws.append(value)
    if not draws:
        return None
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# --------------------------------------------------------------------------- fusion


def fuse(
    per_camera: dict[str, list[dict]],
    frame_pooler: Callable,
    camera_fusion: Callable,
    calibration: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """One score per passage from all three cameras.

    ``calibration`` maps a camera to the ``(centre, scale)`` of its *normal* scores, so
    "how unusual is this, in units of this camera's own noise" means the same thing on all
    three. Without it the raw scales are pooled, which is not scale-free but is what the
    measurement in ``methods/fusion.py`` found to win — a camera with a narrow spread
    contributes little to a pool, which happens to down-weight the unreliable one here.
    """
    by_passage: dict[str, dict[str, float]] = defaultdict(dict)
    labels: dict[str, int] = {}
    for camera, records in per_camera.items():
        scores, view_labels = passage_units(records)
        for passage, values in scores.items():
            pooled = frame_pooler(values)
            if calibration is not None:
                centre, scale = calibration[camera]
                pooled = (pooled - centre) / (scale if scale > 0 else 1.0)
            by_passage[str(passage)][camera] = pooled
            labels[str(passage)] = view_labels[passage]
    fused = {
        p: camera_fusion(np.array([v[c] for c in sorted(v)], dtype=np.float64))
        for p, v in by_passage.items()
    }
    return fused, labels


def calibration_from_val(val_dumps: dict[str, list[dict]]) -> dict[str, tuple[float, float]]:
    """Centre and spread of each camera's scores on the OK-only validation frames.

    Validation, never test: the one-class splits ship an OK-only val partition precisely so
    an operating point can be set without touching a defect.
    """
    out = {}
    for camera, records in val_dumps.items():
        values = np.array([r["score"] for r in records], dtype=np.float64)
        out[camera] = (float(values.mean()), float(values.std()))
    return out


# --------------------------------------------------------------------------- reporting


def fmt(x, places: int = 3) -> str:
    return "–" if x is None else f"{x:.{places}f}"


def verify(run_dir: Path, method: str, split: str, dumps: dict[str, list[dict]]) -> list[str]:
    """Re-derive the reported AUROCs from the dump and diff them against ``result.json``.

    The dump is written by a recorder attached to the same pass that produced the result,
    so these must agree to floating point. If they do not, the dump is stale — refuse to
    report a sweep built on it.
    """
    problems = []
    for camera, records in dumps.items():
        path = run_dir / method / split / "per-camera" / camera / "result.json"
        if not path.exists():
            problems.append(f"{method}/{camera}: no result.json to verify against")
            continue
        result = json.loads(path.read_text())
        checks = [("frame", roc_auc(*frame_arrays(records)), result["frame"]["all"]["auroc"])]
        for unit, builder in (("view", view_units), ("passage", passage_units)):
            scores, labels = builder(records)
            for name in ("max", "mean", "top5"):
                checks.append(
                    (
                        f"{unit}/{name}",
                        pooled_auroc(scores, labels, POOLERS[name]),
                        result[unit][name]["all"]["auroc"],
                    )
                )
        for what, ours, theirs in checks:
            if ours is None or theirs is None:
                continue
            if abs(ours - theirs) > 1e-9:
                problems.append(f"{method}/{camera}/{what}: dump {ours:.6f} vs result {theirs:.6f}")
    return problems


def sweep_table(
    dumps_by_method: dict[str, dict[str, list[dict]]], unit: str, bootstrap: int
) -> str:
    builder = view_units if unit == "view" else passage_units
    names = list(POOLERS)
    lines = [
        f"**{unit} AUROC, every pooler, per method x camera**",
        "",
        "| method | camera | " + " | ".join(names) + " |",
        "|---|---|" + "---:|" * len(names),
    ]
    columns: dict[str, list[float]] = {n: [] for n in names}
    for method, dumps in dumps_by_method.items():
        for camera in CAMERAS:
            scores, labels = builder(dumps[camera])
            row = []
            for name in names:
                value = pooled_auroc(scores, labels, POOLERS[name])
                row.append(fmt(value))
                if value is not None:
                    columns[name].append(value)
            lines.append(f"| {method} | {camera} | " + " | ".join(row) + " |")
    lines.append(
        "| **mean** | | " + " | ".join(fmt(np.mean(columns[n])) for n in names) + " |",
    )

    # A mean over twelve runs hides how consistent the ordering is, which is the whole
    # claim; count the head-to-heads against the current default as well.
    lines += ["", f"**Head to head against `max`, over the {len(columns['max'])} runs**", ""]
    lines += ["| pooler | wins | losses | ties | mean delta |", "|---|---:|---:|---:|---:|"]
    base = np.array(columns["max"])
    for name in names:
        if name == "max":
            continue
        values = np.array(columns[name])
        delta = values - base
        lines.append(
            f"| {name} | {int((delta > 0).sum())} | {int((delta < 0).sum())} |"
            f" {int((delta == 0).sum())} | {np.mean(delta):+.3f} |"
        )

    if bootstrap:
        lines += [
            "",
            (
                f"**Bootstrap 95% interval over resampled {unit}s "
                f"({bootstrap} draws), `max` vs `mean`**"
            ),
            "",
            "| method | camera | max | mean |",
            "|---|---|---|---|",
        ]
        for method, dumps in dumps_by_method.items():
            for camera in CAMERAS:
                scores, labels = builder(dumps[camera])
                cells = []
                for name in ("max", "mean"):
                    point = pooled_auroc(scores, labels, POOLERS[name])
                    ci = bootstrap_ci(scores, labels, POOLERS[name], bootstrap)
                    cells.append(f"{fmt(point)} [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else fmt(point))
                lines.append(f"| {method} | {camera} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fusion_table(
    dumps_by_method: dict[str, dict[str, list[dict]]],
    val_by_method: dict[str, dict[str, list[dict]]] | None,
    bootstrap: int,
) -> str:
    lines = [
        "**Passage AUROC, three cameras fused — against the best single camera**",
        "",
        "Ceiling is a real 1.000 here: every NOK test passage is seen by at least one camera.",
        "",
        "| method | frame pooler | camera fusion | calibration | fused | best single | delta |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for method, dumps in dumps_by_method.items():
        for frame_name in ("max", "top5", "mean"):
            singles = [pooled_auroc(*passage_units(dumps[c]), POOLERS[frame_name]) for c in CAMERAS]
            best = max(v for v in singles if v is not None)
            calibrations: list[tuple[str, dict | None]] = [("none", None)]
            if val_by_method and method in val_by_method:
                calibrations.append(("zscore", calibration_from_val(val_by_method[method])))
            for cal_name, calibration in calibrations:
                for fusion_name, fusion in FUSIONS.items():
                    fused, labels = fuse(dumps, POOLERS[frame_name], fusion, calibration)
                    value = roc_auc(
                        np.array([fused[k] for k in sorted(fused)]),
                        np.array([labels[k] for k in sorted(fused)]),
                    )
                    delta = None if value is None else value - best
                    lines.append(
                        f"| {method} | {frame_name} | {fusion_name} | {cal_name} |"
                        f" {fmt(value)} | {fmt(best)} |"
                        f" {'–' if delta is None else f'{delta:+.3f}'} |"
                    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--method", action="append", default=None, help="repeatable; default all")
    ap.add_argument(
        "--calibrate-from-val",
        action="store_true",
        help="also score the z-scored fusion rules, using the val-partition dumps "
        "(dump_predictions.py --partition val)",
    )
    ap.add_argument("--bootstrap", type=int, default=1000, help="0 to skip")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", default=None, help="write the markdown here as well as stdout")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    methods = args.method or [
        m for m in METHODS if (run_dir / m / args.split / "per-camera").exists()
    ]
    if not methods:
        raise SystemExit(f"no runs under {run_dir}/*/{args.split}/per-camera")

    dumps_by_method = {m: load_method(run_dir, m, args.split) for m in methods}

    if not args.no_verify:
        problems = [p for m in methods for p in verify(run_dir, m, args.split, dumps_by_method[m])]
        if problems:
            print("dump does not reproduce result.json — refusing to sweep:", file=sys.stderr)
            for p in problems:
                print(f"  {p}", file=sys.stderr)
            return 1
        print(f"verified {len(methods)} method(s) against result.json\n", file=sys.stderr)

    val_by_method = None
    if args.calibrate_from_val:
        val_by_method = {m: load_method(run_dir, m, args.split, "val") for m in methods}

    blocks = [
        f"# Aggregation sweep — `{args.split}`, Phase 1, per-camera checkpoints",
        "",
        sweep_table(dumps_by_method, "view", args.bootstrap),
        "",
        sweep_table(dumps_by_method, "passage", args.bootstrap),
        "",
        fusion_table(dumps_by_method, val_by_method, args.bootstrap),
    ]
    markdown = "\n".join(blocks)
    print(markdown)
    if args.out:
        Path(args.out).write_text(markdown + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
