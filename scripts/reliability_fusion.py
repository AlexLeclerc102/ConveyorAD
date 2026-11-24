"""Reliability-weighted fusion — README §7.4's last unmeasured claim.

    uv run python scripts/reliability_fusion.py
    uv run python scripts/reliability_fusion.py --method supersimplenet --split supervised_all

Equal-weight score fusion already reaches the passage-AUROC ceiling for the one method with
no weak camera (Dinomaly, §9), which means passage has no headroom left to demonstrate a
*weighted* fusion on. The only split whose validation set carries real defect labels — so a
weight can be fit from "validation-measured separability" without touching a test defect —
is ``supervised_all``, and only SuperSimpleNet has a supervised path (§7). So this is the one
combination where the reliability weight of §7.4 is even measurable, and it is scored at the
units that still have headroom there: frame and pixel (§9's supervised_all table — 0.880 /
0.900 mean-of-3, both well under 1.0).

Three numbers per unit, all from the same test dump, no GPU:

* **unweighted** — every camera's raw score pooled into one ROC / one pixel accumulator.
  This is the literal `--protocol fused` number, offline.
* **zscored** — each camera calibrated to its own validation mean/std first (equal vote
  after standardising), the ``fusion.py`` calibration that already exists.
* **weighted** — zscored, then multiplied by :func:`conveyorad.methods.fusion.
  reliability_weights`, fit from the *labelled* validation frames of this split.

Frame level pools the per-frame dump directly. Pixel level needs the native masks the dump
does not keep (:mod:`conveyorad.predictions` stores the map, not the ground truth), so it
reloads them from the dataset through the split — still no model inference, just PNG decode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad import load_split
from conveyorad.evaluate import _load_mask
from conveyorad.index import CAMERAS
from conveyorad.methods.fusion import CameraCalibration, reliability_weights
from conveyorad.metrics import BOOTSTRAP_DRAWS, PixelAccumulator, bootstrap_auroc_ci, roc_auc
from conveyorad.predictions import (
    _downscale,
    frame_arrays,
    load_frame,
    predictions_dirname,
    read_meta,
    read_records,
)


def dump_dir(run_dir: Path, method: str, split: str, camera: str, partition: str) -> Path:
    return run_dir / method / split / "per-camera" / camera / predictions_dirname(partition)


def load(run_dir: Path, method: str, split: str, partition: str) -> dict[str, list[dict]]:
    out = {}
    for camera in CAMERAS:
        path = dump_dir(run_dir, method, split, camera, partition)
        if not (path / "predictions.jsonl").exists():
            extra = "" if partition == "test" else f" --partition {partition}"
            raise SystemExit(
                f"no {partition} dump at {path} — run:\n"
                f"  uv run python scripts/dump_predictions.py --method {method} "
                f"--protocol per-camera{extra}"
            )
        out[camera] = list(read_records(path))
    return out


def fmt(x, places: int = 3) -> str:
    return "-" if x is None else f"{x:.{places}f}"


def calibration_and_weights(val: dict[str, list[dict]]):
    """Validation scores/labels, the reliability weight, and a fitted OK-only calibration.

    Shared by the frame and pixel reports so the same weight is used at both units.
    """
    val_scores = {c: [r["score"] for r in val[c]] for c in CAMERAS}
    val_labels = {c: [r["y"] for r in val[c]] for c in CAMERAS}
    val_ok_scores = {
        c: [s for s, y in zip(val_scores[c], val_labels[c], strict=True) if y == 0] for c in CAMERAS
    }
    calibration = CameraCalibration.fit(val_ok_scores, kind="zscore")
    weights = reliability_weights(val_scores, val_labels)
    return val_scores, val_labels, weights, calibration


# --------------------------------------------------------------------------- frame level


def frame_pool(dumps: dict[str, list[dict]], transform) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Concatenate every camera's frame scores into one ranked set.

    ``transform(camera, score) -> float`` is applied per frame before pooling — identity for
    the unweighted baseline, calibration (and calibration x weight) otherwise.
    """
    scores, labels, clusters = [], [], []
    for camera, records in dumps.items():
        s, y, passages = frame_arrays(records)
        scores.append(np.array([transform(camera, v) for v in s]))
        labels.append(y)
        clusters += passages
    return np.concatenate(scores), np.concatenate(labels), clusters


def frame_report(
    test: dict[str, list[dict]],
    val: dict[str, list[dict]],
    bootstrap: int,
) -> str:
    val_scores, val_labels, weights, calibration = calibration_and_weights(val)
    val_auroc = {c: roc_auc(np.array(val_scores[c]), np.array(val_labels[c])) for c in CAMERAS}

    configs = {
        "unweighted": lambda c, s: s,
        "zscored": lambda c, s: calibration.apply(c, s),
        "weighted": lambda c, s: weights[c] * calibration.apply(c, s),
    }

    lines = [
        "**Per-camera validation separability (frame AUROC, labelled val, §7.4 weight input)**",
        "",
        "| camera | val AUROC | weight |",
        "|---|---:|---:|",
    ]
    for c in CAMERAS:
        lines.append(f"| {c} | {fmt(val_auroc[c])} | {weights[c]:.3f} |")

    lines += ["", "**Frame AUROC, three cameras pooled into one ROC — test set**", ""]
    lines += ["| fusion | frame AUROC | 95% CI |", "|---|---:|---:|"]
    for name, transform in configs.items():
        scores, labels, clusters = frame_pool(test, transform)
        point = roc_auc(scores, labels)
        ci = bootstrap_auroc_ci(scores, labels, clusters, n=bootstrap) if bootstrap else None
        ci_s = f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "-"
        lines.append(f"| {name} | {fmt(point)} | {ci_s} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- pixel level


def _frame_index(split, part: str) -> dict[tuple[str, str, str], object]:
    """``(passage_key, camera, stem) -> Frame`` for every Phase-1 frame of ``part``."""
    index = {}
    for passage in split.passages(part):
        for camera, view in passage.views.items():
            for frame in view.frames:
                if frame.has_object():
                    index[(passage.key, camera, frame.stem)] = frame
    return index


def _native_mask(path: Path, size: int, target_shape: tuple[int, int]) -> np.ndarray:
    """A native-resolution mask, downscaled the same way the dump's own maps were.

    :meth:`conveyorad.predictions.PredictionWriter._store_map` calls ``_downscale`` with the
    run's own ``map_size`` on the *native* array; reproducing that call here is what makes
    the reloaded mask line up pixel-for-pixel with the dequantised score map.
    """
    small = _downscale(_load_mask(path), size, mask=True)
    if small.shape != target_shape:  # independent resizes can differ by a rounding pixel
        small = small[: target_shape[0], : target_shape[1]]
    return small


def pixel_pool(
    test: dict[str, list[dict]],
    predictions_dirs: dict[str, Path],
    map_sizes: dict[str, int],
    frame_index: dict,
    transform,
) -> PixelAccumulator:
    acc = PixelAccumulator()
    for camera, records in test.items():
        pred_dir = predictions_dirs[camera]
        size = map_sizes[camera]
        for r in records:
            if not r.get("has_map"):
                continue
            frame = frame_index.get((r["passage"], camera, r["stem"]))
            if frame is None:
                continue
            score_map = load_frame(pred_dir, r)
            if score_map is None:
                continue
            shape = score_map.shape
            valid = _native_mask(frame.object_mask, size, shape)
            truth = (
                _native_mask(frame.anomaly_mask, size, shape)
                if frame.anomaly_mask is not None
                else np.zeros(shape, dtype=bool)
            )
            acc.add(transform(camera, score_map), truth, valid)
    return acc


def pixel_report(
    test: dict[str, list[dict]],
    val: dict[str, list[dict]],
    split,
    run_dir: Path,
    method: str,
    split_name: str,
) -> str:
    _, _, weights, calibration = calibration_and_weights(val)

    def zscore_map(camera, amap):
        return (amap - calibration.center[camera]) / calibration.scale[camera]

    configs = {
        "unweighted": lambda c, m: m,
        "zscored": zscore_map,
        "weighted": lambda c, m: weights[c] * zscore_map(c, m),
    }

    predictions_dirs = {
        c: run_dir / method / split_name / "per-camera" / c / predictions_dirname("test")
        for c in CAMERAS
    }
    map_sizes = {c: read_meta(predictions_dirs[c]).get("map_size", 320) for c in CAMERAS}
    frame_index = _frame_index(split, "test")

    lines = [
        "",
        "**Pixel AUROC, three cameras pooled into one accumulator — test set, Phase 1**",
        "",
    ]
    lines += ["| fusion | pixel AUROC | PRO |", "|---|---:|---:|"]
    for name, transform in configs.items():
        acc = pixel_pool(test, predictions_dirs, map_sizes, frame_index, transform)
        metrics = acc.compute()
        lines.append(f"| {name} | {fmt(metrics.auroc)} | {fmt(metrics.pro)} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--method", default="supersimplenet")
    ap.add_argument("--split", default="supervised_all")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DRAWS)
    ap.add_argument(
        "--skip-pixel", action="store_true", help="frame-level only, seconds not minutes"
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    test = load(run_dir, args.method, args.split, "test")
    val = load(run_dir, args.method, args.split, "val")

    blocks = [
        f"# Reliability-weighted fusion — `{args.method}` / `{args.split}`, Phase 1",
        "",
        frame_report(test, val, args.bootstrap),
    ]
    if not args.skip_pixel:
        split = load_split(args.split)
        blocks.append(pixel_report(test, val, split, run_dir, args.method, args.split))

    markdown = "\n".join(blocks)
    print(markdown)
    if args.out:
        Path(args.out).write_text(markdown + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
