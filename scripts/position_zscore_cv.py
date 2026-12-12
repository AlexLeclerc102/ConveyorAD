"""Per-position z-scoring and spatial pooling of the anomaly map, on the CV folds.

    uv run python scripts/position_zscore_cv.py
    uv run python scripts/position_zscore_cv.py --method dinomaly \
        --split one_class_all_conditions --camera camera_0

Two map-level studies of the paper's section 6, on one run (default: Dinomaly,
``one_class_all_conditions``, ``camera_0``), each fold scored by its own model:

* **Spatial pooling.** A frame's score taken as the mean, the maximum, or the mean of the top
  1 % of the map inside the object mask. Frame AUROC in both readings of the frame unit:
  negatives every frame without an annotated defect, or only the frames of normal passages.
* **Per-position normalisation.** Each map is resampled into the object's own frame (mask
  centroid and principal axes, signs aligned frame to frame within a passage, as in
  ``scripts/peak_position.py``) on a ``--grid`` x ``--grid`` lattice over +-2 SD; a per-cell
  mean and SD are fitted on the fold's normal *validation* frames, and a frame scores the
  maximum of ``(v - mu) / sd`` over its cells. Frames whose mask touches the image border
  are left out (their object frame is not defined), for the raw maximum too, so both are
  scored on the same frames. Reported: frame AUROC per defect class against the frames of
  normal passages, the separation of each class from those frames in SD of the normal
  scores, the rate at which the score's argmax lands on the defect, and view AUROC (mean of
  a view's frames) combined over folds with :func:`conveyorad.metrics.fold_pooled_auroc`.

Needs the test dumps with maps and the validation dumps of the run's camera
(``dump_predictions.py --protocol per-camera --partition val``).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conveyorad.index import default_data_root, index_dataset
from conveyorad.metrics import fold_pooled_auroc, roc_auc
from conveyorad.predictions import load_frame, predictions_dirname, read_records

CLASSES = ("missing_screw", "broken_terminal_slot", "ink_mark")


def object_frame(mask):
    """(centroid, axes, scales) or None if the mask is clipped or too small."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 50 or ys.min() == 0 or xs.min() == 0 or ys.max() >= h - 1 or xs.max() >= w - 1:
        return None
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    order = np.argsort(evals)[::-1]
    axes = evecs[:, order].T
    scales = np.sqrt(np.maximum(evals[order], 1e-9))
    proj = (pts - c) @ axes.T
    for i in range(2):
        if ((proj[:, i] / scales[i]) ** 3).mean() < 0:
            axes[i] *= -1
    return c, axes, scales


def align(axes, scales, reference):
    best, best_score, best_order = None, -np.inf, (0, 1)
    for order in ((0, 1), (1, 0)):
        for sa in (1, -1):
            for sb in (1, -1):
                cand = np.array([axes[order[0]] * sa, axes[order[1]] * sb])
                score = float((cand * reference).sum())
                if score > best_score:
                    best, best_score, best_order = cand, score, order
    return best, scales[list(best_order)]


def resize_mask(mask, shape):
    small = Image.fromarray(mask.astype(np.float32)).resize((shape[1], shape[0]), Image.BOX)
    return np.asarray(small) > 0


def frames_of(directory: Path, by_id: dict, grid: int):
    """Per frame: label fields, map stats inside the object, and its gridded map (or None)."""
    out = []
    previous: dict[str, np.ndarray] = {}
    for r in read_records(directory):
        f = by_id.get(r["id"])
        amap = load_frame(directory, r)
        if f is None or amap is None:
            continue
        mask = np.asarray(Image.open(f.object_mask)) > 0
        small = resize_mask(mask, amap.shape)
        if not small.any():
            continue
        values = amap[small]
        k = max(1, round(0.01 * values.size))
        gt = None
        if f.anomaly_mask is not None and r["y"] == 1:
            full = np.asarray(Image.open(f.anomaly_mask)) > 0
            gt = (
                np.asarray(
                    Image.fromarray(full.astype(np.uint8) * 255).resize(
                        (amap.shape[1], amap.shape[0]), Image.NEAREST
                    )
                )
                > 0
            )
        rec = {
            "passage": r["passage"],
            "y": int(r["y"]),
            "passage_y": int(r["passage_y"]),
            "classes": set(r.get("defect_classes") or []),
            "mean": float(values.mean()),
            "max": float(values.max()),
            "top1": float(np.sort(values)[-k:].mean()),
            "cells": None,
        }
        frame = object_frame(mask)
        if frame is not None:
            c, axes, scales = frame
            ref = previous.get(r["passage"])
            if ref is not None:
                axes, scales = align(axes, scales, ref)
            previous[r["passage"]] = axes
            sy, sx = mask.shape[0] / amap.shape[0], mask.shape[1] / amap.shape[1]
            ys, xs = np.nonzero(small)
            obj = (np.c_[(xs + 0.5) * sx, (ys + 0.5) * sy] - c) @ axes.T / scales
            cell = np.clip(((obj + 2.0) / 4.0 * grid).astype(int), 0, grid - 1)
            flat = cell[:, 0] * grid + cell[:, 1]
            sums = np.bincount(flat, weights=amap[ys, xs], minlength=grid * grid)
            counts = np.bincount(flat, minlength=grid * grid)
            with np.errstate(invalid="ignore", divide="ignore"):
                rec["cells"] = sums / counts
            rec["raw_peak_on_gt"] = (
                None
                if gt is None
                else bool(gt.reshape(-1)[np.argmax(np.where(small, amap, -np.inf))])
            )
            rec["pix_flat"] = flat
            rec["pix_gt"] = None if gt is None else gt[ys, xs]
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--method", default="dinomaly")
    ap.add_argument("--split", default="one_class_all_conditions")
    ap.add_argument("--camera", default="camera_0")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--min-frames", type=int, default=5, help="validation frames a cell needs")
    ap.add_argument("--run-dir", default="outputs/runs")
    args = ap.parse_args()

    by_id = {}
    for p in index_dataset(default_data_root()):
        for cam, v in p.views.items():
            for f in v.frames:
                by_id[f"{p.key}/{cam}/{f.image.stem}"] = f

    spatial = defaultdict(list)
    per_class = defaultdict(lambda: defaultdict(list))
    view_folds = defaultdict(list)
    n_val = []
    for k in range(args.folds):
        run = (
            Path(args.run_dir) / args.method / f"{args.split}_fold{k}" / "per-camera" / args.camera
        )
        test = frames_of(run / predictions_dirname("test"), by_id, args.grid)
        val = frames_of(run / predictions_dirname("val"), by_id, args.grid)
        val = [r for r in val if r["cells"] is not None and r["passage_y"] == 0]
        n_val.append(len(val))
        stack = np.array([r["cells"] for r in val])
        have = (~np.isnan(stack)).sum(0)
        mu = np.nanmean(stack, 0)
        sd = np.nanstd(stack, 0)
        ok_cell = (have >= args.min_frames) & (sd > 0)

        # spatial pooling, all frames
        y = np.array([r["y"] for r in test])
        normal_part = np.array([r["passage_y"] == 0 for r in test])
        for stat in ("mean", "max", "top1"):
            s = np.array([r[stat] for r in test])
            spatial[(stat, "all normal frames")].append(roc_auc(s, y))
            sel = normal_part | (y == 1)
            spatial[(stat, "normal parts")].append(roc_auc(s[sel], y[sel]))

        # per-position z, unclipped frames only
        scored = []
        for r in test:
            if r["cells"] is None:
                continue
            z = (r["cells"] - mu) / np.where(ok_cell, sd, np.nan)
            valid = ok_cell & ~np.isnan(r["cells"])
            if not valid.any():
                continue
            zmax_cell = int(np.nanargmax(np.where(valid, z, -np.inf)))
            r = dict(r, z=float(z[zmax_cell]))
            if r["pix_gt"] is not None:
                r["z_peak_on_gt"] = bool(r["pix_gt"][r["pix_flat"] == zmax_cell].any())
            scored.append(r)
        negatives = [r for r in scored if r["passage_y"] == 0]
        for score in ("max", "z"):
            neg = np.array([r[score] for r in negatives])
            for cls in CLASSES:
                pos = np.array([r[score] for r in scored if r["y"] == 1 and cls in r["classes"]])
                if len(pos) == 0:
                    continue
                s = np.r_[neg, pos]
                lab = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                per_class[(score, cls)]["auroc"].append(roc_auc(s, lab))
                per_class[(score, cls)]["sep"].append((pos.mean() - neg.mean()) / neg.std())
                per_class[(score, cls)]["n"].append(len(pos))
                key = "raw_peak_on_gt" if score == "max" else "z_peak_on_gt"
                hits = [
                    r[key]
                    for r in scored
                    if r["y"] == 1 and cls in r["classes"] and r.get(key) is not None
                ]
                per_class[(score, cls)]["peak"].append(np.mean(hits) if hits else np.nan)
            views = defaultdict(list)
            for r in scored:
                views[r["passage"]].append((r[score], r["y"]))
            view_folds[score].append(
                {
                    p: (float(np.mean([s for s, _ in v])), int(any(t for _, t in v)), p)
                    for p, v in views.items()
                }
            )

    print(
        f"## {args.method} / {args.split} / {args.camera}, {args.folds} folds "
        f"(validation frames per fold: {n_val})\n"
    )
    print("### Spatial pooling inside the object mask, frame AUROC (mean over folds)\n")
    print("| statistic | all normal frames | normal parts only |")
    print("|---|---|---|")
    for stat in ("mean", "max", "top1"):
        a, b = spatial[(stat, "all normal frames")], spatial[(stat, "normal parts")]
        print(f"| {stat} | {np.mean(a):.3f} | {np.mean(b):.3f} |")
    print(
        "\n### Per-position z-score vs raw maximum (unclipped frames, negatives = normal parts)\n"
    )
    print(
        "| class | n (folds) | raw max AUROC | z max AUROC | delta | raw sep | z sep "
        "| raw peak on defect | z peak on defect |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for cls in CLASSES:
        a, b = per_class[("max", cls)], per_class[("z", cls)]
        if not a:
            continue
        print(
            f"| {cls} | {int(np.mean(a['n']))} | {np.mean(a['auroc']):.3f} "
            f"| {np.mean(b['auroc']):.3f} | {np.mean(b['auroc']) - np.mean(a['auroc']):+.3f} "
            f"| {np.mean(a['sep']):+.2f} | {np.mean(b['sep']):+.2f} "
            f"| {np.nanmean(a['peak']):.2f} | {np.nanmean(b['peak']):.2f} |"
        )
    for score in ("max", "z"):
        res = fold_pooled_auroc(view_folds[score], n=0)
        print(
            f"\nview AUROC ({score}, mean of the view's unclipped frames, CV): {res['auroc']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
