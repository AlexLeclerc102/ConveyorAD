"""Peak position in the OBJECT's own frame: mask centroid, principal axes, mask scale.

Bounding-box coordinates are not enough — the parts are placed on the belt at random
orientations, so the same physical feature lands at different box coordinates from passage
to passage, and a box over a part that is half out of view describes the fragment, not the
part. This builds a frame from the mask: centroid for translation, the mask's principal
axes for rotation, the spread along each axis for scale. Frames whose mask touches the
image border are dropped outright, because a clipped mask moves the centroid and the axes.

**The axes have to be made stable along a passage, and the mask's own skew is not enough.**
An eigenvector is defined up to sign, and the major/minor labelling swaps whenever the two
eigenvalues come close — both happen frame to frame as the part enters, rotates slightly and
leaves, and a flip mirrors every coordinate measured in that frame. Skew alone was used
first and flips often (the run prints how often). So each passage is now aligned
sequentially: a frame's axes are matched to the previous frame's by choosing the
permutation and signs that maximise agreement, and only the first frame of a passage is
resolved by skew. Distances to the defect were never affected by a sign flip, but the
per-axis means and spreads were.

Coordinates are in units of one standard deviation of the mask along that axis: roughly
[-1.7, 1.7] over the part, 0 at its centroid.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from conveyorad.index import default_data_root, index_dataset
from conveyorad.methods.crop import load_object_mask
from conveyorad.predictions import load_frame, read_records

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--method", default="dinomaly")
ap.add_argument("--split", default="one_class_all_conditions")
ap.add_argument("--run-dir", default="outputs/runs")
args = ap.parse_args()
method, split = args.method, args.split

by_id = {}
for p in index_dataset(default_data_root()):
    for cam, v in p.views.items():
        for f in v.frames:
            by_id[f"{p.key}/{cam}/{f.image.stem}"] = f


def align(axes, scales, reference):
    """Match ``axes`` to ``reference`` by permutation and sign — the flip fix.

    Returns the aligned axes, the matching scales, and whether anything moved.
    """
    best, best_score = None, -np.inf
    for order in ((0, 1), (1, 0)):
        for sa in (1, -1):
            for sb in (1, -1):
                cand = np.array([axes[order[0]] * sa, axes[order[1]] * sb])
                score = float((cand * reference).sum())
                if score > best_score:
                    best, best_score, best_order = cand, score, order
    moved = best_order != (0, 1) or not np.allclose(best, axes)
    return best, scales[list(best_order)], moved


def object_frame(mask):
    """(centroid, axes, scales) or None if the mask is clipped or degenerate."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return None
    if ys.min() == 0 or xs.min() == 0 or ys.max() >= h - 1 or xs.max() >= w - 1:
        return None  # clipped by the image border
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    centred = pts - c
    evals, evecs = np.linalg.eigh(np.cov(centred.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    axes = evecs.T  # rows: major, minor
    scales = np.sqrt(np.maximum(evals, 1e-9))
    proj = centred @ axes.T
    for i in range(2):  # fix the sign with the mask's own skew
        if ((proj[:, i] / scales[i]) ** 3).mean() < 0:
            axes[i] *= -1
    return c, axes, scales


def to_object(point_xy, frame):
    c, axes, scales = frame
    return (np.asarray(point_xy, float) - c) @ axes.T / scales


for cam in ("camera_0", "camera_1", "camera_2"):
    d = Path(args.run_dir) / method / split / "per-camera" / cam / "predictions"
    if not (d / "predictions.jsonl").exists():
        continue
    groups, offsets, endness = defaultdict(list), defaultdict(list), defaultdict(list)
    previous_axes: dict[str, np.ndarray] = {}
    flips = [0, 0]
    for r in read_records(d):
        f = by_id.get(r["id"])
        amap = load_frame(d, r)
        if f is None or amap is None:
            continue
        mask = load_object_mask(f)
        oframe = object_frame(mask)
        if oframe is None:
            continue
        centre_, axes_, scales_ = oframe
        reference = previous_axes.get(r["passage"])
        if reference is not None:
            axes_, scales_, moved = align(axes_, scales_, reference)
            flips[0] += int(moved)
            flips[1] += 1
        previous_axes[r["passage"]] = axes_
        oframe = (centre_, axes_, scales_)
        sy, sx = amap.shape[0] / mask.shape[0], amap.shape[1] / mask.shape[1]
        small = (
            np.asarray(
                Image.fromarray(mask.astype(np.float32)).resize(
                    (amap.shape[1], amap.shape[0]), Image.BOX
                )
            )
            > 0
        )
        if not small.any():
            continue
        py, px = np.unravel_index(int(np.argmax(np.where(small, amap, -np.inf))), amap.shape)
        peak = to_object((px / sx, py / sy), oframe)
        key = "OK" if r["passage_label"] == "OK" else f"NOK part {r['part_id']}"
        groups[key].append(peak)
        # How far along the part's long axis the peak sits, as a percentile of every object
        # pixel in that same frame. 0.50 is what a peak landing anywhere on the part gives;
        # near 1.00 means the peak is at one of the two ends, which is where the loose
        # metallic screws are. Scored per frame, so it needs no cross-passage sign
        # agreement, and the object's own shape is the null.
        ys_o, xs_o = np.nonzero(mask)
        step_o = max(1, ys_o.size // 20000)
        pix = np.c_[xs_o[::step_o], ys_o[::step_o]].astype(float)
        along = np.abs((pix - oframe[0]) @ oframe[1][0] / oframe[2][0])
        endness[key].append(float((along <= abs(peak[0])).mean()))
        if r.get("gt_px", 0) > 0 and f.anomaly_mask is not None:
            t = np.asarray(Image.open(f.anomaly_mask)) > 0
            if t.ndim == 3:
                t = t.any(-1)
            gys, gxs = np.nonzero(t & mask)
            if gys.size:
                # Distance to the NEAREST defect pixel, not to the centroid. Part 8 carries
                # two separate ink dots, so their centroid is the gap between them and a
                # peak sitting exactly on one dot scores as a 0.7 SD miss.
                step = max(1, gys.size // 4000)
                pts = np.c_[gxs[::step], gys[::step]].astype(float)
                gt_all = (pts - oframe[0]) @ oframe[1].T / oframe[2]
                gt = to_object((gxs.mean(), gys.mean()), oframe)
                nearest = float(np.hypot(*(gt_all - peak).T).min())
                offsets[key].append((nearest, gt, peak))

    share = 100 * flips[0] / max(1, flips[1])
    print(f"\n=== {cam} — peak in object frame (SD units along the mask's own axes)")
    print(
        f"    axes realigned against the previous frame on {share:.0f}% of frames "
        f"({flips[0]}/{flips[1]}) — that many would have been flipped or transposed"
    )
    print(f"{'group':22} {'n':>5} {'major':>16} {'minor':>16}")
    for k in sorted(groups):
        a = np.array(groups[k])
        print(
            f"{k:22} {len(a):5d} {a[:, 0].mean():7.2f} +-{a[:, 0].std():5.2f} "
            f"{a[:, 1].mean():7.2f} +-{a[:, 1].std():5.2f}"
        )
    print(f"  {'group':22} {'peak position along the long axis, percentile of object pixels':>10}")
    for k in sorted(endness):
        e = np.array(endness[k])
        print(
            f"  {k:22} n={len(e):4d}  mean {e.mean():.2f}  median {np.median(e):.2f}  "
            f"in the outer fifth of the part: {100 * (e >= 0.80).mean():.0f}% of frames"
        )
    for k in sorted(offsets):
        near = np.array([n for n, _, _ in offsets[k]])
        gt = np.array([g for _, g, _ in offsets[k]])
        peaks = np.array([q for _, _, q in offsets[k]])
        centroid = np.hypot(*(peaks - gt).T)
        print(
            f"  {k}: defect centroid ({gt[:, 0].mean():+.2f}, {gt[:, 1].mean():+.2f}); "
            f"peak to NEAREST defect pixel {near.mean():.2f} SD "
            f"(median {np.median(near):.2f}, within 0.10 SD of it in "
            f"{100 * (near <= 0.10).mean():.0f}% of frames); to centroid {np.median(centroid):.2f}"
        )
