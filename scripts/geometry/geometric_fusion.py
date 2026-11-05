"""Geometric multi-view fusion on the part's surface (Phase 8, step 5; Phase 5 A / A1).

The calibration-free `fused` protocol pools one *score* per camera. With the three cameras
calibrated (`calibration.json`) and the part's pose known in every frame (`poses.json`),
the per-camera anomaly *maps* can be read at the same physical point instead: sample the
CAD surface, project each point into each camera, keep it where that camera sees it
(z-buffer), and read the map there. That gives, per passage, a [frames x surface points x
cameras] block of map values, which is fused in three ways:

* ``geo-frame``  — per frame, mean over the cameras that see each point; frame score = mean
  of the top `q` of the surface; passage = mean over frames. The geometric analogue of the
  calibration-free baseline (mean frames, mean cameras).
* ``geo-A1``     — per surface point, a high quantile over the whole passage and all
  cameras, *then* the spatial top `q`: a defect hot in a few frames but always at the same
  part location accumulates; clutter and glare that move across the part do not (A1).
* ``geo-A1-max`` — as A1 with the max.

Two controls separate geometry from "score the map on the part only":

* ``mask-topq``  — no geometry: top `q` of each camera's map inside the object mask, mean
  over cameras, mean over frames. The calibration-free version of the same statistic.
* ``geo-percam`` — top `q` of each camera's *visible surface points*, then the mean over
  cameras: geometry as a mask only, without fusing the same point across cameras.

Everything is offline from the per-camera dumps (`scripts/dump_predictions.py`); no GPU.
Passage AUROC is reported pooled and **per defect class** (Phase 5's organising constraint:
nothing is reported pooled-only), against the calibration-free baseline from the same dump.
Surface localisation is scored too: a surface point is a defect point of a passage if it
projects inside the reference defect mask in at least `--gt-frac` of the frames that see it.

    uv run python scripts/geometry/geometric_fusion.py --method dinomaly --split one_class_nominal
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
from cad_fit import load_part, pose
from fit_poses import load_cameras

from conveyorad.index import default_data_root, index_dataset
from conveyorad.methods.crop import load_object_mask
from conveyorad.metrics import roc_auc
from conveyorad.predictions import load_frame, predictions_dirname, read_records, strict_masks

CAMERAS = ("camera_0", "camera_1", "camera_2")
NATIVE = (2456, 1842)
Z_TOL_MM = 1.5  # a point is visible if within this of the nearest surface along the ray


def sample_surface(n, seed=0):
    """Area-weighted points on the CAD, excluding the mating face (on the belt, unseen)."""
    verts, tris = load_part()
    a, b, c = (verts[tris[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    k = rng.choice(len(tris), size=3 * n, p=area / area.sum())
    u, v = rng.random((2, len(k)))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p = a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])
    p = p[p[:, 2] > 0.5]
    return p[:n]


def visible_samples(cam, pts_w, value_map, shape):
    """Map value at each point this camera sees (NaN elsewhere), and the pixel it lands on."""
    h, w = shape
    sx, sy = w / NATIVE[0], h / NATIVE[1]
    uv = cam.project(pts_w)
    mu = (uv[:, 0] + 0.5) * sx - 0.5
    mv = (uv[:, 1] + 0.5) * sy - 0.5
    z = cam.depth(pts_w)
    iu, iv = np.round(mu).astype(int), np.round(mv).astype(int)
    inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h) & (z > 0)
    zbuf = np.full(h * w, np.inf)
    flat = iv[inside] * w + iu[inside]
    np.minimum.at(zbuf, flat, z[inside])
    vis = np.zeros(len(pts_w), bool)
    vis[inside] = z[inside] <= zbuf[flat] + Z_TOL_MM
    out = np.full(len(pts_w), np.nan)
    if value_map is not None:
        vals = cv2.remap(
            value_map.astype(np.float32),
            mu.astype(np.float32)[:, None],
            mv.astype(np.float32)[:, None],
            cv2.INTER_LINEAR,
        )[:, 0]
        out[vis] = vals[vis]
    return out, vis, iu, iv


def topq_mean(x, q):
    x = x[np.isfinite(x)]
    if not x.size:
        return np.nan
    k = max(1, int(np.ceil(q * x.size)))
    return float(np.partition(x, -k)[-k:].mean())


def load_dumps(run_dir, method, split, partition):
    out = {}
    for c in CAMERAS:
        d = run_dir / method / split / "per-camera" / c / predictions_dirname(partition)
        if (d / "predictions.jsonl").exists():
            out[c] = (d, list(read_records(d)))
    return out


def gt_mask(frame, shape):
    """Undilated defect mask at map resolution (the repo's strict convention), or None."""
    if frame is None or frame.anomaly_mask is None or not Path(frame.anomaly_mask).exists():
        return None
    got = strict_masks(frame, shape)
    return None if got is None else got[0]


def passage_blocks(dumps, poses, cams, pts, frames_by_key, with_gt, q=0.01):
    """{passage: dict(values [T,N,C], frame ids, record per (t, camera), gt hits/views [N])}."""
    recs = defaultdict(dict)  # (passage, t) -> camera -> (dir, record)
    for c, (d, rows) in dumps.items():
        for r in rows:
            recs[(r["passage"], r["frame_index"])][c] = (d, r)
    by_passage = defaultdict(list)
    for p, t in sorted(recs):
        by_passage[p].append(t)
    blocks = {}
    for p, ts in by_passage.items():
        if p not in poses:
            continue
        ps = poses[p]
        vals = np.full((len(ts), len(pts), len(CAMERAS)), np.nan)
        hits, views = np.zeros(len(pts)), np.zeros(len(pts))
        mtop = np.full((len(ts), len(CAMERAS)), np.nan)  # no-geometry control
        for i, t in enumerate(ts):
            y = ps["y"].get(str(t))
            if y is None:
                continue
            pw = pose(pts, ps["x"], y, ps["yaw"])
            for j, c in enumerate(CAMERAS):
                if c not in recs[(p, t)]:
                    continue
                d, r = recs[(p, t)][c]
                m = load_frame(d, r)
                if m is None:
                    continue
                v, vis, iu, iv = visible_samples(cams[c], pw, m, m.shape)
                vals[i, :, j] = v
                fr = frames_by_key.get((p, c, t))
                if fr is not None:
                    om = load_object_mask(fr).astype(np.float32)
                    om = cv2.resize(om, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA) > 0
                    if om.any():
                        mtop[i, j] = topq_mean(m[om], q)
                if with_gt and r.get("gt_px", 0):
                    g = gt_mask(frames_by_key.get((p, c, t)), m.shape)
                    if g is not None:
                        hits[vis] += g[iv[vis], iu[vis]]
                views += vis
        blocks[p] = {
            "values": vals,
            "frames": ts,
            "recs": {t: recs[(p, t)] for t in ts},
            "hits": hits,
            "views": views,
            "mtop": mtop,
        }
    return blocks


def normalise(blocks, calib):
    if calib is None:
        return
    for b in blocks.values():
        for j, c in enumerate(CAMERAS):
            mu, sd = calib.get(c, (0.0, 1.0))
            b["values"][:, :, j] = (b["values"][:, :, j] - mu) / (sd if sd > 0 else 1.0)
            b["mtop"][:, j] = (b["mtop"][:, j] - mu) / (sd if sd > 0 else 1.0)


def scores(blocks, q, quantile):
    """Per passage: baseline and geometric scores; per frame: baseline and geometric."""
    passage, frame = {}, []
    for p, b in blocks.items():
        v = b["values"]
        with np.errstate(all="ignore"):
            per_frame_fused = np.nanmean(v, axis=2)  # [T, N]
        fscores = np.array([topq_mean(per_frame_fused[i], q) for i in range(len(b["frames"]))])
        with np.errstate(all="ignore"):
            percam = np.array(
                [
                    [topq_mean(v[i, :, j], q) for j in range(len(CAMERAS))]
                    for i in range(len(b["frames"]))
                ]
            )
            mask_frame = np.nanmean(b["mtop"], axis=1)
        flat = v.transpose(1, 0, 2).reshape(v.shape[1], -1)  # [N, T*C]
        seen = np.isfinite(flat).any(1)
        with np.errstate(all="ignore"):
            acc_q = np.where(
                seen,
                np.nanquantile(np.where(np.isfinite(flat), flat, np.nan), quantile, axis=1),
                np.nan,
            )
            acc_max = np.where(
                seen, np.nanmax(np.where(np.isfinite(flat), flat, -np.inf), 1), np.nan
            )
        # calibration-free baseline from the same records: mean over frames per camera,
        # then mean over cameras (methods/fusion.py's measured best configuration)
        per_cam = defaultdict(list)
        for t in b["frames"]:
            for c, (_, r) in b["recs"][t].items():
                if r["score"] is not None:
                    per_cam[c].append(r["score"])
        any_rec = next(iter(b["recs"][b["frames"][0]].values()))[1]
        classes = sorted(
            {
                k
                for t in b["frames"]
                for _, r in b["recs"][t].values()
                for k in (r.get("defect_classes") or [])
            }
        )
        passage[p] = {
            "y": int(any_rec["passage_y"]),
            "classes": classes,
            "baseline": float(np.mean([np.mean(s) for s in per_cam.values()])),
            "mask-topq": float(np.nanmean(np.nanmean(b["mtop"], axis=0))),
            "geo-percam": float(np.nanmean(np.nanmean(percam, axis=0))),
            "geo-frame": float(np.nanmean(fscores)),
            "geo-A1": topq_mean(acc_q, q),
            "geo-A1-max": topq_mean(acc_max, q),
            "acc": acc_q,
            "gt_hits": b["hits"],
            "gt_views": b["views"],
        }
        for i, t in enumerate(b["frames"]):
            rs = [r for _, r in b["recs"][t].values() if r["score"] is not None]
            if not rs or not np.isfinite(fscores[i]):
                continue
            frame.append(
                {
                    "passage": p,
                    "y": int(max(r["y"] for r in rs)),
                    "baseline": float(np.mean([r["score"] for r in rs])),
                    "mask-topq": float(mask_frame[i]),
                    "geo-frame": float(fscores[i]),
                }
            )
    return passage, frame


def calib_from_val(val_blocks):
    out = {}
    for j, c in enumerate(CAMERAS):
        x = np.concatenate([b["values"][:, :, j].ravel() for b in val_blocks.values()])
        x = x[np.isfinite(x)]
        if x.size:
            out[c] = (float(x.mean()), float(x.std()))
    return out


def report(passage, frame, gt_frac):
    keys = ("baseline", "mask-topq", "geo-percam", "geo-frame", "geo-A1", "geo-A1-max")
    ok = [p for p, r in passage.items() if r["y"] == 0]
    classes = sorted({k for r in passage.values() for k in r["classes"]})
    lines = ["| unit | n NOK / OK | " + " | ".join(keys) + " |", "|---|---|" + "---:|" * len(keys)]

    def row(name, nok):
        sel = nok + ok
        y = [passage[p]["y"] for p in sel]
        vals = [roc_auc([passage[p][k] for p in sel], y) for k in keys]
        lines.append(
            f"| {name} | {len(nok)} / {len(ok)} | "
            + " | ".join("–" if v is None else f"{v:.3f}" for v in vals)
            + " |"
        )

    row("passage, all", [p for p, r in passage.items() if r["y"] == 1])
    for c in classes:
        row(f"passage, {c}", [p for p, r in passage.items() if c in r["classes"]])
    fy = [f["y"] for f in frame]
    fr = [f for f in frame if np.isfinite(f["mask-topq"])]
    fy = [f["y"] for f in fr]
    fa = {k: roc_auc([f[k] for f in fr], fy) for k in ("baseline", "mask-topq", "geo-frame")}
    lines.append(
        f"| frame (any camera's mask) | {sum(fy)} / {len(fy) - sum(fy)} | "
        f"{fa['baseline']:.3f} | {fa['mask-topq']:.3f} | – | {fa['geo-frame']:.3f} | – | – |"
    )
    # surface localisation on NOK passages, from the A1 accumulator
    sv, sy = [], []
    per_class = defaultdict(lambda: ([], []))
    for r in passage.values():
        if r["y"] != 1:
            continue
        seen = (r["gt_views"] > 0) & np.isfinite(r["acc"])
        lab = (r["gt_hits"] >= gt_frac * np.maximum(r["gt_views"], 1)) & (r["gt_hits"] > 0)
        sv.append(r["acc"][seen])
        sy.append(lab[seen])
        for c in r["classes"]:
            per_class[c][0].append(r["acc"][seen])
            per_class[c][1].append(lab[seen])
    sv, sy = np.concatenate(sv), np.concatenate(sy).astype(int)
    head = f"surface localisation (A1 map, NOK passages): AUROC {roc_auc(sv, sy):.3f}"
    loc = [f"{head} over {int(sy.sum())} defect points"]
    for c, (v, yy) in sorted(per_class.items()):
        yy = np.concatenate(yy).astype(int)
        if yy.sum():
            loc.append(f"  {c}: {roc_auc(np.concatenate(v), yy):.3f} ({int(yy.sum())} points)")
    return "\n".join(lines), "\n".join(loc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    ap.add_argument("--geometry", type=Path, default=Path("outputs/geometry"))
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--q", type=float, default=0.01, help="spatial top fraction")
    ap.add_argument("--quantile", type=float, default=0.9, help="A1 temporal quantile")
    ap.add_argument("--gt-frac", type=float, default=0.5)
    ap.add_argument("--calibration", choices=("none", "zscore"), default="none")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    poses = json.load(open(args.geometry / "poses.json"))
    cams = load_cameras(args.geometry)
    pts = sample_surface(args.points)
    frames_by_key = {
        (p.key, c, f.frame_index): f
        for p in index_dataset(default_data_root())
        for c, v in p.views.items()
        for f in v.frames
    }
    test = load_dumps(args.runs, args.method, args.split, "test")
    blocks = passage_blocks(test, poses, cams, pts, frames_by_key, with_gt=True, q=args.q)
    calib = None
    if args.calibration == "zscore":
        val = load_dumps(args.runs, args.method, args.split, "val")
        vb = passage_blocks(val, poses, cams, pts, frames_by_key, with_gt=False)
        calib = calib_from_val(vb)
        if len(calib) < len(CAMERAS):
            raise SystemExit("zscore needs val dumps with maps for every camera")
        normalise(blocks, calib)
    passage, frame = scores(blocks, args.q, args.quantile)
    table, loc = report(passage, frame, args.gt_frac)
    head = (
        f"## {args.method} / {args.split} — calibration {args.calibration}, "
        f"{len(pts)} surface points, q {args.q}, A1 quantile {args.quantile}\n"
    )
    text = head + "\n" + table + "\n\n" + loc + "\n"
    print(text)
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
