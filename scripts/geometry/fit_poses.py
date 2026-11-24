"""The part's pose in every frame of every passage, in the calibration frame (Phase 8, step 5).

camera_1 sees the whole part from near-nadir and its belt frame *is* the calibration frame
(`calibrate.py`), so the CAD is fitted there: (x, y0, yaw) per passage, advance per frame
from the measured belt displacement. The pose is then checked by rendering the CAD into
camera_0 and camera_2 through `calibration.json` and scoring IoU against their masks —
an independent test of pose and calibration together, since neither camera took part.

Passages without belt matches (the three `with_background_objects` ones; step 1 skipped
them) advance at the nominal speed measured in step 1.

    uv run python scripts/geometry/fit_poses.py outputs/geometry --workers 20
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from cad_fit import Camera, displacements, fit_passage, load_masks, load_part, pose, render

from conveyorad.index import default_data_root, index_dataset

REF, F_REF = "camera_1", 4650.0
NOMINAL_MM_PER_FRAME = 6.36


class CalibratedCamera:
    """A camera from `calibration.json`: projects calibration-frame mm to image px."""

    def __init__(self, entry):
        self.K, self.R, self.t = (np.array(entry[k]) for k in ("K", "R", "t"))

    def project(self, X):
        pc = X @ self.R.T + self.t
        p = pc @ self.K.T
        return p[:, :2] / p[:, 2:]

    def depth(self, X):
        return (X @ self.R.T + self.t)[:, 2]


def load_cameras(out):
    calib = json.load(open(out / "calibration.json"))
    return {c: CalibratedCamera(e) for c, e in calib["cameras"].items()}


def travel(disp, frames):
    """{frame index: cumulative advance, mm} over `frames`, zero at the first one."""
    med = np.median(list(disp.values()))
    cum, acc = {}, 0.0
    for t in range(min(frames), max(frames) + 1):
        cum[t] = acc
        acc += disp.get(t, med)
    return cum


def work(args):
    out, key, step = args
    passage = next(p for p in index_dataset(default_data_root()) if p.key == key)
    verts, tris = load_part()
    cam = Camera(out, REF, F_REF)
    disp = displacements(out, REF, key, cam.mm_per_affine_y, cam.H_aff)
    if not disp:
        disp = dict.fromkeys(range(0, 200), NOMINAL_MM_PER_FRAME)
    masks = load_masks(passage.views[REF], step)
    iou, (x, y0, yaw), cum_fit = fit_passage(cam, verts, tris, masks, disp, None)
    # y at every frame any camera has, on the same zero as the fit (first kept mask frame)
    lo = min(cum_fit)
    frames = sorted({f.frame_index for v in passage.views.values() for f in v.frames})
    cum = travel(disp, [min(frames[0], lo), frames[-1]])
    y = {t: y0 + cum[t] - cum[lo] for t in frames}
    check = {}
    cams = load_cameras(out)
    for c in ("camera_0", "camera_2"):
        ious = []
        for t, m in load_masks(passage.views[c], step):
            r = render(cams[c], pose(verts, x, y[t], yaw), tris).astype(bool)
            ious.append((r & m).sum() / max((r | m).sum(), 1))
        check[c] = float(np.mean(ious)) if ious else None
    return key, {
        "x": float(x),
        "yaw": float(yaw),
        "y": y,
        "iou": {REF: float(iou), **check},
        "measured_disp": bool(displacements(out, REF, key, cam.mm_per_affine_y, cam.H_aff)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    keys = [p.key for p in index_dataset(default_data_root())][: args.limit]
    res = {}
    with Pool(args.workers) as pool:
        for key, r in pool.imap_unordered(work, [(args.out, k, args.step) for k in keys]):
            res[key] = r
            i = r["iou"]
            print(
                f"{key}: IoU fit {i[REF]:.3f} | reprojected camera_0 "
                f"{i['camera_0'] or float('nan'):.3f} camera_2 {i['camera_2'] or float('nan'):.3f}"
                f"{'' if r['measured_disp'] else '  (nominal speed)'}",
                flush=True,
            )
    path = args.out / "poses.json"
    json.dump({k: res[k] for k in keys}, open(path, "w"), indent=1)
    for c in (REF, "camera_0", "camera_2"):
        v = [r["iou"][c] for r in res.values() if r["iou"][c] is not None]
        print(f"{c}: mean IoU {np.mean(v):.3f}, min {np.min(v):.3f} over {len(v)} passages")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
