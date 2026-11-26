"""Focal length per camera from the connector's CAD silhouette (Phase 8, step 3).

For a candidate focal f, step 1 fixes the whole camera: the vanishing line and f give the
plane's metric rectification, the travel direction its in-plane rotation, and the belt width
(cameras 0, 1) or the link pitch (camera 2) its scale. Decomposing the plane -> image
homography G = K [r1 r2 t] gives R, t. The part then only needs a pose per passage:
across-belt position x, start position y0 and yaw; its advance from frame to frame is the
measured belt displacement. Rendered CAD silhouettes are compared with the object masks;
the focal with the best mean IoU wins. The 30 mm height of the part is what separates
focal lengths: the top is magnified relative to the plane by d / (d - h).

    uv run python scripts/geometry/cad_fit.py outputs/geometry camera_1 --focals 4000 6000 8000

The CAD model is not shipped: download Harting 09 20 010 3101's 3D model from the
manufacturer, export it as OBJ in millimetres and point ``CONVEYORAD_CAD`` at it (default
``data/harting.obj``). It matches the part closely but is not certified to be its exact
reference. Every geometry script that renders the part reads it through ``load_part``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from geo_common import C, affine_between, affine_h, metric_h

from conveyorad.index import default_data_root, index_dataset

OBJ = Path(os.environ.get("CONVEYORAD_CAD", "data/harting.obj")).expanduser()
BELT_MM, PITCH_MM, RES = 103.0, 35.4, 614.0
DOWN = 4  # silhouettes compared at 1/4 resolution
IMG = (2456 // DOWN, 1842 // DOWN)


def load_part():
    if not OBJ.is_file():
        sys.exit(f"CAD model not found at {OBJ}: set CONVEYORAD_CAD (see this module's docstring)")
    verts, faces = [], []
    for line in OBJ.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    v = np.array(verts)
    # Mating face down: rotate pi about X, then seat the underside on the belt (z = 0).
    v = np.c_[v[:, 0], -v[:, 1], -v[:, 2] + v[:, 2].max()]
    tris = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)])
    return v, tris


class Camera:
    def __init__(self, out: Path, cam: str, f: float, pp=None):
        cfg = json.load(open(out / f"affine_{cam}.json"))
        lat = json.load(open(out / f"lattice_{cam}.json"))
        m2 = json.load(open(out / f"metric2_{cam}.json"))
        self.cam, self.f = cam, f
        pp = C if pp is None else np.asarray(pp, float)
        Hm = metric_h(cfg, f, pp)
        A, _ = affine_between(cfg, f, pp)
        u = A @ [0.0, 1.0]  # travel direction in the metric frame
        ang = np.arctan2(u[0], u[1])
        Rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        if cam == "camera_2":
            sigma = PITCH_MM / np.linalg.norm(A @ [0.0, lat["period_units"]])
        else:
            dX = (m2["edge_fall_px"] - m2["edge_rise_px"]) / RES
            t = u / np.linalg.norm(u)
            w = A @ [dX, 0.0]
            sigma = BELT_MM / abs(w[0] * t[1] - w[1] * t[0])
        self.sigma = sigma
        self.mm_per_affine_y = sigma * np.linalg.norm(u)
        for mirror in (1.0, -1.0):
            S = np.eye(3)
            S[:2, :2] = sigma * np.diag([mirror, 1.0]) @ Rot
            G = np.linalg.inv(S @ Hm)  # plane mm -> image px
            K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
            M = np.linalg.inv(K) @ G
            lam = (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
            if M[2, 2] / lam < 0:
                lam = -lam
            r1, r2, t = M[:, 0] / lam, M[:, 1] / lam, M[:, 2] / lam
            r3 = np.cross(r1, r2)
            R = np.c_[r1, r2, r3]
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            centre = -R.T @ t
            if centre[2] > 0:  # camera above the belt: the part (z >= 0) faces it
                break
        self.K, self.R, self.t, self.centre = K, R, t, centre
        self.aspect_check = np.linalg.norm(M[:, 0]) / np.linalg.norm(M[:, 1])
        self.cfg, self.H_aff = cfg, affine_h(cfg)

    def project(self, X):
        pc = X @ self.R.T + self.t
        p = pc @ self.K.T
        return p[:, :2] / p[:, 2:]

    def backproject(self, px, z):
        """Image pixel -> point on the plane at height z (world mm)."""
        ray = self.R.T @ np.linalg.inv(self.K) @ np.r_[px, 1.0]
        s = (z - self.centre[2]) / ray[2]
        return self.centre + s * ray


def render(cam, verts_w, tris):
    p = cam.project(verts_w) / DOWN
    img = np.zeros((IMG[1], IMG[0]), np.uint8)
    polys = np.round(p[tris] * 8).astype(np.int32)  # 3 bits of sub-pixel precision
    cv2.fillPoly(img, list(polys), 1, lineType=cv2.LINE_8, shift=3)
    # sliver triangles fill no pixel at this scale and leave pinholes; the silhouette is solid
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def pose(verts, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return verts @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]).T + [x, y, 0.0]


def displacements(out, cam, key, mm_per_y, H_aff):
    z = np.load(out / f"matches_{cam}.npz", allow_pickle=True)
    keys = list(z["passages"])
    if key not in keys:
        return None
    pi = keys.index(key)

    def rect(pts):
        q = np.c_[pts, np.ones(len(pts))] @ H_aff.T
        return q[:, :2] / q[:, 2:]

    dy = rect(z["p1"])[:, 1] - rect(z["p0"])[:, 1]
    d = {}
    for k in np.flatnonzero(z["pairs"][:, 0] == pi):
        d[int(z["pairs"][k, 1])] = float(np.median(dy[z["pair"] == k])) * mm_per_y
    return d


def load_masks(view, step, bias=0):
    """Object masks at 1/DOWN resolution; bias > 0 dilates, < 0 erodes by |bias| full-res px."""
    frames = sorted(view.frames, key=lambda f: f.frame_index)
    out = []
    k = np.ones((2 * abs(bias) + 1, 2 * abs(bias) + 1), np.uint8)
    for f in frames[::step]:
        m = cv2.imread(str(f.object_mask), cv2.IMREAD_GRAYSCALE)
        if bias > 0:
            m = cv2.dilate(m, k)
        elif bias < 0:
            m = cv2.erode(m, k)
        m = cv2.resize(m, IMG, interpolation=cv2.INTER_AREA) > 127
        if m.sum() > 50:
            out.append((f.frame_index, m))
    return out


def fit_passage(cam, verts, tris, masks, disp, f_index0):
    # cumulative travel (mm) relative to the first kept frame
    cum = {}
    acc = 0.0
    lo = min(i for i, _ in masks)
    for t in range(lo, max(i for i, _ in masks) + 1):
        cum[t] = acc
        acc += disp.get(t, np.median(list(disp.values())))
    # init from the middle frame: centroid and principal axis back-projected at mid-height
    t_mid, m_mid = masks[len(masks) // 2]
    ys, xs = np.nonzero(m_mid)
    cen = np.array([xs.mean(), ys.mean()]) * DOWN
    cov = np.cov(np.c_[xs, ys].T)
    ev = np.linalg.eigh(cov)[1][:, -1] * DOWN
    p0 = cam.backproject(cen, 15.0)
    p1 = cam.backproject(cen + 50 * ev / np.linalg.norm(ev), 15.0)
    yaw0 = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
    x0, y0 = p0[0], p0[1] - cum[t_mid]

    def neg_iou(params):
        x, y, yaw = params
        tot = 0.0
        for t, m in masks:
            r = render(cam, pose(verts, x, y + cum[t], yaw), tris).astype(bool)
            tot += (r & m).sum() / max((r | m).sum(), 1)
        return -tot / len(masks)

    best = None
    for dyaw in (0.0, np.pi / 2):  # the principal axis may be the short one in a foreshortened view
        res = minimize(
            neg_iou,
            [x0, y0, yaw0 + dyaw],
            method="Nelder-Mead",
            options={
                "xatol": 0.05,
                "fatol": 1e-4,
                "maxiter": 300,
                "initial_simplex": np.array(
                    [
                        [x0, y0, yaw0 + dyaw],
                        [x0 + 4, y0, yaw0 + dyaw],
                        [x0, y0 + 4, yaw0 + dyaw],
                        [x0, y0, yaw0 + dyaw + 0.15],
                    ]
                ),
            },
        )
        if best is None or res.fun < best.fun:
            best = res
    return -best.fun, best.x, cum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("camera")
    ap.add_argument("--focals", type=float, nargs="+", required=True)
    ap.add_argument("--passages", type=int, default=5)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--mask-bias", type=int, default=0, help="dilate (>0) / erode (<0) masks, px")
    ap.add_argument(
        "--pp",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("DX", "DY"),
        help="principal point offset from the image centre, px",
    )
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    verts, tris = load_part()
    passages = [
        p
        for p in index_dataset(default_data_root())
        if p.label == "OK" and p.passage_type == "nominal"
    ][: args.passages]
    results = {}
    for f in args.focals:
        cam = Camera(args.out, args.camera, f, C + np.array(args.pp))
        ious = []
        poses = {}
        for p in passages:
            disp = displacements(args.out, args.camera, p.key, cam.mm_per_affine_y, cam.H_aff)
            masks = load_masks(p.views[args.camera], args.step, args.mask_bias)
            iou, x, cum = fit_passage(cam, verts, tris, masks, disp, None)
            ious.append(iou)
            poses[p.key] = x.tolist()
            if args.overlay and p is passages[0]:
                t, m = masks[len(masks) // 2]
                r = render(cam, pose(verts, x[0], x[1] + cum[t], x[2]), tris)
                vis = np.zeros((*m.shape, 3), np.uint8)
                vis[..., 1] = m * 255
                vis[..., 2] = r * 255
                cv2.imwrite(str(args.out / f"cadfit_{args.camera}_{int(f)}{args.tag}.png"), vis)
        results[f] = {
            "mean_iou": float(np.mean(ious)),
            "ious": ious,
            "poses": poses,
            "camera_height_mm": float(cam.centre[2]),
            "sigma": float(cam.sigma),
            "aspect_check": float(cam.aspect_check),
        }
        print(
            f"{args.camera} f={f:7.0f} px: mean IoU {np.mean(ious):.4f} "
            f"(per passage {', '.join(f'{i:.3f}' for i in ious)}); camera {cam.centre[2]:.0f} mm "
            f"above the belt",
            flush=True,
        )
    for k, v in results.items():  # one file per focal, so runs can go in parallel
        json.dump(
            v, open(args.out / f"cadfit_{args.camera}_{int(k)}{args.tag}.json", "w"), indent=2
        )


if __name__ == "__main__":
    main()
