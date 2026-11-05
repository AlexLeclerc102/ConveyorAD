"""Metric rectification of the belt plane, focal length, link pitch.

Inputs per camera: affine_{cam}.json (vanishing line l, travel direction phi) and
lattice_{cam}.json (link period along travel, transverse-edge slope), both in the affine
frame X across / Y along travel.

For a focal f (px, principal point at the image centre, square pixels), the plane normal is
n = K^T l, and H_r = K R K^-1 (R taking n to the optical axis) maps the image of the plane to
a similarity of the plane. The affine frame and that metric frame differ by an affine map
A(f). The transverse link edges are perpendicular to travel on the belt, so f is the root of
angle(A(f)(0,1), A(f)(1,slope)) = 90 deg.

Then pitch / belt width is scale-free, and the belt width is 103 mm.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, "src")
from conveyorad.index import default_data_root, index_dataset

out = Path(sys.argv[1])
cams = sys.argv[2:] or ["camera_0", "camera_1", "camera_2"]
RES = 614.0
BELT_MM = 103.0
C = np.array([1228.0, 921.0])
passages = [
    p for p in index_dataset(default_data_root()) if p.label == "OK" and p.passage_type == "nominal"
]


def affine_h(cfg):
    S = cfg["scale"]
    N = np.array([[1 / S, 0, -C[0] / S], [0, 1 / S, -C[1] / S], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [cfg["l"][0], cfg["l"][1], 1]])
    c, s = np.cos(cfg["phi"]), np.sin(cfg["phi"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ P @ N


def rot_to_z(n):
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), n @ z
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def metric_h(cfg, f):
    S = cfg["scale"]
    lc = np.array([cfg["l"][0] / S, cfg["l"][1] / S, 1.0])  # vanishing line, centred px
    K = np.diag([f, f, 1.0])
    n = K.T @ lc
    if n[2] < 0:
        n = -n
    R = rot_to_z(n)
    Tc = np.array([[1, 0, -C[0]], [0, 1, -C[1]], [0, 0, 1]])
    return K @ R @ np.linalg.inv(K) @ Tc


def affine_between(cfg, f):
    M = metric_h(cfg, f) @ np.linalg.inv(affine_h(cfg))
    M = M / M[2, 2]
    return M[:2, :2], np.abs(M[2, :2]).max()


def angle(cfg, f, slope):
    A, _ = affine_between(cfg, f)
    u, v = A @ [0.0, 1.0], A @ [1.0, slope]
    return np.degrees(np.arccos((u @ v) / np.linalg.norm(u) / np.linalg.norm(v)))


def edges(cam, cfg):
    """Belt edges in the affine frame (X units), from a wide time-averaged column profile."""
    H = affine_h(cfg)
    z = np.load(out / f"matches_{cam}.npz")
    q = np.c_[z["p0"], np.ones(len(z["p0"]))] @ H.T
    r = q[:, :2] / q[:, 2:]
    lo, hi = np.percentile(r, 2, axis=0), np.percentile(r, 98, axis=0)
    span = hi[0] - lo[0]
    lo[0], hi[0] = lo[0] - 0.4 * span, hi[0] + 0.4 * span
    W, Hh = int((hi[0] - lo[0]) * RES), int((hi[1] - lo[1]) * RES)
    T = np.array([[RES, 0, -lo[0] * RES], [0, RES, -lo[1] * RES], [0, 0, 1]])
    Hpix = T @ H
    acc, cnt = np.zeros(W), np.zeros(W)
    img_valid = np.full((1842, 2456), 255, np.uint8)
    for p in passages:
        for f in sorted(p.views[cam].frames, key=lambda f: f.frame_index)[::4]:
            im = cv2.imread(str(f.image), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            ob = cv2.dilate(
                cv2.imread(str(f.object_mask), cv2.IMREAD_GRAYSCALE), np.ones((31, 31), np.uint8)
            )
            va = (
                cv2.warpPerspective(
                    np.where(ob > 0, 0, 255).astype(np.uint8),
                    Hpix,
                    (W, Hh),
                    flags=cv2.INTER_NEAREST,
                )
                > 0
            )
            inside = cv2.warpPerspective(img_valid, Hpix, (W, Hh), flags=cv2.INTER_NEAREST) > 0
            va &= inside
            ir = cv2.warpPerspective(im, Hpix, (W, Hh))
            acc += np.where(va, ir, 0).sum(axis=0)
            cnt += va.sum(axis=0)
    ok = cnt > 0.3 * cnt.max()
    prof = np.where(ok, acc / np.maximum(cnt, 1), np.nan)
    sm = np.convolve(np.nan_to_num(prof, nan=np.nanmean(prof)), np.ones(7) / 7, "same")
    g = np.gradient(sm)
    g[~(ok & np.roll(ok, 4) & np.roll(ok, -4))] = 0
    np.save(out / f"colprofile_{cam}.npy", np.c_[np.arange(W), prof, g])
    return lo[0], W, prof, g


for cam in cams:
    cfg = json.load(open(out / f"affine_{cam}.json"))
    lat = json.load(open(out / f"lattice_{cam}.json"))
    slope, P = lat["row_slope"], lat["period_units"]
    fs = np.geomspace(1500, 40000, 200)
    angs = np.array([angle(cfg, f, slope) for f in fs])
    i = int(np.argmin(np.abs(angs - 90)))
    f_hat = None
    for j in range(len(fs) - 1):
        a0, a1 = angs[j] - 90, angs[j + 1] - 90
        if a0 * a1 < 0:
            f_hat = brentq(
                lambda f, cfg=cfg, slope=slope: angle(cfg, f, slope) - 90, fs[j], fs[j + 1]
            )
            break
    # Sensitivity: angle at f vs the 90 deg target over the hypotheses.
    print(
        f"{cam}: transverse slope {slope:+.4f}; angle(f) at 3000/6000/12000 px: "
        f"{angle(cfg, 3000, slope):.2f} / {angle(cfg, 6000, slope):.2f} / "
        f"{angle(cfg, 12000, slope):.2f} deg; "
        f"f from orthogonality = {f_hat if f_hat is None else round(f_hat)} px "
        f"(closest-to-90 on grid: {fs[i]:.0f}, {angs[i]:.2f} deg)"
    )
    lo, W, prof, g = edges(cam, cfg)
    order = np.argsort(g)
    rise, fall = int(np.argmax(g)), int(np.argmin(g))
    print(
        f"   edge candidates (affine X, px at RES): rise {rise} ({g[rise]:+.2f}) "
        f"fall {fall} ({g[fall]:+.2f}); window W={W}"
    )
    json.dump(
        {
            "f_orthogonality_px": f_hat,
            "edge_rise_px": rise,
            "edge_fall_px": fall,
            "lo_x": float(lo),
            "W": W,
        },
        open(out / f"metric2_{cam}.json", "w"),
        indent=2,
    )
