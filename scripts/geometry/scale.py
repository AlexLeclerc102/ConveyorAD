"""Pitch and belt speed in mm, and how much they depend on the focal length.

For each camera and each candidate focal f:
  A(f)      affine frame -> metric frame (similarity of the belt plane, arbitrary scale)
  width     |component of A(f)(dX_edges, 0) perpendicular to travel|   (cams 0, 1)
  pitch_mm  = 103 * |A(f)(0, P)| / width
  speed     per frame pair, |A(f)(0, d)| * 103 / width  (mm/frame), compared across cameras
            on the frames all three see (same passage, same PTP frame index).
Also: f from the transverse-edge orthogonality, using the peak of the orientation histogram
nearest 90 deg, with the range it allows for +-0.2 deg of edge-angle error.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geo_common import affine_between

out = Path(sys.argv[1])
RES = 614.0
CAMS = ["camera_0", "camera_1", "camera_2"]
F_CANDIDATES = {  # px: lens mm / pixel pitch
    "12mm@3.45": 12 / 3.45e-3,
    "16mm@3.45": 16 / 3.45e-3,
    "25mm@3.45": 25 / 3.45e-3,
    "12mm@2.74": 12 / 2.74e-3,
    "16mm@2.74": 16 / 2.74e-3,
    "25mm@2.74": 25 / 2.74e-3,
}


def edge_slope(cam):
    h = np.load(out / f"anghist_{cam}.npy")
    h = np.convolve(np.r_[h, h, h], np.ones(9) / 9, "same")[1800:3600]
    seg = slice(800, 1000)  # 80..100 deg
    i = 800 + int(np.argmax(h[seg]))
    w = h[i - 10 : i + 11]
    th = (np.sum(w * np.arange(i - 10, i + 11)) / w.sum() + 0.5) / 10
    return th


def signed_angle(cfg, f, th):
    A, _ = affine_between(cfg, f)
    u = A @ [0.0, 1.0]
    e = A @ [1.0, np.tan(np.radians(th - 90))]
    return np.degrees(np.arctan2(u[0] * e[1] - u[1] * e[0], u @ e))


cfgs = {c: json.load(open(out / f"affine_{c}.json")) for c in CAMS}
lats = {c: json.load(open(out / f"lattice_{c}.json")) for c in CAMS}
m2 = {c: json.load(open(out / f"metric2_{c}.json")) for c in CAMS}

print("== focal from orthogonality (pp at centre) ==")
fs = np.geomspace(1000, 60000, 400)
for c in CAMS:
    th = edge_slope(c)
    res = []
    for dth in (-0.2, 0.0, 0.2):
        a = np.array([abs(signed_angle(cfgs[c], f, th + dth)) - 90 for f in fs])
        j = int(np.argmin(np.abs(a)))
        res.append((fs[j], a[j]))
    print(
        f"{c}: edge gradient {th:.2f} deg -> f = {res[1][0]:.0f} px "
        f"(|angle-90| {abs(res[1][1]):.3f}); "
        f"+-0.2 deg -> {res[0][0]:.0f} .. {res[2][0]:.0f} px"
    )

print("\n== pitch from belt width (cams 0, 1) ==")
for c in ("camera_0", "camera_1"):
    dX = (m2[c]["edge_fall_px"] - m2[c]["edge_rise_px"]) / RES
    P = lats[c]["period_units"]
    row = []
    for name, f in F_CANDIDATES.items():
        A, _ = affine_between(cfgs[c], f)
        t = A @ [0.0, 1.0]
        t /= np.linalg.norm(t)
        w = A @ [dX, 0.0]
        width = abs(w[0] * t[1] - w[1] * t[0])
        pitch = 103.0 * np.linalg.norm(A @ [0.0, P]) / width
        row.append(f"{name} {pitch:.2f}")
    print(f"{c}: belt {dX * RES:.0f} px, period {P * RES:.1f} px -> pitch mm: " + " | ".join(row))
