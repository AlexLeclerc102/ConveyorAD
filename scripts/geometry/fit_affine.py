"""Affine rectification of the belt plane from its own motion.

Between two frames the belt translates rigidly in its plane, so in a rectified frame every
match of a pair moves by the same vector (0, d). Fit the vanishing line l and the travel
direction phi that make that true over all pairs:

    rect(x) = R(phi) . dehom(P(l) . [u, 1]),   P(l) = [[1,0,0],[0,1,0],[l1,l2,1]]
    u = (x - c) / s   (normalised image coordinates)

d per pair is projected out (mean of its dy; the RANSAC prefilter and a soft-L1 loss handle
outliers). Prints the fit and saves {out}/affine_{cam}.json.
"""

import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

out = Path(sys.argv[1])
cams = sys.argv[2:] or ["camera_0", "camera_1", "camera_2"]
C = np.array([1228.0, 921.0])
S = 1228.0


def rect(params, x):
    l1, l2, phi = params
    u = (x - C) / S
    w = 1.0 + l1 * u[:, 0] + l2 * u[:, 1]
    v = u / w[:, None]
    c, s = np.cos(phi), np.sin(phi)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


for cam in cams:
    z = np.load(out / f"matches_{cam}.npz")
    p0, p1, pair = z["p0"], z["p1"], z["pair"]
    # Per-pair RANSAC homography: drops the one-pitch mismatches of a repetitive pattern.
    keep = np.zeros(len(p0), bool)
    for k in np.unique(pair):
        idx = np.flatnonzero(pair == k)
        if len(idx) < 12:
            continue
        _, inl = cv2.findHomography(p0[idx], p1[idx], cv2.RANSAC, 3.0)
        if inl is not None and inl.sum() >= 12:
            keep[idx[inl.ravel() == 1]] = True
    p0, p1, pair = p0[keep], p1[keep], pair[keep]
    _, pair = np.unique(pair, return_inverse=True)
    npairs = pair.max() + 1

    # Initial travel direction: mean image motion.
    m = np.median(p1 - p0, axis=0)
    phi0 = np.arctan2(m[0], m[1])  # rotate motion onto +y

    def residuals(params, p0=p0, p1=p1, pair=pair, npairs=npairs):
        d = rect(params, p1) - rect(params, p0)
        # mean per pair (robustness comes from the loss + the RANSAC prefilter)
        sums = np.bincount(pair, d[:, 1], npairs)
        cnts = np.bincount(pair, None, npairs)
        dy_pair = sums / cnts
        return np.concatenate([d[:, 0], d[:, 1] - dy_pair[pair]]) * S  # ~ pixels

    x0 = np.array([0.0, 0.0, phi0])
    res = least_squares(residuals, x0, loss="soft_l1", f_scale=2.0, x_scale=[0.1, 0.1, 0.1])
    r = residuals(res.x).reshape(2, -1)
    r0 = residuals(x0).reshape(2, -1)

    def med(a):
        return float(np.median(np.abs(a)))

    print(
        f"{cam}: {len(p0)} matches over {npairs} pairs | l = ({res.x[0]:+.4f}, {res.x[1]:+.4f}) "
        f"phi = {np.degrees(res.x[2]):+.2f} deg | median |res| x {med(r[0]):.2f} "
        f"y {med(r[1]):.2f} px "
        f"(no projective term: x {med(r0[0]):.2f} y {med(r0[1]):.2f})"
    )
    # Residual vs image radius, to see lens distortion if any.
    rad = np.linalg.norm((p0 + p1) / 2 - C, axis=1)
    bins = np.quantile(rad, [0, 0.25, 0.5, 0.75, 1.0])
    tot = np.hypot(r[0], r[1])
    print(
        "   |res| by radius quartile:",
        [f"{np.median(tot[(rad >= a) & (rad <= b)]):.2f}" for a, b in itertools.pairwise(bins)],
    )
    json.dump(
        {
            "l": res.x[:2].tolist(),
            "phi": float(res.x[2]),
            "center": C.tolist(),
            "scale": S,
            "n_matches": len(p0),
            "n_pairs": int(npairs),
            "median_abs_res_px": [med(r[0]), med(r[1])],
        },
        open(out / f"affine_{cam}.json", "w"),
        indent=2,
    )
