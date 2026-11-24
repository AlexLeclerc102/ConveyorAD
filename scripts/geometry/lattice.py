"""Link period and link-edge orientation in the affine-rectified frame.

Period: the links repeat along travel (Y), so the per-column masked autocorrelation along Y
peaks at the pitch, independently of any remaining shear.
Shear: the links' transverse edges are perpendicular to travel on the belt; in the
rectified frame they are tilted by the remaining shear. Measured as the dominant orientation
of strong gradients near the across-belt direction.

Saves {out}/lattice_{cam}.json.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
from conveyorad.index import default_data_root, index_dataset

out = Path(sys.argv[1])
cams = sys.argv[2:] or ["camera_0", "camera_1", "camera_2"]
RES = 614.0
MAX_SHIFT = 420  # px of the rectified tile

passages = [
    p for p in index_dataset(default_data_root()) if p.label == "OK" and p.passage_type == "nominal"
]


def affine_h(cfg):
    C, S = np.array(cfg["center"]), cfg["scale"]
    N = np.array([[1 / S, 0, -C[0] / S], [0, 1 / S, -C[1] / S], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [cfg["l"][0], cfg["l"][1], 1]])
    c, s = np.cos(cfg["phi"]), np.sin(cfg["phi"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ P @ N


for cam in cams:
    cfg = json.load(open(out / f"affine_{cam}.json"))
    H = affine_h(cfg)
    z = np.load(out / f"matches_{cam}.npz")
    q = np.c_[z["p0"], np.ones(len(z["p0"]))] @ H.T
    r = q[:, :2] / q[:, 2:]
    lo, hi = np.percentile(r, 2, axis=0), np.percentile(r, 98, axis=0)
    W, Hh = int((hi[0] - lo[0]) * RES), int((hi[1] - lo[1]) * RES)
    T = np.array([[RES, 0, -lo[0] * RES], [0, RES, -lo[1] * RES], [0, 0, 1]])
    Hpix = T @ H
    shifts = np.arange(MAX_SHIFT)
    num = np.zeros(MAX_SHIFT)
    den = np.zeros(MAX_SHIFT)
    ang_hist = np.zeros(1800)  # gradient orientation, 0.1 deg bins over [0, 180)
    for p in passages:
        for f in sorted(p.views[cam].frames, key=lambda f: f.frame_index)[::2]:
            im = cv2.imread(str(f.image), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            ob = cv2.dilate(
                cv2.imread(str(f.object_mask), cv2.IMREAD_GRAYSCALE), np.ones((31, 31), np.uint8)
            )
            valid = np.where(ob > 0, 0, 255).astype(np.uint8)
            im_r = cv2.warpPerspective(im, Hpix, (W, Hh), flags=cv2.INTER_LINEAR)
            va = cv2.warpPerspective(valid, Hpix, (W, Hh), flags=cv2.INTER_NEAREST) > 0
            va = cv2.erode(va.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            hp = im_r - cv2.GaussianBlur(im_r, (0, 0), 20)
            hp[~va] = 0
            m = va.astype(np.float32)
            # Autocorrelation along Y via FFT, summed over columns; den counts valid overlaps.
            F = np.fft.rfft(hp, n=2 * Hh, axis=0)
            G = np.fft.rfft(m, n=2 * Hh, axis=0)
            num += np.fft.irfft(np.abs(F) ** 2, axis=0).sum(axis=1)[:MAX_SHIFT]
            den += np.fft.irfft(np.abs(G) ** 2, axis=0).sum(axis=1)[:MAX_SHIFT]
            # Gradient orientation of strong edges.
            sm = cv2.GaussianBlur(im_r, (0, 0), 1.5)
            gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1)
            mag = np.hypot(gx, gy)
            sel = va & (mag > np.percentile(mag[va], 90))
            th = np.degrees(np.arctan2(gy[sel], gx[sel])) % 180.0
            ang_hist += np.histogram(th, bins=1800, range=(0, 180), weights=mag[sel])[0]
    ac = num / den
    ac = ac / ac[0]
    # Fundamental: highest autocorrelation peak beyond 40 px.
    cand = [s for s in range(41, MAX_SHIFT - 1) if ac[s] > ac[s - 1] and ac[s] >= ac[s + 1]]
    best = max(cand, key=lambda s: ac[s])
    y0, y1, y2 = ac[best - 1], ac[best], ac[best + 1]
    per_px = best + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    # Edges across the belt have gradients along Y: orientation near 90 deg.
    sm_h = np.convolve(np.r_[ang_hist, ang_hist, ang_hist], np.ones(15) / 15, "same")[1800:3600]
    win = slice(600, 1200)  # 60..120 deg
    k = 600 + int(np.argmax(sm_h[win]))
    theta = (k + 0.5) / 10
    # Gradient direction theta -> edge direction theta - 90; row slope dY/dX of the edge.
    slope = float(np.tan(np.radians(theta - 90)))
    res = {
        "camera": cam,
        "res_px_per_unit": RES,
        "period_px": float(per_px),
        "period_units": float(per_px / RES),
        "ac_at_period": float(ac[best]),
        "edge_gradient_deg": theta,
        "row_slope": slope,
        "ac_peaks": [
            (int(s), round(float(ac[s]), 3)) for s in sorted(cand, key=lambda s: -ac[s])[:5]
        ],
    }
    json.dump(res, open(out / f"lattice_{cam}.json", "w"), indent=2)
    np.save(out / f"anghist_{cam}.npy", ang_hist)
    print(
        f"{cam}: period {per_px:.2f} px = {per_px / RES:.4f} units (ac {ac[best]:.2f}); "
        f"transverse-edge gradient at {theta:.1f} deg -> row slope {slope:+.4f}; "
        f"peaks {res['ac_peaks']}"
    )
    # Orientation histogram summary
    top = np.argsort(sm_h)[::-1]
    picks = []
    for i in top:
        if all(abs(i - j) > 50 for j in picks):
            picks.append(i)
        if len(picks) == 4:
            break
    print("   dominant gradient orientations (deg):", [round((i + 0.5) / 10, 1) for i in picks])
