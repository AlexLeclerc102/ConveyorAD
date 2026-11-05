"""Period-folded link tiles, and across-belt scale by registering them to camera_1.

Tile: for one passage, every frame's affine-rectified belt image, shifted by the cumulative
belt displacement (from the matches) and folded modulo the link period, averaged where the
object is not. Result: one mean link, L(X, phase), per camera.

camera_1 is near-nadir, so its tile is metric (mm = X * a1 across, phase * pitch / P1 along).
For another camera, search the across scale s (mm per X unit), offset, mirror and phase that
best match its tile to camera_1's, by normalised cross-correlation of high-passed tiles.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from geo_common import affine_h

from conveyorad.index import default_data_root, index_dataset

out = Path(sys.argv[1])
RES = 614.0
BELT_MM = 103.0
PITCH_MM = 35.4
MM_PX = 4.0  # template grid: px per mm
all_passages = {p.key: p for p in index_dataset(default_data_root())}


def tile(cam, passage_key):
    cfg = json.load(open(out / f"affine_{cam}.json"))
    lat = json.load(open(out / f"lattice_{cam}.json"))
    m2 = json.load(open(out / f"metric2_{cam}.json"))
    H = affine_h(cfg)
    z = np.load(out / f"matches_{cam}.npz", allow_pickle=True)
    keys = list(z["passages"])
    pi = keys.index(passage_key)
    pairs = z["pairs"]

    # per-pair displacement d (affine Y units): mean dY of the pair's matches
    def rect(pts):
        q = np.c_[pts, np.ones(len(pts))] @ H.T
        return q[:, :2] / q[:, 2:]

    dy = rect(z["p1"])[:, 1] - rect(z["p0"])[:, 1]
    d_of = {}
    for k in np.flatnonzero(pairs[:, 0] == pi):
        sel = z["pair"] == k
        d_of[int(pairs[k, 1])] = float(np.median(dy[sel]))
    lo_x = m2["lo_x"]
    W = m2["W"]
    # Y window as in lattice.py
    q = rect(z["p0"])
    lo_y, hi_y = np.percentile(q[:, 1], 2), np.percentile(q[:, 1], 98)
    Hh = int((hi_y - lo_y) * RES)
    T = np.array([[RES, 0, -lo_x * RES], [0, RES, -lo_y * RES], [0, 0, 1]])
    Hpix = T @ H
    Ppx = lat["period_px"]
    nph = round(Ppx)
    acc = np.zeros((nph, W))
    cnt = np.zeros((nph, W))
    frames = sorted(all_passages[passage_key].views[cam].frames, key=lambda f: f.frame_index)
    off = 0.0
    inside = np.full((1842, 2456), 255, np.uint8)
    for f in frames:
        t = f.frame_index
        im = cv2.imread(str(f.image), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        ob = cv2.dilate(
            cv2.imread(str(f.object_mask), cv2.IMREAD_GRAYSCALE), np.ones((31, 31), np.uint8)
        )
        ir = cv2.warpPerspective(im, Hpix, (W, Hh))
        va = (
            cv2.warpPerspective(
                np.where(ob > 0, 0, 255).astype(np.uint8), Hpix, (W, Hh), flags=cv2.INTER_NEAREST
            )
            > 0
        ) & (cv2.warpPerspective(inside, Hpix, (W, Hh), flags=cv2.INTER_NEAREST) > 0)
        hp = ir - cv2.GaussianBlur(ir, (0, 0), 15)
        rows = np.arange(Hh)
        # belt content at row y in this frame sits at belt coordinate y - off (it moved by +d)
        ph = np.floor(((rows - off * RES) % Ppx) / Ppx * nph).astype(int) % nph
        for r in range(Hh):
            acc[ph[r]] += np.where(va[r], hp[r], 0)
            cnt[ph[r]] += va[r]
        if t in d_of:
            off += d_of[t]
        elif frames[-1] is not f:
            print(f"   {cam}: no displacement for frame {t}; tile will smear")
    L = np.where(cnt > 3, acc / np.maximum(cnt, 1), np.nan)
    return L, Ppx, m2


def to_mm_grid(L, Ppx, x_of_col_mm, x_range):
    """Resample a tile onto a (phase mm, x mm) grid; x_of_col_mm maps tile column -> mm."""
    nph, W = L.shape
    xs_mm = np.arange(x_range[0], x_range[1], 1 / MM_PX)
    ys_mm = np.arange(0, PITCH_MM, 1 / MM_PX)
    cols = x_of_col_mm(np.arange(W))
    order = np.argsort(cols)
    out_ = np.full((len(ys_mm), len(xs_mm)), np.nan)
    for i, y in enumerate(ys_mm):
        r = int(y / PITCH_MM * nph) % nph
        row = L[r][order]
        ok = ~np.isnan(row)
        if ok.sum() > 10:
            out_[i] = np.interp(xs_mm, cols[order][ok], row[ok], left=np.nan, right=np.nan)
    return out_


def ncc(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 500:
        return -1, ok.sum()
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float(x @ y / np.sqrt((x @ x) * (y @ y))), int(ok.sum())


if __name__ == "__main__":
    key = sys.argv[2] if len(sys.argv) > 2 else "connector/OK/nominal/-/exp_20250812_152200"
    L1, P1, m1 = tile("camera_1", key)
    a1 = BELT_MM / ((m1["edge_fall_px"] - m1["edge_rise_px"]) / RES)  # mm per X unit
    ref = to_mm_grid(L1, P1, lambda c: (c - m1["edge_rise_px"]) / RES * a1, (-5, BELT_MM + 5))
    np.save(out / "tile_ref.npy", ref)
    for cam in ("camera_0", "camera_2"):
        L, P, m = tile(cam, key)
        np.save(out / f"tile_{cam}.npy", L)
        best = (-2, None)
        for mirror in (1, -1):
            anchor = m["edge_fall_px"] if mirror == 1 else m["edge_rise_px"]
            # anchor edge assumed to be at x = 103 mm (mirror=1) or 0 (mirror=-1)? try both.
            for anchor_mm in (0.0, BELT_MM):
                for s in np.linspace(60, 260, 201):  # mm per X unit

                    def f(c, s=s, a_mm=anchor_mm, mi=mirror, a=anchor):
                        return a_mm + mi * (c - a) / RES * s

                    g = to_mm_grid(L, P, f, (-5, BELT_MM + 5))
                    for sh in range(0, g.shape[0], 2):
                        sc, n = ncc(ref, np.roll(g, sh, axis=0))
                        if sc > best[0]:
                            best = (sc, (mirror, anchor_mm, s, sh, n))
        sc, (mirror, anchor_mm, s, sh, n) = best
        print(
            f"{cam}: best NCC {sc:.3f} at s = {s:.1f} mm/unit, mirror {mirror}, "
            f"anchor edge at {anchor_mm} mm, "
            f"phase {sh / MM_PX:.1f} mm, overlap {n} px"
        )
        if m["edge_fall_px"] - m["edge_rise_px"] > 0:
            s_width = BELT_MM / ((m["edge_fall_px"] - m["edge_rise_px"]) / RES)
            print(f"   (width-based s for comparison: {s_width:.1f})")
