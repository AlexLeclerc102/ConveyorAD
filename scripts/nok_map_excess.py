"""Where on the part does a defective part's extra score sit when its defect is out of view?

Tests 2 and 3 of the follow-up. Each stored map is resampled into the object's own frame
(``position_zscore_cv.frames_of``: mask centroid and principal axes, 40 x 40 cells over
+-2 SD). Per fold and camera, the mean map of the frames of OK passages is subtracted from
the mean map of the NOK frames whose defect is not annotated (k = 0), cell by cell. The
excess is then folded on the two axes (the sign of an axis is not a physical end of the
part) and read as a profile along the long axis: uniform excess means the whole part
scores higher; excess at |u| > 1.2 means the ends (screws and brackets) carry it.

Only frames whose part is whole in the image have an object frame.

    uv run python scripts/nok_map_excess.py --method dinomaly --split one_class_nominal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from position_zscore_cv import frames_of  # noqa: E402

from conveyorad.index import default_data_root, index_dataset  # noqa: E402

GRID = 40
CAMS = ["camera_0", "camera_1", "camera_2"]
OUT = Path("outputs/brightness")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="dinomaly")
    ap.add_argument("--split", default="one_class_nominal")
    args = ap.parse_args()

    by_id = {}
    for p in index_dataset(default_data_root()):
        for cam, v in p.views.items():
            for f in v.frames:
                by_id[f"{p.key}/{cam}/{f.image.stem}"] = f

    centres = (np.arange(GRID) + 0.5) / GRID * 4.0 - 2.0
    U = np.abs(centres)[:, None] * np.ones(GRID)[None, :]  # cells indexed [u, v]
    bins = [0, 0.4, 0.8, 1.2, 1.6, 2.0]
    results = {}
    for cam in CAMS:
        diffs, oks, n_ok, n_k0 = [], [], 0, 0
        per_part = {}
        for fold in range(4):
            d = Path("outputs/runs") / args.method / f"{args.split}_fold{fold}" / "per-camera" / cam / "predictions"
            recs = [r for r in frames_of(d, by_id, GRID) if r["cells"] is not None]
            ok = np.array([r["cells"] for r in recs if r["passage_y"] == 0]).reshape(-1, GRID, GRID)
            k0 = [r for r in recs if r["passage_y"] == 1 and r["y"] == 0]
            k0c = np.array([r["cells"] for r in k0]).reshape(-1, GRID, GRID)
            n_ok, n_k0 = n_ok + len(ok), n_k0 + len(k0c)
            ok_mean = np.nanmean(ok, 0)
            diffs.append(np.nanmean(k0c, 0) - ok_mean)
            oks.append(ok_mean)
            for r, c in zip(k0, k0c):
                part = r["passage"].split("/")[3]
                per_part.setdefault(part, []).append(c - ok_mean)
        diff, okm = np.nanmean(diffs, 0), np.nanmean(oks, 0)
        valid = np.isfinite(diff) & np.isfinite(okm)
        prof = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = valid & (U >= lo) & (U < hi)
            prof.append((np.nanmean(diff[sel]), np.nanmean(okm[sel])))
        results[cam] = (prof, n_ok, n_k0)
        np.save(OUT / f"map_excess_{args.method}_{cam}.npy", diff)
        print(f"\n{cam}: {n_ok} OK frames, {n_k0} NOK k=0 frames (whole part in view, 4 folds)")
        print("  |u| band (SD)   OK mean map   NOK k=0 excess   excess / OK")
        for (lo, hi), (ex, base) in zip(zip(bins[:-1], bins[1:]), prof):
            print(f"  {lo:.1f}-{hi:.1f}          {base:.4f}        {ex:+.4f}         {ex / base:+.0%}")
        print("  per part, mean excess over the object (centre |u|<0.8 / ends |u|>1.2):")
        for part, cs in sorted(per_part.items()):
            m = np.nanmean(np.array(cs), 0)
            c_, e_ = np.nanmean(m[valid & (U < 0.8)]), np.nanmean(m[valid & (U > 1.2)])
            print(f"    part {part}: n={len(cs):3d}  centre {c_:+.4f}  ends {e_:+.4f}")


if __name__ == "__main__":
    main()
