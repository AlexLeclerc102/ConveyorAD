"""What else differs between the OK and NOK connectors? Pose and surface, per frame.

Tests 1 and 4 of the "defective parts score high off their defect" follow-up:

* **Surface (1).** Inside the object mask, beyond the mean brightness: luma contrast (SD),
  saturation and hue (HSV), share of specular highlights, and fine texture (variance of the
  Laplacian inside the eroded mask). The same statistics are taken after dividing out each
  passage's mean colour, so a darker plastic alone cannot carry them.
* **Pose (4).** From the mask: in-image angle of the long axis (mod 180 deg), centroid,
  apparent area, elongation (SD ratio of the principal axes). Frames whose mask touches the
  image border are left out of the pose statistics.

One row per frame -> ``outputs/brightness/part_features.csv``; a summary per camera
(nominal passages, per-passage medians, OK vs NOK) is printed. Frames that show the defect
are kept out of the summary so the defect itself cannot carry a statistic.

    uv run python scripts/nok_part_features.py
"""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, laplace
from sklearn.metrics import roc_auc_score

DATA = Path("/home/alexandreleclerc/work/conveyorad_data")
OUT = Path("outputs/brightness")
SCALE = 4


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mx, mn = rgb.max(-1), rgb.min(-1)
    v = mx
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    return h, s, v


def measure(jpg: Path):
    mask_path = jpg.with_name(jpg.stem + "_bg.png")
    if not mask_path.exists():
        return None
    im = Image.open(jpg)
    im.draft("RGB", (im.width // SCALE, im.height // SCALE))
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    m = Image.open(mask_path).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
    mask = np.asarray(m) > 0
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    if mask.sum() < 200:
        return None
    rel = jpg.relative_to(DATA).parts
    if rel[1] == "OK":
        _, label, condition, passage, camera, _ = rel
        part, key = "", "/".join(rel[:4])
    else:
        _, label, condition, part, passage, camera, _ = rel
        key = "/".join(rel[:5])
    defect_path = jpg.with_suffix(".png")
    shows_defect = defect_path.exists() and bool((np.asarray(Image.open(defect_path)) > 0).any())

    px = rgb[mask]
    luma = px @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    h, s, _ = rgb_to_hsv(px / 255.0)
    norm = px / px.mean(0, keepdims=True)  # passage colour divided out, frame by frame
    nluma = norm @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    inner = binary_erosion(mask, iterations=3)
    lap = laplace(gray)[inner] if inner.sum() > 50 else np.array([np.nan])
    hue_angle = np.angle(np.exp(2j * np.pi * h).mean()) / (2 * np.pi) % 1

    row = {
        "passage": key, "label": label, "condition": condition, "part": part, "camera": camera,
        "frame": int(jpg.stem), "shows_defect": int(shows_defect),
        "luma_mean": float(luma.mean()), "luma_sd": float(luma.std()),
        "luma_cv": float(luma.std() / max(luma.mean(), 1e-6)),
        "norm_luma_sd": float(nluma.std()),
        "sat_mean": float(s.mean()), "hue_mean": float(hue_angle),
        "highlight": float((luma > 220).mean()),
        "lap_var": float(lap.var()), "lap_var_norm": float(lap.var() / max(luma.mean(), 1e-6) ** 2),
    }
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    whole = ys.min() > 0 and xs.min() > 0 and ys.max() < H - 1 and xs.max() < W - 1
    row["whole"] = int(whole)
    if whole:
        pts = np.c_[xs, ys].astype(float)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T))
        major = evec[:, np.argmax(ev)]
        row.update({
            "angle": float(np.degrees(np.arctan2(major[1], major[0])) % 180),
            "cx": float(c[0] / W), "cy": float(c[1] / H),
            "area": float(mask.mean()), "elong": float(np.sqrt(ev.max() / max(ev.min(), 1e-9))),
        })
    return row


def summarise(d: pd.DataFrame) -> None:
    feats_surface = ["luma_mean", "luma_sd", "luma_cv", "norm_luma_sd", "sat_mean", "hue_mean",
                     "highlight", "lap_var", "lap_var_norm"]
    feats_pose = ["angle_dev", "cx", "cy", "area", "elong"]
    d = d[(d.condition == "nominal") & (d.shows_defect == 0)].copy()
    # angle: distance to the OK median angle of that camera, folded on 180 deg
    d["angle_dev"] = np.nan
    for cam, g in d.groupby("camera"):
        ref = np.degrees(np.angle(np.exp(2j * np.radians(g[g.label == "OK"].angle.dropna())).mean()) / 2) % 180
        dev = np.abs((g.angle - ref + 90) % 180 - 90)
        d.loc[g.index, "angle_dev"] = dev
    per = d.groupby(["passage", "camera", "label"])[feats_surface + feats_pose].median().reset_index()
    per["y"] = (per.label == "NOK").astype(int)
    print("AUROC of each statistic for NOK vs OK, nominal passages, per-passage medians,")
    print("frames showing the defect excluded (0.5 = no separation; <0.5 = NOK lower)\n")
    for group, feats in (("surface", feats_surface), ("pose", feats_pose)):
        print(f"-- {group}")
        lines = []
        for f in feats:
            vals = []
            for cam, g in per.groupby("camera"):
                g = g.dropna(subset=[f])
                if g.y.nunique() < 2:
                    vals.append("  n/a")
                    continue
                a = roc_auc_score(g.y, g[f])
                ok, nok = g[g.y == 0][f].median(), g[g.y == 1][f].median()
                vals.append(f"{a:5.2f} (OK {ok:.3g} / NOK {nok:.3g})")
            lines.append(f"{f:14s} " + " | ".join(vals))
        print("               camera_0                      | camera_1                      | camera_2")
        print("\n".join(lines) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jpgs = sorted(DATA.glob("connector/NOK/*/*/exp_*/camera_*/*.jpg")) + sorted(
        DATA.glob("connector/OK/*/exp_*/camera_*/*.jpg")
    )
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(measure, jpgs, chunksize=32) if r is not None]
    cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with (OUT / "part_features.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames -> {OUT / 'part_features.csv'}\n")
    summarise(pd.read_csv(OUT / "part_features.csv"))


if __name__ == "__main__":
    main()
