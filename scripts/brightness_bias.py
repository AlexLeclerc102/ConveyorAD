"""Brightness of every frame, inside the object mask and on the belt around it.

Writes one row per frame (passage, camera, frame, OK/NOK, condition, recording time, mean
RGB inside the object mask, mean RGB of the belt ring around it) to
``outputs/brightness/frames.csv``. The belt ring is the dilated object mask minus the mask:
it sees the same ambient light as the part, so if NOK passages are darker on the belt too
the cause is the light at recording time, and if only the part is darker it is the parts.

    uv run python scripts/brightness_bias.py
"""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

DATA = Path("/home/alexandreleclerc/work/conveyorad_data")
OUT = Path("outputs/brightness")
SCALE = 4  # JPEG draft decode at 1/4 resolution
RING = 12  # belt ring width, in downscaled pixels (~48 native px)


def measure(jpg: Path):
    mask_path = jpg.with_name(jpg.stem + "_bg.png")
    if not mask_path.exists():
        return None
    im = Image.open(jpg)
    im.draft("RGB", (im.width // SCALE, im.height // SCALE))
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    mask = Image.open(mask_path).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
    mask = np.asarray(mask) > 0
    if mask.ndim == 3:
        mask = mask.any(axis=2)
    if mask.sum() < 50:
        return None
    ring = binary_dilation(mask, iterations=RING) & ~mask
    # connector/NOK/condition/part/exp_.../camera/stem.jpg, or connector/OK/condition/exp_.../...
    rel = jpg.relative_to(DATA).parts
    if rel[1] == "OK":
        _, label, condition, passage, camera, _ = rel
        part, key = "", rel[:4]
    else:
        _, label, condition, part, passage, camera, _ = rel
        key = rel[:5]
    obj, belt = rgb[mask].mean(axis=0), rgb[ring].mean(axis=0)
    defect_path = jpg.with_suffix(".png")  # binary defect mask, NOK passages only
    defect_px = 0
    if defect_path.exists():
        defect_px = int((np.asarray(Image.open(defect_path)) > 0).sum())
    return {
        "passage": "/".join(key), "label": label, "condition": condition, "part": part,
        "time": passage.split("_")[-1], "camera": camera, "frame": int(jpg.stem),
        "obj_r": obj[0], "obj_g": obj[1], "obj_b": obj[2],
        "belt_r": belt[0], "belt_g": belt[1], "belt_b": belt[2],
        "obj_frac": float(mask.mean()), "defect_px": defect_px,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jpgs = sorted(DATA.glob("connector/NOK/*/*/exp_*/camera_*/*.jpg")) + sorted(
        DATA.glob("connector/OK/*/exp_*/camera_*/*.jpg")
    )
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(measure, jpgs, chunksize=32) if r is not None]
    with (OUT / "frames.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames -> {OUT / 'frames.csv'}")


if __name__ == "__main__":
    main()
