#!/usr/bin/env python3
"""Rasterise the anomaly polygons into per-pixel *type* masks.

The shipped ``{frame}.png`` masks are binary (0 / 100). This script renders
``annotations.json`` into ``{frame}{suffix}.png`` where the pixel value is the anomaly
type id (1-8), 0 = normal, and 255 = an anomaly instance carrying no type attribute.

Overlapping instances resolve to the lowest type id, so the output is deterministic.

Usage::

    uv run python scripts/rasterize_typed_masks.py --root ~/buawei/conveyorad_data --apply
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (  # noqa: E402
    COCO_CATEGORY_ANOMALY,
    NATIVE_SIZE,
    anomaly_types_of,
    index_dataset,
)

UNTYPED_VALUE = 255


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="~/buawei/conveyorad_data")
    ap.add_argument("--out-suffix", default="_type")
    ap.add_argument("--apply", action="store_true", help="write files (default: dry run)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    written = 0
    disagree = 0
    value_hist: Counter[int] = Counter()

    for passage in index_dataset(root):
        if passage.label != "NOK":
            continue  # OK passages have no anomaly polygons
        for _, view in sorted(passage.views.items()):
            ann = view.load_annotations()
            names = {img["id"]: img["file_name"] for img in ann["images"]}
            by_file: dict[str, list[dict]] = {}
            for a in ann["annotations"]:
                if a.get("category_id") == COCO_CATEGORY_ANOMALY:
                    name = names.get(a["image_id"])
                    if name:
                        by_file.setdefault(name, []).append(a)

            for frame in view.frames:
                out_path = view.root / f"{frame.stem}{args.out_suffix}.png"
                canvas = Image.new("L", NATIVE_SIZE, 0)
                draw = ImageDraw.Draw(canvas)
                # Lowest type id last so it wins on overlap.
                instances = sorted(
                    by_file.get(frame.image.name, []),
                    key=lambda a: -min(anomaly_types_of(a) or {UNTYPED_VALUE}),
                )
                for a in instances:
                    types = anomaly_types_of(a)
                    value = min(types) if types else UNTYPED_VALUE
                    for poly in a.get("segmentation") or []:
                        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
                        if len(pts) >= 3:
                            draw.polygon([tuple(p) for p in pts], fill=value)

                arr = np.asarray(canvas)
                for v in np.unique(arr):
                    value_hist[int(v)] += 1

                # Sanity check against the shipped binary mask.
                if frame.anomaly_mask is not None:
                    binary = np.asarray(Image.open(frame.anomaly_mask)) > 0
                    typed = arr > 0
                    union = (binary | typed).sum()
                    if union and (binary & typed).sum() / union < 0.9:
                        disagree += 1

                if args.apply and (args.overwrite or not out_path.exists()):
                    canvas.save(out_path, optimize=True)
                    written += 1

    print(f"pixel values seen (frames containing each): {dict(sorted(value_hist.items()))}")
    print(f"frames disagreeing with the shipped binary mask (IoU < 0.9): {disagree}")
    print(f"{written} files written" if args.apply else "dry run — rerun with --apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
