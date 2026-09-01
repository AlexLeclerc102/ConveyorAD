#!/usr/bin/env python3
"""Fix the wrong ``width``/``height`` metadata in ``annotations.json``.

60 of the 138 camera views declare a stale square crop size (719² / 566² / 1035²)
instead of the real 2456×1842. Only the metadata is wrong — the polygon coordinates
are already in full-image space. This script verifies that claim per view by
rasterising the object polygons against ``{frame}_bg.png`` and only rewrites the
metadata when the alignment holds.

Usage::

    uv run python scripts/repair_annotation_coords.py --root ~/buawei/conveyorad_data
    uv run python scripts/repair_annotation_coords.py --root ... --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import COCO_CATEGORY_OBJECT, NATIVE_SIZE, index_dataset  # noqa: E402


def rasterize(segmentation: list[list[float]], size: tuple[int, int]) -> np.ndarray:
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for poly in segmentation:
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        if len(pts) >= 3:
            draw.polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(canvas) > 0


def view_alignment(view) -> float | None:
    """Median IoU between the object polygons and ``{frame}_bg.png``. None if no data."""
    ann = view.load_annotations()
    names = {img["id"]: img["file_name"] for img in ann["images"]}
    ious = []
    for a in ann["annotations"]:
        if a.get("category_id") != COCO_CATEGORY_OBJECT:
            continue
        name = names.get(a["image_id"])
        if name is None:
            continue
        bg = view.root / name.replace(".jpg", "_bg.png")
        if not bg.exists():
            continue
        mask = np.asarray(Image.open(bg)) > 0
        if not mask.any():
            continue  # empty object mask; nothing to align against
        pred = rasterize(a.get("segmentation") or [], NATIVE_SIZE)
        union = (pred | mask).sum()
        if union:
            ious.append((pred & mask).sum() / union)
    return float(np.median(ious)) if ious else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="~/buawei/conveyorad_data")
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    ap.add_argument("--min-iou", type=float, default=0.9)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    repaired = skipped = 0

    for passage in index_dataset(root):
        for _, view in sorted(passage.views.items()):
            if not view.has_stale_coordinates():
                continue
            rel = view.root.relative_to(root)
            iou = view_alignment(view)
            if iou is None or iou < args.min_iou:
                print(f"SKIP  {rel}  declared={view.declared_size}  median IoU={iou}")
                skipped += 1
                continue

            print(f"FIX   {rel}  declared={view.declared_size} -> {NATIVE_SIZE}  IoU={iou:.4f}")
            repaired += 1
            if not args.apply:
                continue
            path = view.annotations_path
            if not args.no_backup:
                backup = path.with_suffix(".json.bak")
                if not backup.exists():
                    shutil.copy2(path, backup)
            ann = json.loads(path.read_text())
            for img in ann["images"]:
                img["width"], img["height"] = NATIVE_SIZE
            path.write_text(json.dumps(ann))

    mode = "applied" if args.apply else "dry run — rerun with --apply"
    print(f"\n{repaired} views repaired, {skipped} skipped ({mode})")
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
