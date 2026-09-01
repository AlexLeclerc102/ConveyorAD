#!/usr/bin/env python3
"""Build a frame-level manifest of the ConveyorAD dataset.

Writes a JSON manifest used by the dashboard and by the split definitions.
Reading every mask is slow (~5 min over the full dataset), so pixel statistics
are opt-in via ``--with-pixels``.

Usage::

    uv run python scripts/build_manifest.py --root ~/buawei/conveyorad_data \
        --out manifest.json --with-pixels
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (  # noqa: E402
    COCO_CATEGORY_ANOMALY,
    NATIVE_SIZE,
    anomaly_types_of,
    index_dataset,
)


def _pixel_stats(frame) -> dict:
    import numpy as np
    from PIL import Image

    out = {}
    obj = np.asarray(Image.open(frame.object_mask))
    out["object_px"] = int((obj > 0).sum())
    if frame.anomaly_mask is not None:
        anom = np.asarray(Image.open(frame.anomaly_mask))
        out["anomaly_px"] = int((anom > 0).sum())
        out["anomaly_values"] = sorted(int(v) for v in np.unique(anom))
    else:
        out["anomaly_px"] = 0
        out["anomaly_values"] = []
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="~/buawei/conveyorad_data")
    ap.add_argument("--out", default="manifest.json")
    ap.add_argument("--with-pixels", action="store_true", help="decode every mask (slow)")
    args = ap.parse_args()

    passages = index_dataset(args.root)
    root = Path(args.root).expanduser()

    records = []
    for passage in passages:
        for camera_id, view in sorted(passage.views.items()):
            ann = view.load_annotations()
            images = {img["id"]: img["file_name"] for img in ann["images"]}
            per_file_types: dict[str, Counter] = {}
            for a in ann["annotations"]:
                if a.get("category_id") != COCO_CATEGORY_ANOMALY:
                    continue
                fname = images.get(a["image_id"])
                if fname is None:
                    continue
                bucket = per_file_types.setdefault(fname, Counter())
                types = anomaly_types_of(a)
                for t in types or {0}:  # 0 == unlabelled instance
                    bucket[t] += 1

            declared = view.declared_size
            stale = declared not in (None, NATIVE_SIZE)
            for frame in view.frames:
                rec = {
                    "item": passage.item,
                    "label": passage.label,
                    "type": passage.passage_type,
                    "part_id": passage.part_id,
                    "passage_id": passage.passage_id,
                    "camera_id": camera_id,
                    "frame": frame.frame_index,
                    "image": str(frame.image.relative_to(root)),
                    "object_mask": str(frame.object_mask.relative_to(root)),
                    "anomaly_mask": (
                        str(frame.anomaly_mask.relative_to(root)) if frame.anomaly_mask else None
                    ),
                    "overlay": str(frame.overlay.relative_to(root)) if frame.overlay else None,
                    "anomaly_types": sorted(per_file_types.get(frame.image.name, {})),
                    "n_anomaly_instances": sum(per_file_types.get(frame.image.name, {}).values()),
                    "bad_size_metadata": stale,
                }
                if args.with_pixels:
                    rec.update(_pixel_stats(frame))
                records.append(rec)

    Path(args.out).write_text(json.dumps(records))
    print(f"{len(records)} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
