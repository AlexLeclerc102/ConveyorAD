"""Split part 8's conflated type `8` into the pen stripe (8) and the two dots (6).

Parts 7 and 8 are the same physical connector (README §6.2): part 7 carries a black pen
stripe, part 8 carries that same stripe *plus* two dots added on the top face. Both were
annotated as type `8`, so the id covers two visually distinct defects.

The two populations are separated by polygon area with a wide empty band between them:

===========  ==================  ==================
Camera       dots (max area)     stripe (min area)
===========  ==================  ==================
``camera_0``  459                1181
``camera_1``  290                *stripe not visible from this camera*
``camera_2``  778                1921
===========  ==================  ==================

so any threshold in [778, 1181] separates them. The script asserts that the band really
is empty before touching anything, and refuses to run otherwise.

Usage::

    uv run python scripts/relabel_part8_dots.py --root ~/work/conveyorad_data
    uv run python scripts/relabel_part8_dots.py --root ~/work/conveyorad_data --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (
    COCO_CATEGORY_ANOMALY,
    anomaly_types_of,
    default_data_root,
    index_dataset,
)

PART = "8"
STRIPE_TYPE = 8
DOT_TYPE = 6
#: Any threshold inside the empty band separates the two populations.
THRESHOLD = 950.0
EMPTY_BAND = (778.0, 1181.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    views = [
        (p, cam, v)
        for p in index_dataset(root)
        if p.part_id == PART
        for cam, v in sorted(p.views.items())
    ]
    if not views:
        print(f"no part {PART} found under {root}")
        return 1

    # --- preconditions -----------------------------------------------------------
    in_band = []
    already_split = 0
    for _, _cam, view in views:
        for a in view.load_annotations()["annotations"]:
            if a.get("category_id") != COCO_CATEGORY_ANOMALY:
                continue
            if DOT_TYPE in anomaly_types_of(a):
                already_split += 1
            if EMPTY_BAND[0] < a["area"] < EMPTY_BAND[1]:
                in_band.append(f"{view.root.relative_to(root)} area={a['area']:.0f}")

    if already_split:
        print(f"SKIP: {already_split} instances already carry type {DOT_TYPE} — already applied")
        return 0
    if in_band:
        print(
            f"ABORT: {len(in_band)} instances fall inside the supposedly empty band "
            f"{EMPTY_BAND}; the area separation no longer holds:"
        )
        for item in in_band[:10]:
            print(f"  - {item}")
        return 1

    # --- relabel -----------------------------------------------------------------
    totals: Counter[str] = Counter()
    # keyed by (camera-view path, frame file name) — frame names repeat across passages
    per_frame: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for _, _cam, view in views:
        ann = json.loads(view.annotations_path.read_text())
        names = {img["id"]: img["file_name"] for img in ann["images"]}
        changed = 0
        for a in ann["annotations"]:
            if a.get("category_id") != COCO_CATEGORY_ANOMALY:
                continue
            is_dot = a["area"] < THRESHOLD
            key = "dots" if is_dot else "stripe"
            totals[key] += 1
            per_frame[(str(view.root), names[a["image_id"]])][key] += 1
            if is_dot:
                attrs = a.setdefault("attributes", {})
                attrs[str(STRIPE_TYPE)] = False
                attrs[str(DOT_TYPE)] = True
                changed += 1
        print(f"  {view.root.relative_to(root)}: {changed} instances 8 -> {DOT_TYPE}")
        if args.apply:
            path = view.annotations_path
            if not args.no_backup:
                backup = path.with_suffix(".json.predotsplit.bak")
                if not backup.exists():
                    shutil.copy2(path, backup)
            path.write_text(json.dumps(ann))

    multi = [k for k, c in per_frame.items() if c["stripe"] > 1]
    print(
        f"\ntype {DOT_TYPE} (dots): {totals['dots']}   type {STRIPE_TYPE} (stripe): "
        f"{totals['stripe']}"
    )
    print(f"frames with more than one stripe instance: {len(multi)} (expected 0)")
    print("applied" if args.apply else "dry run — rerun with --apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
