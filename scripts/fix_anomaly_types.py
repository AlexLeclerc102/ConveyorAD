"""Relabel the four mislabelled anomaly tracks (README §6 item 4, §6.1).

Each fix rewrites the one-hot type attributes of a whole track inside a single camera
view. Every fix is verified against the exact instance counts observed at the time of the
audit and refuses to run if the file no longer matches, so this script is idempotent and
safe to re-run.

Usage::

    uv run python scripts/fix_anomaly_types.py --root ~/work/conveyorad_data
    uv run python scripts/fix_anomaly_types.py --root ~/work/conveyorad_data --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import COCO_CATEGORY_ANOMALY, anomaly_types_of, default_data_root

UNTYPED = None


def _shown(counts: dict) -> dict:
    """A type counter with ``None`` spelled out, ordered for a stable printout."""
    return {("untyped" if k is None else k): v for k, v in sorted(counts.items(), key=str)}


#: view -> (remap, expected instance counts before the fix, why)
#: ``remap`` maps the current type (or ``UNTYPED``) to the corrected type. Types absent
#: from ``remap`` are left untouched.
FIXES: dict[str, tuple[dict, dict, str]] = {
    "connector/NOK/with_background_objects/3/exp_20250812_154044/camera_0": (
        {1: 4, 2: 3},
        {1: 22, 2: 22},
        "part 3: track at x=0.14 is type 4, track at x=0.37 is type 3 in every other passage",
    ),
    "connector/NOK/with_background_objects/3/exp_20250812_154044/camera_1": (
        {1: 3, 2: 4},
        {1: 28, 2: 28},
        "part 3: same two defects, but the annotator swapped the ids between cam_0 and cam_1",
    ),
    "connector/NOK/nominal/4/exp_20250812_151522/camera_0": (
        {3: 2},
        {3: 23, 4: 23},
        (
            "part 4: the other 17 views of this part all carry {2, 4}; the track sits "
            "where type 2 sits"
        ),
    ),
    "connector/NOK/nominal/1/exp_20250812_152819/camera_0": (
        {UNTYPED: 7},
        {UNTYPED: 25, 5: 25},
        (
            "part 1: untyped track, median polygon area 855 px matches type 7 (~700) "
            "not type 5 (~8250)"
        ),
    ),
    "connector/NOK/closed_shutter/4/exp_20250812_154421/camera_0": (
        {UNTYPED: 2},
        {UNTYPED: 1, 2: 24, 4: 25},
        "part 4: attribute dropped on a single frame of an otherwise correct type-2 track",
    ),
}


def current_type(annotation: dict) -> int | None:
    types = anomaly_types_of(annotation)
    return min(types) if types else UNTYPED


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    fixed = failed = 0

    for rel, (remap, expected, reason) in FIXES.items():
        path = root / rel / "annotations.json"
        print(f"\n{rel}")
        print(f"  reason: {reason}")
        if not path.exists():
            print("  ERROR: annotations.json not found")
            failed += 1
            continue

        ann = json.loads(path.read_text())
        anomalies = [a for a in ann["annotations"] if a.get("category_id") == COCO_CATEGORY_ANOMALY]
        before = Counter(current_type(a) for a in anomalies)

        if dict(before) != expected:
            print(f"  SKIP: instance counts changed. expected {expected}, found {dict(before)}")
            print("        (already fixed, or the annotations were edited since the audit)")
            failed += 1
            continue

        changed = 0
        for a in anomalies:
            old = current_type(a)
            if old not in remap:
                continue
            new = remap[old]
            attrs = a.setdefault("attributes", {})
            if old is not UNTYPED:
                attrs[str(old)] = False
            attrs[str(new)] = True
            changed += 1

        after = Counter(current_type(a) for a in anomalies)
        shown_before, shown_after = _shown(before), _shown(after)
        print(f"  {shown_before}  ->  {shown_after}   ({changed} instances)")
        fixed += 1

        if args.apply:
            if not args.no_backup:
                backup = path.with_suffix(".json.pretypefix.bak")
                if not backup.exists():
                    shutil.copy2(path, backup)
            path.write_text(json.dumps(ann))

    mode = "applied" if args.apply else "dry run — rerun with --apply"
    print(f"\n{fixed} views fixed, {failed} skipped ({mode})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
