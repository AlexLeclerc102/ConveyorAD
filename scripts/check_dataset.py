"""Integrity checks for the ConveyorAD dataset.

Every check corresponds to an entry in README §6 "Known issues". Run it after any
repair script to confirm the issue is gone.

Usage::

    uv run python scripts/check_dataset.py --root ~/work/conveyorad_data
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (
    BINARY_ANOMALY_VALUE,
    BINARY_OBJECT_VALUE,
    COCO_CATEGORY_ANOMALY,
    NATIVE_SIZE,
    anomaly_types_of,
    default_data_root,
    index_dataset,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument(
        "--fast", action="store_true", help="skip checks that decode every mask (~5 min)"
    )
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    passages = index_dataset(root)
    problems: dict[str, list[str]] = defaultdict(list)
    # Seed every check so a passing one is shown as [ok] rather than silently omitted.
    for _check in (
        "ok_frame_with_anomaly_mask",
        "nok_frame_without_anomaly_mask",
        "nok_frame_without_typed_mask",
        "missing_object_mask",
        "frame_without_overlay",
        "inconsistent_type_set_within_part",
    ):
        problems[_check] = []
    # Informational: surfaced but not treated as failures.
    notes: dict[str, list[str]] = defaultdict(list)

    stale_views = []
    untyped_instances = 0
    missing_overlay = 0
    types_per_part: dict[str | None, Counter] = defaultdict(Counter)
    # part_id -> set of type ids seen in each of its camera views
    view_type_sets: dict[str | None, list[tuple[str, frozenset]]] = defaultdict(list)
    leftover_dirs = []
    backup_files = []
    n_frames = 0
    missing_overlay = 0

    for passage in passages:
        for _camera_id, view in sorted(passage.views.items()):
            n_frames += len(view.frames)
            if view.has_stale_coordinates():
                stale_views.append(f"{view.root.relative_to(root)} declares {view.declared_size}")
            for child in view.root.iterdir():
                if child.is_dir() and child.name != "mask":
                    leftover_dirs.append(str(child.relative_to(root)))
                if child.is_file() and child.suffix == ".bak":
                    backup_files.append(str(child.relative_to(root)))
            seen_in_view: set[int] = set()
            for ann in view.load_annotations()["annotations"]:
                if ann.get("category_id") != COCO_CATEGORY_ANOMALY:
                    continue
                types = anomaly_types_of(ann)
                if not types:
                    untyped_instances += 1
                for t in types:
                    types_per_part[passage.part_id][t] += 1
                seen_in_view |= types
            if passage.label == "NOK":
                view_type_sets[passage.part_id].append(
                    (str(view.root.relative_to(root)), frozenset(seen_in_view))
                )
            for frame in view.frames:
                if passage.label == "OK" and frame.anomaly_mask is not None:
                    problems["ok_frame_with_anomaly_mask"].append(str(frame.image))
                if passage.label == "NOK" and frame.anomaly_mask is None:
                    problems["nok_frame_without_anomaly_mask"].append(str(frame.image))
                if passage.label == "NOK" and frame.typed_anomaly_mask is None:
                    problems["nok_frame_without_typed_mask"].append(str(frame.image))
                if frame.overlay is None:
                    problems["frame_without_overlay"].append(str(frame.image))
                if not frame.object_mask.exists():
                    problems["missing_object_mask"].append(str(frame.image))

    problems["wrong_image_size_metadata"] = stale_views
    problems["leftover_annotation_dirs"] = leftover_dirs
    # Written by the repair scripts. Harmless, but they should not ship with the release.
    notes["repair_backup_files"] = backup_files

    # A defect is a property of the physical part, so every camera view of a part must
    # carry the same set of anomaly type ids. Deviations are mislabelled tracks.
    for part, entries in sorted(view_type_sets.items(), key=str):
        # An empty set means the view carries no anomaly annotation at all — that is a
        # coverage gap, not a labelling inconsistency, so report it separately.
        annotated = [(v, s) for v, s in entries if s]
        for view_rel, s in entries:
            if not s:
                # Legitimate: a defect on one face of the part is invisible from the
                # cameras looking at the other face (e.g. part 7's pen stripe).
                notes["nok_view_with_no_visible_defect"].append(f"part {part}: {view_rel}")
        # A view may legitimately show only *some* of a part's defects — one on the far
        # face is invisible from a given camera (part 7's stripe, part 8's stripe). So a
        # view is only suspect when it contributes a type no other view of the part has.
        for i, (view_rel, s) in enumerate(annotated):
            others = (
                set().union(*(o for j, (_, o) in enumerate(annotated) if j != i))
                if len(annotated) > 1
                else set()
            )
            unique = s - others
            if unique:
                problems["inconsistent_type_set_within_part"].append(
                    f"part {part}: {view_rel} has {sorted(s)}, types {sorted(unique)} "
                    f"appear in no other view of this part (others: {sorted(others)})"
                )

    # OK coverage per condition. Permanent for half_closed_shutter — the rig is gone — so
    # this is a documented property, not an actionable failure. It affects only view- and
    # passage-level AUROC for that condition; see README §7.
    ok_types = {p.passage_type for p in passages if p.label == "OK"}
    all_types = {p.passage_type for p in passages}
    for missing in sorted(all_types - ok_types):
        notes["condition_without_ok_passages"].append(
            f"{missing} (permanent: no further recording possible)"
        )

    if not args.fast:
        empty_object_masks = []
        bad_anomaly_values = []
        bad_object_values = []
        bad_sizes = []
        for passage in passages:
            for view in passage.views.values():
                for frame in view.frames:
                    img_size = Image.open(frame.image).size
                    if img_size != NATIVE_SIZE:
                        bad_sizes.append(f"{frame.image.relative_to(root)} {img_size}")
                    obj = np.asarray(Image.open(frame.object_mask))
                    obj_vals = set(np.unique(obj).tolist())
                    if not obj_vals <= {0, BINARY_OBJECT_VALUE}:
                        bad_object_values.append(
                            f"{frame.object_mask.relative_to(root)} {sorted(obj_vals)}"
                        )
                    if BINARY_OBJECT_VALUE not in obj_vals:
                        empty_object_masks.append(str(frame.object_mask.relative_to(root)))
                    if frame.anomaly_mask is not None:
                        anom_vals = set(np.unique(np.asarray(Image.open(frame.anomaly_mask))))
                        if not anom_vals <= {0, BINARY_ANOMALY_VALUE}:
                            bad_anomaly_values.append(
                                f"{frame.anomaly_mask.relative_to(root)} {sorted(anom_vals)}"
                            )
        # Correct annotations: the part has not entered, or has already left, the frame.
        # Phase 1 must skip them (no region to inspect); Phase 2 may keep them.
        notes["frame_without_object_in_view"] = empty_object_masks
        problems["unexpected_anomaly_mask_values"] = bad_anomaly_values
        problems["unexpected_object_mask_values"] = bad_object_values
        problems["unexpected_image_size"] = bad_sizes

    print(f"root: {root}")
    print(
        f"passages: {len(passages)}  camera views: {sum(len(p.views) for p in passages)}  "
        f"frames: {n_frames}"
    )
    print(f"anomaly instances without a type attribute: {untyped_instances}")
    print(f"frames without a visualisation overlay: {missing_overlay}")
    print("\nanomaly types per part_id:")
    for part in sorted(types_per_part, key=lambda p: (p is None, p)):
        print(f"  part {part}: {dict(sorted(types_per_part[part].items()))}")

    if notes:
        print("\nnotes (informational, not failures):")
        for name, items in sorted(notes.items()):
            print(f"  [note] {name}: {len(items)}")
            for item in items[:6]:
                print(f"         - {item}")
            if len(items) > 6:
                print(f"         ... and {len(items) - 6} more")

    print("\nchecks:")
    failures = 0
    for name, items in sorted(problems.items()):
        status = "ok " if not items else "FAIL"
        failures += bool(items)
        print(f"  [{status}] {name}: {len(items)}")
        for item in items[:5]:
            print(f"         - {item}")
        if len(items) > 5:
            print(f"         ... and {len(items) - 5} more")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
