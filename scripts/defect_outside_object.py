"""How much of each defect falls outside the reference object mask (README §6.3).

    uv run python scripts/defect_outside_object.py
    uv run python scripts/defect_outside_object.py --workers 16 --list-collapsed

For every frame with an anomaly mask, splits the anomaly pixels by defect class (from
``{frame}_type.png``) and counts those outside ``{frame}_bg.png``, per camera, over the whole
dataset and over the test groups alone. Also lists frames whose object mask has collapsed to
a handful of pixels while a defect is annotated — the part is in view, so the mask is wrong
rather than empty.

Offline and CPU-only; a few minutes over the full dataset.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS, DEFECT_CLASSES, PART_GROUPS, default_data_root, index_dataset
from conveyorad.splits import load_split

#: An object mask this small on a frame that carries a defect has collapsed: the smallest
#: legitimate one (a part entering the field of view) is thousands of pixels.
COLLAPSED_MASK_PIXELS = 100


def _gray(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    return arr[..., 0] if arr.ndim == 3 else arr


def _measure(job: tuple) -> list[tuple]:
    frame, camera, in_test = job
    anomaly = _gray(frame.anomaly_mask) > 0
    obj = _gray(frame.object_mask) > 0
    typed = (
        _gray(frame.typed_anomaly_mask)
        if frame.typed_anomaly_mask is not None
        else np.zeros(anomaly.shape, np.uint8)
    )
    rows = []
    for type_id in np.unique(typed[anomaly]):
        pixels = anomaly & (typed == type_id)
        rows.append(
            (
                DEFECT_CLASSES.get(int(type_id), "untyped"),
                camera,
                in_test,
                int(pixels.sum()),
                int((pixels & ~obj).sum()),
                int(obj.sum()),
                str(frame.image),
            )
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument("--split", default="one_class_nominal", help="whose test groups to use")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list-collapsed", action="store_true")
    args = parser.parse_args()

    test_groups = set(load_split(args.split, root=args.root).test_groups)
    jobs = [
        (frame, camera, PART_GROUPS[passage.part_id] in test_groups)
        for passage in index_dataset(args.root)
        if passage.part_id is not None
        for camera, view in passage.views.items()
        for frame in view.frames
        if frame.anomaly_mask is not None
    ]
    print(f"{len(jobs)} frames with an anomaly mask\n")

    totals: dict[tuple[str, str, bool], list[int]] = defaultdict(lambda: [0, 0])
    collapsed: set[tuple[int, str]] = set()
    with ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(_measure, jobs, chunksize=16):
            for cls, camera, in_test, pixels, outside, object_pixels, image in rows:
                totals[(cls, camera, in_test)][0] += pixels
                totals[(cls, camera, in_test)][1] += outside
                if object_pixels < COLLAPSED_MASK_PIXELS:
                    collapsed.add((object_pixels, image))

    def fraction(cls: str, camera: str, subsets: tuple[bool, ...]) -> str:
        pixels = sum(totals[(cls, camera, s)][0] for s in subsets)
        outside = sum(totals[(cls, camera, s)][1] for s in subsets)
        return "–" if not pixels else f"{outside / pixels:.2%}"

    classes = sorted({cls for cls, _, _ in totals})
    print("| class | " + " | ".join(CAMERAS) + " | test only (" + " / ".join(CAMERAS) + ") |")
    print("|---|" + "---:|" * (len(CAMERAS) + 1))
    for cls in classes:
        everything = " | ".join(fraction(cls, c, (False, True)) for c in CAMERAS)
        test = " / ".join(fraction(cls, c, (True,)) for c in CAMERAS)
        print(f"| {cls} | {everything} | {test} |")

    print(
        f"\n{len(collapsed)} frames carry a defect on an object mask under "
        f"{COLLAPSED_MASK_PIXELS} px"
    )
    if args.list_collapsed:
        for object_pixels, image in sorted(collapsed, key=lambda c: c[1]):
            print(f"  {object_pixels:>3} px  {image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
