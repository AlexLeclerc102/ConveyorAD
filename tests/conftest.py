"""A miniature dataset on disk, so the harness is testable without the real 4 629 frames.

It reproduces the parts of the layout the harness actually reads — the OK/NOK asymmetry,
``{frame}.png`` / ``{frame}_bg.png``, ``annotations.json`` with the one-hot type
attributes — at 32x24 px, plus a split JSON over it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (
    BINARY_ANOMALY_VALUE,
    BINARY_OBJECT_VALUE,
    COCO_CATEGORY_ANOMALY,
)

SIZE = (32, 24)  # (width, height)
CAMERAS = ("camera_0", "camera_1", "camera_2")


#: The toy object, ``(row0, row1, col0, col1)``, and the default defect inside it.
OBJECT_BOX = (6, 18, 8, 24)
DEFECT_BOX = (10, 14, 12, 16)
#: A defect straddling the object's top edge: two of its four rows lie outside the object
#: mask, like a terminal slot on the real part's outline (README, Dataset notes).
STRADDLING_DEFECT_BOX = (4, 8, 12, 16)


def _write_view(
    camera_dir: Path,
    *,
    n_frames: int,
    first_index: int,
    defect_type: int | None,
    seed_offset: int | None = None,
    absent_frames: int = 0,
    defect_box: tuple[int, int, int, int] = DEFECT_BOX,
) -> None:
    """Write ``n_frames`` frames; the middle third carries the defect, if any.

    ``absent_frames`` leaves the object mask of the first frames empty, like the real
    passage whose part has not entered the field of view yet. ``seed_offset`` decouples the
    image noise from the stem, so cameras can share frame indices without sharing pixels.
    """
    camera_dir.mkdir(parents=True, exist_ok=True)
    width, height = SIZE
    images, annotations = [], []
    r0, r1, c0, c1 = defect_box
    for i in range(n_frames):
        stem = f"{first_index + i:06d}"
        rng = np.random.default_rng((first_index if seed_offset is None else seed_offset) + i)
        Image.fromarray(rng.integers(0, 60, (height, width, 3), dtype=np.uint8)).save(
            camera_dir / f"{stem}.jpg"
        )

        obj = np.zeros((height, width), np.uint8)
        if i >= absent_frames:
            o0, o1, oc0, oc1 = OBJECT_BOX
            obj[o0:o1, oc0:oc1] = BINARY_OBJECT_VALUE
        Image.fromarray(obj).save(camera_dir / f"{stem}_bg.png")

        images.append({"id": i, "file_name": f"{stem}.jpg", "width": width, "height": height})
        visible = defect_type is not None and n_frames // 3 <= i < 2 * n_frames // 3
        if not visible:
            continue

        anomaly = np.zeros((height, width), np.uint8)
        anomaly[r0:r1, c0:c1] = BINARY_ANOMALY_VALUE
        Image.fromarray(anomaly).save(camera_dir / f"{stem}.png")
        typed = np.zeros((height, width), np.uint8)
        typed[r0:r1, c0:c1] = defect_type
        Image.fromarray(typed).save(camera_dir / f"{stem}_type.png")
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": i,
                "category_id": COCO_CATEGORY_ANOMALY,
                "bbox": [c0, r0, c1 - c0, r1 - r0],
                "area": (c1 - c0) * (r1 - r0),
                "attributes": {str(defect_type): True, "occluded": False},
            }
        )

    (camera_dir / "annotations.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [
                    {"id": 1, "name": "object"},
                    {"id": COCO_CATEGORY_ANOMALY, "name": "anomaly"},
                ],
            }
        )
    )


def _passage(
    root: Path,
    *,
    label: str,
    condition: str,
    part_id: str | None,
    passage_id: str,
    defect_type: int | None,
    n_frames: int = 6,
    blind_camera: str | None = None,
    synchronised: bool = False,
    **view_options,
) -> str:
    """Create one passage and return its :attr:`~conveyorad.index.Passage.key`.

    ``blind_camera`` sees no defect even in a NOK passage — the dataset's defining
    awkwardness (546 such frames in the real test set), so the harness must be exercised
    against it. ``synchronised`` gives the three cameras the same frame indices, as PTP
    does on the real rig; the original toy set keeps them disjoint.
    """
    parts = [root, "connector", label, condition]
    if part_id is not None:
        parts.append(part_id)
    passage_dir = Path(*[str(p) for p in parts]) / passage_id
    for index, camera in enumerate(CAMERAS):
        offset = 100 * (index + 1)
        _write_view(
            passage_dir / camera,
            n_frames=n_frames,
            first_index=100 if synchronised else offset,
            seed_offset=offset,
            defect_type=None if camera == blind_camera else defect_type,
            **view_options,
        )
    return f"connector/{label}/{condition}/{part_id or '-'}/{passage_id}"


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory) -> tuple[Path, Path]:
    """Return ``(dataset_root, splits_dir)`` for a two-condition, four-group toy set."""
    root = tmp_path_factory.mktemp("conveyorad_data")
    splits_dir = tmp_path_factory.mktemp("splits")

    # One line per passage, because the point of this fixture is the differences
    # between the rows. At one argument per line it is 80 lines and they stop being
    # visible, so the formatter is held off over the table.
    # fmt: off
    train_keys = [
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250101_000001", defect_type=None),
        _passage(root, label="NOK", condition="nominal", part_id="1",
                 passage_id="exp_20250101_000002", defect_type=5),
    ]
    val_keys = [
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250101_000003", defect_type=None),
    ]
    test_keys = [
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250101_000004", defect_type=None),
        _passage(root, label="OK", condition="closed_shutter", part_id=None,
                 passage_id="exp_20250101_000005", defect_type=None),
        # Group 2, one camera blind: the appearance-normal frames of a defective part.
        _passage(root, label="NOK", condition="nominal", part_id="2",
                 passage_id="exp_20250101_000006", defect_type=8,
                 blind_camera="camera_2"),
        _passage(root, label="NOK", condition="closed_shutter", part_id="2",
                 passage_id="exp_20250101_000007", defect_type=8),
        # A condition with no OK passages at all, like half_closed_shutter: every camera
        # sees the defect at some point, so the view unit has no negatives, while the
        # frame unit does — the frames before and after the defect crosses the view.
        _passage(root, label="NOK", condition="half_closed_shutter", part_id="3",
                 passage_id="exp_20250101_000008", defect_type=5),
    ]
    # fmt: on

    (splits_dir / "toy.json").write_text(
        json.dumps(
            {
                "name": "toy",
                "description": "synthetic split for the test suite",
                "train_groups": ["1"],
                "test_groups": ["2", "3"],
                "splits": {"train": train_keys, "val": val_keys, "test": test_keys},
            },
            indent=2,
        )
    )
    return root, splits_dir


#: Frames per camera, in the stream dataset's OK passage, with no object in view yet.
ABSENT_FRAMES = 2


@pytest.fixture(scope="session")
def stream_dataset(tmp_path_factory) -> tuple[Path, Path]:
    """``(dataset_root, splits_dir)`` for the Phase 2 and streaming tests.

    What the original toy set lacks, all of it present in the real data: cameras sharing
    PTP frame indices, so arrival order interleaves them; frames with an empty object mask
    at the start of a passage (README, Dataset notes), which Phase 2 keeps and Phase 1 drops; and a
    defect straddling the object's outline, part of it outside the object mask (§6.3).
    """
    root = tmp_path_factory.mktemp("conveyorad_stream")
    splits_dir = tmp_path_factory.mktemp("stream_splits")
    # fmt: off
    train_keys = [
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250102_000001", defect_type=None, synchronised=True),
        _passage(root, label="NOK", condition="nominal", part_id="1",
                 passage_id="exp_20250102_000002", defect_type=5, synchronised=True),
    ]
    val_keys = [
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250102_000003", defect_type=None, synchronised=True),
    ]
    test_keys = [
        _passage(root, label="OK", condition="with_background_objects", part_id=None,
                 passage_id="exp_20250102_000004", defect_type=None, synchronised=True,
                 absent_frames=ABSENT_FRAMES),
        _passage(root, label="OK", condition="nominal", part_id=None,
                 passage_id="exp_20250102_000005", defect_type=None, synchronised=True),
        _passage(root, label="NOK", condition="nominal", part_id="2",
                 passage_id="exp_20250102_000006", defect_type=4, synchronised=True,
                 defect_box=STRADDLING_DEFECT_BOX),
    ]
    # fmt: on
    (splits_dir / "stream.json").write_text(
        json.dumps(
            {
                "name": "stream",
                "description": "synthetic split with synchronised cameras for Phase 2 tests",
                "train_groups": ["1"],
                "test_groups": ["2"],
                "splits": {"train": train_keys, "val": val_keys, "test": test_keys},
            },
            indent=2,
        )
    )
    return root, splits_dir


@pytest.fixture(scope="session")
def stream_split(stream_dataset):
    from conveyorad.splits import load_split

    root, splits_dir = stream_dataset
    return load_split("stream", root=root, splits_dir=splits_dir)


@pytest.fixture(scope="session")
def toy_split(tiny_dataset):
    from conveyorad.splits import load_split

    root, splits_dir = tiny_dataset
    return load_split("toy", root=root, splits_dir=splits_dir)
