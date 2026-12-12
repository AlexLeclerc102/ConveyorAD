"""Filesystem index over the ConveyorAD dataset.

The on-disk layout is::

    {root}/{item}/OK/{type}/{passage_id}/{camera_id}/
    {root}/{item}/NOK/{type}/{part_id}/{passage_id}/{camera_id}/

Note the asymmetry: OK passages carry no ``part_id`` level. ``index_dataset``
normalises that away by exposing ``Passage.part_id is None`` for OK passages.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

#: The repository checkout this module belongs to (``src/conveyorad/index.py`` -> ``.``).
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Fallback dataset location, used when ``CONVEYORAD_ROOT`` is unset: ``data/`` at the
#: root of the checkout (ignored by git; a symlink to the dataset works).
FALLBACK_DATA_ROOT = REPO_ROOT / "data"


def default_data_root() -> Path:
    """Where the dataset lives: ``CONVEYORAD_ROOT`` if set, else :data:`FALLBACK_DATA_ROOT`.

    Every script's ``--root`` default and both Streamlit apps resolve through here, so the
    dataset can move without a sweep through fifteen files.

    A **function**, not a module constant: a constant freezes the environment as it was at
    first import, which silently ignores a ``CONVEYORAD_ROOT`` set afterwards — including
    by a test, and including by anything that imports this module before configuring itself.
    """
    return Path(os.environ.get("CONVEYORAD_ROOT", FALLBACK_DATA_ROOT)).expanduser()


def default_reference_root() -> Path:
    """Where the reference repositories (Dinomaly, EfficientAD, SuperSimpleNet) are checked out.

    ``CONVEYORAD_REFERENCE_ROOT`` if set, else the directory that contains this checkout, so
    cloning them next to ``conveyorad/`` needs no configuration. Only the parity tests, the
    MVTec parity script and the EfficientAD teacher-weight lookup read it.
    """
    return Path(os.environ.get("CONVEYORAD_REFERENCE_ROOT", REPO_ROOT.parent)).expanduser()


CAMERAS = ("camera_0", "camera_1", "camera_2")

PASSAGE_TYPES = (
    "nominal",
    "half_closed_shutter",
    "closed_shutter",
    "inc_speed",
    "with_background_objects",
)

#: Anomaly type ids used in the CVAT attributes of ``annotations.json``.
#: Id 1 is unused in the released data.
ANOMALY_TYPE_IDS = (2, 3, 4, 5, 6, 7, 8)

#: Human-readable name per type id.
ANOMALY_TYPE_NAMES = {
    2: "broken terminal slot",
    3: "broken terminal slot",
    4: "broken terminal slot",
    5: "missing central screw",
    6: "small ink dots",
    7: "missing corner screw",
    8: "large ink blot",
}

#: Coarser semantic grouping. Ids 2, 3 and 4 are the same defect *class* on different
#: terminal slots, so per-type metrics over them measure location, not defect type;
#: report per defect class as well.
DEFECT_CLASSES = {
    2: "broken_terminal_slot",
    3: "broken_terminal_slot",
    4: "broken_terminal_slot",
    5: "missing_screw",
    6: "ink_mark",
    7: "missing_screw",
    8: "ink_mark",
}

#: ``part_id`` -> split group. Parts 7 and 8 are the same physical connector (part 8 is
#: part 7 with two extra dots), so they must never be split across train and test. Every
#: other part is an independent object. See README, Dataset notes.
PART_GROUPS = {"1": "1", "2": "2", "3": "3", "4": "4", "5": "5", "7": "7+8", "8": "7+8"}

#: The 14 OK passages are 7 physical connectors, two passes each, keyed by the passage's
#: ``exp_YYYYMMDD_HHMMSS`` time stamp (recording notes). OK passages carry no
#: ``part_id`` on disk, so this table is the only record of which passages are one object.
#: Consecutive in recording order except ``ok6`` / ``ok7``. ``scripts/build_splits.py``
#: groups the cross-validation folds by it.
OK_CONNECTORS = {
    "ok1": ("151743", "151817"),
    "ok2": ("151834", "151850"),
    "ok3": ("152044", "152200"),
    "ok4": ("152310", "152333"),
    "ok5": ("152353", "152432"),  # nominal + with_background_objects
    "ok6": ("154203", "154348"),  # closed_shutter x 2
    "ok7": ("152527", "155644"),  # with_background_objects + inc_speed
}

#: Whether the connector was turned 180 degrees between its two passes, so that the side
#: cameras (0 and 2) see the other face on the second pass. Measured from the side-camera
#: images (each turned pass shows the reversed terminal numbering and the printed label),
#: not recorded at capture time. The top camera (1) sees the same face either way.
OK_CONNECTOR_TURNED = {
    "ok1": True,
    "ok2": False,
    "ok3": True,
    "ok4": True,
    "ok5": True,
    "ok6": True,
    "ok7": False,
}

#: Non-positional CVAT attributes that must not be mistaken for a type id.
_NON_TYPE_ATTRS = frozenset({"occluded", "keyframe", "Rotation", "rot90", "rotationnumber"})

COCO_CATEGORY_OBJECT = 1
COCO_CATEGORY_ANOMALY = 2

#: Value written into the binary anomaly masks shipped with the dataset.
BINARY_ANOMALY_VALUE = 100
#: Value written into the binary background/object masks (``*_bg.png``).
BINARY_OBJECT_VALUE = 255

_FRAME_RE = re.compile(r"^(?P<stem>\d+)\.jpg$")
_PASSAGE_RE = re.compile(r"^exp_\d{8}_\d{6}$")

NATIVE_SIZE = (2456, 1842)  # (width, height) of every JPG on disk

#: Acquisition frame rate, identical on all three PTP-synchronised cameras.
FPS = 15.0

#: Belt speed of each condition relative to ``nominal``, measured from the object's
#: centroid displacement between consecutive frames. Absolute speed is unrecoverable —
#: no camera calibration was recorded — but the ratio is, and it is camera-invariant:
#: the three cameras independently give 1.54, 1.55 and 1.55 for ``inc_speed``.
RELATIVE_BELT_SPEED = {
    "nominal": 1.00,
    "half_closed_shutter": 0.95,
    "closed_shutter": 0.96,
    "with_background_objects": 1.01,
    "inc_speed": 1.55,
}


@dataclass(frozen=True)
class Frame:
    """One time step of one camera."""

    stem: str
    image: Path
    #: ``None`` only on a frame handed to a Phase 2 pipeline, which may not see the mask —
    #: see :func:`conveyorad.evaluate.blind`. Every indexed frame has one.
    object_mask: Path | None
    anomaly_mask: Path | None
    typed_anomaly_mask: Path | None
    overlay: Path | None

    @property
    def frame_index(self) -> int:
        """Global PTP-synchronised frame counter, shared across the 3 cameras."""
        return int(self.stem)

    def has_object(self) -> bool:
        """False when the target part is not in this camera's field of view.

        True of 14 frames, at the very start or end of a passage. The annotation is
        correct — there is simply nothing to segment — but such a frame has no valid input
        for Phase 1, where the object mask defines the region to inspect.
        """
        import numpy as np
        from PIL import Image

        if self.object_mask is None or not self.object_mask.exists():
            return False
        return bool(np.asarray(Image.open(self.object_mask)).any())


@dataclass
class CameraView:
    camera_id: str
    root: Path
    frames: list[Frame]
    annotations_path: Path

    def load_annotations(self) -> dict:
        with self.annotations_path.open() as fh:
            return json.load(fh)

    @property
    def declared_size(self) -> tuple[int, int] | None:
        """(width, height) declared by ``annotations.json``.

        For 60 of the 138 camera views this is a stale square crop size and does
        *not* match :data:`NATIVE_SIZE`; see :meth:`has_stale_coordinates`. The
        polygon *coordinates* in those files are nonetheless correct.
        """
        ann = self.load_annotations()
        if not ann["images"]:
            return None
        first = ann["images"][0]
        return (first["width"], first["height"])

    def has_stale_coordinates(self) -> bool:
        """True when ``annotations.json`` declares a size other than :data:`NATIVE_SIZE`.

        Metadata-only defect: the polygon coordinates are verified to be in full-image
        space regardless (median IoU 1.0 against the rasterised PNG masks). It still
        breaks COCO loaders that trust the declared size.
        """
        return self.declared_size not in (None, NATIVE_SIZE)


@dataclass
class Passage:
    """One object crossing the belt, seen by all 3 cameras."""

    item: str
    label: str  # "OK" | "NOK"
    passage_type: str
    part_id: str | None  # None for OK passages (no part level on disk)
    passage_id: str
    root: Path
    views: dict[str, CameraView] = field(default_factory=dict)

    @property
    def key(self) -> str:
        part = self.part_id if self.part_id is not None else "-"
        return f"{self.item}/{self.label}/{self.passage_type}/{part}/{self.passage_id}"

    @property
    def n_frames(self) -> int:
        return sum(len(v.frames) for v in self.views.values())

    def anomaly_type_ids(self) -> set[int]:
        """Anomaly type ids present anywhere in this passage's annotations."""
        found: set[int] = set()
        for view in self.views.values():
            for ann in view.load_annotations()["annotations"]:
                if ann.get("category_id") != COCO_CATEGORY_ANOMALY:
                    continue
                found |= anomaly_types_of(ann)
        return found


def anomaly_types_of(annotation: dict) -> set[int]:
    """Extract the anomaly type ids from a COCO annotation's CVAT attributes.

    Types are stored one-hot as boolean attributes named ``"1"``..``"8"``.
    Returns an empty set for the (rare) unlabelled instances.
    """
    attrs = annotation.get("attributes") or {}
    return {
        int(name)
        for name, value in attrs.items()
        if value is True and name not in _NON_TYPE_ATTRS and name.isdigit()
    }


def _index_camera(camera_dir: Path) -> CameraView:
    frames: list[Frame] = []
    overlay_dir = camera_dir / "mask"
    for jpg in sorted(camera_dir.glob("*.jpg")):
        m = _FRAME_RE.match(jpg.name)
        if m is None:
            continue
        stem = m.group("stem")
        anomaly = camera_dir / f"{stem}.png"
        typed = camera_dir / f"{stem}_type.png"
        overlay = overlay_dir / f"{stem}.jpg"
        frames.append(
            Frame(
                stem=stem,
                image=jpg,
                object_mask=camera_dir / f"{stem}_bg.png",
                anomaly_mask=anomaly if anomaly.exists() else None,
                typed_anomaly_mask=typed if typed.exists() else None,
                overlay=overlay if overlay.exists() else None,
            )
        )
    return CameraView(
        camera_id=camera_dir.name,
        root=camera_dir,
        frames=frames,
        annotations_path=camera_dir / "annotations.json",
    )


def _index_passage(
    passage_dir: Path, *, item: str, label: str, passage_type: str, part_id: str | None
) -> Passage:
    passage = Passage(
        item=item,
        label=label,
        passage_type=passage_type,
        part_id=part_id,
        passage_id=passage_dir.name,
        root=passage_dir,
    )
    for camera_dir in sorted(passage_dir.iterdir()):
        if camera_dir.is_dir() and camera_dir.name.startswith("camera_"):
            passage.views[camera_dir.name] = _index_camera(camera_dir)
    return passage


def index_dataset(root: str | Path) -> list[Passage]:
    """Walk the dataset root and return every passage, sorted by :attr:`Passage.key`."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")

    passages: list[Passage] = []
    for item_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for label in ("OK", "NOK"):
            label_dir = item_dir / label
            if not label_dir.is_dir():
                continue
            for type_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
                for child in sorted(p for p in type_dir.iterdir() if p.is_dir()):
                    if _PASSAGE_RE.match(child.name):
                        # OK layout: no part_id level.
                        candidates = [(None, child)]
                    else:
                        # NOK layout: child is the part_id directory.
                        candidates = [
                            (child.name, p) for p in sorted(child.iterdir()) if p.is_dir()
                        ]
                    for part_id, passage_dir in candidates:
                        passages.append(
                            _index_passage(
                                passage_dir,
                                item=item_dir.name,
                                label=label,
                                passage_type=type_dir.name,
                                part_id=part_id,
                            )
                        )
    passages.sort(key=lambda p: p.key)
    return passages
