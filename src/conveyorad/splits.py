"""Loading and using the ConveyorAD benchmark splits.

Splits are JSON files under ``splits/`` listing passage keys. Every split shares the same
test set, so results across supervision regimes are directly comparable. See README, Protocol.

    from conveyorad.splits import load_split

    split = load_split("one_class_nominal", root="data")
    for frame, label in split.frames("train"):
        ...
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from conveyorad.index import (
    COCO_CATEGORY_ANOMALY,
    DEFECT_CLASSES,
    PART_GROUPS,
    CameraView,
    Frame,
    Passage,
    anomaly_types_of,
    default_data_root,
    index_dataset,
)

Partition = Literal["train", "val", "test"]

# The ground-truth label is not a free choice — it follows from the unit being classified.
# 546 test frames come from a defective part but show no defect, because it faces away
# from that camera. What they are depends entirely on the question being asked:
#
#   frame level   -> "does THIS IMAGE contain a visible defect?"  -> they are NORMAL
#   view level    -> "does this camera ever see the defect?"      -> from its own frames
#   passage level -> "is THIS PART defective?"                    -> they are DEFECTIVE
#
# So each unit has one correct labelling, provided by :meth:`Split.frames`,
# :meth:`Split.views` and :meth:`Split.labelled_passages` respectively. Frame-level labels
# never come from the OK/NOK folder, and passage-level labels never come from a mask.

SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"

#: The evaluation units, coarsest last.
UNITS = ("frame", "view", "passage")

#: ``half_closed_shutter`` has no OK passages and the rig is no longer available, so this
#: is permanent. It does **not** mean the condition is unevaluable — see
#: :meth:`Split.unevaluable_conditions`, which resolves it per unit.
CONDITIONS_WITHOUT_OK_PASSAGES = ("half_closed_shutter",)


@lru_cache(maxsize=8)
def _index(root: str) -> tuple[Passage, ...]:
    return tuple(index_dataset(root))


@dataclass
class Split:
    name: str
    description: str
    train_groups: list[str]
    test_groups: list[str]
    root: Path
    partitions: dict[str, list[Passage]] = field(default_factory=dict)
    _class_counts_cache: dict = field(default_factory=dict, repr=False)

    def passages(self, partition: Partition) -> list[Passage]:
        return self.partitions[partition]

    # -- unit 1: the single image ------------------------------------------------

    def frames(
        self,
        partition: Partition,
        *,
        camera: str | None = None,
        exclude_unseen_defects: bool = False,
        require_object: bool = False,
    ) -> Iterator[tuple[Frame, int]]:
        """Yield ``(frame, label)`` for **image-level** classification.

        The question is "does this image contain a visible defect?", so the label is 1 iff
        the frame's ground-truth mask is non-empty. A frame from a defective part whose
        defect faces away from the camera is therefore **normal** — it genuinely shows
        nothing wrong, and labelling it otherwise would ask a detector to fire on an
        image with nothing to see.

        ``exclude_unseen_defects`` drops those frames entirely instead. This is a
        sensitivity check, not the default protocol — the default folds them in as
        ordinary negatives, which is what they visually are.

        ``require_object`` drops the 14 frames in which the part has not yet entered, or
        has already left, the camera's field of view. **Phase 1 must set this** — those
        frames have an empty object mask, so there is no region to inspect. Phase 2 may
        keep them: an empty belt is a legitimate normal frame, and in
        ``with_background_objects`` a distractor with no target present is a useful hard
        negative.
        """
        for passage in self.partitions[partition]:
            for camera_id, view in sorted(passage.views.items()):
                if camera is not None and camera_id != camera:
                    continue
                for frame in view.frames:
                    label = frame_label(frame)
                    if exclude_unseen_defects and passage.label == "NOK" and label == 0:
                        continue
                    if require_object and not frame.has_object():
                        continue
                    yield frame, label

    # -- segmenter training data (Phase 2) ------------------------------------------

    @property
    def is_supervised(self) -> bool:
        """True when the training partition contains defective passages.

        The one-class splits train on OK passages only; the ``supervised_*`` splits also
        train on NOK ones. This is what decides whether a Phase 2 segmenter may see them.
        """
        return any(p.label == "NOK" for p in self.partitions["train"])

    def segmentation_frames(
        self,
        partition: Partition = "train",
        *,
        camera: str | None = None,
        include_defective: bool | None = None,
    ) -> list[Frame]:
        """Frames a Phase 2 segmenter may train on; each carries its reference object mask.

        README, Protocol: any frame of the split's **train** partition, with its object mask — OK
        passages only on a one-class split, OK **and** NOK on a supervised one, where the
        defect labels are already public and a segmenter that has seen a missing screw
        learns that the part is still the whole part. ``val`` is allowed too, for checkpoint
        selection; ``test`` never is.

        ``include_defective`` defaults to :attr:`is_supervised`. Pass ``False`` on a
        supervised split for the OK-only ablation, which separates anomaly supervision from
        a segmenter that has seen defects. ``True`` on a one-class split raises: it has no
        defective passages to include, so asking for them is a mistake about the split.

        Frames with an empty object mask are kept — they are the only examples of "no
        object here" a segmenter will see. The mask is at ``frame.object_mask``.
        """
        if partition == "test":
            raise ValueError("a segmenter may not train or select on the test partition")
        if include_defective is None:
            include_defective = self.is_supervised
        elif include_defective and not self.is_supervised:
            raise ValueError(
                f"{self.name!r} is a one-class split: its training partition has no defective "
                "passages, and it may not use any"
            )
        frames: list[Frame] = []
        for passage in self.partitions[partition]:
            if passage.label == "NOK" and not include_defective:
                continue
            for camera_id, view in sorted(passage.views.items()):
                if camera is None or camera_id == camera:
                    frames.extend(view.frames)
        return frames

    # -- unit 2: one camera's sequence of one passage -------------------------------

    def views(
        self, partition: Partition, *, camera: str | None = None
    ) -> Iterator[tuple[Passage, str, CameraView, int]]:
        """Yield ``(passage, camera_id, view, label)`` for **view-level** classification.

        The question is "does this camera ever see a defect during the passage?", so the
        label is 1 iff any frame of the view shows one. Four of part 7's six views are
        legitimately negative: its pen stripe faces away from those cameras throughout.
        """
        for passage in self.partitions[partition]:
            for camera_id, view in sorted(passage.views.items()):
                if camera is not None and camera_id != camera:
                    continue
                label = int(any(frame_label(f) for f in view.frames))
                yield passage, camera_id, view, label

    # -- unit 3: the part crossing the belt ----------------------------------------

    def labelled_passages(self, partition: Partition) -> Iterator[tuple[Passage, int]]:
        """Yield ``(passage, label)`` for **passage-level** classification.

        The question is "is this part defective?" — the one an inspection line actually
        asks. The label comes from the OK/NOK folder and never from a mask: a part is
        defective whether or not any individual frame happens to show it. A system scores
        a passage by pooling over all its frames and all three cameras.
        """
        for passage in self.partitions[partition]:
            yield passage, int(passage.label == "NOK")

    def defect_classes(self, partition: Partition) -> set[str]:
        classes: set[str] = set()
        for passage in self.partitions[partition]:
            for t in passage.anomaly_type_ids():
                if t in DEFECT_CLASSES:
                    classes.add(DEFECT_CLASSES[t])
        return classes

    def novel_defect_classes(self) -> set[str]:
        """Defect classes present in test but never seen in train or val.

        Only a meaningful distinction for the **supervised** splits, where it isolates
        generalisation to an unseen defect class — it returns ``{"ink_mark"}`` there. A
        one-class split sees no defects at all, so by construction every test class is
        "novel" and the answer carries no information. Use :attr:`sees_defects` to tell
        the two situations apart.
        """
        seen = self.defect_classes("train") | self.defect_classes("val")
        return self.defect_classes("test") - seen

    @property
    def sees_defects(self) -> bool:
        """True when the split exposes any defective data before test time."""
        return bool(self.defect_classes("train") or self.defect_classes("val"))

    def conditions(self, partition: Partition) -> set[str]:
        return {p.passage_type for p in self.partitions[partition]}

    def class_counts(
        self, partition: Partition = "test", unit: str = "frame"
    ) -> dict[str, Counter]:
        """Per condition, how many negatives and positives that unit has.

        Decodes every mask for ``unit="frame"`` or ``"view"``, so results are cached.
        """
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
        key = (partition, unit)
        if key in self._class_counts_cache:
            return self._class_counts_cache[key]

        out: dict[str, Counter] = defaultdict(Counter)
        if unit == "passage":
            for passage, label in self.labelled_passages(partition):
                out[passage.passage_type][label] += 1
        elif unit == "view":
            for passage, _camera_id, _view, label in self.views(partition):
                out[passage.passage_type][label] += 1
        else:
            for passage in self.partitions[partition]:
                for _camera_id, view in sorted(passage.views.items()):
                    for frame in view.frames:
                        out[passage.passage_type][frame_label(frame)] += 1

        result = dict(out)
        self._class_counts_cache[key] = result
        return result

    def unevaluable_conditions(
        self, partition: Partition = "test", unit: str = "frame"
    ) -> set[str]:
        """Conditions with only one class at this unit, where AUROC is undefined.

        Resolving this per unit matters. ``half_closed_shutter`` has no OK passages, so it
        is undefined at view and passage level — but at **frame** level it has 53 negatives
        (frames of the defective part in which the defect is not visible), which are
        negatives under exactly the same rule used everywhere else, so frame-level AUROC
        *is* defined there. See README, Protocol for the caveat on their diversity.
        """
        counts = self.class_counts(partition, unit)
        return {cond for cond, c in counts.items() if not (c[0] and c[1])}


def frame_label(frame: Frame) -> int:
    """1 when the frame's anomaly mask contains any anomalous pixel."""
    import numpy as np
    from PIL import Image

    if frame.anomaly_mask is None or not frame.anomaly_mask.exists():
        return 0
    return int(bool(np.asarray(Image.open(frame.anomaly_mask)).any()))


def frame_defect_classes(frame: Frame, view_annotations: dict) -> set[str]:
    """Defect classes annotated on one frame, given its view's parsed annotations.json."""
    names = {img["id"]: img["file_name"] for img in view_annotations["images"]}
    classes: set[str] = set()
    for a in view_annotations["annotations"]:
        if a.get("category_id") != COCO_CATEGORY_ANOMALY:
            continue
        if names.get(a["image_id"]) != frame.image.name:
            continue
        for t in anomaly_types_of(a):
            if t in DEFECT_CLASSES:
                classes.add(DEFECT_CLASSES[t])
    return classes


def available_splits(splits_dir: str | Path = SPLITS_DIR) -> list[str]:
    return sorted(p.stem for p in Path(splits_dir).glob("*.json"))


def load_split(
    name: str,
    root: str | Path | None = None,
    splits_dir: str | Path = SPLITS_DIR,
) -> Split:
    path = Path(splits_dir) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no split named {name!r}; available: {available_splits(splits_dir)}"
        )
    doc = json.loads(path.read_text())

    # Resolved here rather than in the signature: a default evaluated at import time would
    # freeze CONVEYORAD_ROOT as it was when this module was first imported.
    root = default_data_root() if root is None else Path(root).expanduser()
    by_key = {p.key: p for p in _index(str(root))}
    missing = [k for keys in doc["splits"].values() for k in keys if k not in by_key]
    if missing:
        raise KeyError(f"{len(missing)} passages in the split are not under {root}: {missing[:3]}")

    split = Split(
        name=doc["name"],
        description=doc["description"],
        train_groups=doc["train_groups"],
        test_groups=doc["test_groups"],
        root=root,
        partitions={part: [by_key[k] for k in keys] for part, keys in doc["splits"].items()},
    )

    # A physical object must never straddle train/val and test.
    def groups(part: str) -> set[str]:
        return {PART_GROUPS[p.part_id] for p in split.partitions[part] if p.part_id is not None}

    leaked = (groups("train") | groups("val")) & groups("test")
    if leaked:
        raise ValueError(f"split {name!r} leaks object group(s) {sorted(leaked)} into test")

    # The grouped-CV splits also name the OK connectors (two passes each); the same rule
    # holds for them. The base splits predate that knowledge and carry no such table.
    connectors = (doc.get("cv") or {}).get("ok_connectors")
    if connectors:
        sides = {
            part: {connectors[k] for k in keys if k in connectors}
            for part, keys in doc["splits"].items()
        }
        shared = (sides["train"] | sides["val"]) & sides["test"] | sides["train"] & sides["val"]
        if shared:
            raise ValueError(f"split {name!r} splits OK connector(s) {sorted(shared)}")
    return split
