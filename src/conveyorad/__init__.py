"""ConveyorAD: multi-view video anomaly detection on a conveyor belt."""

from conveyorad.index import (
    ANOMALY_TYPE_IDS,
    ANOMALY_TYPE_NAMES,
    DEFECT_CLASSES,
    CAMERAS,
    Frame,
    PART_GROUPS,
    Passage,
    PASSAGE_TYPES,
    index_dataset,
)

__all__ = [
    "ANOMALY_TYPE_IDS",
    "ANOMALY_TYPE_NAMES",
    "DEFECT_CLASSES",
    "CAMERAS",
    "Frame",
    "Passage",
    "PART_GROUPS",
    "PASSAGE_TYPES",
    "index_dataset",
]
from conveyorad.splits import Split, available_splits, frame_label, load_split  # noqa: E402

__all__ += ["Split", "available_splits", "frame_label", "load_split"]
__version__ = "0.1.0"
