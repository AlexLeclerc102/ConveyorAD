"""ConveyorAD: multi-view video anomaly detection on a conveyor belt."""

from conveyorad.index import (
    ANOMALY_TYPE_IDS,
    ANOMALY_TYPE_NAMES,
    CAMERAS,
    DEFECT_CLASSES,
    PART_GROUPS,
    PASSAGE_TYPES,
    Frame,
    Passage,
    index_dataset,
)

__all__ = [
    "ANOMALY_TYPE_IDS",
    "ANOMALY_TYPE_NAMES",
    "CAMERAS",
    "DEFECT_CLASSES",
    "PART_GROUPS",
    "PASSAGE_TYPES",
    "Frame",
    "Passage",
    "index_dataset",
]
from conveyorad.splits import Split, available_splits, frame_label, load_split

__all__ += ["Split", "available_splits", "frame_label", "load_split"]

from conveyorad.evaluate import (  # noqa: E402
    EvalResult,
    FramePrediction,
    UnitMetrics,
    evaluate,
    evaluate_per_camera,
)

__all__ += [
    "EvalResult",
    "FramePrediction",
    "UnitMetrics",
    "evaluate",
    "evaluate_per_camera",
]
__version__ = "0.1.0"
