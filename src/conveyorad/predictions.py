"""Per-frame prediction dumps — what the metrics throw away.

:func:`conveyorad.evaluate.evaluate` reduces a run to AUROCs. That is the right output for
a results table and the wrong one for the question "*where* does this method fail?", which
needs the thing the reduction consumed: one score, one anomaly map and one ground truth per
frame. Re-running a method to look at ten frames is not an option — a full test pass is
minutes of GPU — so a run writes them once, here, and every visualisation reads this.

Layout under ``{run_dir}/predictions/``::

    meta.json          run identity, and how the maps were stored
    predictions.jsonl  one JSON object per frame, in evaluation order
    maps/{passage}/{camera}/{stem}.png

**Maps are stored lossily on purpose.** A float32 map at native 2456x1842 is 18 MB; 2 408
of them is 43 GB, which no one will keep next to a checkpoint. Each map is instead
downscaled to :data:`DEFAULT_MAP_SIZE` on its long side and quantised to 8 bits between its
own min and max, which are recorded so the original scale is recoverable to ~0.4 % of the
frame's range. That is far below the resolution at which an overlay is read, and rank
metrics recomputed from the stored maps agree with the exact ones to ~1e-3 — but it means
this dump is *for looking at*, and headline numbers still come from ``result.json``.

The per-frame diagnostics (:func:`map_diagnostics`) are computed once at dump time on that
downscaled pair, because they are what turns a table of scores into a failure list:
``peak_in_gt`` separates "missed it" from "found it in the wrong place", and ``pixel_auroc``
grades the map of a single frame rather than the pooled 1.1e10-pixel average.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from conveyorad.evaluate import FrameObservation
from conveyorad.metrics import roc_auc
from conveyorad.splits import frame_label

#: Long side, in pixels, the stored anomaly maps are downscaled to.
DEFAULT_MAP_SIZE = 320

#: Name of the dump directory inside a run directory.
PREDICTIONS_DIRNAME = "predictions"


def predictions_dirname(partition: str) -> str:
    """Where a dump of ``partition`` lives inside a run directory.

    ``test`` keeps the bare :data:`PREDICTIONS_DIRNAME` that the explorer and every existing
    dump already use; anything else is suffixed. Without this the partitions share a path,
    so dumping ``val`` — which is how a fusion gets calibrated without touching a defect —
    silently destroys the test dump, leaving it next to a ``result.json`` that still
    describes the test pass. That corruption reads as a finding rather than as an error,
    which is why the convention lives here rather than in whichever script dumps next.
    """
    return PREDICTIONS_DIRNAME if partition == "test" else f"{PREDICTIONS_DIRNAME}-{partition}"


_RECORDS_FILE = "predictions.jsonl"
_META_FILE = "meta.json"
_MAPS_DIR = "maps"


def _sanitise(key: str) -> str:
    return key.replace("/", "__")


def _downscale(array: np.ndarray, size: int, *, mask: bool = False) -> np.ndarray:
    """Fit ``array`` inside a ``size``-long-side box.

    Masks are area-averaged and then thresholded above zero rather than sampled: a defect
    is ~600 px of 4.5 Mpx, so nearest-neighbour sampling deletes most of them outright.
    Any overlap survives, which dilates a mask by at most one output pixel.
    """
    height, width = array.shape
    if max(height, width) <= size:
        out = array.astype(np.float32)
    else:
        scale = size / max(height, width)
        target = (max(1, round(width * scale)), max(1, round(height * scale)))
        resample = Image.BOX if mask else Image.BILINEAR
        out = np.asarray(
            Image.fromarray(array.astype(np.float32)).resize(target, resample), dtype=np.float32
        )
    return out > 0 if mask else out


def strict_masks(frame, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    """``(defect, object)`` masks for ``frame``, resampled to ``shape``, **undilated**.

    The dump's own masks are area-averaged and kept on *any* overlap, which grows a defect
    by up to one output pixel — measured at 1.6x the dots' true share of the object on part
    8. That is invisible to a rank over thousands of object pixels and decisive for anything
    counting a small set of hot pixels, so every analysis that asks "is the defect in this
    set" reloads the native masks through here and keeps an output pixel only when the
    defect covers at least half of it.

    Returns ``None`` when the frame has no defect mask, or when the resampled defect and
    the object do not overlap.
    """
    from PIL import Image

    from conveyorad.methods.crop import load_object_mask

    if frame.anomaly_mask is None:
        return None

    def box(arr: np.ndarray) -> np.ndarray:
        img = Image.fromarray(np.asarray(arr, dtype=np.float32))
        return np.asarray(img.resize((shape[1], shape[0]), Image.BOX), dtype=np.float32)

    truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
    if truth.ndim == 3:
        truth = truth.any(-1)
    inside = box(load_object_mask(frame)) > 0
    positives = (box(truth) >= 0.5) & inside
    if not positives.any() or not (inside & ~positives).any():
        return None
    return positives, inside


def map_diagnostics(
    amap: np.ndarray, truth: np.ndarray | None, valid: np.ndarray | None = None
) -> dict:
    """Per-frame localisation quality for one (already downscaled) map.

    ``valid`` is the object mask under Phase 1: everything is measured inside it, the same
    restriction the pixel metrics use, so a hot background does not count either way.
    """
    inside = np.ones(amap.shape, dtype=bool) if valid is None else valid
    if not inside.any():
        return {}
    values = amap[inside]
    out = {
        "map_max": float(values.max()),
        "map_mean": float(values.mean()),
        "map_p99": float(np.percentile(values, 99)),
        "object_px": int(inside.sum()),
    }
    if truth is None:
        return out

    positives = truth & inside
    out["gt_px"] = int(positives.sum())
    if not positives.any():
        return out

    negatives = inside & ~truth
    out["gt_mean"] = float(amap[positives].mean())
    out["gt_max"] = float(amap[positives].max())
    if negatives.any():
        out["bg_mean"] = float(amap[negatives].mean())
        out["bg_p99"] = float(np.percentile(amap[negatives], 99))
        out["pixel_auroc"] = roc_auc(
            np.concatenate([amap[positives], amap[negatives]]),
            np.concatenate(
                [np.ones(int(positives.sum()), int), np.zeros(int(negatives.sum()), int)]
            ),
        )
    # Where the method actually pointed. A frame can be scored correctly and still be a
    # localisation failure, and the two need separating before a heatmap is worth opening.
    peak = np.unravel_index(int(np.argmax(np.where(inside, amap, -np.inf))), amap.shape)
    out["peak_in_gt"] = bool(truth[peak])
    out["peak_yx"] = [int(peak[0]), int(peak[1])]
    # ``peak_in_gt`` alone is harsher than it looks: a defect is ~600 px of 4.5 Mpx, so at
    # the stored resolution the target is a handful of pixels and a near miss reads the
    # same as pointing at the far side of the part. The distance says which it was, in
    # units of the object's own size so that the three cameras' scales are comparable.
    coordinates = np.argwhere(positives)
    distance = float(np.hypot(coordinates[:, 0] - peak[0], coordinates[:, 1] - peak[1]).min())
    out["peak_distance"] = distance
    out["peak_distance_rel"] = distance / float(np.sqrt(inside.sum()))
    return out


@dataclass
class PredictionWriter:
    """Collects :class:`~conveyorad.evaluate.FrameObservation`s into a dump directory.

    Satisfies the ``recorder`` protocol of :func:`conveyorad.evaluate.evaluate`, so a dump
    costs one extra keyword argument and no second pass over the data.
    """

    out_dir: Path
    map_size: int = DEFAULT_MAP_SIZE
    store_maps: bool = True
    dataset_root: Path | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        (self.out_dir / _MAPS_DIR).mkdir(parents=True, exist_ok=True)
        self._fh = (self.out_dir / _RECORDS_FILE).open("w")
        self._n = 0
        self._n_maps = 0
        if self.dataset_root is not None:
            self.dataset_root = Path(self.dataset_root).expanduser().resolve()

    # -- recording -----------------------------------------------------------------

    def __call__(self, obs: FrameObservation) -> None:
        self.add(obs)

    def add(self, obs: FrameObservation) -> None:
        passage = obs.passage
        frame = obs.frame
        record = {
            "id": f"{passage.key}/{obs.camera}/{frame.stem}",
            "passage": passage.key,
            "item": passage.item,
            "passage_label": passage.label,
            "passage_y": int(passage.label == "NOK"),
            "condition": passage.passage_type,
            "part_id": passage.part_id or "-",
            "passage_id": passage.passage_id,
            "camera": obs.camera,
            "stem": frame.stem,
            "frame_index": frame.frame_index,
            "y": int(obs.label),
            "unseen_defect": bool(obs.unseen_defect),
            # None: a Phase 2 frame with no object, which the pipeline did not score.
            "score": None if obs.prediction.score is None else float(obs.prediction.score),
            "defect_classes": sorted(obs.defect_classes),
            "image": self._relative(frame.image),
            "has_map": False,
        }
        if obs.prediction.object_present is not None:  # Phase 2: the pipeline's segmentation
            record["object_present"] = bool(obs.prediction.object_present)
            record["object_iou"] = obs.object_iou

        amap = obs.prediction.anomaly_map
        if amap is not None:
            truth = obs.truth
            if truth is None and frame.anomaly_mask is not None:
                truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
            record.update(self._store_map(amap, truth, obs))

        self._fh.write(json.dumps(record) + "\n")
        self._n += 1

    def _store_map(self, amap: np.ndarray, truth: np.ndarray | None, obs: FrameObservation) -> dict:
        native = truth.shape if truth is not None else amap.shape
        small = _downscale(np.asarray(amap, dtype=np.float32), self.map_size)
        shape = small.shape
        small_truth = _downscale(truth, self.map_size, mask=True) if truth is not None else None
        small_valid = (
            _downscale(obs.object_mask, self.map_size, mask=True)
            if obs.object_mask is not None
            else None
        )
        # The three are resized independently, so a rounding difference of one pixel is
        # possible between a map in model space and a mask in native space.
        if small_truth is not None and small_truth.shape != shape:
            small_truth = (
                np.asarray(
                    Image.fromarray(small_truth.astype(np.float32)).resize(
                        (shape[1], shape[0]), Image.BOX
                    )
                )
                > 0
            )
        if small_valid is not None and small_valid.shape != shape:
            small_valid = (
                np.asarray(
                    Image.fromarray(small_valid.astype(np.float32)).resize(
                        (shape[1], shape[0]), Image.BOX
                    )
                )
                > 0
            )

        out: dict = {
            "has_map": True,
            "map_shape": [int(shape[0]), int(shape[1])],
            "native_shape": [int(native[0]), int(native[1])],
        }
        out.update(map_diagnostics(small, small_truth, small_valid))

        if self.store_maps:
            vmin, vmax = float(small.min()), float(small.max())
            span = vmax - vmin
            quantised = (
                np.zeros(shape, np.uint8)
                if span <= 0
                else np.round((small - vmin) / span * 255).astype(np.uint8)
            )
            rel = (
                Path(_MAPS_DIR) / _sanitise(obs.passage.key) / obs.camera / f"{obs.frame.stem}.png"
            )
            path = self.out_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(quantised).save(path, optimize=True)
            out.update({"map": str(rel), "map_vmin": vmin, "map_vmax": vmax})
            self._n_maps += 1
        return out

    def _relative(self, path: Path) -> str:
        if self.dataset_root is None:
            return str(path)
        try:
            return str(Path(path).resolve().relative_to(self.dataset_root))
        except ValueError:
            return str(path)

    # -- lifecycle -----------------------------------------------------------------

    @property
    def n_records(self) -> int:
        return self._n

    @property
    def n_maps(self) -> int:
        return self._n_maps

    def close(self, **extra) -> Path:
        self._fh.close()
        meta = {
            "n_records": self._n,
            "n_maps": self._n_maps,
            "map_size": self.map_size,
            "dataset_root": str(self.dataset_root) if self.dataset_root else None,
            **self.meta,
            **extra,
        }
        (self.out_dir / _META_FILE).write_text(json.dumps(meta, indent=2))
        return self.out_dir

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        if not self._fh.closed:
            self.close()


# ------------------------------------------------------------------------------ reading


def read_records(predictions_dir: str | Path) -> Iterator[dict]:
    """Stream the records of a dump, in evaluation order."""
    path = Path(predictions_dir) / _RECORDS_FILE
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_meta(predictions_dir: str | Path) -> dict:
    path = Path(predictions_dir) / _META_FILE
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------------------------------
# rebuilding the evaluation units from a dump
# ---------------------------------------------------------------------------------
#
# :mod:`conveyorad.evaluate` builds frame, view and passage units while a model runs; these
# rebuild the same three from a dump, so a pooling sweep, a fusion rule or a confidence
# interval can be recomputed offline in seconds rather than by replaying a GPU pass. The
# label rules must match the harness exactly — frame label from the mask, view label from
# any frame of that camera, passage label from the OK/NOK folder — which is what
# ``pooling_sweep.py --verify`` checks against each run's ``result.json`` before reporting.


def frame_arrays(records: Sequence[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Image level: the label is the frame's own mask, never the OK/NOK folder.

    The third return is each frame's passage, the cluster an interval has to resample.
    Unscored frames (Phase 2, no object) are left out, as the harness leaves them out.
    """
    records = [r for r in records if r["score"] is not None]
    return (
        np.array([r["score"] for r in records], dtype=np.float64),
        np.array([r["y"] for r in records], dtype=int),
        [r["passage"] for r in records],
    )


def group_scores(
    records: Sequence[dict],
    key: Callable[[dict], object],
    label: Callable[[list[dict]], int],
) -> tuple[dict[object, np.ndarray], dict[object, int]]:
    grouped: dict[object, list[dict]] = {}
    for r in records:
        grouped.setdefault(key(r), []).append(r)
    scores = {
        k: np.array([r["score"] for r in v if r["score"] is not None], dtype=np.float64)
        for k, v in grouped.items()
    }
    labels = {k: label(v) for k, v in grouped.items()}
    return scores, labels


def view_units(records: Sequence[dict]):
    """View level: does this camera ever see the defect during the passage?"""
    return group_scores(
        records,
        key=lambda r: (r["passage"], r["camera"]),
        label=lambda rs: int(any(r["y"] for r in rs)),
    )


def passage_units(records: Sequence[dict]):
    """Passage level: is this part defective? The label is the folder, not any mask."""
    return group_scores(
        records,
        key=lambda r: r["passage"],
        label=lambda rs: int(rs[0]["passage_y"]),
    )


def pooled_arrays(
    scores: dict[object, np.ndarray], labels: dict[object, int], pooler: Callable
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One score per unit, with the passage each unit belongs to.

    A view key is ``(passage, camera)`` and a passage key is the passage itself, so the
    cluster is the first element either way — which matters for a fused run, where one
    passage contributes three views. A unit with no scored frame pools to ``inf``, as in the
    harness (:func:`conveyorad.evaluate.evaluate`).
    """
    keys = sorted(scores, key=str)
    return (
        np.array([pooler(scores[k]) if scores[k].size else np.inf for k in keys]),
        np.array([labels[k] for k in keys]),
        [k[0] if isinstance(k, tuple) else k for k in keys],
    )


def load_frame(predictions_dir: str | Path, record: dict) -> np.ndarray | None:
    """Dequantise one stored map back onto the scores' own scale.

    Returns ``None`` when the run was dumped without maps. A record that came back
    through pandas carries ``NaN`` rather than a missing key for the frames that have no
    map, so the check is on the type, not on truthiness.
    """
    stored = record.get("map")
    if not isinstance(stored, str) or not stored:
        return None
    path = Path(predictions_dir) / stored
    if not path.exists():
        return None
    quantised = np.asarray(Image.open(path), dtype=np.float32) / 255.0
    vmin, vmax = float(record.get("map_vmin", 0.0)), float(record.get("map_vmax", 1.0))
    return quantised * (vmax - vmin) + vmin


def to_dataframe(predictions_dir: str | Path):
    """The dump as a :class:`pandas.DataFrame`, one row per frame."""
    import pandas as pd

    return pd.DataFrame(list(read_records(predictions_dir)))


def is_dump(path: str | Path) -> bool:
    return (Path(path) / _RECORDS_FILE).exists()


# ------------------------------------------------------------------ operating points


def threshold_at_fpr(scores: Sequence[float], labels: Sequence[int], fpr: float) -> float:
    """Lowest threshold whose false-positive rate on the negatives is at most ``fpr``.

    An AUROC needs no threshold, but a failure list does: "which frames are wrong" is only
    a question once a decision is made. This is the operating point the one-class splits'
    OK-only validation set exists to set — set it on normals, then look at what it costs.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    negatives = np.sort(scores[labels == 0])
    if negatives.size == 0:
        return float(scores.min()) if scores.size else 0.0
    index = int(np.ceil((1.0 - fpr) * negatives.size))
    index = min(index, negatives.size - 1)
    return float(negatives[index])


def best_f1_threshold(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """``(threshold, f1)`` at the F1-maximising cut. Ties go to the higher threshold."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0 or labels.sum() == labels.size:
        return float(scores.max() if scores.size else 0.0), float("nan")
    order = np.argsort(-scores, kind="mergesort")
    ordered = labels[order]
    tp = np.cumsum(ordered)
    fp = np.cumsum(1 - ordered)
    fn = ordered.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    best = int(np.argmax(f1))
    return float(scores[order][best]), float(f1[best])


def confusion(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict:
    """Counts and rates of the decision ``score >= threshold``."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    predicted = scores >= threshold
    tp = int((predicted & (labels == 1)).sum())
    fp = int((predicted & (labels == 0)).sum())
    fn = int((~predicted & (labels == 1)).sum())
    tn = int((~predicted & (labels == 0)).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def dump_from_frames(
    out_dir: str | Path,
    frames: Iterable,
    predictor,
    *,
    passage_of=None,
    dataset_root: str | Path | None = None,
    **meta,
) -> Path:
    """Dump predictions for a bare iterable of frames, outside the harness.

    The harness route (``evaluate(..., recorder=writer)``) is the one to use for a
    benchmark run — it produces the metrics at the same time. This is for the ad-hoc case:
    a handful of frames, a model being debugged, no split involved.
    """
    from conveyorad.evaluate import FrameObservation, _as_prediction

    writer = PredictionWriter(Path(out_dir), dataset_root=dataset_root, meta=meta)
    for frame in frames:
        passage = passage_of(frame) if passage_of else None
        if passage is None:
            raise ValueError("passage_of must resolve a Passage for every frame")
        writer.add(
            FrameObservation(
                frame=frame,
                passage=passage,
                camera=frame.image.parent.name,
                label=frame_label(frame),
                prediction=_as_prediction(predictor(frame)),
                object_mask=None,
                truth=None,
                defect_classes=(),
                unseen_defect=False,
            )
        )
    return writer.close()
