"""Loading and drawing for ``app/results_explorer.py``.

Everything here is Streamlit-free so it can be unit-tested and reused from a notebook: run
discovery over ``outputs/runs``, the tidy tables the charts are built from, and the image
compositing that puts an anomaly map next to the ground truth it was supposed to find.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.evaluate import DEFAULT_POOLING
from conveyorad.predictions import (
    PREDICTIONS_DIRNAME,
    load_frame,
    read_meta,
    read_records,
)

#: Run directories scanned by default, in order. ``runs_nocal`` is a second experiment
#: root rather than a special case: any directory holding ``{method}/{split}/{unit}/`` may
#: be added, and runs from different roots are told apart by the root's name.
DEFAULT_RUN_ROOTS = ("outputs/runs", "outputs/runs_nocal", "outputs/runs_phase2")

HEADLINE_METRICS = ("frame_auroc", "pixel_auroc", "pro", "passage_auroc")

#: Whole-pipeline cost columns (README §7), from the GPU measurement when there is one.
COST_METRICS = ("latency_ms", "latency_p95_ms", "fps", "gpu_mb", "rss_mb", "params_m")

#: 3 cameras x 15 fps, for results that predate storing the budget alongside their cost.
REALTIME_SECONDS_PER_FRAME = 1.0 / 45.0


def cost_columns(result: dict) -> dict:
    """The leaderboard's cost cells for one run: GPU if measured, else CPU, else blanks.

    One device per row, because latency is only comparable on the same device; the full
    per-device table is in each run's ``result.md``.
    """
    cost = result.get("cost") or {}
    devices = {k: v for k, v in cost.items() if isinstance(v, dict)}
    chosen = devices.get("cuda") or devices.get("cpu") or next(iter(devices.values()), None)
    if chosen is None:
        return {**dict.fromkeys(COST_METRICS), "device": None, "meets_22ms": None}
    budget = cost.get("realtime_seconds_per_frame", REALTIME_SECONDS_PER_FRAME)

    def mb(value):
        return None if value is None else value / 2**20

    params = chosen.get("parameters")
    return {
        "latency_ms": chosen["latency_mean_s"] * 1000,
        "latency_p95_ms": chosen["latency_p95_s"] * 1000,
        "fps": chosen["throughput_fps"],
        "gpu_mb": mb(chosen.get("peak_gpu_bytes")),
        "rss_mb": mb(chosen.get("peak_rss_bytes")),
        "params_m": None if params is None else params / 1e6,
        "device": chosen.get("device_name", chosen.get("device")),
        "meets_22ms": chosen["latency_mean_s"] <= budget,
    }


#: The breakdowns ``result.json`` carries, and where each lives inside it.
BREAKDOWNS = {
    "condition (frame)": ("frame_by_condition", ("auroc", "ap")),
    "camera (frame)": ("frame_by_camera", ("auroc", "ap")),
    "defect class (frame)": ("frame_by_defect_class", ("auroc", "ap")),
    "condition (pixel)": ("pixel_by_condition", ("auroc", "ap", "pro")),
}


# --------------------------------------------------------------------------- runs


@dataclass
class Run:
    """One scored unit: a per-camera model, a fused triple, or a joint model."""

    id: str
    directory: Path
    root: str
    method: str
    split: str
    protocol: str
    unit: str
    result: dict = field(default_factory=dict, repr=False)

    @property
    def predictions_dir(self) -> Path:
        return self.directory / PREDICTIONS_DIRNAME

    @property
    def has_predictions(self) -> bool:
        return (self.predictions_dir / "predictions.jsonl").exists()

    @property
    def markdown(self) -> str:
        path = self.directory / "result.md"
        return path.read_text() if path.exists() else ""

    def headline(self) -> dict:
        return self.result.get("headline", {})


def discover_runs(roots: Iterable[str | Path]) -> list[Run]:
    """Every ``result.json`` under ``roots``, identified by its path.

    The path *is* the identity — ``{root}/{method}/{split}/{protocol}/{unit}`` — because
    that is what ``run_benchmark.py`` writes and what a user recognises. A directory that
    holds only a ``predictions/`` dump (no result) is picked up too, so a partial dump is
    still browsable.
    """
    runs: list[Run] = []
    for raw in roots:
        root = Path(raw).expanduser()
        if not root.is_dir():
            continue
        directories = {p.parent for p in root.rglob("result.json")}
        dumps = root.rglob(f"{PREDICTIONS_DIRNAME}/predictions.jsonl")
        directories |= {p.parent.parent for p in dumps}
        for directory in sorted(directories):
            relative = directory.relative_to(root)
            parts = relative.parts
            if not parts:
                continue
            result = {}
            result_path = directory / "result.json"
            if result_path.exists():
                try:
                    result = json.loads(result_path.read_text())
                except json.JSONDecodeError:
                    continue
            runs.append(
                Run(
                    id=f"{root.name}/{relative}",
                    directory=directory,
                    root=root.name,
                    method=parts[0],
                    split=parts[1] if len(parts) > 1 else result.get("split", "?"),
                    protocol=parts[2] if len(parts) > 2 else "?",
                    unit=parts[3] if len(parts) > 3 else (parts[2] if len(parts) > 2 else "?"),
                    result=result,
                )
            )
    return runs


def headline_table(runs: Sequence[Run]) -> pd.DataFrame:
    """One row per run: the four numbers that belong in a results table, plus provenance."""
    rows = []
    for run in runs:
        result = run.result
        head = run.headline()
        rows.append(
            {
                "run": run.id,
                "method": run.method,
                "split": run.split,
                "protocol": run.protocol,
                "unit": run.unit,
                **{m: head.get(m) for m in HEADLINE_METRICS},
                "frame_ap": result.get("frame", {}).get("all", {}).get("ap"),
                "n_frames": result.get("n_frames"),
                "pooling": result.get("pooling"),
                "phase": result.get("phase"),
                "object_iou": (result.get("segmentation") or {}).get("all", {}).get("iou"),
                **cost_columns(result),
                "predictions": run.has_predictions,
            }
        )
    return pd.DataFrame(rows)


def breakdown_table(runs: Sequence[Run], breakdown: str) -> pd.DataFrame:
    """Tidy ``(run, group, metric, value, n_anomalous)`` for one of :data:`BREAKDOWNS`."""
    key, metrics = BREAKDOWNS[breakdown]
    rows = []
    for run in runs:
        for group, values in (run.result.get(key) or {}).items():
            for metric in metrics:
                rows.append(
                    {
                        "run": run.id,
                        "method": run.method,
                        "unit": run.unit,
                        "group": group,
                        "metric": metric,
                        "value": values.get(metric),
                        "n_anomalous": values.get("n_anomalous") or values.get("n_positive"),
                        "n_normal": values.get("n_normal") or values.get("n_negative"),
                    }
                )
    return pd.DataFrame(rows)


def unit_table(runs: Sequence[Run], pooling: str | None = None) -> pd.DataFrame:
    """Frame / view / passage AUROC side by side — how far pooling carries a method."""
    rows = []
    for run in runs:
        pool = pooling or run.result.get("pooling", DEFAULT_POOLING)
        frame = run.result.get("frame", {}).get("all", {})
        view = (run.result.get("view", {}).get(pool) or {}).get("all", {})
        passage = (run.result.get("passage", {}).get(pool) or {}).get("all", {})
        for unit, values in (("frame", frame), ("view", view), ("passage", passage)):
            rows.append(
                {
                    "run": run.id,
                    "pooling": pool,
                    "eval_unit": unit,
                    "auroc": values.get("auroc"),
                    "ap": values.get("ap"),
                    "n_normal": values.get("n_normal"),
                    "n_anomalous": values.get("n_anomalous"),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- predictions


def predictions_frame(predictions_dir: str | Path) -> pd.DataFrame:
    """A dump as a DataFrame, with the derived columns the failure pages filter on."""
    frame = pd.DataFrame(list(read_records(predictions_dir)))
    if frame.empty:
        return frame
    frame["defect_class"] = frame["defect_classes"].apply(
        lambda v: ", ".join(v) if isinstance(v, list) and v else "-"
    )
    # Rank-normalised score: comparable between two methods whose raw scales differ by
    # orders of magnitude, which is the whole difficulty of putting them side by side.
    frame["percentile"] = frame["score"].rank(pct=True)
    if "peak_in_gt" not in frame:
        frame["peak_in_gt"] = np.nan
    if "pixel_auroc" not in frame:
        frame["pixel_auroc"] = np.nan
    # Named ``class`` rather than ``outcome``: an outcome is TP/FP/FN/TN and only exists
    # once a threshold does, which is :func:`label_outcomes`'s job.
    frame["class"] = np.where(frame["y"] == 1, "anomalous", "normal")
    return frame


#: How far the map's peak may sit from the ground truth and still count as pointing at it,
#: in units of the object's own size (``peak_distance_rel``). A defect is a few pixels wide
#: at the stored resolution, so requiring the single hottest pixel to land *inside* it
#: over-reports mislocalisation; 0.1 of an object side is about one defect width away.
DEFAULT_LOCALISATION_TOLERANCE = 0.1


def label_outcomes(
    frame: pd.DataFrame, threshold: float, tolerance: float = DEFAULT_LOCALISATION_TOLERANCE
) -> pd.DataFrame:
    """Add ``predicted`` / ``outcome`` (TP, FP, FN, TN) / ``margin`` at one threshold.

    ``margin`` is signed distance to the cut, so sorting by it puts the worst mistakes —
    the ones the method was most confident about — at the top of a failure list.
    """
    out = frame.copy()
    out["predicted"] = (out["score"] >= threshold).astype(int)
    outcome = np.where(
        out["y"] == 1,
        np.where(out["predicted"] == 1, "TP", "FN"),
        np.where(out["predicted"] == 1, "FP", "TN"),
    )
    out["outcome"] = outcome
    out["margin"] = out["score"] - threshold
    # Detected but pointing somewhere else: correct at the image level, useless on the
    # line. Judged on the distance where the dump has one, so that a near miss on a
    # three-pixel target is not counted the same as pointing at the other end of the part.
    if "peak_distance_rel" in out:
        off_target = out["peak_distance_rel"].fillna(0) > tolerance
    else:  # a dump written before the distance existed; NaN must not count as off target
        off_target = out["peak_in_gt"].fillna(True).astype(bool).eq(False)
    out["mislocalised"] = (out["outcome"] == "TP") & off_target
    return out


def roc_points(
    scores: Sequence[float], labels: Sequence[int], max_points: int = 400
) -> pd.DataFrame:
    """(fpr, tpr, threshold) along the ROC, thinned to something a chart can draw."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0 or labels.sum() == labels.size:
        return pd.DataFrame(columns=["fpr", "tpr", "threshold"])
    order = np.argsort(-scores, kind="mergesort")
    ordered = labels[order]
    tpr = np.cumsum(ordered) / max(1, ordered.sum())
    fpr = np.cumsum(1 - ordered) / max(1, (1 - ordered).sum())
    thresholds = scores[order]
    frame = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})
    frame = pd.concat([pd.DataFrame({"fpr": [0.0], "tpr": [0.0], "threshold": [np.inf]}), frame])
    if len(frame) > max_points:
        frame = frame.iloc[:: max(1, len(frame) // max_points)]
    return frame.reset_index(drop=True)


def pr_points(
    scores: Sequence[float], labels: Sequence[int], max_points: int = 400
) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0:
        return pd.DataFrame(columns=["recall", "precision", "threshold"])
    order = np.argsort(-scores, kind="mergesort")
    ordered = labels[order]
    tp = np.cumsum(ordered)
    fp = np.cumsum(1 - ordered)
    frame = pd.DataFrame(
        {
            "recall": tp / max(1, ordered.sum()),
            "precision": tp / np.maximum(tp + fp, 1),
            "threshold": scores[order],
        }
    )
    if len(frame) > max_points:
        frame = frame.iloc[:: max(1, len(frame) // max_points)]
    return frame.reset_index(drop=True)


# ------------------------------------------------------------------------ drawing

#: Anchors of a perceptually ordered colour map (an ``inferno`` approximation). Held here
#: rather than pulled from matplotlib, which the viz extra deliberately does not depend on.
_INFERNO = np.array(
    [
        (0, 0, 4),
        (22, 11, 57),
        (66, 10, 104),
        (106, 23, 110),
        (147, 38, 103),
        (188, 55, 84),
        (221, 81, 58),
        (243, 120, 25),
        (252, 165, 10),
        (246, 215, 70),
        (252, 255, 164),
    ],
    dtype=np.float32,
)

_TURBO = np.array(
    [
        (48, 18, 59),
        (61, 89, 168),
        (39, 150, 235),
        (25, 205, 195),
        (99, 235, 122),
        (183, 246, 62),
        (240, 218, 56),
        (254, 155, 45),
        (232, 84, 20),
        (177, 25, 4),
        (122, 4, 3),
    ],
    dtype=np.float32,
)

COLORMAPS = {"inferno": _INFERNO, "turbo": _TURBO}


def colorize(
    values: np.ndarray, cmap: str | None = "inferno", anchors: np.ndarray | None = None
) -> np.ndarray:
    """Map values already normalised to [0, 1] onto an RGB uint8 image."""
    if anchors is None:
        anchors = COLORMAPS.get(cmap, _INFERNO)
    position = np.clip(values, 0, 1) * (len(anchors) - 1)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(anchors) - 1)
    weight = (position - low)[..., None]
    rgb = anchors[low] * (1 - weight) + anchors[high] * weight
    return rgb.astype(np.uint8)


def normalise(amap: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Scale a map to [0, 1].

    Pass ``vmin``/``vmax`` when two runs are shown side by side: normalising each map by
    its own extremes makes every heatmap look equally confident, which is exactly the
    comparison a reader is trying to make.
    """
    low = float(np.nanmin(amap)) if vmin is None else float(vmin)
    high = float(np.nanmax(amap)) if vmax is None else float(vmax)
    if not np.isfinite(high - low) or high - low <= 0:
        return np.zeros_like(amap, dtype=np.float32)
    return np.clip((amap - low) / (high - low), 0, 1).astype(np.float32)


def run_scale(frame: pd.DataFrame, quantile: float = 0.5) -> tuple[float, float] | None:
    """A colour scale shared by every frame of a run, from the dump's stored extremes.

    Each map is quantised per frame, but ``map_vmin``/``map_vmax`` travel with it and
    :func:`conveyorad.predictions.load_frame` puts it back on the method's own score scale —
    so the frames *are* comparable, and only a per-frame colour stretch destroys that. This
    reads the two columns rather than loading a single map.

    The default takes the **median** frame's range rather than the run's extremes, and that
    is a deliberate trade. This run's per-frame maxima span 0.105 at the 2nd percentile to
    0.387 at the 98th, so a scale covering the hottest frame renders every ordinary one
    nearly black — technically honest, useless to look at. On the median range a typical
    frame uses the whole ramp, colder frames stay dim, and the hottest saturate, which is
    itself the thing worth seeing. Lower ``quantile`` toward 0 to stop the saturation.
    """
    if not {"map_vmin", "map_vmax"} <= set(frame.columns):
        return None
    low = pd.to_numeric(frame["map_vmin"], errors="coerce").dropna()
    high = pd.to_numeric(frame["map_vmax"], errors="coerce").dropna()
    if low.empty or high.empty:
        return None
    return float(low.quantile(quantile)), float(high.quantile(1 - quantile))


def mask_outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """Boundary pixels of a binary mask, by dilation minus the mask itself."""
    if not mask.any():
        return np.zeros_like(mask)
    grown = mask.copy()
    for _ in range(max(1, width)):
        shifted = grown.copy()
        shifted[1:, :] |= grown[:-1, :]
        shifted[:-1, :] |= grown[1:, :]
        shifted[:, 1:] |= grown[:, :-1]
        shifted[:, :-1] |= grown[:, 1:]
        grown = shifted
    return grown & ~mask


def bbox_of(mask: np.ndarray, pad: float = 0.15) -> tuple[int, int, int, int] | None:
    """``(left, top, right, bottom)`` around a mask, padded by a fraction of its size."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    margin_y = int((bottom - top) * pad)
    margin_x = int((right - left) * pad)
    return (
        max(0, left - margin_x),
        max(0, top - margin_y),
        min(mask.shape[1], right + margin_x),
        min(mask.shape[0], bottom + margin_y),
    )


def compose(
    image_path: str | Path,
    amap: np.ndarray | None = None,
    *,
    truth_path: str | Path | None = None,
    object_path: str | Path | None = None,
    alpha: float = 0.6,
    cmap: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
    show_truth: bool = True,
    crop_to_object: bool = False,
    peak: tuple[int, int] | None = None,
    width: int = 520,
    top_ratio: float | None = None,
    inside_object_only: bool = False,
) -> Image.Image:
    """One frame with its anomaly map over it and the ground truth outlined.

    The map is blended with an opacity proportional to its own value, so cold regions stay
    transparent and the image underneath remains readable — a flat alpha hides the part and
    makes every map look like a blob. Ground truth is drawn as an outline, never a fill,
    because a filled mask covers the pixels the map is being judged on.

    ``top_ratio`` draws **only** the hottest fraction of the map, and is how to see what an
    image score is actually made of: Dinomaly's is the mean of the hottest 1 %
    (``top_ratio=0.01``), so at that setting this shows the score's entire input, which is
    around 40 of 4 000 object pixels. A defect that lifts a region without owning the single
    hottest pixel appears here; under a peak marker it does not. The fraction is taken
    inside the object mask when one is given, since that is the population every metric uses.

    ``inside_object_only`` stops the map being drawn outside the object.
    :meth:`conveyorad.methods.crop.Crop.paste_back` fills everything beyond the Phase 1 crop
    window with the crop map's *own minimum* — a per-frame constant that moves as the part
    enters and leaves, and not a measurement. Under a per-frame scale it is always the
    minimum and so invisible; against a fixed scale it repaints the background frame to
    frame, which reads as the map changing when nothing has.
    """
    image = Image.open(image_path).convert("RGB")
    canvas = np.asarray(image).astype(np.float32)
    height, width_px = canvas.shape[:2]

    truth = None
    if truth_path and Path(truth_path).exists():
        truth = np.asarray(Image.open(truth_path).resize((width_px, height), Image.NEAREST)) > 0
        if truth.ndim == 3:
            truth = truth.any(axis=2)

    obj = None
    if object_path and Path(object_path).exists():
        obj = np.asarray(Image.open(object_path).resize((width_px, height), Image.NEAREST))
        if obj.ndim == 3:
            obj = obj.any(axis=2)
        obj = obj > 0

    if amap is not None:
        resized = np.asarray(
            Image.fromarray(np.asarray(amap, dtype=np.float32)).resize(
                (width_px, height), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        inside = obj if obj is not None else np.ones(resized.shape, dtype=bool)
        low, high = vmin, vmax
        visible = inside if (inside_object_only or top_ratio) else np.ones_like(inside)
        if top_ratio and inside.any():
            # Rescale from the cut so the kept set is coloured across the full ramp; at 1 %
            # a handful of pixels all sitting at the top of the run's range would otherwise
            # render as one flat colour.
            cut = float(np.quantile(resized[inside], 1 - top_ratio))
            visible = inside & (resized >= cut)
            low, high = cut, float(resized[inside].max())
        strength = normalise(resized, low, high)
        rgb = colorize(strength, cmap).astype(np.float32)
        weight = (alpha * strength) * visible
        canvas = canvas * (1 - weight[..., None]) + rgb * weight[..., None]

    if show_truth and truth is not None and truth.any():
        outline = mask_outline(truth, width=max(2, height // 400))
        canvas[outline] = (0.0, 255.0, 120.0)

    if peak is not None and amap is not None:
        y = int(peak[0] / amap.shape[0] * height)
        x = int(peak[1] / amap.shape[1] * width_px)
        canvas = _draw_cross(canvas, y, x, size=max(8, height // 60))

    box = bbox_of(obj) if (crop_to_object and obj is not None) else None

    out = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    if box is not None:
        out = out.crop(box)
    if out.width > width:
        out = out.resize((width, max(1, round(out.height * width / out.width))))
    return out


def _draw_cross(canvas: np.ndarray, y: int, x: int, size: int, colour=(80, 200, 255)) -> np.ndarray:
    """Mark the map's hottest pixel — where the method actually pointed."""
    height, width = canvas.shape[:2]
    y0, y1 = max(0, y - size), min(height, y + size + 1)
    x0, x1 = max(0, x - size), min(width, x + size + 1)
    thickness = max(1, size // 6)
    canvas[max(0, y - thickness) : y + thickness + 1, x0:x1] = colour
    canvas[y0:y1, max(0, x - thickness) : x + thickness + 1] = colour
    return canvas


#: Ramps for shading *tables*, kept apart from the heatmap colour maps above: a table is
#: read as text, so these stay light enough for dark type. Rolled by hand because
#: ``Styler.background_gradient`` pulls in matplotlib, which nothing else here needs.
TABLE_RAMPS = {
    "blues": np.array(
        [(247, 251, 255), (198, 219, 239), (107, 174, 214), (49, 130, 189), (8, 81, 156)],
        dtype=np.float32,
    ),
    "redgreen": np.array(
        [(215, 48, 39), (252, 141, 89), (254, 224, 139), (145, 207, 96), (26, 152, 80)],
        dtype=np.float32,
    ),
    "diverging": np.array(
        [(178, 24, 43), (239, 138, 98), (247, 247, 247), (103, 169, 207), (33, 102, 172)],
        dtype=np.float32,
    ),
}


def heat_style(
    frame: pd.DataFrame,
    vmin: float = 0.5,
    vmax: float = 1.0,
    ramp: str = "blues",
    subset: Sequence[str] | None = None,
) -> pd.DataFrame:
    """CSS background colours for a table, for ``Styler.apply(..., axis=None)``.

    Values outside ``[vmin, vmax]`` clamp, and anything non-numeric is left unshaded.
    """
    anchors = TABLE_RAMPS[ramp]
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for column in frame.columns:
        if subset is not None and column not in subset:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().all():
            continue
        scaled = ((values - vmin) / (vmax - vmin)).clip(0, 1)
        for index, value in scaled.items():
            if pd.isna(value):
                continue
            rgb = colorize(np.array([[value]], dtype=np.float32), None, anchors)[0, 0]
            # Dark type on a light cell, light type on a dark one.
            luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            colour = "#111" if luminance > 140 else "#fff"
            styles.loc[index, column] = (
                f"background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]}); color: {colour}"
            )
    return styles


def colorbar(width: int = 260, height: int = 14, cmap: str = "inferno") -> Image.Image:
    ramp = np.tile(np.linspace(0, 1, width, dtype=np.float32), (height, 1))
    return Image.fromarray(colorize(ramp, cmap))


# ------------------------------------------------------------------- frame lookup


def frame_paths(record: dict, dataset_root: str | Path) -> dict:
    """Absolute paths to the image and masks a record refers to."""
    root = Path(dataset_root).expanduser()
    image = Path(record["image"])
    if not image.is_absolute():
        image = root / image
    directory, stem = image.parent, image.stem
    anomaly = directory / f"{stem}.png"
    return {
        "image": image,
        "object": directory / f"{stem}_bg.png",
        "anomaly": anomaly if anomaly.exists() else None,
        "typed": directory / f"{stem}_type.png",
    }


def heatmap_for(predictions_dir: str | Path, record: dict) -> np.ndarray | None:
    return load_frame(predictions_dir, record)


# ------------------------------------------------------------------ segmenter errors

#: Where ``train_segmenter.py`` / ``dump_segmentation.py`` put per-frame segmentation dumps.
DEFAULT_SEGMENTER_ROOTS = ("outputs/segmenters",)

#: The ways a Phase 2 segmenter can be wrong about a frame, worst first. A missed object
#: leaves the frame unscored, a phantom one scores whatever the crop lands on, and a low IoU
#: moves the crop — which of the three it was decides what the anomaly model saw.
SEGMENTATION_ERRORS = ("missed object", "phantom object", "low IoU")

#: Fill colours of :func:`segmentation_overlay`.
SEGMENTATION_COLOURS = {
    "agreed": (0, 200, 120),
    "missed": (40, 120, 255),
    "extra": (255, 50, 50),
}


@dataclass
class SegmenterDump:
    id: str
    directory: Path
    split: str
    variant: str
    partition: str


def discover_segmenter_dumps(roots: Iterable[str | Path]) -> list[SegmenterDump]:
    """Every ``{split}/{variant}/frames-{partition}/segmentation.jsonl`` under ``roots``."""
    from conveyorad.segmentation import SEGMENTATION_RECORDS_FILE

    dumps = []
    for raw in roots:
        root = Path(raw).expanduser()
        if not root.is_dir():
            continue
        for path in sorted(root.rglob(f"frames-*/{SEGMENTATION_RECORDS_FILE}")):
            directory = path.parent
            checkpoint = directory.parent.relative_to(root).parts
            partition = directory.name.removeprefix("frames-")
            dumps.append(
                SegmenterDump(
                    id=f"{'/'.join(checkpoint)} · {partition}",
                    directory=directory,
                    split=checkpoint[0] if checkpoint else "?",
                    variant="/".join(checkpoint[1:]) or "?",
                    partition=partition,
                )
            )
    return dumps


def segmentation_frame(directory: str | Path) -> pd.DataFrame:
    from conveyorad.segmentation import read_segmentation_records

    frame = pd.DataFrame(read_segmentation_records(directory))
    if frame.empty:
        return frame
    frame["iou"] = pd.to_numeric(frame["iou"], errors="coerce")
    return frame


def label_segmentation_errors(frame: pd.DataFrame, iou_threshold: float) -> pd.DataFrame:
    """Add ``error``: one of :data:`SEGMENTATION_ERRORS`, or ``ok``.

    An object that is both in view and predicted present is a low-IoU error below the
    threshold. A frame with nothing in view and nothing predicted has no IoU and is ``ok``.
    """
    out = frame.copy()
    in_view, present = out["object_in_view"].astype(bool), out["predicted_present"].astype(bool)
    out["error"] = np.select(
        [
            in_view & ~present,
            ~in_view & present,
            in_view & present & (out["iou"].fillna(0) < iou_threshold),
        ],
        list(SEGMENTATION_ERRORS),
        default="ok",
    )
    return out


def segmentation_errors(frame: pd.DataFrame, kinds: Sequence[str]) -> pd.DataFrame:
    """The error frames of ``kinds``, worst first: by kind, then by IoU."""
    errors = frame[frame["error"].isin(kinds)].copy()
    errors["_rank"] = errors["error"].map({k: i for i, k in enumerate(SEGMENTATION_ERRORS)})
    return errors.sort_values(["_rank", "iou"], na_position="first").drop(columns="_rank")


def passage_error_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per passage: error frames per camera and the worst IoU, most errors first."""
    if frame.empty:
        return pd.DataFrame()
    errors = frame.assign(is_error=frame["error"] != "ok")
    counts = errors.pivot_table(
        index="passage", columns="camera", values="is_error", aggfunc="sum", fill_value=0
    )
    counts.columns = [f"errors {c}" for c in counts.columns]
    summary = errors.groupby("passage").agg(
        condition=("condition", "first"),
        label=("passage_label", "first"),
        frames=("id", "size"),
        errors=("is_error", "sum"),
        worst_iou=("iou", "min"),
    )
    table = summary.join(counts).reset_index()
    return table.sort_values(["errors", "worst_iou"], ascending=[False, True])


def segmentation_overlay(
    image_path: str | Path,
    predicted_path: str | Path | None,
    reference_path: str | Path | None,
    *,
    alpha: float = 0.5,
    width: int = 520,
    crop: bool = False,
) -> Image.Image:
    """One frame with the predicted mask compared, pixel by pixel, to the reference.

    Green where both agree, blue where the reference has the part and the prediction does
    not (missed), red where the prediction claims pixels the reference does not (extra).
    ``crop`` zooms on both masks together, so a phantom object far from the part stays in
    the picture.
    """
    with Image.open(image_path) as image:
        # DCT-scaled decode: three 4.5 Mpx JPEGs per slider step is otherwise slow.
        target = width * (4 if crop else 1)
        image.draft("RGB", (target, max(1, round(image.height * target / image.width))))
        image = image.convert("RGB")
        canvas = np.asarray(image).astype(np.float32)
    height, width_px = canvas.shape[:2]

    def load(path) -> np.ndarray:
        if path is None or not Path(path).exists():
            return np.zeros((height, width_px), dtype=bool)
        with Image.open(path) as mask:
            arr = np.asarray(mask.convert("L").resize((width_px, height), Image.NEAREST)) > 0
        return arr

    predicted, reference = load(predicted_path), load(reference_path)
    colours = SEGMENTATION_COLOURS
    for region, colour in (
        (predicted & reference, colours["agreed"]),
        (reference & ~predicted, colours["missed"]),
        (predicted & ~reference, colours["extra"]),
    ):
        if region.any():
            canvas[region] = canvas[region] * (1 - alpha) + np.array(colour, np.float32) * alpha
    outline = mask_outline(reference, width=max(1, height // 500))
    canvas[outline] = (255.0, 255.0, 255.0)

    out = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    box = bbox_of(predicted | reference, pad=0.3) if crop else None
    if box is not None:
        out = out.crop(box)
    if out.width != width:
        out = out.resize((width, max(1, round(out.height * width / out.width))))
    return out


def dump_meta(predictions_dir: str | Path) -> dict:
    return read_meta(predictions_dir)
