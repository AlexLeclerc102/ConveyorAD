"""The ConveyorAD evaluation harness.

One pass over a split's frames, producing every number the benchmark reports:

* **frame** (image) AUROC / AP, overall and broken down by condition, camera and defect
  class;
* **pixel** AUROC / AP / PRO, overall and per condition;
* **view** and **passage** AUROC / AP, obtained by pooling the frame scores — the coarser
  units are never predicted directly, so a method only ever has to score single images.

Two things the harness refuses to average away:

* **Conditions.** ``robustness`` is the point of the dataset; a single mean over a test
  set that is 52 %% nominal would hide it. Conditions where one class is absent at that
  unit are reported as skipped rather than silently given a meaningless AUROC — see
  :meth:`conveyorad.splits.Split.unevaluable_conditions`.
* **Phases.** Phase 1 hands the model the object mask, so it scores only object pixels and
  drops the 14 frames where the part is out of view; Phase 2 scores the whole frame and
  keeps them. Passing the phase is mandatory because the two numbers are not comparable.

Usage::

    from conveyorad import load_split
    from conveyorad.evaluate import evaluate

    split = load_split("one_class_nominal")
    result = evaluate(split, my_predictor, phase=1)
    print(result.to_markdown())
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from conveyorad.index import CAMERAS, Frame, Passage
from conveyorad.metrics import (
    PixelAccumulator,
    PixelMetrics,
    average_precision,
    bootstrap_auroc_ci,
    roc_auc,
)
from conveyorad.splits import Partition, Split, frame_defect_classes, frame_label

Phase = Literal[1, 2]

#: How per-frame scores become a view- or passage-level score. ``mean`` is the default,
#: measured rather than argued: over the ten runs on disk it beats ``max`` by ~0.05 view
#: AUROC, replicated independently on ``one_class_nominal`` and ``one_class_all_conditions``
#: (see ``scripts/pooling_sweep.py`` and README §7.4).
#:
#: ``max`` was the default first, on the a-priori argument that a passage is defective if
#: the defect is visible in *any* frame, so a mean over the 546 of 1 924 NOK test frames
#: that show nothing dilutes the evidence. That argument is sound and empirically wrong:
#: it counts the dilution and ignores the other tail, where a distractor entering the belt
#: for two frames owns the maximum of a whole view. The dilution is bounded and the
#: distractor is not. The same holds one level up, where the three cameras are fused: the
#: any-frame argument sounds stronger there — a defect one camera sees is real evidence
#: about the part — but max-over-cameras only ties `mean` for methods with no weak camera
#: and loses by 0.11-0.13 for the rest, so a fused run pools every frame of a passage,
#: across all three cameras, with this same rule (README §8).
#:
#: ``top5`` is the middle ground, and is what to report if single-frame false positives
#: dominate. A 10% trimmed mean was also swept and is statistically indistinguishable
#: from ``mean`` (10-11 wins over 30 run x camera pairs), so ``mean`` wins on simplicity.
POOLERS: dict[str, Callable[[np.ndarray], float]] = {
    "max": lambda s: float(s.max()),
    "mean": lambda s: float(s.mean()),
    "top5": lambda s: float(np.sort(s)[-5:].mean()),
}

DEFAULT_POOLING = "mean"


@dataclass(frozen=True)
class FramePrediction:
    """What a method returns for one image.

    ``score`` is the image-level anomaly score: higher means more anomalous, and the scale
    is free — every headline metric is rank-based. ``anomaly_map`` is the per-pixel score
    at native resolution (it is resized if not); omit it to evaluate image level only.
    """

    score: float
    anomaly_map: np.ndarray | None = None


class Predictor(Protocol):
    """Anything callable on a :class:`~conveyorad.index.Frame`.

    Returning a bare float is allowed and means "image level only".
    """

    def __call__(self, frame: Frame) -> FramePrediction | float: ...


@dataclass(frozen=True)
class FrameObservation:
    """Everything the harness knows about one frame, at the moment it scores it.

    Handed to the optional ``recorder`` of :func:`evaluate`. The metrics reduce a run to a
    handful of AUROCs and drop this; a failure analysis needs exactly this, and re-deriving
    it costs a second full inference pass. ``truth`` and ``object_mask`` are the arrays the
    harness had already decoded — ``truth`` is ``None`` when the method returned no map,
    since nothing then required reading the ground truth.
    """

    frame: Frame
    passage: Passage
    camera: str
    label: int
    prediction: FramePrediction
    object_mask: np.ndarray | None = None
    truth: np.ndarray | None = None
    defect_classes: tuple[str, ...] = ()
    unseen_defect: bool = False


class Recorder(Protocol):
    """Anything the harness can hand a :class:`FrameObservation` to.

    :class:`conveyorad.predictions.PredictionWriter` is the implementation that ships.
    """

    def __call__(self, observation: FrameObservation) -> None: ...


# ---------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------


@dataclass
class UnitMetrics:
    """Detection result for one group at one evaluation unit."""

    n_normal: int
    n_anomalous: int
    auroc: float | None
    ap: float | None
    #: 95% percentile bootstrap interval on ``auroc``, resampling whole passages — see
    #: :func:`conveyorad.metrics.bootstrap_auroc_ci`. ``None`` on a group too small or
    #: single-class to have one, and on results written before intervals existed.
    auroc_ci: tuple[float, float] | None = None

    @property
    def evaluable(self) -> bool:
        return bool(self.n_normal and self.n_anomalous)

    def as_dict(self) -> dict:
        return {
            "n_normal": self.n_normal,
            "n_anomalous": self.n_anomalous,
            "auroc": self.auroc,
            "ap": self.ap,
            "auroc_ci": list(self.auroc_ci) if self.auroc_ci else None,
        }


@dataclass
class EvalResult:
    split: str
    partition: str
    phase: int
    n_frames: int
    has_maps: bool
    frame: dict[str, UnitMetrics] = field(default_factory=dict)
    frame_by_condition: dict[str, UnitMetrics] = field(default_factory=dict)
    frame_by_camera: dict[str, UnitMetrics] = field(default_factory=dict)
    frame_by_defect_class: dict[str, UnitMetrics] = field(default_factory=dict)
    pixel: dict[str, PixelMetrics] = field(default_factory=dict)
    pixel_by_condition: dict[str, PixelMetrics] = field(default_factory=dict)
    view: dict[str, dict[str, UnitMetrics]] = field(default_factory=dict)
    passage: dict[str, dict[str, UnitMetrics]] = field(default_factory=dict)
    skipped: dict[str, list[str]] = field(default_factory=dict)
    pooling: str = DEFAULT_POOLING
    exclude_unseen_defects: bool = False
    #: Wall-clock seconds :meth:`~conveyorad.methods.base.Method.fit` took to produce the
    #: checkpoint(s) behind this result. A single float for one model (``joint``, or one
    #: camera of ``per-camera``); a ``{camera: seconds}`` dict for ``fused``, which trains
    #: three. ``None`` if not measured (e.g. training-free methods, or an older run).
    train_seconds: float | dict[str, float] | None = None
    #: Mean seconds of inference per frame, keyed by the device it was measured on (e.g.
    #: ``{"cuda": ..., "cpu": ...}``) — set by ``run_benchmark.py`` after evaluation, not by
    #: the harness itself, since it requires reloading the checkpoint per device.
    inference_seconds_per_frame: dict[str, float] = field(default_factory=dict)

    # -- convenience ------------------------------------------------------------

    @property
    def headline(self) -> dict[str, float | None]:
        """The four numbers that belong in a results table row."""
        pixel = self.pixel.get("all")
        return {
            "frame_auroc": self.frame["all"].auroc,
            "pixel_auroc": pixel.auroc if pixel else None,
            "pro": pixel.pro if pixel else None,
            "passage_auroc": self.passage[self.pooling]["all"].auroc,
        }

    def as_dict(self) -> dict:
        def units(d: dict[str, UnitMetrics]) -> dict:
            return {k: v.as_dict() for k, v in d.items()}

        return {
            "split": self.split,
            "partition": self.partition,
            "phase": self.phase,
            "n_frames": self.n_frames,
            "pooling": self.pooling,
            "exclude_unseen_defects": self.exclude_unseen_defects,
            "train_seconds": self.train_seconds,
            "inference_seconds_per_frame": self.inference_seconds_per_frame,
            "headline": self.headline,
            "frame": units(self.frame),
            "frame_by_condition": units(self.frame_by_condition),
            "frame_by_camera": units(self.frame_by_camera),
            "frame_by_defect_class": units(self.frame_by_defect_class),
            "pixel": {k: v.as_dict() for k, v in self.pixel.items()},
            "pixel_by_condition": {k: v.as_dict() for k, v in self.pixel_by_condition.items()},
            "view": {p: units(g) for p, g in self.view.items()},
            "passage": {p: units(g) for p, g in self.passage.items()},
            "skipped": self.skipped,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent)

    def to_markdown(self) -> str:
        def fmt(x: float | None) -> str:
            return "–" if x is None else f"{x:.3f}"

        lines = [
            f"### {self.split} — {self.partition}, Phase {self.phase}",
            "",
            f"{self.n_frames} frames scored"
            + ("" if self.has_maps else ", **image level only** (no anomaly maps)")
            + f"; pooling `{self.pooling}`"
            + (", unseen-defect frames excluded" if self.exclude_unseen_defects else "")
            + ".",
            "",
        ]
        if self.train_seconds is not None or self.inference_seconds_per_frame:
            if isinstance(self.train_seconds, dict):
                train_str = ", ".join(f"{c} {t:.1f}s" for c, t in self.train_seconds.items())
            elif self.train_seconds is not None:
                train_str = f"{self.train_seconds:.1f}s"
            else:
                train_str = "–"
            infer_str = (
                ", ".join(
                    f"{d} {s * 1000:.1f} ms/frame"
                    for d, s in self.inference_seconds_per_frame.items()
                )
                or "–"
            )
            lines += [f"Training time: {train_str}. Inference: {infer_str}.", ""]
        lines += [
            "| Unit | n normal | n anomalous | AUROC | AP |",
            "|---|---:|---:|---:|---:|",
        ]
        rows: list[tuple[str, UnitMetrics]] = [("frame", self.frame["all"])]
        rows += [(f"view ({self.pooling})", self.view[self.pooling]["all"])]
        rows += [(f"passage ({self.pooling})", self.passage[self.pooling]["all"])]
        for name, m in rows:
            lines.append(
                f"| {name} | {m.n_normal} | {m.n_anomalous} | {fmt(m.auroc)} | {fmt(m.ap)} |"
            )

        if self.has_maps:
            p = self.pixel["all"]
            lines += [
                "",
                "| Pixel | n positive | n negative | AUROC | AP | PRO |",
                "|---|---:|---:|---:|---:|---:|",
                (
                    f"| all | {p.n_positive} | {p.n_negative} | {fmt(p.auroc)} |"
                    f" {fmt(p.ap)} | {fmt(p.pro)} |"
                ),
            ]

        lines += ["", "**Per condition**", ""]
        header = "| Condition | frame AUROC | frame AP |"
        rule = "|---|---:|---:|"
        if self.has_maps:
            header += " pixel AUROC | PRO |"
            rule += "---:|---:|"
        lines += [header, rule]
        for cond, m in self.frame_by_condition.items():
            row = f"| {cond} | {fmt(m.auroc)} | {fmt(m.ap)} |"
            if self.has_maps:
                pm = self.pixel_by_condition.get(cond)
                row += f" {fmt(pm.auroc if pm else None)} | {fmt(pm.pro if pm else None)} |"
            lines.append(row)

        if self.frame_by_camera:
            lines += [
                "",
                "**Per camera (frame level)**",
                "",
                "| Camera | AUROC | AP |",
                "|---|---:|---:|",
            ]
            for cam, m in self.frame_by_camera.items():
                lines.append(f"| {cam} | {fmt(m.auroc)} | {fmt(m.ap)} |")
            aurocs = [m.auroc for m in self.frame_by_camera.values() if m.auroc is not None]
            if aurocs:
                lines.append(f"| **mean** | {fmt(float(np.mean(aurocs)))} | |")

        if self.frame_by_defect_class:
            lines += [
                "",
                "**Per defect class (frame level, class positives vs all negatives)**",
                "",
                "| Class | n anomalous | AUROC | AP |",
                "|---|---:|---:|---:|",
            ]
            for cls, m in self.frame_by_defect_class.items():
                lines.append(f"| {cls} | {m.n_anomalous} | {fmt(m.auroc)} | {fmt(m.ap)} |")

        skipped = {u: c for u, c in self.skipped.items() if c}
        if skipped:
            lines += ["", "**Skipped** (only one class present at that unit):", ""]
            for unit, conds in skipped.items():
                lines.append(f"* {unit}: {', '.join(conds)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------
# the harness
# ---------------------------------------------------------------------------------


@dataclass
class _Group:
    """Scores, labels and the passage each came from.

    The passage is carried so the interval can resample it: at frame level the members of
    one passage are one observation, not thirty-three. At view and passage level one
    observation already *is* one unit, and the cluster only matters for a ``fused`` or
    ``joint`` run, where a passage contributes three views.
    """

    scores: list[float] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    clusters: list[str] = field(default_factory=list)

    def add(self, score: float, label: int, cluster: str) -> None:
        self.scores.append(score)
        self.labels.append(label)
        self.clusters.append(cluster)

    def compute(self) -> UnitMetrics:
        labels = np.asarray(self.labels, dtype=int)
        scores = np.asarray(self.scores, dtype=float)
        n_pos = int(labels.sum())
        return UnitMetrics(
            n_normal=int(labels.size - n_pos),
            n_anomalous=n_pos,
            auroc=roc_auc(scores, labels),
            ap=average_precision(scores, labels),
            auroc_ci=bootstrap_auroc_ci(scores, labels, self.clusters),
        )


def _as_prediction(out: FramePrediction | float) -> FramePrediction:
    if isinstance(out, FramePrediction):
        return out
    return FramePrediction(score=float(out))


def _load_mask(path, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    from PIL import Image

    arr = np.asarray(Image.open(path)) > 0
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(f"mask {path} is {arr.shape}, expected {expected_shape}")
    return arr


def _frame_shape(frame: Frame, object_mask: np.ndarray | None) -> tuple[int, int]:
    """(height, width) of a frame, without decoding it when it can be avoided."""
    if object_mask is not None:
        return object_mask.shape
    from PIL import Image

    with Image.open(frame.image) as image:  # header only, no pixel decode
        width, height = image.size
    return height, width


def pixel_region(object_mask: np.ndarray | None, truth: np.ndarray) -> np.ndarray | None:
    """The pixels a pixel metric is computed over: the object mask **or** the defect.

    The reference object mask does not contain every defect (README §6, issue 8). A broken
    terminal slot sits on the part's outline and its polygon runs a few pixels past the
    mask — 4.1 % of the class's pixels on cameras 0 and 2 — and the mask follows the visible
    silhouette, so the empty socket of a missing corner screw falls outside it. Scoring over
    the object mask alone silently drops those positives. The union keeps every negative the
    object mask defined and adds back exactly the defect pixels it cut off, so no negative
    changes and no positive is lost.
    """
    if object_mask is None:
        return None
    return object_mask | truth


def _resize_map(anomaly_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bring a prediction to ground-truth resolution.

    Methods routinely score on a downscaled input; upsampling here rather than requiring
    native-resolution output keeps that from being a silent shape error.
    """
    if anomaly_map.shape == shape:
        return anomaly_map
    from PIL import Image

    height, width = shape
    resized = Image.fromarray(np.asarray(anomaly_map, dtype=np.float32)).resize(
        (width, height), Image.BILINEAR
    )
    return np.asarray(resized, dtype=np.float32)


def evaluate(
    split: Split,
    predictor: Predictor,
    *,
    phase: Phase = 1,
    partition: Partition = "test",
    cameras: Iterable[str] | None = None,
    pooling: str = DEFAULT_POOLING,
    exclude_unseen_defects: bool = False,
    per_defect_class: bool = True,
    recorder: Recorder | None = None,
    progress: bool = True,
) -> EvalResult:
    """Score every frame of ``partition`` and reduce to the benchmark's three units.

    ``phase=1`` restricts pixel metrics to the object mask ``{frame}_bg.png`` and drops
    frames where the object is out of view; ``phase=2`` scores the full frame and keeps
    them. ``cameras`` restricts evaluation to a subset — pass one camera when following
    the default per-camera protocol, then combine the three results.

    ``exclude_unseen_defects`` drops, from the **frame and pixel** metrics, the frames of
    defective passages whose defect isn't visible in that frame — a sensitivity check
    (§7) confirming a result does not hinge on counting them as negatives. They are still
    pooled into the view and passage scores, because at those units they are part of the
    passage whatever they show.

    ``recorder`` is called once per scored frame with a :class:`FrameObservation`, including
    the unseen-defect frames an ``exclude_unseen_defects`` run leaves out of the metrics
    (flagged as such). Pass a :class:`conveyorad.predictions.PredictionWriter` to keep the
    per-frame scores and maps for a failure analysis; the metrics themselves are unaffected.
    """
    if pooling not in POOLERS:
        raise ValueError(f"pooling must be one of {sorted(POOLERS)}, got {pooling!r}")
    if phase not in (1, 2):
        raise ValueError(f"phase must be 1 or 2, got {phase!r}")
    wanted_cameras = set(cameras) if cameras is not None else set(CAMERAS)

    frames_all = _Group()
    by_condition: dict[str, _Group] = defaultdict(_Group)
    by_camera: dict[str, _Group] = defaultdict(_Group)
    #: ``(score, passage key)`` — the key so the interval can resample whole passages.
    class_scores: dict[str, list[tuple[float, str]]] = defaultdict(list)
    negatives: list[tuple[float, str]] = []

    pixel_all = PixelAccumulator()
    pixel_by_condition: dict[str, PixelAccumulator] = defaultdict(PixelAccumulator)

    view_groups: dict[str, _Group] = {p: _Group() for p in POOLERS}
    view_by_condition: dict[str, dict[str, _Group]] = {p: defaultdict(_Group) for p in POOLERS}
    passage_scores: dict[str, list[float]] = defaultdict(list)
    passage_meta: dict[str, tuple[int, str]] = {}

    n_frames = 0
    has_maps = False

    view_items = list(split.views(partition))
    if progress:
        try:
            from tqdm import tqdm

            view_items = tqdm(view_items, desc=f"{split.name}/{partition} phase {phase}")
        except ImportError:  # pragma: no cover - tqdm is a hard dep, but keep it optional
            pass

    for passage, camera_id, view, view_label in view_items:
        if camera_id not in wanted_cameras:
            continue
        condition = passage.passage_type
        want_classes = per_defect_class or recorder is not None
        annotations = view.load_annotations() if want_classes else None

        view_frame_scores: list[float] = []
        for frame in view.frames:
            object_mask = None
            if phase == 1:
                object_mask = _load_mask(frame.object_mask)
                if not object_mask.any():
                    continue  # part not in this camera's field of view yet, or already gone

            label = frame_label(frame)
            prediction = _as_prediction(predictor(frame))
            score = float(prediction.score)
            n_frames += 1

            view_frame_scores.append(score)
            passage_scores[passage.key].append(score)

            unseen_defect = exclude_unseen_defects and passage.label == "NOK" and label == 0
            classes = (
                frame_defect_classes(frame, annotations)
                if annotations is not None and label
                else set()
            )

            truth = None
            if prediction.anomaly_map is not None and not unseen_defect:
                has_maps = True
                if frame.anomaly_mask is not None:
                    truth = _load_mask(frame.anomaly_mask)
                else:  # a normal frame ships no anomaly mask at all
                    truth = np.zeros(_frame_shape(frame, object_mask), dtype=bool)
                amap = _resize_map(prediction.anomaly_map, truth.shape)
                region = pixel_region(object_mask, truth)
                pixel_all.add(amap, truth, region)
                pixel_by_condition[condition].add(amap, truth, region)

            if recorder is not None:
                recorder(
                    FrameObservation(
                        frame=frame,
                        passage=passage,
                        camera=camera_id,
                        label=label,
                        prediction=prediction,
                        object_mask=object_mask,
                        truth=truth,
                        defect_classes=tuple(sorted(classes)),
                        unseen_defect=unseen_defect,
                    )
                )

            if unseen_defect:
                continue

            frames_all.add(score, label, passage.key)
            by_condition[condition].add(score, label, passage.key)
            by_camera[camera_id].add(score, label, passage.key)

            if per_defect_class:
                if label:
                    for cls in classes:
                        class_scores[cls].append((score, passage.key))
                else:
                    negatives.append((score, passage.key))

        if not view_frame_scores:
            continue
        arr = np.asarray(view_frame_scores, dtype=float)
        for name, pool in POOLERS.items():
            pooled = pool(arr)
            view_groups[name].add(pooled, view_label, passage.key)
            view_by_condition[name][condition].add(pooled, view_label, passage.key)
        passage_meta[passage.key] = (int(passage.label == "NOK"), condition)

    if n_frames == 0:
        raise ValueError(
            f"no frames evaluated for {split.name}/{partition} "
            f"with cameras={sorted(wanted_cameras)}"
        )

    passage_groups: dict[str, _Group] = {p: _Group() for p in POOLERS}
    passage_by_condition: dict[str, dict[str, _Group]] = {p: defaultdict(_Group) for p in POOLERS}
    for key, scores in passage_scores.items():
        label, condition = passage_meta[key]
        arr = np.asarray(scores, dtype=float)
        for name, pool in POOLERS.items():
            pooled = pool(arr)
            passage_groups[name].add(pooled, label, key)
            passage_by_condition[name][condition].add(pooled, label, key)

    def evaluable(groups: dict[str, _Group]) -> dict[str, UnitMetrics]:
        return {k: g.compute() for k, g in sorted(groups.items())}

    result = EvalResult(
        split=split.name,
        partition=partition,
        phase=int(phase),
        n_frames=n_frames,
        has_maps=has_maps,
        pooling=pooling,
        exclude_unseen_defects=exclude_unseen_defects,
        frame={"all": frames_all.compute()},
        frame_by_condition=evaluable(by_condition),
        frame_by_camera=evaluable(by_camera),
        view={
            name: {"all": g.compute(), **evaluable(view_by_condition[name])}
            for name, g in view_groups.items()
        },
        passage={
            name: {"all": g.compute(), **evaluable(passage_by_condition[name])}
            for name, g in passage_groups.items()
        },
    )

    if per_defect_class and negatives:
        neg = np.asarray([s for s, _ in negatives], dtype=float)
        neg_keys = [k for _, k in negatives]
        for cls, pos in sorted(class_scores.items()):
            scores = np.concatenate([neg, np.asarray([s for s, _ in pos], dtype=float)])
            labels = np.concatenate([np.zeros(neg.size, int), np.ones(len(pos), int)])
            result.frame_by_defect_class[cls] = UnitMetrics(
                n_normal=int(neg.size),
                n_anomalous=len(pos),
                auroc=roc_auc(scores, labels),
                ap=average_precision(scores, labels),
                auroc_ci=bootstrap_auroc_ci(scores, labels, neg_keys + [k for _, k in pos]),
            )

    if has_maps:
        result.pixel = {"all": pixel_all.compute()}
        result.pixel_by_condition = {
            cond: acc.compute() for cond, acc in sorted(pixel_by_condition.items())
        }

    result.skipped = {
        "frame": sorted(c for c, m in result.frame_by_condition.items() if not m.evaluable),
        "view": sorted(
            c for c, m in result.view[pooling].items() if c != "all" and not m.evaluable
        ),
        "passage": sorted(
            c for c, m in result.passage[pooling].items() if c != "all" and not m.evaluable
        ),
    }
    return result


def evaluate_per_camera(
    split: Split, predictor_factory: Callable[[str], Predictor], **kwargs
) -> dict[str, EvalResult]:
    """Run the default protocol: one model per camera, evaluated independently.

    ``predictor_factory(camera_id)`` returns the predictor trained on that camera. The
    three views differ enough in scale and angle that this is the benchmark's default;
    a single joint model is the harder variant and is run through :func:`evaluate`
    directly.
    """
    return {
        camera: evaluate(split, predictor_factory(camera), cameras=[camera], **kwargs)
        for camera in CAMERAS
    }
