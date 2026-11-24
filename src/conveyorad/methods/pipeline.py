"""Everything between a JPEG on disk and a :class:`~conveyorad.evaluate.FramePrediction`.

Two jobs, one class:

* **Phase 2 inference.** A segmenter predicts the object mask, and a Phase 1 anomaly
  checkpoint is run on the crop centred on that prediction — the same per-camera window,
  so the checkpoint sees its training distribution up to segmentation error (README §9).
  The prediction carries the mask and the object-present decision the harness scores.
* **Cost measurement, both phases.** :mod:`conveyorad.cost` times this, not a method's
  ``predict`` alone, so segmentation, decode, crop, the network and the paste back to native
  resolution are all inside the number. In Phase 1 the segmenter is absent and the mask is
  read from disk, which is what "given" means.

**Streaming.** A :class:`Pipeline` holds no frames and never asks for one; it answers the
frame it is handed, and keeps no state from one frame to the next.

**When no object is predicted, nothing is scored.** The anomaly model does not run, and the
prediction carries the segmentation (``object_present=False``) with no score and no map.
There is no part to inspect, so any score would only describe whatever the crop happened to
fall on — an empty belt at the image centre, or a distractor — and each method used to turn
an empty mask into a different number (PatchCore scored it exactly 0, Dinomaly and
EfficientAD scored the unmasked centre crop). The harness leaves such a frame out of every
anomaly metric and counts the decision in the object-present table; a view or passage in
which no frame had an object is scored as anomalous, because a part the pipeline never found
cannot pass as normal (:func:`conveyorad.evaluate.evaluate`). A segmenter that misses a
defective part mid-passage therefore shows up as object-present false negatives, and as
defect frames missing from the frame metrics — not as a score computed on a guessed crop.

**The preprocessing cache is off** whenever the crop comes from a predicted mask: the cached
crop is keyed by frame, and would silently be the one centred on the *reference* mask.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from conveyorad.evaluate import FramePrediction
from conveyorad.index import Frame
from conveyorad.methods.base import Method
from conveyorad.segmentation import Segmentation

#: Key of a single model that serves every camera (the ``joint`` protocol).
ANY_CAMERA = "*"

#: ``--segmenter oracle``: the reference masks, for the Phase 1 -> Phase 2 attribution run.
ORACLE_SEGMENTER = "oracle"


def load_segmenter(path: str, *, device: str | None = None):
    """A trained :class:`~conveyorad.methods.segmenter.ObjectSegmenter`, or the oracle."""
    if path == ORACLE_SEGMENTER:
        from conveyorad.segmentation import OracleSegmenter

        return OracleSegmenter()
    from conveyorad.methods.segmenter import ObjectSegmenter

    return ObjectSegmenter.load(path, device=device)


def load_pipeline(
    device: str,
    *,
    method: str,
    checkpoints: Mapping[str, str],
    segmenter: str | None = None,
    with_maps: bool = True,
) -> Pipeline:
    """Rebuild a pipeline from checkpoints on ``device``.

    Module-level and keyword-only on purpose: ``functools.partial(load_pipeline, ...)`` is
    the picklable builder :func:`conveyorad.cost.measure_cost` sends to a fresh process.
    """
    from conveyorad.methods import get_method

    cls = get_method(method)
    models = {camera: cls.load(path, device=device) for camera, path in checkpoints.items()}
    seg = load_segmenter(segmenter, device=device) if segmenter else None
    return Pipeline(models, segmenter=seg, with_maps=with_maps)


class Pipeline:
    """Segmenter (optional) + anomaly model(s), callable one frame at a time."""

    #: Consumed by :func:`conveyorad.evaluate.evaluate`: this predictor never looks ahead.
    sees_future = False

    def __init__(
        self,
        methods: Mapping[str, Method],
        *,
        segmenter=None,
        with_maps: bool = True,
        use_cache: bool = False,
    ) -> None:
        """``methods`` maps camera -> model, or ``{ANY_CAMERA: model}`` for a joint one.

        ``use_cache=False`` (the default) turns off each method's preprocessing cache, so a
        cost measurement includes the JPEG decode. It is forced off for the crop whenever a
        segmenter is present.
        """
        if not methods:
            raise ValueError("a pipeline needs at least one anomaly model")
        self.methods = dict(methods)
        if not use_cache or segmenter is not None:
            for method in self.methods.values():
                method.config = replace(method.config, cache_dir=None)
        self.segmenter = segmenter
        self.with_maps = with_maps

    # -- routing ----------------------------------------------------------------

    def method_for(self, frame: Frame) -> Method:
        camera = frame.image.parent.name
        method = self.methods.get(camera) or self.methods.get(ANY_CAMERA)
        if method is None:
            raise KeyError(f"no anomaly model for {camera}; have {sorted(self.methods)}")
        return method

    @property
    def batch_size(self) -> int:
        sizes = [m.config.batch_size for m in self.methods.values()]
        if self.segmenter is not None:
            sizes.append(getattr(self.segmenter, "batch_size", 1))
        return max(1, min(sizes))

    def parameters(self) -> int:
        """Total parameters of every stage — the only hardware-independent cost number."""
        total = 0
        for method in self.methods.values():
            total += sum(p.numel() for m in method.modules().values() for p in m.parameters())
        if self.segmenter is not None and hasattr(self.segmenter, "parameters"):
            total += int(self.segmenter.parameters())
        return int(total)

    # -- inference --------------------------------------------------------------

    def __call__(self, frame: Frame) -> FramePrediction:
        return self.predict_batch([frame])[0]

    def _segment(self, frames: Sequence[Frame]) -> list[Segmentation]:
        batch = getattr(self.segmenter, "predict_batch", None)
        if batch is not None:
            return list(batch(frames))
        return [self.segmenter(frame) for frame in frames]

    def _run_models(
        self, frames: Sequence[Frame], masks: Sequence[np.ndarray] | None
    ) -> list[FramePrediction]:
        """Anomaly model(s) on ``frames``; consecutive frames sharing a model are batched."""
        out: list[FramePrediction] = []
        start = 0
        while start < len(frames):
            method = self.method_for(frames[start])
            end = start + 1
            while end < len(frames) and self.method_for(frames[end]) is method:
                end += 1
            kwargs = {} if masks is None else {"object_masks": masks[start:end]}
            out += method.predict(frames[start:end], with_maps=self.with_maps, **kwargs)
            start = end
        return out

    def predict_batch(self, frames: Sequence[Frame]) -> list[FramePrediction]:
        """Frames in arrival order, one prediction each.

        With a segmenter, only the frames it finds an object in reach the anomaly model; the
        others come back with their segmentation and no score (see the module docstring).
        """
        frames = list(frames)
        if self.segmenter is None:
            return self._run_models(frames, None)
        segmentations = self._segment(frames)
        present = [i for i, s in enumerate(segmentations) if s.present]
        scored = self._run_models(
            [frames[i] for i in present], [segmentations[i].mask for i in present]
        )
        out = [
            FramePrediction(score=None, object_mask=s.mask, object_present=False)
            for s in segmentations
        ]
        for i, prediction in zip(present, scored, strict=True):
            out[i] = replace(prediction, object_mask=segmentations[i].mask, object_present=True)
        return out
