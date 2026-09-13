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
frame it is handed. Its only state is the last mask it predicted *with an object present* in
each camera view, which is legal under the protocol (frame *t* may use frames before *t*).

**When no object is predicted.** The harness still needs a score and a map for the frame,
so the anomaly model still runs, and the pipeline reports ``object_present=False``
alongside. The window is centred on the **last mask this view predicted with the object
present**, and the map is suppressed outside that mask — a belt conveys parts in a straight
line, and a segmentation dropout in the middle of a passage is far likelier than the part
vanishing. If the view has predicted no object yet (the part has not entered, or the first
frames were missed), the window falls back to the image centre and the map is left
unmasked, as :meth:`Crop.window` already does for an empty mask. Scoring such a frame as
"normal" instead was rejected: a pipeline that stops inspecting whenever its segmenter
misses would turn every segmentation failure on a defective part into a silent pass, and
the harness could not tell that from detection.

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
        self._last_present: dict[str, np.ndarray] = {}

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

    def reset(self) -> None:
        """Forget the per-view stream state, e.g. between a timing pass and a real one."""
        self._last_present.clear()

    # -- inference --------------------------------------------------------------

    def __call__(self, frame: Frame) -> FramePrediction:
        return self.predict_batch([frame])[0]

    def crop_mask(self, frame: Frame, segmentation: Segmentation) -> np.ndarray:
        """The mask the crop is centred on — see the module docstring for the fallback."""
        view = str(frame.image.parent)
        if segmentation.present:
            self._last_present[view] = segmentation.mask
            return segmentation.mask
        held = self._last_present.get(view)
        if held is not None and held.shape == segmentation.mask.shape:
            return held
        return np.zeros(segmentation.mask.shape, dtype=bool)

    def _segment(self, frames: Sequence[Frame]) -> list[Segmentation]:
        batch = getattr(self.segmenter, "predict_batch", None)
        if batch is not None:
            return list(batch(frames))
        return [self.segmenter(frame) for frame in frames]

    def predict_batch(self, frames: Sequence[Frame]) -> list[FramePrediction]:
        """Frames in arrival order; consecutive frames sharing a model are batched."""
        frames = list(frames)
        segmentations = self._segment(frames) if self.segmenter is not None else None
        out: list[FramePrediction] = []
        start = 0
        while start < len(frames):
            method = self.method_for(frames[start])
            end = start + 1
            while end < len(frames) and self.method_for(frames[end]) is method:
                end += 1
            chunk = frames[start:end]
            if segmentations is None:
                out += method.predict(chunk, with_maps=self.with_maps)
            else:
                segs = segmentations[start:end]
                masks = [self.crop_mask(f, s) for f, s in zip(chunk, segs, strict=True)]
                predictions = method.predict(chunk, with_maps=self.with_maps, object_masks=masks)
                out += [
                    replace(p, object_mask=s.mask, object_present=s.present)
                    for p, s in zip(predictions, segs, strict=True)
                ]
            start = end
        return out
