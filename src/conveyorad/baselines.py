"""Trivial predictors that bracket what any real method can score.

These are not methods. They exist so that a results table has a floor and a ceiling, and
so that the harness itself can be checked: :class:`Oracle` must produce exactly 1.0 at
every unit and :class:`Chance` must produce 0.5 +- sampling noise. If either drifts, the
harness is wrong, not the method.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from conveyorad.evaluate import FramePrediction
from conveyorad.index import Frame

#: Fraction of a frame a defect typically covers (~600 px of 4.5 Mpx), used only to put
#: :class:`Oracle`'s image score on a [0, 1] scale.
TYPICAL_DEFECT_AREA_FRACTION = 1.3e-4


def frame_key(frame: Frame) -> str:
    """A frame's identity, independent of where the dataset is checked out.

    ``passage/camera/file`` — enough to be unique, and stable across machines, so a
    baseline's scores are reproducible rather than a function of the absolute path.
    """
    return "/".join(frame.image.parts[-3:])


def _stable_uniform(*parts: str, seed: int = 0) -> float:
    """A deterministic pseudo-random number in [0, 1) from a frame's identity.

    Hash-derived rather than drawn from a generator so a score does not depend on the
    order frames happen to be visited in — which keeps runs reproducible under
    ``--cameras`` and any future parallelism — nor on ``PYTHONHASHSEED``.
    """
    digest = hashlib.blake2b("\0".join((str(seed), *parts)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


@dataclass
class Chance:
    """Uniform random scores: the AUROC 0.5 floor."""

    seed: int = 0
    with_maps: bool = False
    map_size: tuple[int, int] = (128, 96)

    def __call__(self, frame: Frame) -> FramePrediction:
        score = _stable_uniform(frame_key(frame), seed=self.seed)
        amap = None
        if self.with_maps:
            rng = np.random.default_rng(int(score * 2**32))
            amap = rng.random(self.map_size, dtype=np.float32)
        return FramePrediction(score=score, anomaly_map=amap)


@dataclass
class Oracle:
    """Reads the ground truth: the AUROC 1.0 ceiling.

    ``noise`` mixes in a random score so the harness can also be exercised at intermediate
    values — at ``noise=1.0`` this degenerates to :class:`Chance`.
    """

    noise: float = 0.0
    seed: int = 0
    with_maps: bool = True

    def __call__(self, frame: Frame) -> FramePrediction:
        from PIL import Image

        truth = None
        if frame.anomaly_mask is not None and frame.anomaly_mask.exists():
            truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
        area = 0.0 if truth is None else float(truth.mean())
        # Normalised so the score spans [0, 1]: a defect covers ~1e-4 of a frame, and a
        # raw area would sit so close to zero that any ``noise`` term would swamp it
        # instead of degrading it.
        score = min(1.0, float(np.sqrt(area / TYPICAL_DEFECT_AREA_FRACTION)))
        if self.noise:
            score = (1 - self.noise) * score + self.noise * _stable_uniform(
                frame_key(frame), seed=self.seed
            )
        amap = None
        if self.with_maps:
            amap = truth.astype(np.float32) if truth is not None else None
            if amap is None:
                from conveyorad.index import NATIVE_SIZE

                amap = np.zeros((NATIVE_SIZE[1], NATIVE_SIZE[0]), dtype=np.float32)
            if self.noise:
                rng = np.random.default_rng(
                    int(_stable_uniform(frame_key(frame), seed=self.seed + 1) * 2**32)
                )
                amap = (1 - self.noise) * amap + self.noise * rng.random(
                    amap.shape, dtype=np.float32
                )
        return FramePrediction(score=float(score), anomaly_map=amap)


@dataclass
class MeanIntensity:
    """Scores a frame by the mean brightness inside the object mask.

    A genuinely uninformative-but-not-random baseline: it responds to the lighting
    conditions rather than to defects, so a method that fails to beat it on
    ``closed_shutter`` is detecting illumination, not anomalies.
    """

    def __call__(self, frame: Frame) -> FramePrediction:
        from PIL import Image

        if frame.object_mask is None:
            raise ValueError("mean_intensity reads the given object mask: Phase 1 only")
        image = np.asarray(Image.open(frame.image).convert("L"), dtype=np.float32)
        mask = np.asarray(Image.open(frame.object_mask)) > 0
        value = float(image[mask].mean()) if mask.any() else 0.0
        return FramePrediction(score=-value)


@dataclass
class WithSegmenter:
    """Makes any Phase 1 predictor a Phase 2 one by adding a segmenter's output.

    For the baselines, whose anomaly score does not depend on the object mask: the anomaly
    predictor is called unchanged and the segmentation is attached. A real method's crop
    *does* depend on it, and is wired through :class:`conveyorad.methods.pipeline.Pipeline`
    instead. Like the pipeline, a frame the segmenter finds no object in is not scored.
    """

    predictor: object
    segmenter: object

    def __call__(self, frame: Frame) -> FramePrediction:
        segmentation = self.segmenter(frame)
        if not segmentation.present:
            return FramePrediction(score=None, object_mask=segmentation.mask, object_present=False)
        out = self.predictor(frame)
        prediction = out if isinstance(out, FramePrediction) else FramePrediction(float(out))
        return FramePrediction(
            score=prediction.score,
            anomaly_map=prediction.anomaly_map,
            object_mask=segmentation.mask,
            object_present=segmentation.present,
        )


BASELINES = {
    "chance": Chance,
    "oracle": Oracle,
    "mean_intensity": MeanIntensity,
}
