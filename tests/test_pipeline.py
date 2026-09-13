"""Segmenter + Phase 1 checkpoint, end to end: the Phase 2 pipeline on a real method.

PatchCore on the toy set, because it fits in a forward pass. What is pinned is the wiring the
harness cannot see from outside: the crop really is centred on the *predicted* mask, a missed
object has a defined fallback, the cache cannot smuggle the reference crop back in, and with
a perfect segmenter nothing at all changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from conveyorad.evaluate import blind, evaluate
from conveyorad.segmentation import OracleSegmenter, Segmentation, load_reference_mask

torch = pytest.importorskip("torch")

TINY = {"image_size": 64, "batch_size": 4, "cache_dir": None}


@pytest.fixture(scope="module")
def patchcore(toy_split):
    from conveyorad.methods import get_method

    cls = get_method("patchcore")
    method = cls(cls.config_class(**TINY, coreset_ratio=0.25, reweight_neighbours=4))
    method.fit([f for f, _ in toy_split.frames("train", require_object=True)])
    return method


def _phase_free(result) -> dict:
    doc = result.as_dict()
    for key in ("phase", "segmentation", "segmentation_by_condition", "segmentation_by_camera"):
        doc.pop(key, None)
    return doc


def test_a_perfect_segmenter_reproduces_phase_1_exactly(patchcore, toy_split):
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    phase1 = evaluate(toy_split, Pipeline({ANY_CAMERA: patchcore}), phase=1, progress=False)
    phase2 = evaluate(
        toy_split,
        Pipeline({ANY_CAMERA: patchcore}, segmenter=OracleSegmenter()),
        phase=2,
        progress=False,
    )
    assert _phase_free(phase2) == _phase_free(phase1)
    assert phase2.segmentation["all"].iou == pytest.approx(1.0)


@dataclass
class _Shifted:
    """The reference mask moved ``dx`` pixels right: a segmenter that is slightly off."""

    dx: int

    def __call__(self, frame) -> Segmentation:
        mask = np.roll(load_reference_mask(frame), self.dx, axis=1)
        return Segmentation(mask=mask, present=True)


def test_the_crop_is_centred_on_the_predicted_mask(patchcore, toy_split):
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    frame = next(f for f, _ in toy_split.frames("test", require_object=True))
    reference = load_reference_mask(frame)
    shifted = _Shifted(dx=6)(frame).mask
    assert patchcore.crop.window(frame, shifted) != patchcore.crop.window(frame, reference)

    oracle = Pipeline({ANY_CAMERA: patchcore}, segmenter=OracleSegmenter())(blind(frame))
    moved = Pipeline({ANY_CAMERA: patchcore}, segmenter=_Shifted(dx=6))(blind(frame))
    direct = patchcore.predict([frame], object_masks=[shifted])[0]

    assert moved.score == direct.score
    np.testing.assert_array_equal(moved.anomaly_map, direct.anomaly_map)
    assert not np.array_equal(moved.anomaly_map, oracle.anomaly_map)
    np.testing.assert_array_equal(moved.object_mask, shifted)


@dataclass
class _Scripted:
    """Present on the frames listed, absent on every other one."""

    present_on: set = field(default_factory=set)

    def __call__(self, frame) -> Segmentation:
        mask = load_reference_mask(frame)
        if frame.stem in self.present_on:
            return Segmentation(mask=mask, present=True)
        return Segmentation(mask=np.zeros_like(mask), present=False)


def test_a_missed_object_holds_the_views_last_mask(patchcore, toy_split):
    """The fallback of README §9: last mask with the object present, else the image centre."""
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    view = next(iter(toy_split.passages("test")[0].views.values()))
    first, second = view.frames[0], view.frames[1]
    pipeline = Pipeline({ANY_CAMERA: patchcore}, segmenter=_Scripted({first.stem}))

    pipeline(blind(first))
    missed = pipeline(blind(second))
    assert missed.object_present is False
    assert not missed.object_mask.any()  # the harness scores what was predicted...
    held = patchcore.predict([second], object_masks=[load_reference_mask(first)])[0]
    assert missed.score == held.score  # ...but the crop used the held mask

    # A view that has never seen the object falls back to the centre, unmasked.
    fresh = Pipeline({ANY_CAMERA: patchcore}, segmenter=_Scripted())
    empty = np.zeros_like(load_reference_mask(second))
    centred = patchcore.predict([second], object_masks=[empty])[0]
    assert fresh(blind(second)).score == centred.score
    assert np.isfinite(centred.score)

    pipeline.reset()
    assert pipeline(blind(second)).score == centred.score


def test_a_predicted_mask_never_reads_the_crop_cache(patchcore, toy_split, tmp_path):
    from dataclasses import replace

    frame = next(f for f, _ in toy_split.frames("test", require_object=True))
    patchcore.save(tmp_path / "model.pt")
    cached = type(patchcore).load(tmp_path / "model.pt")
    cached.config = replace(cached.config, cache_dir=str(tmp_path / "cache"))

    reference = cached.predict([frame])[0]  # writes the reference crop to the cache
    assert any(tmp_path.rglob("*.npy"))
    shifted = _Shifted(dx=6)(frame).mask
    moved = cached.predict([frame], object_masks=[shifted])[0]
    uncached = patchcore.predict([frame], object_masks=[shifted])[0]
    assert moved.score == uncached.score != reference.score


def test_the_pipeline_is_a_streaming_predictor_and_counts_every_stage(patchcore, toy_split):
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    class Counted(OracleSegmenter):
        def parameters(self) -> int:
            return 1000

    plain = Pipeline({ANY_CAMERA: patchcore})
    both = Pipeline({ANY_CAMERA: patchcore}, segmenter=Counted())
    assert plain.sees_future is False
    assert plain.parameters() > 0
    assert both.parameters() == plain.parameters() + 1000
    with pytest.raises(KeyError):
        Pipeline({"camera_9": patchcore}).method_for(next(f for f, _ in toy_split.frames("test")))
