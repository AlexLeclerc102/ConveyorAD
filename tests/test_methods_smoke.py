"""Every reference method, end to end on the 32x24 toy dataset.

Not a quality check — the toy images are noise and nothing here asserts an AUROC. It is a
wiring check: the method fits on training frames, the harness can score a split with it,
maps come back at native resolution, and a saved model reloads to the same predictions.
It runs on CPU in seconds, which is what makes it the guard while the real runs wait for a
GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.evaluate import evaluate

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.slow

#: Enough to exercise every code path and small enough to stay a unit test.
TINY = {"image_size": 64, "batch_size": 4, "cache_dir": None}

#: Per method, the smallest configuration that still exercises every code path.
METHOD_CONFIGS = {
    "patchcore": {"coreset_ratio": 0.25, "reweight_neighbours": 4},
    "efficientad": {"steps": 2, "train_batch_size": 2},
    "supersimplenet": {"epochs": 2, "train_batch_size": 4, "hidden_dim": 16},
    # 70 = 5 patches of 14. The others are happy at 64; a ViT with a 14 px patch is not.
    "dinomaly": {
        "image_size": 70,
        "steps": 2,
        "train_batch_size": 2,
        "target_layers": (2, 3),
        "fuse_groups": ((0,), (1,)),
        "decoder_depth": 2,
    },
}


def build_method(name, **overrides):
    from conveyorad.methods import get_method

    cls = get_method(name)
    return cls(cls.config_class(**{**TINY, **METHOD_CONFIGS.get(name, {}), **overrides}))


@pytest.fixture(scope="module")
def method_names():
    from conveyorad.methods import available_methods

    return available_methods()


@pytest.fixture(scope="module")
def fitted(request, toy_split):
    """One fitted model per method, reused across this module's tests.

    Module-scoped on purpose: nothing here mutates the model, and refitting per test means
    constructing a ViT-B and running it on CPU four times over, which turns a seconds-long
    wiring check into a coffee break.
    """
    if request.param == "efficientad":
        from conveyorad.methods.efficientad import find_teacher_weights

        try:
            find_teacher_weights("small")
        except FileNotFoundError:
            pytest.skip("EfficientAD needs the published teacher_small.pth (see README)")
    method = build_method(request.param)
    method.fit([f for f, _ in toy_split.frames("train", require_object=True)])
    return method


def _names():
    from conveyorad.methods import available_methods

    return available_methods()


@pytest.mark.parametrize("fitted", _names(), indirect=True)
def test_fit_then_predict_returns_native_resolution_maps(fitted, toy_split):
    frames = [f for f, _ in toy_split.frames("test", require_object=True)][:4]
    predictions = fitted.predict(frames)

    assert len(predictions) == len(frames)
    for prediction in predictions:
        assert np.isfinite(prediction.score)
        assert prediction.anomaly_map is not None
        # The toy frames are 32x24, not the real dataset's size; the map must follow the
        # data, which is what the crop's inferred native size guarantees.
        assert prediction.anomaly_map.shape == (24, 32)
        assert np.isfinite(prediction.anomaly_map).all()


@pytest.mark.parametrize("fitted", _names(), indirect=True)
def test_evaluates_through_the_harness(fitted, toy_split):
    frames = [f for f, _ in toy_split.frames("test", require_object=True)]
    result = evaluate(toy_split, fitted.predictor(frames), phase=1, progress=False)

    assert result.n_frames > 0
    assert result.has_maps
    assert 0.0 <= result.frame["all"].auroc <= 1.0
    assert result.pixel["all"].auroc is not None


@pytest.mark.parametrize("fitted", _names(), indirect=True)
def test_save_load_round_trip_is_exact(fitted, toy_split, tmp_path):
    frames = [f for f, _ in toy_split.frames("test", require_object=True)][:4]
    before = fitted.predict(frames)

    path = tmp_path / "model.pt"
    fitted.save(path)
    restored = type(fitted).load(path)
    after = restored.predict(frames)

    assert restored.crop == fitted.crop
    for a, b in zip(before, after, strict=True):
        assert a.score == pytest.approx(b.score, rel=1e-5)
        np.testing.assert_allclose(a.anomaly_map, b.anomaly_map, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("fitted", _names(), indirect=True)
def test_the_batch_predictor_matches_direct_prediction(fitted, toy_split):
    """The sequential prefetch must not change any score.

    Tolerance rather than equality: the prefetch batches differently from the direct call,
    and float32 convolution and cdist are not bit-identical across batch shapes.
    """
    frames = [f for f, _ in toy_split.frames("test", require_object=True)][:6]
    direct = fitted.predict(frames)
    predictor = fitted.predictor(frames)
    for frame, expected in zip(frames, direct, strict=True):
        assert predictor(frame).score == pytest.approx(expected.score, rel=1e-4)


def _dilate(mask, radius: int):
    """Grow a boolean mask by ``radius`` pixels, without pulling in scipy."""
    out = mask.copy()
    for _ in range(radius):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


@pytest.mark.parametrize("fitted", _names(), indirect=True)
def test_phase_1_scores_nothing_outside_the_object(fitted, toy_split):
    """The given mask must reach the map, not just the harness's pixel accounting.

    The harness restricts *pixel* metrics to the object mask itself, so a method that
    ignored the mask would still look fine there — and would quietly lose the whole benefit
    of Phase 1 at image level, where a distractor on the belt can own the maximum.

    A narrow band around the object is exempt: the map is masked in model-input space and
    then bilinearly resized on the way back to native resolution, so the mask edge smears by
    about one model-space pixel. That is harmless — the image score is taken from the masked
    model-space map, before the resize — but it means the assertion has to be made outside a
    dilated mask rather than outside the mask itself. Pixels beyond the crop window are 0,
    which is why the comparison is against the object's minimum rather than an equality.
    """
    from conveyorad.methods.data import load_object_mask

    frames = [f for f, _ in toy_split.frames("test", require_object=True)][:3]
    for frame, prediction in zip(frames, fitted.predict(frames), strict=True):
        obj = load_object_mask(frame)
        _, _, side = fitted.crop.window(frame)
        band = int(np.ceil(side / fitted.config.image_size)) + 1
        outside = ~_dilate(obj, band)

        amap = prediction.anomaly_map
        # The invariant is not "zero outside" — an anomaly map is on an arbitrary scale and
        # EfficientAD's is partly negative — but "nothing outside can outrank anything
        # inside", which is what makes the image score a statement about the object.
        assert amap[outside].max() <= amap[obj].min()
        assert amap[obj].max() > amap[obj].min()  # the object is still actually scored


def test_masking_a_map_does_not_depend_on_its_batch():
    """A frame's masked map is the same scored alone or beside other frames.

    It once was not: a frame whose object mask had no pixel left at model resolution was
    left unmasked alone and flattened to its minimum in a batch, which moved one real test
    frame's Dinomaly score from 0.031 to 0.410 between Phase 1 and Phase 2.
    """
    from conveyorad.methods.base import _mask_map

    generator = torch.Generator().manual_seed(0)
    maps = torch.randn(3, 1, 8, 8, generator=generator)
    weights = torch.zeros(3, 1, 8, 8)
    weights[0, :, 2:6, 2:6] = 1  # an object
    weights[2, :, 1:3, 4:7] = 1  # another; frame 1's mask is empty at this resolution

    batched = _mask_map(maps, weights)
    for i in range(3):
        alone = _mask_map(maps[i : i + 1], weights[i : i + 1])
        assert torch.equal(batched[i : i + 1], alone)
    assert torch.equal(batched[1], maps[1])  # no object: left untouched
    outside = weights[0] < 0.5
    assert batched[0][outside].max() <= batched[0][~outside].min()


def test_every_planned_method_is_registered(method_names):
    """Fails loudly while a method is still missing, rather than silently testing three."""
    assert set(method_names) == {"patchcore", "efficientad", "supersimplenet", "dinomaly"}
