"""Segmenter + Phase 1 checkpoint, end to end: the Phase 2 pipeline on a real method.

PatchCore on the toy set, because it fits in a forward pass. What is pinned is the wiring the
harness cannot see from outside: the crop really is centred on the *predicted* mask, a missed
object never reaches the anomaly model, the cache cannot smuggle the reference crop back in,
and with a perfect segmenter nothing at all changes.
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


def test_a_phase_2_dump_goes_beside_the_phase_2_run_and_keeps_the_segmentation(
    patchcore, toy_split, tmp_path, monkeypatch
):
    """``dump_predictions.py --phase 2`` reuses Phase 1 checkpoints but not their directory."""
    import argparse
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dump_predictions

    from conveyorad.evaluate import DEFAULT_POOLING
    from conveyorad.index import CAMERAS

    runs, phase_2 = tmp_path / "runs", tmp_path / "runs_phase2"
    for camera in CAMERAS:
        patchcore.save(runs / "patchcore" / "toy" / "per-camera" / camera / "model.pt")
    monkeypatch.setattr(dump_predictions, "load_split", lambda name, root: toy_split)
    args = argparse.Namespace(
        method="patchcore",
        baseline=None,
        noise=0.0,
        split="toy",
        partition="test",
        root=str(toy_split.root),
        run_dir=str(runs),
        out=str(phase_2),
        protocol="per-camera",
        calibration="zscore",
        recalibrate=False,
        phase=2,
        segmenter="oracle",
        pooling=DEFAULT_POOLING,
        device="cpu",
        map_size=32,
        no_maps=False,
        max_passages=None,
        write_result=False,
    )
    assert dump_predictions.run(args) == 0

    written = phase_2 / "patchcore" / "toy" / "per-camera" / "camera_0" / "predictions"
    lines = (written / "predictions.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines if line]
    assert records and all(r["object_present"] and r["object_iou"] == 1.0 for r in records)
    assert json.loads((written / "meta.json").read_text())["segmenter"] == "oracle"
    assert not (runs / "patchcore" / "toy" / "per-camera" / "camera_0" / "predictions").exists()

    args.segmenter = None
    with pytest.raises(SystemExit, match="--segmenter"):
        dump_predictions.run(args)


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


def test_a_missed_object_never_reaches_the_anomaly_model(patchcore, toy_split, monkeypatch):
    """README §9: no object, nothing to inspect — the prediction is the segmentation alone."""
    from conveyorad.methods.pipeline import ANY_CAMERA, Pipeline

    view = next(iter(toy_split.passages("test")[0].views.values()))
    first, second = view.frames[0], view.frames[1]
    alone = Pipeline({ANY_CAMERA: patchcore}, segmenter=_Scripted({first.stem}))(blind(first))

    batches = []
    original = patchcore.predict

    def counted(frames, **kwargs):
        batches.append(len(frames))
        return original(frames, **kwargs)

    monkeypatch.setattr(patchcore, "predict", counted)
    pipeline = Pipeline({ANY_CAMERA: patchcore}, segmenter=_Scripted({first.stem}))
    found, missed = pipeline.predict_batch([blind(first), blind(second)])

    assert batches == [1]  # only the frame with an object was scored
    assert found.object_present is True
    assert found.score == alone.score  # and exactly as it is on its own
    assert missed.object_present is False
    assert missed.score is None and missed.anomaly_map is None
    assert not missed.object_mask.any()

    # The same again frame by frame, the way the harness streams: still no model call.
    batches.clear()
    assert pipeline(blind(second)).score is None
    assert batches == []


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
