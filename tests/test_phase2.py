"""Phase 2 in the harness: predicted masks, streaming order, and what gets reported.

README, Protocol defines the protocol; these pin the parts the harness enforces by construction —
the pipeline never sees the object mask, frames arrive in line order one at a time, and
segmentation is scored against the reference without touching the anomaly metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pytest
from conftest import ABSENT_FRAMES

from conveyorad.baselines import Chance, Oracle, WithSegmenter
from conveyorad.evaluate import (
    POOLERS,
    FramePrediction,
    RunningPool,
    evaluate,
    stream,
    stream_frames,
)
from conveyorad.index import CAMERAS
from conveyorad.segmentation import OracleSegmenter, Segmentation, load_reference_mask


def _phase_free(result) -> dict:
    """``as_dict`` without the fields that exist to differ between the phases."""
    doc = result.as_dict()
    for key in ("phase", "segmentation", "segmentation_by_condition", "segmentation_by_camera"):
        doc.pop(key, None)
    return doc


def test_an_oracle_segmenter_reproduces_phase_1_exactly(toy_split):
    """With the reference mask as its segmentation, Phase 2 *is* Phase 1.

    Every number — frame, pixel, view, passage, per condition, camera and class, intervals
    included — must be identical, not close: both phases feed the same frames in the same
    order and score pixels over the same region.
    """
    predictor = Oracle(noise=0.3)
    phase1 = evaluate(toy_split, predictor, phase=1, progress=False)
    phase2 = evaluate(
        toy_split, WithSegmenter(predictor, OracleSegmenter()), phase=2, progress=False
    )
    assert _phase_free(phase2) == _phase_free(phase1)

    segmentation = phase2.segmentation["all"]
    assert segmentation.iou == pytest.approx(1.0)
    assert segmentation.present["fn"] == segmentation.present["fp"] == 0
    assert set(phase2.segmentation_by_camera) == set(CAMERAS)
    assert "segmentation" not in phase1.as_dict()


def test_phase_2_keeps_the_frames_without_an_object_but_does_not_score_them(stream_split):
    """Every frame is handed over; the ones found empty count only as segmentation.

    With the reference masks as segmentation those are exactly the frames Phase 1 drops, so
    every anomaly number — frame, pixel, view, passage — is Phase 1's.
    """
    predictor = Oracle(noise=0.3)
    phase1 = evaluate(stream_split, predictor, phase=1, progress=False)
    phase2 = evaluate(
        stream_split, WithSegmenter(predictor, OracleSegmenter()), phase=2, progress=False
    )
    absent = ABSENT_FRAMES * len(CAMERAS)
    assert phase2.n_frames == phase1.n_frames + absent
    present = phase2.segmentation["all"].present
    assert present == {"tp": phase1.n_frames, "fp": 0, "fn": 0, "tn": absent}
    by_condition = phase2.segmentation_by_condition["with_background_objects"]
    assert by_condition.present["tn"] == absent
    doc1, doc2 = _phase_free(phase1), _phase_free(phase2)
    doc1.pop("n_frames", None)
    doc2.pop("n_frames", None)
    assert doc2 == doc1


def test_only_a_frame_without_an_object_may_go_unscored(toy_split):
    @dataclass
    class Unscored:
        def __call__(self, frame) -> FramePrediction:
            mask = load_reference_mask(frame)
            return FramePrediction(score=None, object_mask=mask, object_present=True)

    with pytest.raises(ValueError, match="without a score"):
        evaluate(toy_split, Unscored(), phase=2, progress=False)
    with pytest.raises(ValueError, match="without a score"):
        evaluate(toy_split, lambda frame: FramePrediction(score=None), phase=1, progress=False)


@dataclass
class _NeverFinds:
    """Finds the object everywhere except in one camera view, where it never does."""

    passage_id: str
    camera: str

    def __call__(self, frame) -> Segmentation:
        mask = load_reference_mask(frame)
        parts = frame.image.parts
        if self.passage_id in parts and self.camera in parts:
            return Segmentation(mask=np.zeros_like(mask), present=False)
        return Segmentation(mask=mask, present=bool(mask.any()))


def test_a_view_where_the_object_is_never_found_is_scored_anomalous(toy_split):
    """No frame of a view scored: the part was never found, and that cannot pass as normal."""
    ok = next(p for p in toy_split.passages("test") if p.label == "OK")
    camera = next(iter(ok.views))
    phase1 = evaluate(toy_split, Oracle(), phase=1, cameras=[camera], progress=False)
    view1 = phase1.view["mean"]["all"]
    assert view1.auroc == 1.0  # the oracle separates every view

    phase2 = evaluate(
        toy_split,
        WithSegmenter(Oracle(), _NeverFinds(ok.passage_id, camera)),
        phase=2,
        cameras=[camera],
        progress=False,
    )
    view2 = phase2.view["mean"]["all"]
    assert (view2.n_normal, view2.n_anomalous) == (view1.n_normal, view1.n_anomalous)
    # That OK view now ranks above every anomalous one: it loses exactly its own pairs.
    assert view2.auroc == pytest.approx(1.0 - 1.0 / view2.n_normal)


def test_the_pixel_region_keeps_a_defect_that_straddles_the_outline(stream_split):
    """Half of the stream set's defect lies outside the object mask; all of it is scored."""
    from PIL import Image

    result = evaluate(stream_split, Oracle(), phase=1, progress=False)
    defect_pixels = 0
    for frame, label in stream_split.frames("test"):
        if label:
            truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
            inside = load_reference_mask(frame)
            assert (truth & ~inside).any()  # the fixture really does straddle
            defect_pixels += int(truth.sum())
    assert result.pixel["all"].n_positive == defect_pixels
    assert result.pixel["all"].auroc == pytest.approx(1.0, abs=1e-3)


@dataclass
class _Missing:
    """A segmenter that loses the part on every other frame."""

    calls: int = 0

    def __call__(self, frame) -> Segmentation:
        self.calls += 1
        mask = load_reference_mask(frame)
        if self.calls % 2:
            return Segmentation(mask=np.zeros_like(mask), present=False)
        return Segmentation(mask=mask, present=bool(mask.any()))


def test_a_segmenter_that_misses_the_object_is_scored_as_such(toy_split):
    phase1 = evaluate(toy_split, Oracle(), phase=1, progress=False)
    missing = _Missing()
    phase2 = evaluate(toy_split, WithSegmenter(Oracle(), missing), phase=2, progress=False)

    segmentation = phase2.segmentation["all"]
    missed = (missing.calls + 1) // 2
    assert segmentation.present["fn"] == missed
    assert segmentation.present["tp"] == missing.calls - missed
    # Every missed frame is a zero-IoU frame, every other one is perfect.
    assert segmentation.mean_iou == pytest.approx((missing.calls - missed) / missing.calls)
    assert segmentation.iou < 1.0
    # A missed frame is not scored: it leaves the frame metrics instead of moving them.
    scored = phase2.frame["all"]
    assert scored.n_normal + scored.n_anomalous == missing.calls - missed
    assert phase1.frame["all"].n_normal + phase1.frame["all"].n_anomalous == missing.calls
    payload = json.loads(phase2.to_json())
    assert payload["segmentation"]["all"]["object_present"]["fn"] == missed
    assert "Object segmentation" in phase2.to_markdown()


def test_phase_2_requires_a_segmentation_from_the_predictor(toy_split):
    with pytest.raises(ValueError, match="object_mask and object_present"):
        evaluate(toy_split, Oracle(), phase=2, progress=False)


@dataclass
class _Spy:
    """Records what the harness hands over, and in which order."""

    seen: list = field(default_factory=list)

    def __call__(self, frame) -> FramePrediction:
        self.seen.append(frame)
        mask = load_reference_mask(frame)
        return FramePrediction(score=0.5, object_mask=mask, object_present=bool(mask.any()))


def test_a_phase_2_predictor_never_receives_the_object_mask(stream_split):
    spy = _Spy()
    evaluate(stream_split, spy, phase=2, progress=False)
    assert spy.seen
    assert all(f.object_mask is None and f.overlay is None for f in spy.seen)

    phase1 = _Spy()
    evaluate(stream_split, phase1, phase=1, progress=False)
    assert all(f.object_mask is not None for f in phase1.seen)


@pytest.mark.parametrize("phase", [1, 2])
def test_frames_arrive_in_line_order_one_at_a_time(stream_split, phase):
    """Passage by passage, then by PTP frame index with the cameras interleaved.

    So by the time any frame is scored, no frame after it — on any camera — has been.
    """
    spy = _Spy()
    evaluate(stream_split, spy, phase=phase, progress=False)

    passages = [f.image.parents[1] for f in spy.seen]
    order = list(dict.fromkeys(passages))
    assert [p.name for p in order] == [p.passage_id for p in stream_split.passages("test")]
    # Each passage is contiguous: once the stream leaves it, it never comes back.
    assert sum(1 for a, b in pairwise(passages) if a != b) == len(order) - 1

    for passage in order:
        frames = [f for f in spy.seen if f.image.parents[1] == passage]
        keys = [(f.frame_index, f.image.parent.name) for f in frames]
        assert keys == sorted(keys)
        # Synchronised cameras: the first three frames are one instant on three cameras.
        assert [f.image.parent.name for f in frames[:3]] == list(CAMERAS)

    expected = [f.image for f in stream_frames(stream_split, "test", require_object=phase == 1)]
    assert [f.image for f in spy.seen] == expected


def test_stream_restricts_to_the_requested_cameras(stream_split):
    cameras = {camera for _, camera, _, _ in stream(stream_split, "test", ["camera_1"])}
    assert cameras == {"camera_1"}


def test_a_prefetching_predictor_is_refused_in_phase_2(toy_split):
    from conveyorad.methods.fusion import CameraCalibration, FusedPredictor

    class Prefetching(_Spy):
        sees_future = True

    with pytest.raises(ValueError, match="streaming"):
        evaluate(toy_split, Prefetching(), phase=2, progress=False)
    # Phase 1 allows it: the reference methods batch independent per-frame computations.
    evaluate(toy_split, Prefetching(), phase=1, progress=False)

    fused = FusedPredictor(predictors={"camera_0": Prefetching()}, calibration=CameraCalibration())
    assert fused.sees_future
    assert not FusedPredictor(
        predictors={"camera_0": _Spy()}, calibration=CameraCalibration()
    ).sees_future


def test_running_pools_match_the_whole_array_definitions():
    rng = np.random.default_rng(0)
    for size in (1, 3, 5, 6, 33, 200):
        scores = rng.normal(size=size)
        pool = RunningPool()
        for score in scores:
            pool.add(float(score))
        assert pool.value("max") == POOLERS["max"](scores)
        assert pool.value("top5") == POOLERS["top5"](scores)
        assert pool.value("mean") == pytest.approx(POOLERS["mean"](scores), rel=1e-12)
    with pytest.raises(ValueError):
        RunningPool().value("mean")


def test_the_prediction_dump_records_the_segmentation(stream_split, tmp_path):
    from conveyorad.predictions import PredictionWriter, read_records

    writer = PredictionWriter(tmp_path / "p", map_size=32)
    evaluate(
        stream_split,
        WithSegmenter(Chance(with_maps=True), OracleSegmenter()),
        phase=2,
        recorder=writer,
        progress=False,
    )
    writer.close()
    records = list(read_records(tmp_path / "p"))
    assert all("object_present" in r for r in records)
    assert sum(not r["object_present"] for r in records) == ABSENT_FRAMES * len(CAMERAS)
