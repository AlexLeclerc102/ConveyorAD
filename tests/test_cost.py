"""Whole-pipeline cost: the fields, the budget flag, and the tables that report them."""

from __future__ import annotations

import functools
import sys
import time
from pathlib import Path

import pytest

from conveyorad.cost import (
    REALTIME_SECONDS_PER_FRAME,
    budget_fields,
    measure_cost,
    measure_on_device,
    timing_sample,
)
from conveyorad.evaluate import stream_frames

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "app"))

FIELDS = (
    "device",
    "device_name",
    "n_frames",
    "latency_mean_s",
    "latency_p95_s",
    "throughput_fps",
    "batch_size",
    "peak_gpu_bytes",
    "peak_rss_bytes",
    "parameters",
    "with_maps",
    "meets_realtime",
)


class _Fake:
    """Decodes the JPEG and sleeps: a pipeline whose latency is known."""

    with_maps = True
    batch_size = 4

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.frames = 0

    def __call__(self, frame):
        return self.predict_batch([frame])[0]

    def predict_batch(self, frames):
        from PIL import Image

        for frame in frames:
            Image.open(frame.image).convert("RGB")
        time.sleep(self.delay * len(frames))
        self.frames += len(frames)
        return [None] * len(frames)

    def parameters(self) -> int:
        return 123


def test_every_cost_field_is_reported_and_the_budget_is_judged_on_the_mean(toy_split):
    frames = [f for f, _ in toy_split.frames("test")][:8]
    fast = measure_on_device(lambda device: _Fake(0.0), frames, "cpu", n_frames=5, n_warmup=1)
    assert set(FIELDS) <= set(fast)
    assert fast["n_frames"] == 5 and fast["batch_size"] == 4 and fast["parameters"] == 123
    assert fast["peak_gpu_bytes"] is None and fast["peak_rss_bytes"] > 0 and fast["device_name"]
    assert fast["meets_realtime"]

    slow = measure_on_device(lambda device: _Fake(0.03), frames, "cpu", n_frames=3, n_warmup=1)
    assert 0.03 > REALTIME_SECONDS_PER_FRAME
    assert slow["latency_mean_s"] >= 0.03 and slow["latency_p95_s"] >= 0.03
    assert not slow["meets_realtime"]
    assert slow["throughput_fps"] <= 1 / 0.03

    assert budget_fields()["realtime_frames_per_second"] == 45.0


def test_the_timing_sample_is_the_harness_stream(stream_split):
    sample = timing_sample(stream_split, "test", None, 7, require_object=True)
    assert [f.image for f in sample] == [
        f.image for f in stream_frames(stream_split, "test", require_object=True)[:7]
    ]
    # Phase 2 keeps the frames with no object and hands them over blind.
    blind = timing_sample(stream_split, "test", None, 3, require_object=False, blind_frames=True)
    assert all(f.object_mask is None for f in blind)
    assert not stream_frames(stream_split, "test")[0].has_object()


def test_cost_is_measured_in_a_fresh_process_from_the_checkpoints(toy_split, tmp_path):
    """The path run_benchmark.py and backfill_cost.py take, Phase 2 segmenter included."""
    from conveyorad.methods import get_method
    from conveyorad.methods.pipeline import ANY_CAMERA, load_pipeline

    cls = get_method("patchcore")
    method = cls(
        cls.config_class(
            image_size=64, batch_size=4, cache_dir=None, coreset_ratio=0.25, reweight_neighbours=4
        )
    )
    method.fit([f for f, _ in toy_split.frames("train", require_object=True)])
    method.save(tmp_path / "model.pt")

    builder = functools.partial(
        load_pipeline,
        method="patchcore",
        checkpoints={ANY_CAMERA: str(tmp_path / "model.pt")},
        segmenter="oracle",
        with_maps=True,
    )
    frames = timing_sample(toy_split, "test", None, 4, require_object=False, blind_frames=True)
    cost = measure_cost(builder, frames, devices=["cpu"], n_frames=3, n_warmup=1)
    assert set(cost) == {"cpu"}
    fields = cost["cpu"]
    assert set(FIELDS) <= set(fields)
    expected = sum(p.numel() for m in method.modules().values() for p in m.parameters())
    assert fields["parameters"] == expected > 0
    assert fields["latency_mean_s"] > 0 and fields["n_frames"] == 3


def _cost(latency: float, device: str = "cuda") -> dict:
    return {
        **budget_fields(),
        device: {
            "device": device,
            "device_name": "Test GPU",
            "latency_mean_s": latency,
            "latency_p95_s": latency * 1.5,
            "throughput_fps": 1 / latency,
            "batch_size": 8,
            "peak_gpu_bytes": 2 * 2**30 if device == "cuda" else None,
            "peak_rss_bytes": 3 * 2**30,
            "parameters": 70_000_000,
            "with_maps": True,
            "meets_realtime": latency <= REALTIME_SECONDS_PER_FRAME,
        },
    }


def test_a_result_reports_its_cost(toy_split):
    import json

    from conveyorad.baselines import Chance
    from conveyorad.evaluate import evaluate

    result = evaluate(toy_split, Chance(), phase=1, progress=False)
    result.cost = _cost(0.015)
    assert json.loads(result.to_json())["cost"]["cuda"]["parameters"] == 70_000_000
    markdown = result.to_markdown()
    assert "**Pipeline cost**" in markdown and "| Test GPU | 15.0 ms |" in markdown


def test_results_table_has_the_cost_columns_and_the_budget_flag():
    import results_table

    runs = {
        "fast": {"per-camera": {c: {"cost": _cost(0.010)} for c in ("camera_0", "camera_1")}},
        "slow": {"per-camera": {"camera_0": {"cost": _cost(0.050)}}},
        "old": {"per-camera": {"camera_0": {"inference_seconds_per_frame": {"cuda": 0.01}}}},
    }
    table = results_table.cost_table(runs, "per-camera")
    rows = {line.split("|")[1].strip(): line for line in table.splitlines()[2:]}
    assert set(rows) == {"fast", "slow"}  # a run without a cost has no row
    assert "10.0 ms" in rows["fast"] and rows["fast"].rstrip().endswith("| yes |")
    assert rows["slow"].rstrip().endswith("| no |")
    assert "2048 MB" in rows["fast"] and "70.0 M" in rows["fast"]


def test_results_table_reports_phase_2_segmentation():
    import results_table

    def segmented(iou: float, fn: int) -> dict:
        node = {"iou": iou, "object_present": {"tp": 10, "fp": 0, "fn": fn, "tn": 2}}
        return {"segmentation": {"all": node}, "segmentation_by_condition": {"nominal": node}}

    runs = {"m": {"joint": {"joint": segmented(0.9, 1)}}}
    table = results_table.segmentation_table(runs, "joint")
    assert "| m | 0.900 | 0.900 | 10 / 0 / 1 / 2 |" in table
    assert results_table.segmentation_table({"m": {"joint": {"joint": {}}}}, "joint") == ""


def test_the_leaderboard_takes_the_gpu_cost_and_flags_the_budget():
    import explorer_lib as lib

    both = {"cost": {**_cost(0.030, "cpu"), **_cost(0.010, "cuda")}}
    columns = lib.cost_columns(both)
    assert columns["latency_ms"] == pytest.approx(10.0)
    assert columns["device"] == "Test GPU" and columns["meets_22ms"] is True
    assert columns["gpu_mb"] == pytest.approx(2048)
    cpu_only = lib.cost_columns({"cost": _cost(0.030, "cpu")})
    assert cpu_only["meets_22ms"] is False and cpu_only["gpu_mb"] is None
    assert lib.cost_columns({})["latency_ms"] is None
