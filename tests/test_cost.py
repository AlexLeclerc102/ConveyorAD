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
    # Without require_object the frames with no object are kept, and blind_frames hides the
    # mask as Phase 2 does.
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


def test_training_memory_is_tracked_over_the_block():
    from conveyorad.cost import track_training_memory

    with track_training_memory("cpu") as memory:
        assert memory["device"] == "cpu" and "peak_rss_bytes" not in memory
        torch.zeros(1024, 1024).sum()
    assert memory["peak_rss_bytes"] > 0 and memory["seconds"] >= 0
    assert memory["peak_gpu_allocated_bytes"] is None and memory["peak_gpu_reserved_bytes"] is None


def test_every_budgeted_setting_exists_on_its_config():
    """A renamed ``epochs``/``steps`` field would otherwise make the short run a TypeError."""
    from dataclasses import fields

    from conveyorad.cost import TRAINING_MEMORY_BUDGETS
    from conveyorad.methods import get_method
    from conveyorad.methods.segmenter import SegmenterConfig

    assert set(TRAINING_MEMORY_BUDGETS) == {
        "segmenter",
        "patchcore",
        "efficientad",
        "supersimplenet",
        "dinomaly",
    }
    for name, budget in TRAINING_MEMORY_BUDGETS.items():
        config = SegmenterConfig if name == "segmenter" else get_method(name).config_class
        assert set(budget) <= {f.name for f in fields(config)}, name


def test_training_memory_script_measures_a_short_fit(tiny_dataset, tmp_path):
    import measure_training_memory as script

    root, splits_dir = tiny_dataset
    base = {"root": str(root), "splits_dir": str(splits_dir), "device": "cpu"}
    patchcore = script.measure(
        script.Job(
            method="patchcore",
            split="toy",
            camera="camera_0",
            overrides={
                "image_size": 64,
                "batch_size": 4,
                "cache_dir": None,
                "coreset_ratio": 0.25,
                "reweight_neighbours": 4,
            },
            **base,
        )
    )
    assert patchcore["unit"] == "camera_0" and patchcore["train_frames"] > 0
    assert not patchcore["shortened"] and patchcore["peak_rss_bytes"] > 0

    segmenter = script.measure(
        script.Job(
            method="segmenter",
            split="toy",
            camera=None,
            overrides={"input_width": 64, "input_height": 48, "pretrained_backbone": False},
            **base,
        )
    )
    assert segmenter["shortened"] and segmenter["budget"] == {"epochs": 2}
    assert segmenter["unit"] == "ok+nok"

    for record in (patchcore, segmenter):
        path = tmp_path / record["method"] / record["split"] / f"{record['unit']}.json"
        path.parent.mkdir(parents=True)
        path.write_text(__import__("json").dumps(record))
    table = script.summary(tmp_path)
    assert "| patchcore | toy | camera_0 |" in table and "| epochs=2 |" in table


def test_the_training_memory_grid_mirrors_phase_1(tiny_dataset):
    import measure_training_memory as script

    root, splits_dir = tiny_dataset
    base = {"root": str(root), "splits_dir": str(splits_dir)}
    # The toy split has a defective training passage, like the supervised splits.
    jobs = script.grid(
        ("patchcore", "supersimplenet", "segmenter"), ["toy"], protocol="per-camera", base=base
    )
    assert {j.method for j in jobs} == {"supersimplenet", "segmenter"}
    assert all(j.overrides == {"supervised": True} for j in jobs if j.method == "supersimplenet")
    assert len(jobs) == 4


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


def _memory_record(method: str, unit: str, gpu_mb: int, *, shortened: bool = True) -> dict:
    return {
        "method": method,
        "split": "s",
        "unit": unit,
        "train_frames": 10,
        "shortened": shortened,
        "budget": {"epochs": 2} if shortened else {},
        "device_name": "Test GPU",
        "peak_gpu_allocated_bytes": gpu_mb * 2**20,
        "peak_gpu_reserved_bytes": 2 * gpu_mb * 2**20,
        "peak_rss_bytes": 3000 * 2**20,
        "seconds": 1.0,
    }


def test_results_table_reports_training_time_and_memory(tmp_path):
    import json

    import results_table

    memory_root = tmp_path / "training_memory"
    for record, name in (
        (_memory_record("ssn", "camera_0", 100), "camera_0.json"),
        (_memory_record("ssn", "camera_1", 300), "camera_1.json"),
        (_memory_record("ssn", "camera_1", 350, shortened=False), "camera_1.full.json"),
        (_memory_record("segmenter", "ok", 50), "ok.json"),
    ):
        path = memory_root / record["method"] / "s" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
    memory = results_table.load_training_memory(memory_root, "s")
    assert not memory["ssn"]["camera_1"]["shortened"]  # the full run wins over the short one

    segmenter = tmp_path / "segmenters" / "s" / "ok" / "segmenter.pt"
    segmenter.parent.mkdir(parents=True)
    (segmenter.parent / "segmentation.json").write_text(json.dumps({"train_seconds": 60.0}))
    pipeline = {"segmenter": str(segmenter)}
    runs = {
        "ssn": {
            "per-camera": {
                "camera_0": {"train_seconds": 10.0, "pipeline": pipeline},
                "camera_1": {"train_seconds": 30.0, "pipeline": pipeline},
            }
        },
        "timeonly": {"per-camera": {"camera_0": {"train_seconds": 5.0}}},
    }
    table = results_table.training_table(runs, "per-camera", memory)
    rows = {line.split("|")[1].strip(): line for line in table.splitlines()[2:]}
    assert set(rows) == {"ssn", "timeonly", "segmenter (ok)"}
    # Time is the mean, memory the largest camera's model.
    assert "| 20.0s | 350 MB | 700 MB | 3000 MB | full, Test GPU |" in rows["ssn"]
    assert "| 5.0s | – | – | – | – |" in rows["timeonly"]
    assert "| 60.0s | 50 MB | 100 MB | 3000 MB | epochs=2, Test GPU |" in rows["segmenter (ok)"]
    # The oracle segmenter trains nothing, and a table with nothing to say is omitted.
    oracle = {"m": {"joint": {"joint": {"pipeline": {"segmenter": "oracle"}}}}}
    assert results_table.training_table(oracle, "joint", {}) == ""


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
