"""What a whole pipeline costs at inference (README §7, "Cost of the pipeline").

Every result, in both phases, reports these fields per device:

=====================  =========================================================================
``latency_mean_s``     seconds per frame at batch size 1, JPEG decode to score + native map
``latency_p95_s``      95th percentile of the same
``throughput_fps``     frames per second at the pipeline's own batch size
``peak_gpu_bytes``     ``torch.cuda.max_memory_allocated`` from before the models load; ``None``
                       on CPU
``peak_rss_bytes``     peak resident set size of the measuring process
``parameters``         every stage, frozen backbones included
``device_name``        the GPU or CPU model; latency is only comparable on the same one
``meets_realtime``     ``latency_mean_s`` within :data:`REALTIME_SECONDS_PER_FRAME`
=====================  =========================================================================

**Isolated by default.** Peak RSS is a lifetime maximum, so measured inside the process that
just ran an evaluation it would report the evaluation's histograms, not the pipeline. Each
device is therefore measured in a fresh ``spawn`` subprocess that only builds the pipeline
and times it, which also keeps one device's CUDA context out of the other's numbers. That
needs the builder to be picklable — a module-level function or a ``functools.partial`` of
one; tests pass ``isolate=False``.

**Decode is included on purpose.** The methods' preprocessing cache stores the cropped,
resized input, which would take a 4.5 Mpx JPEG decode out of the timed path; a line has no
such cache for a part it has never seen. :class:`~conveyorad.methods.pipeline.Pipeline`
turns the cache off by default.
"""

from __future__ import annotations

import platform
import resource
import time
from collections.abc import Callable, Sequence

import numpy as np

from conveyorad.index import CAMERAS, FPS, Frame

#: 3 cameras x 15 fps on one device.
REALTIME_FRAMES_PER_SECOND = len(CAMERAS) * FPS
#: About 22 ms. The flag is on the **mean**: a device that averages inside the budget keeps
#: up with the line, and ``latency_p95_s`` is reported next to it for the jitter.
REALTIME_SECONDS_PER_FRAME = 1.0 / REALTIME_FRAMES_PER_SECOND

#: Frames timed per device. Enough for a p95 to mean something, few enough that a CPU pass
#: over a ViT-B stays in minutes.
DEFAULT_TIMED_FRAMES = 40
DEFAULT_WARMUP_FRAMES = 3

#: A pipeline builder: ``device -> Pipeline``. Must be picklable when ``isolate=True``.
PipelineBuilder = Callable[[str], object]


def available_devices() -> list[str]:
    import torch

    return ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(torch.device(device))
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return int(peak if platform.system() == "Darwin" else peak * 1024)


def timing_sample(
    split,
    partition: str,
    cameras: Sequence[str] | None,
    n: int,
    *,
    require_object: bool,
    blind_frames: bool = False,
) -> list[Frame]:
    """The first ``n`` frames the harness would feed, in its own streaming order.

    So a fused or joint pipeline is timed on the cameras interleaved, as on the line, and a
    per-camera one on its own camera. ``require_object`` drops what Phase 1 drops, decoding
    only as many object masks as it takes; ``blind_frames`` clears the object mask, as the
    harness does for Phase 2.
    """
    from conveyorad.evaluate import blind, stream

    out: list[Frame] = []
    for _, _, _, frame in stream(split, partition, cameras):
        if require_object and not frame.has_object():
            continue
        out.append(blind(frame) if blind_frames else frame)
        if len(out) >= n:
            break
    return out


def measure_on_device(
    build: PipelineBuilder,
    frames: Sequence[Frame],
    device: str,
    *,
    n_frames: int = DEFAULT_TIMED_FRAMES,
    n_warmup: int = DEFAULT_WARMUP_FRAMES,
) -> dict:
    """Build the pipeline on ``device`` and time it, in this process."""
    import torch

    frames = list(frames)
    if not frames:
        raise ValueError("cost measurement needs at least one frame")
    cuda = device.startswith("cuda")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(device)

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    pipeline = build(device)

    warm = frames[:n_warmup] or frames[:1]
    for frame in warm:
        pipeline(frame)
    timed = frames[n_warmup : n_warmup + n_frames] or frames[:1]
    if hasattr(pipeline, "reset"):
        pipeline.reset()

    latencies = []
    for frame in timed:
        sync()
        started = time.perf_counter()
        pipeline(frame)
        sync()
        latencies.append(time.perf_counter() - started)

    if hasattr(pipeline, "reset"):
        pipeline.reset()
    batch_size = int(getattr(pipeline, "batch_size", 1))
    sync()
    started = time.perf_counter()
    for start in range(0, len(timed), batch_size):
        pipeline.predict_batch(timed[start : start + batch_size])
    sync()
    throughput = len(timed) / (time.perf_counter() - started)

    latency_mean = float(np.mean(latencies))
    return {
        "device": device,
        "device_name": device_name(device),
        "n_frames": len(timed),
        "latency_mean_s": latency_mean,
        "latency_p95_s": float(np.percentile(latencies, 95)),
        "throughput_fps": float(throughput),
        "batch_size": batch_size,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(device)) if cuda else None,
        "peak_rss_bytes": _peak_rss_bytes(),
        "parameters": int(pipeline.parameters()) if hasattr(pipeline, "parameters") else None,
        "with_maps": bool(getattr(pipeline, "with_maps", True)),
        "meets_realtime": latency_mean <= REALTIME_SECONDS_PER_FRAME,
    }


def measure_cost(
    build: PipelineBuilder,
    frames: Sequence[Frame],
    *,
    devices: Sequence[str] | None = None,
    isolate: bool = True,
    **kwargs,
) -> dict[str, dict]:
    """``{device: fields}`` for every device, each in its own subprocess unless told not to."""
    devices = list(devices) if devices is not None else available_devices()
    out: dict[str, dict] = {}
    for device in devices:
        if not isolate:
            out[device] = measure_on_device(build, frames, device, **kwargs)
            continue
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            out[device] = pool.submit(
                measure_on_device, build, list(frames), device, **kwargs
            ).result()
    return out


def budget_fields() -> dict:
    """The constants a reader needs next to the numbers, stored once per result."""
    return {
        "realtime_frames_per_second": REALTIME_FRAMES_PER_SECOND,
        "realtime_seconds_per_frame": REALTIME_SECONDS_PER_FRAME,
        "latency_includes": "JPEG decode -> segmentation (Phase 2) -> crop -> model -> "
        "image score + native-resolution map, batch size 1",
    }
