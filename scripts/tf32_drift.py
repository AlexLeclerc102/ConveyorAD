"""Measure how much cuDNN TF32 moves a method's score, per method.

``nets.pick_device`` disables cuDNN TF32 because EfficientAD showed a score that depends on
the shape of the batch it was computed in (2.7e-3 relative, same frame, same weights, batch
of 6 vs alone) -- see its docstring. That number is EfficientAD's alone; PatchCore,
SuperSimpleNet and Dinomaly were never measured (TASKS.md, "Tests still owed").

This loads each method's already-trained camera_0 checkpoint from
``outputs/runs/{method}/one_class_nominal/per-camera/camera_0`` (no retraining), scores the
same handful of test frames alone and in a batch of 6, once with
``cudnn.allow_tf32 = True`` and once with it forced ``False``, and reports the relative
batch-vs-alone drift both ways. Dinomaly is the interesting case: it is ViT, so its cost is
matmul (already full precision under torch's default), and its conv usage is limited to the
patch embed -- its TF32 drift may be near zero.

    uv run python scripts/tf32_drift.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from conveyorad.methods import get_method
from conveyorad.splits import load_split

METHODS = ["patchcore", "efficientad", "supersimplenet", "dinomaly"]
CAMERA = "camera_0"
N_FRAMES = 6


def relative_drift(scores_alone: list[float], scores_batched: list[float]) -> float:
    """Max relative drift, falling back to absolute drift for a near-zero score."""
    diffs = [
        abs(a - b) / abs(a) if abs(a) > 1e-6 else abs(a - b)
        for a, b in zip(scores_alone, scores_batched, strict=True)
    ]
    return max(diffs)


def score_alone_and_batched(method, frames) -> tuple[list[float], list[float]]:
    direct = [method.predict([f])[0].score for f in frames]
    batched = [p.score for p in method.predict(frames)]
    return direct, batched


def main() -> int:
    split = load_split("one_class_nominal", root="~/work/conveyorad_data")
    frames = [f for f, _ in split.frames("test", require_object=True)][:N_FRAMES]

    print(f"{'method':<16} {'TF32 off (baseline)':>20} {'TF32 on':>20}")
    for name in METHODS:
        ckpt = (
            Path("outputs/runs") / name / "one_class_nominal" / "per-camera" / CAMERA / "model.pt"
        )
        if not ckpt.exists():
            print(f"{name:<16} {'(no checkpoint)':>20}")
            continue

        cls = get_method(name)
        method = cls.load(ckpt, device="cuda")

        torch.backends.cudnn.allow_tf32 = False
        alone_off, batched_off = score_alone_and_batched(method, frames)
        drift_off = relative_drift(alone_off, batched_off)

        torch.backends.cudnn.allow_tf32 = True
        alone_on, batched_on = score_alone_and_batched(method, frames)
        drift_on = relative_drift(alone_on, batched_on)

        torch.backends.cudnn.allow_tf32 = False  # restore the harness default
        print(f"{name:<16} {drift_off:>20.2e} {drift_on:>20.2e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
