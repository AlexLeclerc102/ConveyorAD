"""Train the Phase 2 segmentation baseline on a split, and report its IoU.

    uv run python scripts/train_segmenter.py --split one_class_nominal
    uv run python scripts/train_segmenter.py --split supervised_all
    uv run python scripts/train_segmenter.py --split supervised_all --ok-only   # ablation
    uv run python scripts/train_segmenter.py --split one_class_nominal --set epochs=60

Trains :class:`conveyorad.methods.segmenter.ObjectSegmenter` — LR-ASPP / MobileNetV3, one
model for all three cameras — on :meth:`Split.segmentation_frames`: the **train** partition
with its reference object masks, OK passages only on a one-class split and OK + NOK on a
supervised one (README §7). The checkpoint with the best validation IoU is kept; the
one-class splits' validation set is OK-only, which is fine for a segmenter.

The checkpoint lands at ``outputs/segmenters/{split}/{variant}/segmenter.pt``, where the
variant is ``ok`` or ``ok+nok``. Pass it to ``run_benchmark.py --phase 2 --segmenter``.

After training, the segmenter is run over the **test** partition once and its IoU and
object-present decisions are written per condition and camera to ``segmentation.json`` /
``segmentation.md`` next to the checkpoint. That is a report, not model selection — nothing
is chosen on it — and it is the same accounting a Phase 2 ``result.json`` carries.
``--no-report`` skips it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.evaluate import blind, stream
from conveyorad.index import default_data_root
from conveyorad.segmentation import SegmentationMetrics, compare_masks, load_reference_mask
from conveyorad.splits import available_splits, load_split


def parse_overrides(pairs: list[str]) -> dict:
    """``--set key=value`` into typed kwargs, using JSON rules with a string fallback."""
    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def report(segmenter, split, partition: str) -> tuple[dict, str]:
    """IoU and object-present counts over ``partition``, overall, per condition and camera."""
    overall = SegmentationMetrics()
    by_condition: dict[str, SegmentationMetrics] = defaultdict(SegmentationMetrics)
    by_camera: dict[str, SegmentationMetrics] = defaultdict(SegmentationMetrics)
    batch: list[tuple] = []

    def flush() -> None:
        predictions = segmenter.predict_batch([blind(frame) for _, _, frame in batch])
        for (condition, camera, frame), prediction in zip(batch, predictions, strict=True):
            compared = compare_masks(
                prediction.mask, load_reference_mask(frame), prediction.present
            )
            for metrics in (overall, by_condition[condition], by_camera[camera]):
                metrics.add(compared)
        batch.clear()

    for passage, camera, _view, frame in stream(split, partition):
        batch.append((passage.passage_type, camera, frame))
        if len(batch) >= segmenter.batch_size:
            flush()
    if batch:
        flush()

    groups = {
        "all": overall,
        **dict(sorted(by_condition.items())),
        **dict(sorted(by_camera.items())),
    }
    doc = {name: m.as_dict() for name, m in groups.items()}

    def fmt(x) -> str:
        return "–" if x is None else f"{x:.3f}"

    lines = [
        f"### {split.name} — segmenter on {partition}",
        "",
        "| group | frames | IoU | mean IoU | present TP | FP | FN | TN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in groups.items():
        c = m.present
        lines.append(
            f"| {name} | {m.n_frames} | {fmt(m.iou)} | {fmt(m.mean_iou)} |"
            f" {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} |"
        )
    return doc, "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="one_class_nominal", choices=available_splits())
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument("--camera", default=None, help="train on one camera only")
    parser.add_argument(
        "--ok-only",
        action="store_true",
        help="supervised splits: train on OK passages only (the ablation of README §7)",
    )
    parser.add_argument("--out", default=None, help="checkpoint path; default under outputs/")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--report-partition", default="test", choices=("val", "test"))
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    from conveyorad.methods.segmenter import ObjectSegmenter, SegmenterConfig

    split = load_split(args.split, root=args.root)
    include_defective = False if args.ok_only else None
    train = split.segmentation_frames(
        "train", camera=args.camera, include_defective=include_defective
    )
    val = split.segmentation_frames("val", camera=args.camera, include_defective=include_defective)
    variant = "ok+nok" if any("/NOK/" in str(f.image) for f in train) else "ok"
    if args.camera:
        variant += f"-{args.camera}"
    out = Path(args.out or f"outputs/segmenters/{args.split}/{variant}/segmenter.pt")

    config = SegmenterConfig(
        **{"device": args.device, "seed": args.seed, **parse_overrides(args.set)}
    )
    print(f"=== segmenter / {args.split} / {variant} ===")
    print(f"  {len(train)} training frames, {len(val)} validation frames -> {out}")
    segmenter = ObjectSegmenter(config)
    segmenter.fit(train, val)
    segmenter.save(out)
    print(
        f"  trained in {segmenter.train_seconds:.0f}s, {segmenter.parameters() / 1e6:.2f} M params"
    )

    if not args.no_report:
        doc, markdown = report(segmenter, split, args.report_partition)
        doc = {
            "split": args.split,
            "variant": variant,
            "partition": args.report_partition,
            "train_frames": len(train),
            "train_seconds": segmenter.train_seconds,
            "parameters": segmenter.parameters(),
            "config": config.as_dict(),
            "groups": doc,
        }
        (out.parent / "segmentation.json").write_text(json.dumps(doc, indent=2))
        (out.parent / "segmentation.md").write_text(markdown)
        print()
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
