"""Per-frame dump of already-trained segmenters, for the results explorer.

    uv run python scripts/dump_segmentation.py                    # every checkpoint found
    uv run python scripts/dump_segmentation.py \
        --checkpoint outputs/segmenters/one_class_nominal/ok/segmenter.pt

``segmentation.json`` says how many test frames a segmenter got wrong; this says which.
It runs each checkpoint over the partition exactly as ``train_segmenter.py``'s report does
— blind frames, the checkpoint's own threshold and object-present rule — and writes one
record and one predicted mask per frame to ``frames-{partition}/`` next to the checkpoint.
New trainings write it themselves; this is for checkpoints that predate that.

The totals are recomputed on the way and checked against ``segmentation.json``, so a dump
that disagrees with the reported numbers says so rather than being browsed as if it matched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_segmenter import memory_line, report

from conveyorad.index import default_data_root
from conveyorad.segmentation import SegmentationWriter, frames_dirname
from conveyorad.splits import load_split


def split_of(checkpoint: Path) -> str:
    """The split a checkpoint was trained on: its report says, else its path does."""
    report_path = checkpoint.parent / "segmentation.json"
    if report_path.exists():
        return json.loads(report_path.read_text())["split"]
    return checkpoint.parent.parent.name  # outputs/segmenters/{split}/{variant}/segmenter.pt


def check_against_report(
    checkpoint: Path, partition: str, doc: dict, markdown: str, update: bool = False
) -> None:
    """Compare the recomputed totals with ``segmentation.json``.

    With ``update``, a report that differs (e.g. computed before a reference-mask fix) has
    its ``groups`` and ``segmentation.md`` replaced; the training metadata is kept.
    """
    report_path = checkpoint.parent / "segmentation.json"
    if not report_path.exists():
        return
    stored = json.loads(report_path.read_text())
    if stored.get("partition") != partition:
        return
    before, after = stored["groups"]["all"], doc["all"]
    same = before["object_present"] == after["object_present"] and (
        abs((before["iou"] or 0) - (after["iou"] or 0)) < 1e-6
    )
    if same:
        print("  matches segmentation.json")
    elif update:
        stored["groups"] = doc
        report_path.write_text(json.dumps(stored, indent=2))
        if stored.get("train_memory"):
            markdown += f"\n\nTraining peak memory: {memory_line(stored['train_memory'])}\n"
        (checkpoint.parent / "segmentation.md").write_text(markdown)
        print(f"  updated segmentation.json: iou {before['iou']:.4f} -> {after['iou']:.4f}")
    else:
        print(f"  WARNING: differs from segmentation.json: {before} vs {after}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[], type=Path)
    parser.add_argument("--segmenters", default="outputs/segmenters", type=Path)
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument("--partition", default="test", choices=("val", "test"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--update-report",
        action="store_true",
        help="rewrite segmentation.json/.md where the recomputed totals differ",
    )
    args = parser.parse_args()

    from conveyorad.methods.segmenter import ObjectSegmenter

    checkpoints = args.checkpoint or sorted(args.segmenters.rglob("segmenter.pt"))
    if not checkpoints:
        print(f"no segmenter.pt under {args.segmenters}", file=sys.stderr)
        return 1
    for checkpoint in checkpoints:
        split = load_split(split_of(checkpoint), root=args.root)
        out = checkpoint.parent / frames_dirname(args.partition)
        print(f"=== {checkpoint} on {split.name} / {args.partition} -> {out}")
        segmenter = ObjectSegmenter.load(checkpoint, device=args.device)
        writer = SegmentationWriter(out, dataset_root=args.root)
        doc, markdown = report(segmenter, split, args.partition, writer)
        writer.close()
        print(f"  {writer.n_records} frames")
        check_against_report(checkpoint, args.partition, doc, markdown, args.update_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
