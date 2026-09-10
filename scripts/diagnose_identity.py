"""How much of a score is the defect, and how much is just an unfamiliar part?

    uv run python scripts/diagnose_identity.py --method patchcore --camera camera_1

Every NOK test passage is a physical part (2, 3, 7, 8) that no split ever trains on, while
the OK passages are the familiar ones. A one-class detector can therefore separate the test
set by recognising an *unseen object*, without ever locating a defect — and a headline
AUROC cannot tell the two apart.

This decomposes it two ways:

Two confounds have to be removed before any of it means anything.

* **Condition.** Part 7 appears only under ``nominal``, so comparing it against a
  mixed-condition OK group measures lighting as much as identity.
* **Object completeness.** Inside a defective passage the frames where the defect is *not*
  visible are overwhelmingly the first and last, where the part is half out of frame. For
  parts 2, 3 and 8 those frames are 100% border-touching at a fraction of the object's full
  area, so "defect visible vs hidden" within a passage compares whole objects with half
  objects and says nothing about defects. This script prints the completeness columns so
  that trap is visible rather than assumed away.

Part 7 escapes both: its defect is hidden for a *viewpoint* reason, so its frames are full
objects, and part 8 is **the same physical connector** plus two ink dots. That pair gives an
identity-controlled defect estimate, which is the last table below.

Reproduces the tables in README section 9.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import default_data_root
from conveyorad.methods import get_method
from conveyorad.metrics import roc_auc
from conveyorad.splits import frame_label, load_split


def object_completeness(frame) -> tuple[bool, int]:
    """``(does the object touch the image border, object area in pixels)``.

    A part that is still entering the field of view touches the border and covers a small
    fraction of its full area. Both are needed to tell a genuinely defect-free view of a
    whole part from a half-visible one.
    """
    from conveyorad.methods.crop import load_object_mask, object_bbox

    mask = load_object_mask(frame)
    box = object_bbox(mask)
    if box is None:
        return True, 0
    x0, y0, width, height = box
    rows, cols = mask.shape
    touches = x0 == 0 or y0 == 0 or x0 + width >= cols or y0 + height >= rows
    return touches, int(mask.sum())


def score_everything(method, split, camera: str, batch_size: int = 8) -> list[dict]:
    records: list[dict] = []
    for partition in ("train", "val", "test"):
        for passage, label in split.labelled_passages(partition):
            view = passage.views.get(camera)
            if view is None:
                continue
            frames = [f for f in view.frames if f.has_object()]
            predictions = []
            for start in range(0, len(frames), batch_size):
                predictions += method.predict(frames[start : start + batch_size], with_maps=False)
            for frame, prediction in zip(frames, predictions, strict=True):
                touches, area = object_completeness(frame)
                records.append(
                    {
                        "partition": partition,
                        "label": label,
                        "part": passage.part_id,
                        "passage": passage.key,
                        "condition": passage.passage_type,
                        "score": prediction.score,
                        "visible": bool(frame_label(frame)),
                        "touches_border": touches,
                        "area": area,
                    }
                )

    # Object area only means something relative to how large that part gets at its fullest.
    largest = defaultdict(int)
    for r in records:
        largest[r["part"]] = max(largest[r["part"]], r["area"])
    for r in records:
        r["area_frac"] = r["area"] / max(1, largest[r["part"]])
    return records


def auroc(negatives, positives) -> float | None:
    if not negatives or not positives:
        return None
    scores = np.array([r["score"] for r in negatives + positives], dtype=float)
    labels = np.array([0] * len(negatives) + [1] * len(positives), dtype=int)
    return roc_auc(scores, labels)


def mean_score(rows) -> float:
    return float(np.mean([r["score"] for r in rows])) if rows else float("nan")


def report(records, condition: str) -> None:
    matched = [r for r in records if r["condition"] == condition]
    print(f"\nMean frame score, {condition} only")
    print(f"  {'group':44} {'n':>4} {'mean':>7}")
    for name, rows in (
        ("OK train (in the model's own fit)", [r for r in matched if r["partition"] == "train"]),
        (
            "OK val (held out)",
            [r for r in matched if r["partition"] == "val" and r["label"] == 0],
        ),
        (
            "OK test (held out)",
            [r for r in matched if r["partition"] == "test" and r["label"] == 0],
        ),
    ):
        print(f"  {name:44} {len(rows):4d} {mean_score(rows):7.4f}")

    grouped = defaultdict(list)
    for r in matched:
        if r["partition"] == "test" and r["label"] == 1:
            grouped[(r["part"], r["visible"])].append(r)
    print()
    print(f"  {'group':30} {'n':>4} {'mean':>7} {'border':>8} {'area':>7}")
    for part in sorted({k[0] for k in grouped}):
        for visible in (False, True):
            rows = grouped.get((part, visible), [])
            if not rows:
                continue
            tag = f"part {part}, defect {'VISIBLE' if visible else 'hidden '}"
            print(
                f"  {tag:30} {len(rows):4d} {mean_score(rows):7.4f} "
                f"{np.mean([r['touches_border'] for r in rows]):8.2f} "
                f"{np.mean([r['area_frac'] for r in rows]):7.2f}"
            )
    ok = [r for r in matched if r["partition"] == "test" and r["label"] == 0]
    print(
        f"  {'OK test (for comparison)':30} {len(ok):4d} {mean_score(ok):7.4f} "
        f"{np.mean([r['touches_border'] for r in ok]):8.2f} "
        f"{np.mean([r['area_frac'] for r in ok]):7.2f}"
    )
    print(
        "\n  A 'hidden' row at ~1.00 border and a low area is the start/end of the passage,"
        "\n  not a defect-free view of the part: do not read it as a defect comparison."
    )


def placement_noise(matched, part: str, visible_only: bool = False) -> tuple[float, int]:
    """Spread of the per-passage mean score within one part, and how many passages it has.

    **The part 7 -> part 8 step is between passages, not within one.** Parts are placed on
    the belt by hand, so two passages of the same object differ in position and rotation as
    well as in whatever was done to the part between them. Both parts happen to have been
    recorded twice under ``nominal``, which makes that nuisance measurable: two passages of
    the *same* part in the *same* defect state differ by placement alone, so the gap between
    them is a floor under any claim about the gap between parts 7 and 8.
    """
    by_passage = defaultdict(list)
    for r in matched:
        if r["part"] == part and (r["visible"] or not visible_only):
            by_passage[r["passage"]].append(r)
    means = [mean_score(rows) for rows in by_passage.values()]
    return (max(means) - min(means) if len(means) > 1 else float("nan")), len(means)


def controlled_pair(records, condition: str) -> None:
    """Identity and defect effects, each with the other held fixed.

    Parts 7 and 8 are the same physical connector, part 8 carrying two extra ink dots, so
    the step from one to the other isolates the defect. Part 7 against OK test isolates
    identity: neither side shows a defect to this camera.

    Neither step controls **placement** — see :func:`placement_noise`, whose figure is
    printed underneath and without which neither effect should be quoted.
    """
    matched = [r for r in records if r["condition"] == condition and r["partition"] == "test"]
    ok = [r for r in matched if r["label"] == 0]
    part7 = [r for r in matched if r["part"] == "7"]
    part8 = [r for r in matched if r["part"] == "8" and r["visible"]]
    if not (ok and part7 and part8):
        print("\n(the part 7 / part 8 pair is not present in this split or camera)")
        return

    print(f"\nIdentity vs defect, {condition}, with the other held fixed")
    print(f"  {'OK test':44} {len(ok):4d} {mean_score(ok):7.4f}")
    print(f"  {'part 7, defect never in view':44} {len(part7):4d} {mean_score(part7):7.4f}")
    label8 = "part 8 = part 7 + 2 ink dots, dots in view"
    print(f"  {label8:44} {len(part8):4d} {mean_score(part8):7.4f}")
    identity = mean_score(part7) - mean_score(ok)
    defect = mean_score(part8) - mean_score(part7)
    print(
        f"\n  IDENTITY  (OK test -> part 7, no defect either side) {identity:+.4f}"
        f"   AUROC {auroc(ok, part7):.3f}"
    )
    print(
        f"  DEFECT    (part 7 -> part 8, same physical object)   {defect:+.4f}"
        f"   AUROC {auroc(part7, part8):.3f}"
    )
    if defect > 0:
        print(
            f"\n  Recognising an unfamiliar part is worth {identity / defect:.1f}x seeing the"
            " defect on it."
        )
    print("  The defect term is measured on the ink dots, the smallest defect class.")

    spread7, n7 = placement_noise(matched, "7")
    spread8, n8 = placement_noise(matched, "8", visible_only=True)
    print(
        f"\n  PLACEMENT the same part, same defect state, a different passage"
        f"\n    part 7, {n7} passages   {spread7:+.4f}"
        f"\n    part 8, {n8} passages   {spread8:+.4f}"
    )
    floor = max(spread7, spread8)
    if floor == floor and floor >= abs(defect):
        print(
            "\n  The defect step is inside that floor, so on this run it is not separable"
            "\n  from where the part happened to sit on the belt. Both parts were recorded"
            "\n  twice and no more, so the floor itself rests on two passages."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="patchcore")
    parser.add_argument("--camera", default="camera_1")
    parser.add_argument("--split", default="one_class_nominal")
    parser.add_argument("--condition", default="nominal", help="the condition to match on")
    parser.add_argument("--root", default=default_data_root())
    parser.add_argument("--runs", default="outputs/runs")
    args = parser.parse_args()

    checkpoint = (
        Path(args.runs) / args.method / args.split / "per-camera" / args.camera / "model.pt"
    )
    if not checkpoint.exists():
        raise SystemExit(f"no checkpoint at {checkpoint}; run scripts/run_benchmark.py first")

    split = load_split(args.split, root=args.root)
    method = get_method(args.method).load(checkpoint)
    records = score_everything(method, split, args.camera)

    print(f"=== {args.method} / {args.split} / {args.camera} ===")
    report(records, args.condition)
    controlled_pair(records, args.condition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
