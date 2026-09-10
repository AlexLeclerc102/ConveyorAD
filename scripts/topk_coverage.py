"""Is the defect in the top 1 % of map pixels — the set the image score is made of?

    uv run python scripts/topk_coverage.py
    uv run python scripts/topk_coverage.py --split one_class_all_conditions --by passage
    uv run python scripts/topk_coverage.py --sweep --group broken_terminal_slot

`docs/localisation-study.md` §7 records that the four methods reduce a map to a scalar in
different ways, and that Dinomaly — the method that wins — uses the **mean of the hottest
1 % of pixels** (`dinomaly.py:318`, ``top_ratio=0.01``). §5 then records that the map's
single maximum sits on the loose end screws rather than on a `broken_terminal_slot`, in
every frame of 5 of 12 runs, while the same map still ranks that slot at 0.90 pixel AUROC.

Those two leave one question open, and it is open question 1 of that document: a top-1 %
mean does not care where the *maximum* is, only whether the defect is anywhere in the set
it averages. If the slot never enters that set, the class's poor frame AUROC (0.701) has a
complete mechanical explanation — the score is computed from pixels the defect is not in —
and no amount of better ranking below the cut can help it. If it enters sometimes, the
failure is one of weight rather than of visibility, which is a different fix.

Everything here is a **within-frame rank**, like `defect_response.py` and for the same
reason: where the part sat on the belt cannot move it, so the placement floor of §3 does
not apply. Four quantities per frame, inside the object mask:

* ``entry q`` — the rank of the *best* defect pixel, as a fraction of the object. The
  defect enters the top-q set exactly when ``entry q <= q``, so one number per frame gives
  the hit rate at every q at once. This is the statistic to read; the rest describe how
  much of the set the defect owns once it is in.
* ``in top q`` — the rate of ``entry q <= q`` over frames, at ``--q`` (default 1 %).
* ``recall`` / ``precision`` at that q — the share of the defect inside the set, and the
  share of the set that is defect. Chance precision is ``gt_px/object_px``, ~0.1 % here.
* ``dscore`` — what the defect is *worth* to the score: the top-q mean, minus the top-q
  mean of the same frame with the defect pixels deleted and the set backfilled from the
  next-hottest object pixels, in units of that frame's own object-value SD. It is the
  counterfactual "what would this frame have scored if the defect were invisible",
  computed without a second model pass, and it is in-frame so it is placement-free.
* ``of gap`` — the same counterfactual in map units, as a share of the run's mean
  defective-minus-clean frame score. Frame AUROC is built on exactly that separation, so
  this says how much of the metric's raw material the defect actually supplies. It is
  blank for SuperSimpleNet, whose score is a classification head rather than a pooling of
  the map, so the two quantities are not on one scale.

**Each method pools its map differently, and the q that matters differs with it** —
PatchCore and EfficientAD take a maximum (``--q 0``, which gives ``k=1``), Dinomaly the
top-1 % mean, SuperSimpleNet nothing at all. At any other q the columns describe the *map*
rather than that method's score, which is still the question for a Phase 5 aggregator but
is not the same claim. The footer of each block names the statistic.

**Ties are shared out, not broken.** The stored maps are quantised to 8 bits, so the
top-q cut usually lands inside a run of equal values (measured: 1-7 pixels of a
k=42 set). Taking them in raster order would let the object's shape decide the answer, so
a partially-taken level contributes its defect pixels *pro rata* — the expectation under
uniform random tie-breaking. ``entry q`` is reported on strictly-greater counts, which is
the optimistic edge of the same tie and the right one for "could it be in the set at all".

**The defect mask is undilated** (:func:`conveyorad.predictions.strict_masks`). It matters
more here than anywhere: the dump's masks are kept on any overlap, which inflates a defect
by ~1.6x, and this counts membership of a set of ~40 pixels.

Two caveats that bound the claim:

1. ``q`` is a fraction of the **object**, and Dinomaly's 1 % is a fraction of the whole
   392x392 **crop**, which is a larger set — the object is roughly a third of its crop, so
   the method's real cut is nearer ``q=0.03``. Read the sweep, not one row, before saying
   the defect is outside the score's support. ``--q`` exists for that.
2. A frame's GT mask marks the defect only when it is visible, so this measures the frames
   where there was something to find.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS, default_data_root, index_dataset
from conveyorad.predictions import load_frame, predictions_dirname, read_records, strict_masks

METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")

#: What each method actually reduces its map to, and whether that scalar lives on the map's
#: own scale. ``dscore`` is a property of the *map* at the q asked for; it is only that
#: method's own score loss when its statistic matches — so the ``of gap`` column, which
#: divides by the run's OK-to-defective score separation, is suppressed where it does not.
#: ``--q 0`` gives ``k=1``, the maximum, which is the right cut for PatchCore and EfficientAD.
SCORE_STATISTIC = {
    "patchcore": ("max of the map, masked to the object", True),
    "efficientad": ("max of the map", True),
    "dinomaly": ("mean of the hottest 1% of the CROP", True),
    "supersimplenet": ("a classification head, not the map", False),
}

#: Fractions of the object swept by ``--sweep``. 0.01 is Dinomaly's ``top_ratio`` read as a
#: share of the object; 0.03 is roughly the same cut read as the share of the crop the
#: method actually takes it over, and 1/N (the maximum) is the left edge of the same family.
SWEEP = (0.001, 0.003, 0.01, 0.03, 0.10)


def frame_stats(amap: np.ndarray, positives: np.ndarray, inside: np.ndarray, q: float) -> dict:
    """Top-q membership of the defect for one frame. See the module docstring."""
    values = amap[inside].astype(np.float64)
    labels = positives[inside]
    n = values.size
    k = max(1, round(q * n))

    # Group the object's pixels into descending levels of equal value, with how many
    # pixels and how many defect pixels each level holds.
    order = np.argsort(-values, kind="mergesort")
    counts = np.unique(-values, return_counts=True)[1]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    defect_per_level = np.add.reduceat(labels[order].astype(np.float64), starts)

    # A level the cut lands inside contributes its defect pixels pro rata — the expectation
    # under uniform random tie-breaking, rather than letting raster order decide.
    taken = np.clip(k - starts, 0, counts)
    in_set = float((defect_per_level * (taken / counts)).sum())

    # ``entry``: how many object pixels outrank the hottest defect pixel outright. The
    # defect is in the top-k set whenever that count is below k.
    entry_count = int((values > values[labels].max()).sum())

    # The counterfactual: the same statistic on the object with the defect deleted, so the
    # set refills from the next-hottest pixels. This is what the frame would have scored had
    # the defect looked like nothing at all, rather than like the rest of the part.
    kept = np.sort(values[~labels])[::-1]
    spread = float(values.std()) or 1.0
    actual = float(np.sort(values)[::-1][:k].mean())
    counterfactual = float(kept[: min(k, kept.size)].mean())

    return {
        "entry": entry_count / n,
        "dscore_raw": actual - counterfactual,
        "entry_count": entry_count,
        "hit": float(entry_count < k),
        "recall": in_set / float(labels.sum()),
        "precision": in_set / k,
        "chance": float(labels.sum()) / n,
        "dscore": (actual - counterfactual) / spread,
        "gt_px": int(labels.sum()),
        "object_px": n,
        "k": k,
    }


def score_gap(records: list[dict]) -> float:
    """Mean frame score of the defective frames minus that of the clean ones.

    The denominator that makes ``dscore`` mean something: frame AUROC is built on exactly
    this separation, so a counterfactual worth 2 % of it is worth 2 % of the metric.
    """
    defective = [r["score"] for r in records if r["y"]]
    clean = [r["score"] for r in records if not r["y"]]
    if not defective or not clean:
        return float("nan")
    return float(np.mean(defective) - np.mean(clean))


def collect(dump: Path, frames_by_id: dict, q: float) -> tuple[list[dict], float]:
    """Per-frame stats for every defective frame of one run's dump, and the run's gap."""
    out = []
    records = list(read_records(dump))
    for r in records:
        if not r.get("gt_px", 0):
            continue
        frame = frames_by_id.get(r["id"])
        amap = load_frame(dump, r)
        if frame is None or amap is None:
            continue
        masks = strict_masks(frame, amap.shape)
        if masks is None:
            continue
        positives, inside = masks
        stats = frame_stats(amap, positives, inside, q)
        stats.update(
            passage=r["passage"],
            condition=r["condition"],
            part=r["part_id"],
            defect=r["defect_classes"][0] if r["defect_classes"] else "untyped",
        )
        out.append(stats)
    return out, score_gap(records)


def summarise(rows: list[dict]) -> dict:
    def col(name):
        return np.array([r[name] for r in rows], dtype=float)

    return {
        "n": len(rows),
        "entry": float(np.median(col("entry"))),
        "hit": float(col("hit").mean()),
        "recall": float(col("recall").mean()),
        "precision": float(col("precision").mean()),
        "chance": float(col("chance").mean()),
        "dscore": float(col("dscore").mean()),
        "dscore_raw": float(col("dscore_raw").mean()),
        "k": float(col("k").mean()),
    }


HEADER = (
    f"{'method':15} {'camera':9} {'group':40} {'n':>4} {'entry q':>9} "
    f"{'in top q':>9} {'recall':>7} {'precision':>10} {'chance':>8} "
    f"{'dscore':>7} {'of gap':>8}"
)


def row(method: str, camera: str, group: str, s: dict, gap: float) -> str:
    comparable = SCORE_STATISTIC.get(method, ("", False))[1]
    share = (
        f"{s['dscore_raw'] / gap:8.1%}" if comparable and gap and np.isfinite(gap) else f"{'-':>8}"
    )
    return (
        f"{method:15} {camera:9} {group:40} {s['n']:4d} {s['entry']:9.4f} "
        f"{s['hit']:9.3f} {s['recall']:7.3f} {s['precision']:10.4f} "
        f"{s['chance']:8.4f} {s['dscore']:7.2f} {share}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--by", default="class", choices=("class", "passage", "part", "condition"))
    ap.add_argument("--q", type=float, default=0.01, help="top fraction of the object to take")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--sweep", action="store_true", help="hit rate against q, pooled per class")
    ap.add_argument("--group", default=None, help="restrict the sweep to one defect class")
    args = ap.parse_args()

    frames_by_id: dict = {}
    for passage in index_dataset(default_data_root()):
        for camera, view in passage.views.items():
            for frame in view.frames:
                frames_by_id[f"{passage.key}/{camera}/{frame.image.stem}"] = frame

    keyer = {
        "class": lambda r: r["defect"],
        "passage": lambda r: f"{r['defect'][:12]} {r['passage'].split('/', 2)[2]}",
        "part": lambda r: f"part {r['part']}",
        "condition": lambda r: r["condition"],
    }[args.by]

    print(f"{args.split}: does the defect reach the top {args.q:.1%} of the object's pixels?")
    print("within-frame ranks, undilated defect mask, ties shared pro rata\n")
    print(HEADER)

    everything: list[tuple[str, str, dict]] = []
    for method in args.methods:
        for camera in CAMERAS:
            dump = (
                Path(args.run_dir) / method / args.split / "per-camera" / camera
            ) / predictions_dirname("test")
            if not (dump / "predictions.jsonl").exists():
                continue
            rows, gap = collect(dump, frames_by_id, args.q)
            grouped: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                grouped[keyer(r)].append(r)
                everything.append((method, camera, r))
            for group, members in sorted(grouped.items()):
                print(row(method, camera, group, summarise(members), gap))
        note, comparable = SCORE_STATISTIC.get(method, ("", False))
        marker = "" if comparable else "  (dscore is a map property, not this method's score)"
        print(f"{'':15} image score: {note}{marker}\n")

    if args.sweep:
        subject = [(m, c, r) for m, c, r in everything if args.group in (None, r["defect"])]
        title = args.group or "all defect classes"
        print(f"Hit rate against q — {title}, share of frames whose best defect pixel is inside\n")
        print(f"{'method':15} {'camera':9} {'n':>4} " + "".join(f"{q:>9.1%}" for q in SWEEP))
        by_run: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m, c, r in subject:
            by_run[(m, c)].append(r)
        for (m, c), members in sorted(by_run.items()):
            entry = np.array([r["entry_count"] for r in members])
            size = np.array([r["object_px"] for r in members])
            cells = "".join(
                f"{float((entry < np.maximum(1, np.round(q * size))).mean()):9.3f}" for q in SWEEP
            )
            print(f"{m:15} {c:9} {len(members):4d} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
