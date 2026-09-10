"""Does the model respond to the defect, or only to the unfamiliar part?

    uv run python scripts/defect_response.py
    uv run python scripts/defect_response.py --split one_class_all_conditions --by part

README section 9 estimates the defect signal by stepping from part 7 to part 8 — the same
physical connector plus two ink dots. `scripts/placement_floor.py` shows that step is
smaller than the noise between two passages of the *same* part, because the parts are placed
on the belt by hand and those are two separate recordings. No amount of extra runs fixes
that: every method and camera scores the same four passages.

This asks the same question with a statistic that cannot be moved by placement at all.
Every quantity below is computed **inside a single frame**, ranking that frame's defect
pixels against its own object pixels:

* ``pixel AUROC`` — per frame, defect pixels against the rest of the object. Chance is
  0.500 whatever the part's position, rotation, scale or overall score, because it is a
  rank statistic within one image.
* ``peak in GT`` — did the map's argmax land on the defect? Its chance rate is not 0.5 but
  ``gt_px / object_px``, the defect's share of the object, which is ~1 % here; the ``lift``
  column is the ratio of the two and is the honest way to read it.

A model that separates the test set by recognising an unseen object scores 0.5 and lift 1.0
here no matter how large its score gap is. A model that has actually found the defect
cannot. So this decides what the part 7 -> part 8 step could not.

**``--strict`` matters for the peak, not for the AUROC.** The dump downscales masks by
area-averaging and keeping any overlap, which *dilates* the defect: measured on part 8, the
dots' share of the object comes out about 1.6x larger at 320 px than natively. That makes
the stored ``peak_in_gt`` optimistic — the target it has to hit is bigger than the real
dots. ``--strict`` reloads the native masks and keeps a pixel only when the defect covers at
least half of it. It roughly halves the peak rate (0.53 -> 0.26 for Dinomaly on camera_0)
and leaves pixel AUROC alone, or slightly better (0.947 -> 0.960), because a rank over
thousands of object pixels does not care about a one-pixel border while a single argmax
does. It costs a mask reload per frame, so it is opt-in.

The consequence is worth stating plainly: **on the strict mask the map's maximum is usually
NOT on the dots.** The peak is still 15-70x more likely to land there than chance, but
"the model points at the defect" is the wrong summary; "the model ranks the defect well
above the rest of the object, and its single hottest pixel is usually elsewhere" is right,
and it is the same gap between a good map and a bad scalar that the rest of this analysis is
about.

One caveat neither flag removes: a frame's GT mask marks the defect, so this measures
localisation *given* the defect is visible. It says nothing about the frames where it is not.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS, default_data_root, index_dataset
from conveyorad.metrics import roc_auc
from conveyorad.predictions import load_frame, predictions_dirname, read_records

METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")
#: Part 8 is the ink-dot half of the identity-controlled pair, so it is the row that
#: replaces the part 7 -> part 8 step; the others are here to say whether it is
#: representative or simply the smallest defect.
PAIR_PART = "8"


def cluster_bootstrap_mean(values, clusters, n: int = 2000, seed: int = 0):
    """Interval on a mean, resampling whole passages — same argument as in `metrics`."""
    values = np.asarray(values, dtype=float)
    members: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(clusters):
        members[key].append(i)
    groups = [np.asarray(v) for v in members.values()]
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        picked = rng.integers(0, len(groups), len(groups))
        draws.append(values[np.concatenate([groups[j] for j in picked])].mean())
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def strict_diagnostics(dump: Path, records: list[dict], frames_by_id: dict) -> None:
    """Recompute ``pixel_auroc``/``peak_in_gt`` in place against an undilated mask.

    A downscaled pixel counts as defect only if the defect covers at least half of it,
    against the dump's "any overlap at all". See the module docstring.
    """
    from PIL import Image

    def box(arr, shape):
        img = Image.fromarray(arr.astype(np.float32))
        return np.asarray(img.resize((shape[1], shape[0]), Image.BOX), dtype=np.float32)

    for r in records:
        frame = frames_by_id.get(r["id"])
        amap = load_frame(dump, r)
        if frame is None or amap is None or frame.anomaly_mask is None:
            r.pop("pixel_auroc", None)
            continue
        truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
        if truth.ndim == 3:
            truth = truth.any(-1)
        from conveyorad.methods.crop import load_object_mask

        inside = box(load_object_mask(frame), amap.shape) > 0
        positives = (box(truth, amap.shape) >= 0.5) & inside
        negatives = inside & ~positives
        if not positives.any() or not negatives.any():
            r.pop("pixel_auroc", None)
            continue
        r["gt_px"], r["object_px"] = int(positives.sum()), int(inside.sum())
        r["pixel_auroc"] = roc_auc(
            np.r_[amap[positives], amap[negatives]],
            np.r_[np.ones(int(positives.sum()), int), np.zeros(int(negatives.sum()), int)],
        )
        peak = np.unravel_index(int(np.argmax(np.where(inside, amap, -np.inf))), amap.shape)
        r["peak_in_gt"] = bool(positives[peak])


def rows_for(records, key):
    """Defective frames that have a map and a ground-truth mask, grouped by ``key``."""
    out = defaultdict(list)
    for r in records:
        if r.get("gt_px", 0) > 0 and "pixel_auroc" in r and r["pixel_auroc"] is not None:
            out[key(r)].append(r)
    return out


def summarise(rows) -> dict:
    auroc = np.array([r["pixel_auroc"] for r in rows], dtype=float)
    hit = np.array([bool(r["peak_in_gt"]) for r in rows], dtype=float)
    chance = np.array([r["gt_px"] / max(1, r["object_px"]) for r in rows], dtype=float)
    passages = [r["passage"] for r in rows]
    return {
        "n": len(rows),
        "auroc": float(auroc.mean()),
        "auroc_ci": cluster_bootstrap_mean(auroc, passages),
        "hit": float(hit.mean()),
        "chance": float(chance.mean()),
        "lift": float(hit.mean() / chance.mean()) if chance.mean() > 0 else float("nan"),
        "distance": float(np.mean([r.get("peak_distance_rel", np.nan) for r in rows])),
    }


def fmt_ci(ci) -> str:
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--by", default="class", choices=("class", "part"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="undilate the defect mask by reloading the native one (slow; see the docstring)",
    )
    args = ap.parse_args()

    frames_by_id: dict = {}
    if args.strict:
        for passage in index_dataset(default_data_root()):
            for camera, view in passage.views.items():
                for frame in view.frames:
                    frames_by_id[f"{passage.key}/{camera}/{frame.image.stem}"] = frame

    if args.by == "class":

        def key(r):
            return r["defect_classes"][0] if r["defect_classes"] else "untyped"
    else:

        def key(r):
            return f"part {r['part_id']}"

    mask = "strict (>=50% coverage)" if args.strict else "as dumped (any overlap, ~1.6x dilated)"
    print(f"{args.split}: per-frame localisation, defect pixels vs the rest of the object")
    print(f"defect mask: {mask}\n")
    print(
        f"{'method':15} {'camera':9} {'group':24} {'n':>5} {'pixel AUROC':>22} "
        f"{'peak in GT':>11} {'chance':>8} {'lift':>6}"
    )

    pair_rows = defaultdict(list)
    for method in METHODS:
        for camera in CAMERAS:
            dump = Path(args.run_dir) / method / args.split / "per-camera" / camera
            dump = dump / predictions_dirname("test")
            if not (dump / "predictions.jsonl").exists():
                continue
            records = list(read_records(dump))
            if args.strict:
                strict_diagnostics(dump, records, frames_by_id)
            for group, rows in sorted(rows_for(records, key).items()):
                s = summarise(rows)
                print(
                    f"{method:15} {camera:9} {group:24} {s['n']:5d} "
                    f"{s['auroc']:8.3f}{fmt_ci(s['auroc_ci']):>14} "
                    f"{s['hit']:11.3f} {s['chance']:8.4f} {s['lift']:6.1f}"
                )
            for r in rows_for(records, lambda r: r["part_id"]).get(PAIR_PART, []):
                pair_rows[(method, camera)].append(r)
        print()

    if pair_rows:
        print(f"The identity-controlled pair — part {PAIR_PART}'s ink dots only\n")
        print(
            f"{'method':15} {'camera':9} {'n':>5} {'pixel AUROC':>22} {'peak in GT':>11} "
            f"{'chance':>8} {'lift':>6}"
        )
        for (method, camera), rows in sorted(pair_rows.items()):
            s = summarise(rows)
            print(
                f"{method:15} {camera:9} {s['n']:5d} "
                f"{s['auroc']:8.3f}{fmt_ci(s['auroc_ci']):>14} "
                f"{s['hit']:11.3f} {s['chance']:8.4f} {s['lift']:6.1f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
