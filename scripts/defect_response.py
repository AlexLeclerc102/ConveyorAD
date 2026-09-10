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

Two caveats it cannot remove. The maps are the dump's downscaled 8-bit ones (~320 px long
side), so a defect of ~600 native px is a handful of pixels here and ``peak in GT`` is
harsh. And a frame's GT mask marks the defect, so this measures localisation *given* the
defect is visible — it says nothing about the frames where it is not.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS
from conveyorad.predictions import predictions_dirname, read_records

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
    args = ap.parse_args()

    if args.by == "class":

        def key(r):
            return r["defect_classes"][0] if r["defect_classes"] else "untyped"
    else:

        def key(r):
            return f"part {r['part_id']}"

    print(f"{args.split}: per-frame localisation, defect pixels vs the rest of the object\n")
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
