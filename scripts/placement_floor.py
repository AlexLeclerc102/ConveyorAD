"""How much of the part 7 -> part 8 step is the ink dots, and how much is placement?

    uv run python scripts/placement_floor.py one_class_nominal

The identity-controlled defect estimate of README section 9 compares part 7 with part 8 —
the same physical connector, plus two ink dots. But parts are placed on the belt by hand,
so those are two *passages*, differing in position and rotation as well as in the dots.

Both parts were recorded twice under ``nominal``, so the nuisance is measurable: two
passages of the same part in the same defect state differ by placement alone. This prints
that floor next to the defect and identity steps, for every method x camera at once, from
the per-frame dumps — no model reloading. ``diagnose_identity.py`` prints the same floor
for a single run, next to the table it belongs under.

The comparison is somewhat harsh: each step averages two passages a side, so its own noise
is about a factor sqrt(2) below the raw gap between two passages, and a gap over two
passages is a crude estimate of a spread. What it cannot be fixed by is more runs — every
method and camera scores the same four passages, so a placement draw that flatters part 8
flatters it for all of them.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.predictions import read_records

METHODS = ("patchcore", "efficientad", "supersimplenet", "dinomaly")
CAMERAS = ("camera_0", "camera_1", "camera_2")
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "one_class_nominal"

print(
    f"{'method':15} {'cam':9} {'p7 A':>7} {'p7 B':>7} {'|d|':>7} "
    f"{'p8 A':>7} {'p8 B':>7} {'|d|':>7} {'defect':>8} {'identity':>9}"
)
rows = defaultdict(list)
for m in METHODS:
    for cam in CAMERAS:
        d = Path(f"outputs/runs/{m}/{SPLIT}/per-camera/{cam}/predictions")
        if not (d / "predictions.jsonl").exists():
            continue
        recs = list(read_records(d))
        by_passage = defaultdict(list)
        for r in recs:
            by_passage[(r["passage_label"], r["part_id"], r["condition"], r["passage"])].append(r)

        def mean_of(key, visible_only=False, *, group=by_passage):
            rs = group[key]
            rs = [r for r in rs if r["y"]] if visible_only else rs
            return float(np.mean([r["score"] for r in rs])) if rs else float("nan")

        p7 = sorted(k for k in by_passage if k[1] == "7" and k[2] == "nominal")
        p8 = sorted(k for k in by_passage if k[1] == "8" and k[2] == "nominal")
        ok = [k for k in by_passage if k[0] == "OK" and k[2] == "nominal"]
        if len(p7) != 2 or len(p8) != 2:
            print(f"{m:15} {cam:9} part7={len(p7)} part8={len(p8)} — skipped")
            continue
        a7, b7 = (mean_of(k) for k in p7)
        a8, b8 = (mean_of(k, visible_only=True) for k in p8)
        ok_mean = float(np.mean([r["score"] for k in ok for r in by_passage[k]]))
        defect = np.mean([a8, b8]) - np.mean([a7, b7])
        identity = np.mean([a7, b7]) - ok_mean
        print(
            f"{m:15} {cam:9} {a7:7.4f} {b7:7.4f} {abs(a7 - b7):7.4f} "
            f"{a8:7.4f} {b8:7.4f} {abs(a8 - b8):7.4f} {defect:+8.4f} {identity:+9.4f}"
        )
        rows["p7"].append(abs(a7 - b7))
        rows["p8"].append(abs(a8 - b8))
        rows["defect"].append(defect)
        rows["identity"].append(identity)

        # OK-to-OK passage spread, as a second read on between-passage noise
        oks = [mean_of(k) for k in ok]
        if len(oks) > 1:
            rows["ok_spread"].append(float(np.std(oks)))

print()
for k in ("p7", "p8", "defect", "identity", "ok_spread"):
    v = np.array(rows[k])
    if v.size:
        print(
            f"{k:10} mean |value| = {np.mean(np.abs(v)):.4f}   range "
            f"[{v.min():+.4f}, {v.max():+.4f}]   n={v.size}"
        )
