"""Training time of every checkpoint on disk, and whether something else ran on the GPU meanwhile.

    uv run python scripts/training_time_report.py [--roots outputs/runs outputs/runs_seed1 ...]

``train_seconds`` is stored in each checkpoint's result.json (it survives reuse). A fit's
interval is [mtime(model.pt) - train_seconds, mtime(model.pt)]. A fit counts as *clean* when
that interval overlaps no other fit and no logged run (BEGIN/END lines in outputs/**/*.log)
other than the one that produced it.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def fits(roots):
    out = []
    for root in roots:
        for res in Path(root).rglob("result.json"):
            rel = res.parent.relative_to(root).parts  # method, split, protocol[, camera]
            if len(rel) < 3 or rel[2] not in ("per-camera", "joint"):
                continue
            ckpt = res.parent / "model.pt"
            if not ckpt.exists():
                continue
            t = json.loads(res.read_text()).get("train_seconds")
            if not isinstance(t, (int, float)):
                continue
            end = ckpt.stat().st_mtime
            out.append(
                {
                    "root": root,
                    "method": rel[0],
                    "split": rel[1],
                    "protocol": rel[2],
                    "unit": rel[3] if len(rel) > 3 else "joint",
                    "t": t,
                    "start": end - t,
                    "end": end,
                    "path": str(ckpt),
                }
            )
    for seg in Path("outputs/segmenters").glob("*/*/segmentation.json"):
        d = json.loads(seg.read_text())
        ck = seg.parent / "segmenter.pt"
        if ck.exists() and d.get("train_seconds"):
            end = ck.stat().st_mtime
            out.append(
                {
                    "root": "segmenters",
                    "method": "segmenter",
                    "split": d["split"],
                    "protocol": "seg",
                    "unit": d["variant"],
                    "t": d["train_seconds"],
                    "start": end - d["train_seconds"],
                    "end": end,
                    "path": str(ck),
                }
            )
    return out


def logged_runs():
    pat = re.compile(r"^=== (.*?)\s+(BEGIN|END)\s+(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
    runs = []
    for log in glob.glob("outputs/**/*.log", recursive=True):
        open_ = {}
        for line in open(log, errors="replace"):
            m = pat.match(line)
            if not m:
                continue
            cmd, kind, ts = m.groups()
            ts = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()
            if kind == "BEGIN":
                open_[cmd] = ts
            elif cmd in open_:
                runs.append((log, cmd, open_.pop(cmd), ts))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["outputs/runs"])
    args = ap.parse_args()
    F = fits(args.roots)
    R = logged_runs()
    for f in F:
        own = [r for r in R if r[2] - 5 <= f["start"] and f["end"] <= r[3] + 5]
        others = [r for r in R if r[2] < f["end"] and r[3] > f["start"] and r not in own]
        # a logged run of another log active at the same time (same log runs sequentially)
        own_logs = {r[0] for r in own}
        f["busy_logs"] = [r for r in others if r[0] not in own_logs]
        f["busy_fits"] = [
            g
            for g in F
            if g is not f
            and g["start"] < f["end"]
            and g["end"] > f["start"]
            and not (
                g["method"] == f["method"]
                and g["split"] == f["split"]
                and g["protocol"] == f["protocol"]
            )
        ]
        f["clean"] = not f["busy_logs"] and not f["busy_fits"]
    groups = defaultdict(list)
    for f in F:
        split = re.sub(r"_fold\d$", "", f["split"])
        kind = "fold" if "_fold" in f["split"] else "base"
        groups[(f["root"], f["method"], split, kind, f["protocol"])].append(f)
    print(
        "| root | method | split | splits | protocol | fits | clean"
        " | median s (all) | median s (clean) | min–max s | total min |"
    )
    print("|---|---|---|---|---|---:|---:|---:|---:|---|---:|")
    tot = 0
    for k in sorted(groups):
        g = groups[k]
        ts = [f["t"] for f in g]
        cl = [f["t"] for f in g if f["clean"]]
        tot += sum(ts)
        print(
            f"| {' | '.join(k)} | {len(g)} | {len(cl)} | {statistics.median(ts):.0f} | "
            f"{statistics.median(cl):.0f} | "
            if cl
            else f"| {' | '.join(k)} | {len(g)} | 0 | {statistics.median(ts):.0f} | – | ",
            end="",
        )
        print(f"{min(ts):.0f}–{max(ts):.0f} | {sum(ts) / 60:.1f} |")
    print(
        f"\nTotal training time over all fits: {tot / 3600:.1f} h"
        f" ({len(F)} fits, {sum(f['clean'] for f in F)} clean)"
    )


if __name__ == "__main__":
    main()
