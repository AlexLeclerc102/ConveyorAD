"""Phase 5 A0 — is a defect *visible* for only part of a passage, or is the model intermittent?

    uv run python scripts/visibility_duty_cycle.py
    uv run python scripts/visibility_duty_cycle.py --split one_class_all_conditions --by passage
    uv run python scripts/visibility_duty_cycle.py --methods dinomaly --q 0.03
    uv run python scripts/visibility_duty_cycle.py --phases 5 --agreement

Watching `outputs/overlay_*.mp4`, the slot detections are not stable: the model does not
respond to the defect through the whole passage. Two different worlds produce that picture,
and they call for opposite temporal aggregators (TASKS.md, Phase 5 A0):

* the defect is only **in view** for part of the passage — self-occlusion as the part
  translates, glare — which is a property of the dataset, per class and camera; or
* the defect is in view throughout and the **model** fires on some frames and not others.

So this separates the two, per NOK view (one passage seen by one camera), from the Phase 1
per-frame dumps. No model pass, no GPU.

* ``visible`` — share of the view's scored frames whose ground-truth anomaly mask is
  non-empty. The dataset side of the question; identical for every method. **Annotated is
  not the same as easy to see**: the mask marks a slot that glare or the part's angle makes
  nearly invisible, so this is an upper bound on what a camera actually shows.
* ``vis runs`` — how many separate stretches those visible frames form. 1 means the defect
  comes into view once and stays; more means it drops out and returns.
* ``duty`` — share of the visible frames whose map *responds*: the best undilated defect
  pixel is inside the top ``q`` of the object's pixels (``topk_coverage.frame_stats``, the
  same within-frame rank, so placement cannot move it). The model side.
* ``runs z`` — Wald-Wolfowitz runs test on the response sequence over the visible frames,
  combined over views by Stouffer's method. Strongly **negative** means responses come in
  contiguous stretches (fewer on/off switches than chance). Near **0** means the switching
  is as frequent as a coin flip at the same duty, which is flicker.
* ``rho(size)`` — rank correlation between responding and the defect's visible area in that
  frame, averaged over views. Positive means the map fires when more of the defect shows.

Two follow-ups separate "the image is harder to read on those frames" (angle, glare) from
"this model is intermittent":

* ``--phases N`` — hit rate by position inside the visible stretch, cut into N equal parts
  (0 = the defect has just come into view, N-1 = about to leave). The part moves across the
  field of view, so its angle to the camera changes monotonically along the passage; a
  phase that is consistently better, across methods, points at viewpoint.
* ``--agreement`` — for every pair of methods, on the same visible frames of the same
  camera: how often both respond, against what independent responders at those duty cycles
  would give (``lift`` = observed / expected), and the phi correlation. Lift well above 1
  means the methods fire on the *same* frames, which a property of the image explains and
  model noise does not. Pairs where either method almost never responds are uninformative.

Caveats: the dump's map is ~320 px on its long side, so a defect that undilates to nothing
at that size counts as visible (its native mask is non-empty) but unmeasurable, and is left
out of ``duty``; the ``unmeas`` column counts those. ``q`` is a share of the object, as in
``topk_coverage.py``, whose docstring explains why Dinomaly's own cut is nearer ``q=0.03``.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from topk_coverage import METHODS, frame_stats

from conveyorad.index import CAMERAS, default_data_root, index_dataset
from conveyorad.predictions import (
    load_frame,
    predictions_dirname,
    read_records,
    strict_masks,
)


def count_runs(flags: list[bool]) -> int:
    """Maximal stretches of ``True``."""
    return sum(1 for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1]))


def runs_z(seq: list[bool]) -> float | None:
    """Wald-Wolfowitz z for a binary sequence; None when it is constant or too short."""
    n1 = sum(seq)
    n0 = len(seq) - n1
    n = n1 + n0
    if n1 == 0 or n0 == 0 or n < 3:
        return None
    runs = 1 + sum(1 for a, b in pairwise(seq) if a != b)
    expected = 1 + 2 * n1 * n0 / n
    variance = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n * n * (n - 1))
    return (runs - expected) / np.sqrt(variance) if variance > 0 else None


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    for value in np.unique(x):  # average ties
        tied = x == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(_ranks(np.asarray(x, float)), _ranks(np.asarray(y, float)))[0, 1])


def view_frames(dump: Path, frames_by_id: dict, q: float) -> dict[str, list[dict]]:
    """Every scored frame of every NOK view in this run's dump, in PTP order.

    Visible frames carry ``hit`` (None if the defect undilates to nothing) and ``phase``,
    their position in the view's visible stretch from 0 (first visible frame) to 1 (last).
    """
    by_view: dict[str, list[dict]] = defaultdict(list)
    for r in read_records(dump):
        if r["passage_y"] != 1:
            continue
        frame = {
            "id": r["id"],
            "index": r["frame_index"],
            "visible": bool(r["y"]),
            "hit": None,
            "size": 0,
            "defect": r["defect_classes"][0] if r["defect_classes"] else None,
            "condition": r["condition"],
        }
        if r["y"] and r.get("gt_px"):
            amap = load_frame(dump, r)
            source = frames_by_id.get(r["id"])
            masks = None if amap is None or source is None else strict_masks(source, amap.shape)
            if masks is not None and masks[0][masks[1]].any():
                stats = frame_stats(amap, masks[0], masks[1], q)
                frame.update(hit=bool(stats["hit"]), size=stats["gt_px"])
        by_view[r["passage"]].append(frame)

    for frames in by_view.values():
        frames.sort(key=lambda f: f["index"])
        visible = [f for f in frames if f["visible"]]
        for i, f in enumerate(visible):
            f["phase"] = i / (len(visible) - 1) if len(visible) > 1 else 0.5
    return by_view


def view_defect(frames: list[dict]) -> str:
    defects = {f["defect"] for f in frames if f["visible"] and f["defect"]}
    return defects.pop() if len(defects) == 1 else "mixed"


def view_rows(by_view: dict[str, list[dict]]) -> list[dict]:
    """One summary per NOK view."""
    rows = []
    for passage, frames in by_view.items():
        visible = [f for f in frames if f["visible"]]
        if not visible:
            continue  # a camera that never sees this passage's defect: the view is OK
        measured = [f for f in visible if f["hit"] is not None]
        hits = [f["hit"] for f in measured]
        rows.append(
            {
                "passage": passage,
                "defect": view_defect(frames),
                "condition": frames[0]["condition"],
                "frames": len(frames),
                "visible": len(visible) / len(frames),
                "vis_runs": count_runs([f["visible"] for f in frames]),
                "unmeasurable": len(visible) - len(measured),
                "duty": float(np.mean(hits)) if hits else float("nan"),
                "hit_runs": count_runs(hits),
                "z": runs_z(hits),
                "rho": spearman([float(h) for h in hits], [f["size"] for f in measured]),
            }
        )
    return rows


def pooled(rows: list[dict]) -> dict:
    zs = [r["z"] for r in rows if r["z"] is not None]
    rhos = [r["rho"] for r in rows if r["rho"] is not None]
    duties = [r["duty"] for r in rows if np.isfinite(r["duty"])]
    return {
        "views": len(rows),
        "visible": float(np.mean([r["visible"] for r in rows])),
        "vis_runs": float(np.mean([r["vis_runs"] for r in rows])),
        "unmeasurable": sum(r["unmeasurable"] for r in rows),
        "duty": float(np.mean(duties)) if duties else float("nan"),
        "hit_runs": float(np.mean([r["hit_runs"] for r in rows])),
        "z": float(np.sum(zs) / np.sqrt(len(zs))) if zs else float("nan"),
        "n_z": len(zs),
        "rho": float(np.mean(rhos)) if rhos else float("nan"),
    }


HEADER = (
    f"{'method':15} {'camera':9} {'group':34} {'views':>5} {'visible':>8} {'vis runs':>9} "
    f"{'duty':>6} {'hit runs':>9} {'runs z':>7} {'(n)':>4} {'rho(size)':>10} {'unmeas':>7}"
)


def line(method: str, camera: str, group: str, s: dict) -> str:
    return (
        f"{method:15} {camera:9} {group:34} {s['views']:5d} {s['visible']:8.2f} "
        f"{s['vis_runs']:9.2f} {s['duty']:6.2f} {s['hit_runs']:9.2f} {s['z']:7.2f} "
        f"{s['n_z']:4d} {s['rho']:10.2f} {s['unmeasurable']:7d}"
    )


def phase_table(runs: dict, n_phases: int) -> None:
    """Hit rate by position in the visible stretch, per class, camera and method.

    Each view contributes its own per-phase rate and views are averaged, so a long passage
    does not outweigh a short one.
    """
    print(f"\nHit rate by phase of the visible stretch ({n_phases} equal parts, 0 = just in view)")
    print(
        "mean over views of each view's per-phase rate; (n) = views with a frame in every phase\n"
    )
    print(
        f"{'defect':22} {'camera':9} {'method':15} "
        + "".join(f"{p:>7}" for p in range(n_phases))
        + f"{'(n)':>6}"
    )
    cells: dict[tuple[str, str, str], list[list[float]]] = defaultdict(list)
    for (method, camera), by_view in runs.items():
        for frames in by_view.values():
            measured = [f for f in frames if f["visible"] and f["hit"] is not None]
            if not measured:
                continue
            bins = [[] for _ in range(n_phases)]
            for f in measured:
                bins[min(int(f["phase"] * n_phases), n_phases - 1)].append(f["hit"])
            if all(bins):
                cells[(view_defect(frames), camera, method)].append([np.mean(b) for b in bins])
    for (defect, camera, method), rates in sorted(cells.items()):
        mean = np.mean(rates, axis=0)
        print(
            f"{defect:22} {camera:9} {method:15} "
            + "".join(f"{v:7.2f}" for v in mean)
            + f"{len(rates):6d}"
        )


def agreement_table(runs: dict) -> None:
    """Do two methods respond on the same visible frames? See the module docstring."""
    print("\nMethod agreement on the same visible frames: both respond, observed vs independent")
    print("lift = P(both) / (duty_a * duty_b); phi = correlation of the two hit sequences\n")
    print(
        f"{'defect':22} {'camera':9} {'pair':30} {'frames':>7} {'duty a':>7} {'duty b':>7} "
        f"{'both':>6} {'expect':>7} {'lift':>6} {'phi':>6}"
    )
    methods = sorted({m for m, _ in runs})
    for camera in CAMERAS:
        hits: dict[str, dict[str, tuple[str, bool]]] = {}
        for m in methods:
            by_view = runs.get((m, camera))
            if by_view is None:
                continue
            hits[m] = {
                f["id"]: (view_defect(frames), f["hit"])
                for frames in by_view.values()
                for f in frames
                if f["visible"] and f["hit"] is not None
            }
        for a, b in combinations(sorted(hits), 2):
            shared = hits[a].keys() & hits[b].keys()
            per_defect: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
            for fid in shared:
                per_defect[hits[a][fid][0]].append((hits[a][fid][1], hits[b][fid][1]))
            for defect, pairs in sorted(per_defect.items()):
                x = np.array([p[0] for p in pairs], float)
                y = np.array([p[1] for p in pairs], float)
                pa, pb, both = x.mean(), y.mean(), (x * y).mean()
                expect = pa * pb
                lift = both / expect if expect > 0 else float("nan")
                phi = float(np.corrcoef(x, y)[0, 1]) if 0 < pa < 1 and 0 < pb < 1 else float("nan")
                print(
                    f"{defect:22} {camera:9} {a + ' / ' + b:30} {len(pairs):7d} "
                    f"{pa:7.2f} {pb:7.2f} {both:6.2f} {expect:7.2f} {lift:6.2f} {phi:6.2f}"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--by", default="class", choices=("class", "passage", "condition"))
    ap.add_argument("--q", type=float, default=0.01, help="top fraction of the object to take")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--phases", type=int, default=0, help="hit rate by phase of the passage")
    ap.add_argument("--agreement", action="store_true", help="do methods fire on the same frames")
    args = ap.parse_args()

    frames_by_id: dict = {}
    for passage in index_dataset(default_data_root()):
        for camera, view in passage.views.items():
            for frame in view.frames:
                frames_by_id[f"{passage.key}/{camera}/{frame.image.stem}"] = frame

    keyer = {
        "class": lambda r: r["defect"],
        "passage": lambda r: f"{r['defect'][:12]} {r['passage'].split('/', 2)[2]}",
        "condition": lambda r: r["condition"],
    }[args.by]

    print(f"{args.split}: defect visibility vs map response over NOK views, q={args.q:.1%}\n")
    print(HEADER)
    runs: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for method in args.methods:
        for camera in CAMERAS:
            dump = (
                Path(args.run_dir) / method / args.split / "per-camera" / camera
            ) / predictions_dirname("test")
            if not (dump / "predictions.jsonl").exists():
                continue
            runs[(method, camera)] = by_view = view_frames(dump, frames_by_id, args.q)
            grouped: dict[str, list[dict]] = defaultdict(list)
            for r in view_rows(by_view):
                grouped[keyer(r)].append(r)
            for group, members in sorted(grouped.items()):
                print(line(method, camera, group, pooled(members)), flush=True)
        print()

    if args.phases:
        phase_table(runs, args.phases)
    if args.agreement:
        agreement_table(runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
