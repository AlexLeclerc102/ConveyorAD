"""AUROC under a moved camera, from ``scripts/camera_robustness.py``'s output.

    uv run python scripts/camera_robustness_report.py
    uv run python scripts/camera_robustness_report.py --clean-window   # sensitivity

Units and rules are the paper's (``paper/sections/protocol.tex``), on the CV folds, combined
by :func:`conveyorad.metrics.fold_pooled_auroc` (pairs within a fold, every distinct unit
weighted once, bootstrap over passages):

* **view, per camera** (the single-camera headline): mean of the view's frame scores; the
  view is defective if any of its kept frames shows the defect *after* the warp.
* **passage, fused**: mean of every kept frame of the passage over the three cameras;
  label from the OK/NOK folder.
* **frame, all** and **frame, OK parts** (negatives: frames of normal passages only):
  per camera the mean of the folds' own AUROCs, then the mean over cameras (tab:percamera).

A frame whose part left the warped field is dropped (Phase 1 has nothing to inspect); a
view with no frame left is dropped and counted. ``--clean-window`` also drops every frame
whose crop window contains pixels the original field of view did not cover (filled by
reflection), to check that the fill is not what moves the numbers.

Writes ``report.md``, ``report.json`` and ``heatmap.png`` next to the JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.metrics import fold_pooled_auroc, roc_auc

CAMERAS = ["camera_0", "camera_1", "camera_2"]
COLUMNS = [
    "view camera_0",
    "view camera_1",
    "view camera_2",
    "passage fused",
    "frame all",
    "frame OK parts",
]


def transform_order(names) -> list[str]:
    def key(n: str):
        if n.startswith("identity"):
            return (0, n == "identity_warp", 0.0)
        kind = next(k for k in ("roll", "tilt", "pan", "zoom") if n.startswith(k))
        rank = ["roll", "tilt", "pan", "zoom"].index(kind) + 1
        v = n[len(kind) :]
        val = 180.0 if v == "180" else float(v)
        return (rank, 0, abs(val - 1) if kind == "zoom" else abs(val), val)

    return sorted(names, key=key)


def auroc(folds, n):
    res = fold_pooled_auroc(folds, n=n)
    if res is None:
        return None
    return {
        "auroc": res["auroc"],
        "ci": res["auroc_ci"],
        "n_normal": res["n_normal"],
        "n_anomalous": res["n_anomalous"],
    }


def metrics_for(records, folds_ids, n_boot):
    """All columns for one transform's records (already filtered to kept frames)."""
    out = {}
    view_scores = defaultdict(list)
    view_y = defaultdict(int)
    for r in records:
        k = (r["fold"], r["camera"], r["passage"])
        view_scores[k].append(r["score"])
        view_y[k] |= r["y"]
    for cam in CAMERAS:
        folds = [
            {
                f"{p}|{c}": (float(np.mean(s)), view_y[(f, c, p)], p)
                for (f, c, p), s in view_scores.items()
                if f == fold and c == cam
            }
            for fold in folds_ids
        ]
        out[f"view {cam}"] = auroc(folds, n_boot)

    pas = defaultdict(list)
    pas_y = {}
    for r in records:
        pas[(r["fold"], r["passage"])].append(r["score"])
        pas_y[r["passage"]] = r["passage_y"]
    folds = [
        {p: (float(np.mean(s)), pas_y[p], p) for (f, p), s in pas.items() if f == fold}
        for fold in folds_ids
    ]
    out["passage fused"] = auroc(folds, n_boot)

    for col, keep in (
        ("frame all", lambda r: True),
        ("frame OK parts", lambda r: r["y"] == 1 or r["passage_y"] == 0),
    ):
        # As in tab:percamera: per camera, the mean of the folds' own frame AUROCs
        # (cv_summary.py), then the mean over cameras. No interval for that mean.
        per_cam = []
        for cam in CAMERAS:
            per_fold = []
            for fold in folds_ids:
                sel = [r for r in records if r["fold"] == fold and r["camera"] == cam and keep(r)]
                a = roc_auc([r["score"] for r in sel], [r["y"] for r in sel])
                if a is not None:
                    per_fold.append(a)
            if per_fold:
                per_cam.append(float(np.mean(per_fold)))
        out[col] = (
            {"auroc": float(np.mean(per_cam)), "ci": None, "per_camera": per_cam}
            if len(per_cam) == len(CAMERAS)
            else None
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--out", default="outputs/camera_robustness")
    ap.add_argument("--clean-window", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=500)
    args = ap.parse_args()

    base = Path(args.out) / args.split
    records = []
    for cam in CAMERAS:
        path = base / f"{cam}.jsonl"
        if path.exists():
            records += [json.loads(line) for line in path.open()]
    if not records:
        raise SystemExit(f"no JSONL under {base}")
    folds_ids = sorted({r["fold"] for r in records})
    by_t = defaultdict(list)
    for r in records:
        by_t[r["transform"]].append(r)

    # Views present under identity, to count views that lose every frame.
    id_views = {(r["fold"], r["camera"], r["passage"]) for r in by_t["identity"]}

    report = {}
    for name in transform_order(by_t):
        rs = by_t[name]
        kept = [
            r
            for r in rs
            if r["score"] is not None and (not args.clean_window or r["invalid_frac"] == 0.0)
        ]
        views = {(r["fold"], r["camera"], r["passage"]) for r in kept}
        row = metrics_for(kept, folds_ids, args.bootstrap)
        row["_frames_kept"] = len(kept) / len(rs)
        row["_views_lost"] = len(id_views - views)
        row["_label_flips"] = sum(r["y"] != r["y_orig"] for r in kept)
        row["_invalid_mean"] = float(np.mean([r["invalid_frac"] for r in kept])) if kept else None
        report[name] = row
        print(
            f"{name:14s} "
            + " ".join(f"{(row[c] or {}).get('auroc') or float('nan'):.3f}" for c in COLUMNS),
            flush=True,
        )

    suffix = "_clean" if args.clean_window else ""
    (base / f"report{suffix}.json").write_text(json.dumps(report, indent=1))

    ref = report["identity"]
    lines = [
        f"# PatchCore under a moved camera — {args.split}, CV ({len(folds_ids)} folds)"
        + (" — clean windows only" if args.clean_window else ""),
        "",
        (
            "AUROC [95 % CI over passages]; Δ against `identity`. Kept: share of frames whose "
            "part is still in the field. Fill: mean share of the crop window outside the "
            "original field of view."
        ),
        "",
        "| transform | " + " | ".join(COLUMNS) + " | kept | views lost | label flips | fill |",
        "|---|" + "---|" * (len(COLUMNS) + 4),
    ]
    for name, row in report.items():
        cells = []
        for c in COLUMNS:
            m = row[c]
            if m is None:
                cells.append("–")
                continue
            ci = f" [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]" if m["ci"] else ""
            d = "" if name == "identity" else f" ({m['auroc'] - ref[c]['auroc']:+.3f})"
            cells.append(f"{m['auroc']:.3f}{d}{ci}")
        inv = row["_invalid_mean"]
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {row['_frames_kept']:.0%} | {row['_views_lost']} | {row['_label_flips']}"
            + f" | {'–' if inv is None else f'{inv:.0%}'} |"
        )
    (base / f"report{suffix}.md").write_text("\n".join(lines) + "\n")

    heatmap(report, base / f"heatmap{suffix}.png", args)
    print(f"-> {base / f'report{suffix}.md'}")
    return 0


def heatmap(report, path, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    names = [n for n in report if n != "identity_warp"]
    a = np.array(
        [
            [np.nan if report[n][c] is None else report[n][c]["auroc"] for c in COLUMNS]
            for n in names
        ]
    )
    d = a - a[names.index("identity")]

    # Diverging: two hues around a neutral gray midpoint (no hue at zero).
    div = LinearSegmentedColormap.from_list("div", ["#b4462b", "#e8e6e1", "#2b6cb0"])
    seq = LinearSegmentedColormap.from_list("seq", ["#eef3fa", "#2b6cb0", "#14365f"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(names) + 1.8), sharey=True)
    for ax, data, cmap, norm, title, fmt in (
        (axes[0], a, seq, plt.Normalize(0.5, 1.0), "AUROC", "{:.3f}"),
        (axes[1], d, div, TwoSlopeNorm(0.0, vmin=-0.3, vmax=0.3), "Δ AUROC vs identity", "{:+.3f}"),
    ):
        im = ax.imshow(np.clip(data, norm.vmin, norm.vmax), cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(COLUMNS)), COLUMNS, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isfinite(data[i, j]):
                    rgba = cmap(norm(np.clip(data[i, j], norm.vmin, norm.vmax)))
                    dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.5
                    ax.text(
                        j,
                        i,
                        fmt.format(data[i, j]),
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if dark else "#1f1f1f",
                    )
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    title = f"PatchCore, {args.split}, camera rotation about its optical centre and zoom"
    if args.clean_window:
        title += " (clean windows)"
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    raise SystemExit(main())
