"""Figures of the paper, from the dataset and the stored runs. No model pass.

    uv run python scripts/paper_figures.py                 # every figure that has its inputs
    uv run python scripts/paper_figures.py triplet strip
    uv run python scripts/paper_figures.py visibility --visibility-json <file>.json

Writes PDF and PNG under ``--out`` (default ``paper/figures``):

* ``triplet``    one instant seen by the three cameras, with the part enlarged;
* ``strip``      one view from entry to exit, and the frames in which the defect is in view;
* ``maps``       anomaly maps on a normal part, a broken slot and the ink dots, one scale;
* ``visibility`` mean and max pooling against the share of frames showing the defect
  (needs the JSON written by ``scripts/pooling_visibility.py --out``);
* ``identity``   a defective view's exit after its defect has left the field, over a normal
  view at the same positions, with Dinomaly's frame scores (needs the fold's dump).

Colours follow one palette throughout: blue for the first series and for map intensity,
orange for the second series, ink greys for everything that is not data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import CAMERAS, default_data_root
from conveyorad.predictions import load_frame, read_records
from conveyorad.splits import load_split

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
#: one hue, light to dark, transparent where the map is cold so the part shows through
MAP_CMAP = LinearSegmentedColormap.from_list(
    "map",
    [
        (0.0, (0.80, 0.89, 0.98, 0.0)),
        (0.15, (0.62, 0.77, 0.96, 0.65)),
        (0.5, (0.16, 0.47, 0.84, 0.9)),
        (1.0, (0.05, 0.21, 0.42, 1.0)),
    ],
)
FULL_WIDTH = 7.0  # inches, the two-column text width
OUTLINE = [pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()]

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


# ----------------------------------------------------------------------------- helpers


def image(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def mask(path) -> np.ndarray | None:
    path = Path(path) if path else None
    if path is None or not path.exists():
        return None
    return np.asarray(Image.open(path).convert("L")) > 0


def box(m: np.ndarray, margin: float = 0.25) -> tuple[int, int, int, int]:
    """Bounding box ``(x0, y0, x1, y1)`` of a mask, grown by ``margin`` of its size."""
    ys, xs = np.nonzero(m)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    return (
        int(xs.min() - margin * w),
        int(ys.min() - margin * h),
        int(xs.max() + margin * w),
        int(ys.max() + margin * h),
    )


def crop(array: np.ndarray, window, fill=255) -> np.ndarray:
    """Cut ``window`` out of ``array``, padding with ``fill`` where it leaves the frame."""
    x0, y0, x1, y1 = window
    h, w = array.shape[:2]
    out = np.full((y1 - y0, x1 - x0, *array.shape[2:]), fill, dtype=array.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = array[sy0:sy1, sx0:sx1]
    return out


def outline(ax, m: np.ndarray | None, color="white") -> None:
    """Contour of a boolean mask, legible on any background."""
    if m is None or not m.any():
        return
    contours = ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.9)
    contours.set_path_effects(OUTLINE)


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(AXIS)
        side.set_linewidth(0.6)


def find_passage(split, stamp: str):
    for partition in split.partitions.values():
        for passage in partition:
            if passage.passage_id.endswith(stamp):
                return passage
    raise SystemExit(f"no passage ending in {stamp} in {split.name}")


def frames_of(passage, camera: str) -> list:
    return sorted(passage.views[camera].frames, key=lambda f: f.frame_index)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}.pdf / .png")


# ----------------------------------------------------------------------------- figures


def triplet(args, split) -> None:
    """One frame index, three cameras: the whole frame, and the part enlarged."""
    passage = find_passage(split, args.triplet_passage)
    fig, axes = plt.subplots(
        2, 3, figsize=(FULL_WIDTH, 3.6), gridspec_kw={"height_ratios": [1.0, 0.72]}
    )
    for column, camera in enumerate(CAMERAS):
        frame = next(f for f in frames_of(passage, camera) if f.frame_index == args.triplet_frame)
        img, obj, defect = image(frame.image), mask(frame.object_mask), mask(frame.anomaly_mask)
        window = box(obj, 0.15)
        top, bottom = axes[0, column], axes[1, column]
        top.imshow(img)
        x0, y0, x1, y1 = window
        top.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.0)
        )
        top.set_title(camera.replace("_", " "), color=INK)
        bottom.imshow(crop(img, window))
        outline(bottom, crop(defect, window, fill=False) if defect is not None else None)
        bare(top)
        bare(bottom)
    axes[1, 0].set_ylabel("part, defect outlined")
    axes[0, 0].set_ylabel(f"frame {args.triplet_frame}")
    fig.subplots_adjust(wspace=0.04, hspace=0.05)
    save(fig, args.out, "triplet")


def strip(args, split) -> None:
    """One view from entry to exit; under it, the frames in which the defect is annotated."""
    passage = find_passage(split, args.strip_passage)
    frames = frames_of(passage, args.strip_camera)
    visible = np.array([bool((m := mask(f.anomaly_mask)) is not None and m.any()) for f in frames])
    objects = [mask(f.object_mask) for f in frames]
    full = max((o for o in objects if o is not None), key=lambda o: o.sum())
    x0, y0, x1, y1 = box(full, 0.2)
    half_w, half_h = (x1 - x0) // 2, (y1 - y0) // 2

    # tiles only where a real share of the part is in the frame; the bar shows every frame
    area = np.array([0 if o is None else o.sum() for o in objects])
    inside = np.flatnonzero(area >= 0.1 * area.max())
    picks = np.unique(np.linspace(inside[0], inside[-1], args.strip_tiles).round().astype(int))
    fig = plt.figure(figsize=(FULL_WIDTH, 1.75))
    grid = fig.add_gridspec(2, len(picks), height_ratios=[1.0, 0.16], hspace=0.12, wspace=0.04)
    for column, index in enumerate(picks):
        frame, obj = frames[index], objects[index]
        ys, xs = np.nonzero(obj)
        cx, cy = int(xs.mean()), int(ys.mean())
        window = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
        ax = fig.add_subplot(grid[0, column])
        ax.imshow(crop(image(frame.image), window))
        defect = mask(frame.anomaly_mask)
        outline(ax, crop(defect, window, fill=False) if defect is not None else None)
        ax.set_title(f"{frame.frame_index}", color=INK_2, pad=2)
        bare(ax)

    bar = fig.add_subplot(grid[1, :])
    for i, shown in enumerate(visible):
        bar.add_patch(
            Rectangle((i + 0.06, 0), 0.88, 1, facecolor=BLUE if shown else GRID, edgecolor="none")
        )
    for index in picks:
        bar.plot([index + 0.5], [1.25], marker="v", color=INK_2, markersize=3, clip_on=False)
    bar.set_xlim(0, len(frames))
    bar.set_ylim(0, 1)
    bar.set_yticks([])
    bar.set_xticks([])
    for side in bar.spines.values():
        side.set_visible(False)
    n_visible = int(visible.sum())
    bar.text(0, -0.35, f"defect in view: {n_visible} of {len(frames)} frames", color=BLUE,
             va="top", ha="left")  # fmt: skip
    bar.text(len(frames), -0.35, "not in view", color=MUTED, va="top", ha="right")
    save(fig, args.out, "strip")


def maps(args) -> None:
    """Anomaly maps of one run on a normal part, a broken slot and the ink dots, one scale."""
    dump = (
        Path(args.run_dir) / args.maps_method / args.maps_split / "per-camera" / args.maps_camera
    ) / "predictions"
    if not (dump / "predictions.jsonl").exists():
        print(f"maps: no dump at {dump}, skipped", file=sys.stderr)
        return
    records = [r for r in read_records(dump) if r.get("has_map")]
    root = Path(args.root)

    def pick(test) -> dict:
        candidates = [r for r in records if test(r)]
        return max(candidates, key=lambda r: r["object_px"])

    chosen = [
        ("normal part", pick(lambda r: not r["passage_y"] and r["condition"] == "nominal")),
        (
            "broken terminal slot",
            pick(lambda r: r["part_id"] == "3" and r["condition"] == "nominal" and r["y"]),
        ),
        (
            "ink dots",
            pick(lambda r: r["part_id"] == "8" and r["condition"] == "nominal" and r["y"]),
        ),
    ]

    panels = []
    for title, record in chosen:
        stem = root / record["image"]
        img = image(stem)
        obj = mask(stem.with_name(stem.stem + "_bg.png"))
        defect = mask(stem.with_suffix(".png"))
        amap = load_frame(dump, record)
        amap = np.asarray(
            Image.fromarray(amap).resize((img.shape[1], img.shape[0]), Image.BILINEAR)
        )
        window = box(obj, 0.12)
        inside = crop(obj, window, fill=False)
        panels.append(
            {
                "title": title,
                "image": crop(img, window),
                "map": crop(amap, window, fill=0.0),
                "object": inside,
                "defect": crop(defect, window, fill=False) if defect is not None else None,
            }
        )
    on_part = np.concatenate([p["map"][p["object"]] for p in panels])
    vmin, vmax = float(np.percentile(on_part, 50)), float(on_part.max())

    fig, axes = plt.subplots(2, 3, figsize=(4.4, 4.3))
    shown = None
    for column, panel in enumerate(panels):
        top, bottom = axes[0, column], axes[1, column]
        top.imshow(panel["image"])
        outline(top, panel["defect"])
        top.set_title(panel["title"], color=INK)
        # washed out, so that a darker blue reads as a higher score
        gray = 150 + 0.4 * panel["image"].mean(axis=2)
        bottom.imshow(gray, cmap="gray", vmin=0, vmax=255)
        heat = np.where(panel["object"], panel["map"], np.nan)
        shown = bottom.imshow(heat, cmap=MAP_CMAP, vmin=vmin, vmax=vmax)
        outline(bottom, panel["defect"])
        peak = np.unravel_index(np.nanargmax(heat), heat.shape)
        bottom.plot(peak[1], peak[0], marker="o", markersize=5.5, markerfacecolor="none",
                    markeredgecolor=ORANGE, markeredgewidth=1.4, path_effects=OUTLINE)  # fmt: skip
        bare(top)
        bare(bottom)
    axes[1, 0].set_ylabel("anomaly map on the part")
    fig.subplots_adjust(wspace=0.04, hspace=0.03, right=0.9)
    bar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.36])
    bar = fig.colorbar(shown, cax=bar_ax)
    bar.set_label("score", color=INK_2)
    bar.outline.set_edgecolor(AXIS)
    bar.ax.tick_params(length=2, width=0.5)
    save(fig, args.out, "maps")
    print("  ring: the map's maximum on the part; outline: the annotated defect; "
          f"scale {vmin:.3f}-{vmax:.3f}")  # fmt: skip


def visibility(args) -> None:
    """Mean and max pooling against the share of frames that show the defect."""
    path = Path(args.visibility_json)
    if not path.exists():
        print(f"visibility: no {path} (run scripts/pooling_visibility.py --out), skipped",
              file=sys.stderr)  # fmt: skip
        return
    runs = [
        r
        for r in json.loads(path.read_text())
        if r["split"] == args.visibility_split and r["length"] == args.visibility_length
    ]
    if not runs:
        print("visibility: no run for that split and length, skipped", file=sys.stderr)
        return
    order = ["dinomaly", "efficientad", "patchcore", "supersimplenet"]
    names = {"dinomaly": "Dinomaly", "efficientad": "EfficientAD", "patchcore": "PatchCore",
             "supersimplenet": "SuperSimpleNet"}  # fmt: skip
    runs.sort(key=lambda r: order.index(r["method"]))
    low = min(min(r["auroc"][p]) for r in runs for p in ("mean", "max"))
    fig, axes = plt.subplots(1, len(runs), figsize=(FULL_WIDTH, 1.9), sharey=True)
    for ax, run in zip(np.atleast_1d(axes), runs, strict=True):
        length = run["length"]
        x = np.arange(length + 1) / length
        for pooler, color in (("mean", BLUE), ("max", ORANGE)):
            y = np.array(run["auroc"][pooler])
            ci = run["auroc_ci"][pooler]
            if ci:
                band = np.array(ci)
                ax.fill_between(x, band[:, 0], band[:, 1], color=color, alpha=0.12, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.6, label=pooler)  # fmt: skip
        ax.set_title(names.get(run["method"], run["method"]), color=INK)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(max(0.4, low - 0.08), 1.005)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("view AUROC")
    first.legend(frameon=False, loc="lower right", handlelength=1.4, labelcolor=INK_2)
    fig.supxlabel("share of the unit's frames that show the defect", color=INK_2, fontsize=7.5,
                  y=-0.04)  # fmt: skip
    fig.subplots_adjust(wspace=0.08)
    save(fig, args.out, "visibility")


def identity(args) -> None:
    """A defective view's last annotated frames and its exit, over a normal view at the same
    positions in the field, with each frame's score and its percentile among normal frames."""
    run = (
        Path(args.run_dir) / "dinomaly" / args.identity_split / "per-camera" / args.identity_camera
    )
    records = list(read_records(run / "predictions"))
    normal_scores = np.sort([r["score"] for r in records if r["passage_y"] == 0])
    views: dict[str, list[dict]] = {}
    for r in records:
        views.setdefault(r["passage"], []).append(r)
    defective = next(sorted(v, key=lambda r: r["frame_index"])
                     for p, v in views.items() if p.endswith(args.identity_passage))  # fmt: skip
    normal = sorted(views[sorted(p for p, v in views.items()
                                 if v[0]["passage_y"] == 0 and "/nominal/" in p)[0]],
                    key=lambda r: r["frame_index"])  # fmt: skip
    last = max(r["frame_index"] for r in defective if r["y"] == 1)
    after = [r["frame_index"] for r in defective if r["frame_index"] > last]
    wanted = [last - 1, last, *np.unique(np.linspace(after[0], after[-2], 4).round().astype(int))]
    by_index = {r["frame_index"]: r for r in defective}
    f0, f1 = defective[0]["frame_index"], defective[-1]["frame_index"]
    g0, g1 = normal[0]["frame_index"], normal[-1]["frame_index"]
    normal_by_index = {r["frame_index"]: r for r in normal}
    root = Path(args.root)

    def tile(ax, record, window_of):
        path = root / record["image"]
        obj = mask(path.with_name(path.stem + "_bg.png"))
        window = window_of(obj)
        ax.imshow(crop(image(path), window))
        defect = mask(path.with_name(path.stem + ".png"))
        outline(ax, crop(defect, window, fill=False) if defect is not None else None)
        pct = np.searchsorted(normal_scores, record["score"]) / len(normal_scores)
        ax.set_xlabel(f"{record['score']:.3f}  ({pct:.2f})", color=INK_2, labelpad=2)
        bare(ax)

    def fixed_window(reference):
        ref = mask((root / reference["image"]).with_name(Path(reference["image"]).stem + "_bg.png"))
        x0, y0, x1, y1 = box(ref, 0.15)
        return lambda _obj: (x0, y0, x1, y1)

    fig, axes = plt.subplots(2, len(wanted), figsize=(FULL_WIDTH, 2.9))
    top_window = fixed_window(by_index[wanted[0]])
    for column, index in enumerate(wanted):
        record = by_index[index]
        tile(axes[0, column], record, top_window)
        title = "defect in view" if record["y"] == 1 else "out of view"
        axes[0, column].set_title(f"frame {index}\n{title}", color=BLUE if record["y"] else INK_2,
                                  pad=2)  # fmt: skip
        rel = (index - f0) / (f1 - f0)
        match = min(normal_by_index, key=lambda j: abs((j - g0) / (g1 - g0) - rel))
        if column == 0:
            bottom_window = fixed_window(normal_by_index[match])
        tile(axes[1, column], normal_by_index[match], bottom_window)
    axes[0, 0].set_ylabel("defective", color=INK)
    axes[1, 0].set_ylabel("normal", color=INK)
    fig.subplots_adjust(wspace=0.05, hspace=0.35)
    save(fig, args.out, "identity")


FIGURES = ("triplet", "strip", "maps", "visibility", "identity")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("figures", nargs="*", choices=[*FIGURES, []], help="default: all")
    ap.add_argument("--out", type=Path, default=Path("paper/figures"))
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--triplet-passage", default="155244", help="end of the passage id")
    ap.add_argument("--triplet-frame", type=int, default=42)
    ap.add_argument("--strip-passage", default="153602")
    ap.add_argument("--strip-camera", default="camera_0", choices=CAMERAS)
    ap.add_argument("--strip-tiles", type=int, default=9)
    ap.add_argument("--maps-method", default="dinomaly")
    ap.add_argument("--maps-split", default="one_class_all_conditions")
    ap.add_argument("--maps-camera", default="camera_0", choices=CAMERAS)
    ap.add_argument("--visibility-json", default="outputs/pooling_visibility_cv.json")
    ap.add_argument("--visibility-split", default="one_class_nominal")
    ap.add_argument("--visibility-length", type=int, default=6)
    ap.add_argument("--identity-split", default="one_class_nominal_fold0")
    ap.add_argument("--identity-camera", default="camera_0", choices=CAMERAS)
    ap.add_argument("--identity-passage", default="154016")
    args = ap.parse_args()

    wanted = args.figures or list(FIGURES)
    split = None
    if {"triplet", "strip"} & set(wanted):
        split = load_split("one_class_nominal", root=args.root)
    if "triplet" in wanted:
        triplet(args, split)
    if "strip" in wanted:
        strip(args, split)
    if "maps" in wanted:
        maps(args)
    if "visibility" in wanted:
        visibility(args)
    if "identity" in wanted:
        identity(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
