"""Render passages as video, with everything the localisation analysis claims drawn on.

    uv run python scripts/overlay_video.py --method dinomaly --camera camera_0

One row per frame, two panels: the frame on the left, its anomaly map on the right, the
same overlays on both. It exists to be *checked* — every number in README §9's localisation
tables is computed here again, per frame, and drawn where it can be seen to be right or
wrong.

What is drawn, and what to check it against:

* **cyan outline** — the object mask, the Phase 1 crop. Everything is measured inside it.
* **green outline** — the ground-truth defect. Absent on frames where the defect is not
  visible, which is most of the first and last frames of a passage.
* **red cross** — the map's maximum *inside the object mask*, which is what ``peak_in_gt``
  scores. Not the maximum of the raw map: a hot background is excluded, and that is worth
  watching for, because the two differ.
* **yellow axes** — the object's own frame: centroid, major and minor axis of the mask,
  one standard deviation long. This is the frame ``peak_position.py`` measures in, and it
  is why "the same end of the connector" survives the part being placed at a new angle.
* **HUD** — frame score, per-frame pixel AUROC, and the peak-to-defect distance in SD units
  of the part. A frame whose object touches the image border is marked CLIPPED and is
  excluded from the object-frame statistics, since a clipped mask moves the centroid and
  rotates the axes.

Colours are BGR because the drawing is OpenCV's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from conveyorad.index import default_data_root, index_dataset
from conveyorad.methods.crop import load_object_mask
from conveyorad.metrics import roc_auc
from conveyorad.predictions import load_frame, predictions_dirname, read_records

CYAN, GREEN, RED, YELLOW, WHITE = (
    (255, 255, 0),
    (0, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 255, 255),
)


def object_frame(mask: np.ndarray):
    """(centroid, axes, scales, clipped) in native pixels — see ``peak_position.py``."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return None
    clipped = bool(ys.min() == 0 or xs.min() == 0 or ys.max() >= h - 1 or xs.max() >= w - 1)
    pts = np.c_[xs, ys].astype(float)
    centre = pts.mean(0)
    centred = pts - centre
    evals, evecs = np.linalg.eigh(np.cov(centred.T))
    order = np.argsort(evals)[::-1]
    axes, scales = evecs[:, order].T, np.sqrt(np.maximum(evals[order], 1e-9))
    proj = centred @ axes.T
    for i in range(2):
        if ((proj[:, i] / scales[i]) ** 3).mean() < 0:
            axes[i] *= -1
    return centre, axes, scales, clipped


def contour(canvas, mask: np.ndarray, colour, thickness=2) -> None:
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, found, -1, colour, thickness)


def heat(amap: np.ndarray, inside: np.ndarray, shape, span=None) -> np.ndarray:
    """The map as a colour image.

    ``span`` is a **shared** (lo, hi) across every frame in the video, which is the only
    way the colours mean the same thing in a normal passage and a defective one. The stored
    maps support this: each is quantised per frame, but ``map_vmin``/``map_vmax`` travel
    with it and :func:`load_frame` puts it back on the method's own score scale, so values
    are comparable frame to frame. Passing ``None`` restores the per-frame stretch, which
    shows the *shape* of one map at the cost of every cross-frame comparison — a normal part
    then looks exactly as hot as a defective one.

    **Everything outside the object is painted flat, because it is not a measurement.**
    :meth:`conveyorad.methods.crop.Crop.paste_back` fills the region outside the Phase 1
    crop window with the crop map's *own minimum* — a sensible fill, since a zero would rank
    the belt above the object for a method whose map goes negative, and Phase 1 confines
    every pixel metric to the object mask so the fill reaches no statistic. But it is a
    per-frame constant, and it moves as the object enters and leaves (0.076 at the start of
    a passage against 0.025 in the middle, on part 8). Colouring it against a shared scale
    therefore repaints the whole background frame to frame, which reads as the map changing
    when nothing has. Under the old per-frame stretch it was always the minimum, so it was
    always black and the problem was invisible.
    """
    if span is None:
        values = amap[inside] if inside.any() else amap
        lo, hi = float(values.min()), float(values.max())
    else:
        lo, hi = span
    norm = np.clip((amap - lo) / max(1e-9, hi - lo), 0, 1)
    small = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    small[~inside] = (32, 32, 32)  # flat: outside the object is fill, not model output
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def render(record, frame, dump: Path, width: int, span=None):
    image = cv2.imread(str(frame.image))
    if image is None:
        return None
    amap = load_frame(dump, record)
    if amap is None:
        return None
    mask = load_object_mask(frame)
    frame_geom = object_frame(mask)
    if frame_geom is None:
        return None
    centre, axes, scales, clipped = frame_geom

    truth = None
    if frame.anomaly_mask is not None:
        truth = np.asarray(Image.open(frame.anomaly_mask)) > 0
        if truth.ndim == 3:
            truth = truth.any(-1)

    # the peak, exactly as map_diagnostics finds it: the argmax inside the object mask,
    # located on the stored (downscaled) map and then lifted back to native pixels
    small_obj = (
        np.asarray(
            Image.fromarray(mask.astype(np.float32)).resize(
                (amap.shape[1], amap.shape[0]), Image.BOX
            )
        )
        > 0
    )
    if not small_obj.any():
        return None
    py, px = np.unravel_index(int(np.argmax(np.where(small_obj, amap, -np.inf))), amap.shape)
    sy, sx = mask.shape[0] / amap.shape[0], mask.shape[1] / amap.shape[1]
    peak_native = np.array([px * sx, py * sy])

    # the same two numbers the tables report, recomputed here
    pixel_auroc, distance, peak_hit = None, None, None
    if truth is not None and (truth & mask).any():
        big = cv2.resize(amap, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        pos, neg = truth & mask, mask & ~truth
        if pos.any() and neg.any():
            pixel_auroc = roc_auc(
                np.r_[big[pos], big[neg]],
                np.r_[np.ones(int(pos.sum()), int), np.zeros(int(neg.sum()), int)],
            )
        gys, gxs = np.nonzero(truth & mask)
        to_obj = lambda p: (p - centre) @ axes.T / scales  # noqa: E731
        # nearest defect pixel, not the centroid: part 8's two ink dots have their centroid
        # in the gap between them, where a peak on either dot scores as a miss
        step = max(1, gys.size // 4000)
        gt_pts = to_obj(np.c_[gxs[::step], gys[::step]].astype(float))
        distance = float(np.hypot(*(gt_pts - to_obj(peak_native)).T).min())
        peak_hit = bool((truth & mask)[int(peak_native[1]), int(peak_native[0])])

    scale = width / image.shape[1]
    size = (int(image.shape[0] * scale), width)
    left = cv2.resize(image, (size[1], size[0]))
    right = heat(amap, small_obj, size, span)

    for canvas in (left, right):
        small_mask = cv2.resize(
            mask.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        contour(canvas, small_mask, CYAN, 1)
        if truth is not None and truth.any():
            small_truth = cv2.resize(
                truth.astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            contour(canvas, small_truth, GREEN, 2)
        origin = (centre * scale).astype(int)
        for axis, length, thick in ((axes[0], scales[0], 2), (axes[1], scales[1], 2)):
            tip = ((centre + axis * length) * scale).astype(int)
            cv2.arrowedLine(canvas, tuple(origin), tuple(tip), YELLOW, thick, tipLength=0.15)
        cv2.circle(canvas, tuple(origin), 4, YELLOW, -1)
        pk = (peak_native * scale).astype(int)
        cv2.drawMarker(canvas, tuple(pk), RED, cv2.MARKER_CROSS, 26, 2)
        cv2.circle(canvas, tuple(pk), 13, RED, 1)

    panel = np.hstack([left, right])
    hud = np.zeros((128, panel.shape[1], 3), dtype=np.uint8)
    part = record["part_id"] or "-"
    scale_note = (
        f"map colour scale {span[0]:.3f}-{span[1]:.3f}, shared by every frame"
        if span
        else "map colour scale: PER FRAME - not comparable between frames"
    )
    line1 = (
        f"{record['passage_label']} part {part}  {record['condition']}  "
        f"{record['camera']}  frame {record['frame_index']:>4}   score {record['score']:.4f}"
    )
    if pixel_auroc is None:
        line2 = "defect not visible in this frame" + ("   CLIPPED" if clipped else "")
    else:
        line2 = (
            f"pixel AUROC {pixel_auroc:.3f}   peak on defect: "
            f"{'YES' if peak_hit else 'no'}   peak to nearest defect px {distance:.2f} SD"
            + ("   CLIPPED (excluded from object-frame stats)" if clipped else "")
        )
    for i, text in enumerate((line1, line2, scale_note)):
        cv2.putText(
            hud, text, (12, 32 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 1, cv2.LINE_AA
        )
    legend = (
        "cyan object mask   green ground-truth defect   red map max inside object   "
        "yellow object frame   grey = outside the object, not measured"
    )
    strip = np.zeros((34, panel.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        strip, legend, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 170, 170), 1, cv2.LINE_AA
    )
    return np.vstack([hud, panel, strip])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="dinomaly")
    ap.add_argument("--split", default="one_class_all_conditions")
    ap.add_argument("--camera", default="camera_0")
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--out", default="outputs/overlay.mp4")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=620, help="per panel")
    ap.add_argument(
        "--parts",
        default="2,3,7,8,OK",
        help="one passage per entry; 'OK' picks a normal passage",
    )
    ap.add_argument(
        "--per-frame-scale",
        action="store_true",
        help="stretch each map to its own range; breaks comparison between passages",
    )
    ap.add_argument(
        "--condition",
        default="nominal",
        help="prefer this condition when a part has several passages ('any' to ignore)",
    )
    args = ap.parse_args()

    dump_root = Path(args.run_dir) / args.method / args.split / "per-camera" / args.camera
    dump = dump_root / predictions_dirname("test")
    records = list(read_records(dump))
    by_id = {}
    for passage in index_dataset(default_data_root()):
        for camera, view in passage.views.items():
            for frame in view.frames:
                by_id[f"{passage.key}/{camera}/{frame.image.stem}"] = frame

    chosen = []
    for want in args.parts.split(","):
        want = want.strip()
        pool = [
            r
            for r in records
            if (r["passage_label"] == "OK" if want == "OK" else r["part_id"] == want)
        ]
        if not pool:
            print(f"no passage for {want!r}", file=sys.stderr)
            continue
        keys = sorted({r["passage"] for r in pool})
        if args.condition != "any":
            preferred = sorted({r["passage"] for r in pool if r["condition"] == args.condition})
            keys = preferred or keys
        key = keys[0]
        chosen.append(
            sorted([r for r in pool if r["passage"] == key], key=lambda r: r["frame_index"])
        )

    span = None
    if not args.per_frame_scale:
        # one pass to fix a common colour scale over every frame that will be drawn
        values = []
        for group in chosen:
            for record in group[:: max(1, len(group) // 12)]:
                frame = by_id.get(record["id"])
                amap = load_frame(dump, record)
                if frame is None or amap is None:
                    continue
                mask = load_object_mask(frame)
                small = (
                    np.asarray(
                        Image.fromarray(mask.astype(np.float32)).resize(
                            (amap.shape[1], amap.shape[0]), Image.BOX
                        )
                    )
                    > 0
                )
                if small.any():
                    values.append(amap[small])
        if values:
            pooled = np.concatenate(values)
            span = (float(np.percentile(pooled, 1)), float(np.percentile(pooled, 99.5)))
            print(f"shared colour scale {span[0]:.4f} to {span[1]:.4f}")

    writer, out = None, Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    for group in chosen:
        for record in group:
            frame = by_id.get(record["id"])
            if frame is None:
                continue
            canvas = render(record, frame, dump, args.width, span)
            if canvas is None:
                continue
            if writer is None:
                writer = cv2.VideoWriter(
                    str(out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    args.fps,
                    (canvas.shape[1], canvas.shape[0]),
                )
            writer.write(canvas)
            written += 1
        print(f"{group[0]['passage']}: {len(group)} frames")
    if writer is not None:
        writer.release()
    print(f"\nwrote {written} frames to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
