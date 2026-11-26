"""PatchCore under a moved camera: rotation about the optical centre and zoom.

    uv run python scripts/camera_robustness.py                       # every transform
    uv run python scripts/camera_robustness.py --transforms identity roll+5 --limit 40
    uv run python scripts/camera_robustness_report.py                # tables + heatmap

**What is simulated, and why it is exact.** A camera that turns about its own optical
centre (roll, tilt, pan) or changes focal length (zoom) sees the same rays redistributed:
the new image is the old one warped by ``H = K R K^-1`` (rotation) or ``K S K^-1`` (zoom),
whatever the depth of the scene. No hidden face of the part has to be invented. What is
missing is only the part of the new field of view that lay outside the old one; it is
filled by reflection and its share of the crop window is recorded (``invalid_frac``).
A camera that *moves* (translation, orbit) would need depth and is not simulated.

``K``: the focal lengths of the geometry appendix (7 270 px for camera_0 and camera_2,
4 650 px for camera_1) and the principal point at the image centre, which the appendix
also assumes. Roll and zoom do not depend on the focal length; tilt and pan do.

**Pipeline.** The native frame, its object mask and its anomaly mask are warped together;
then the unchanged Phase 1 path runs: the checkpoint's own fixed window, centred on the
*warped* object mask, the same resize, the same masked PatchCore score. Nothing is
retrained: the per-camera checkpoints of the CV folds are reused, and the test frames are
exactly those of the folds' prediction dumps (frames showing the part).

* The frame label is recomputed from the warped anomaly mask (a defect may leave the field).
* A frame whose warped object mask is empty is dropped, the Phase 1 rule for a part out of
  view; ``kept`` in the output counts them.
* ``identity`` goes through the same code with no warp, and must reproduce the dump's
  scores; ``identity_warp`` warps with H = I and checks that the warp itself is lossless.

One JSONL per camera under ``--out``: one record per (fold, transform, frame).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

#: Focal lengths in pixels, from the geometry appendix (paper/sections/geometry.tex).
FOCAL = {"camera_0": 7270.0, "camera_1": 4650.0, "camera_2": 7270.0}
NATIVE_W, NATIVE_H = 2456, 1842
CAMERAS = ["camera_0", "camera_1", "camera_2"]
RECORD_FIELDS = (
    "passage",
    "passage_y",
    "condition",
    "part_id",
    "camera",
    "stem",
    "frame_index",
    "defect_classes",
    "unseen_defect",
)


def transform_grid() -> dict[str, tuple[str, float]]:
    """``{name: (kind, value)}``; angles in degrees, zoom as a scale factor."""
    grid: dict[str, tuple[str, float]] = {
        "identity": ("identity", 0.0),
        "identity_warp": ("warp", 0.0),
    }
    for a in (5, 10, 15, 30, 45, 90):
        grid[f"roll+{a}"] = ("roll", float(a))
        grid[f"roll-{a}"] = ("roll", float(-a))
    grid["roll180"] = ("roll", 180.0)
    for a in (1, 2, 5):
        for kind in ("tilt", "pan"):
            grid[f"{kind}+{a}"] = (kind, float(a))
            grid[f"{kind}-{a}"] = (kind, float(-a))
    for s in (0.8, 0.9, 1.1, 1.25):
        grid[f"zoom{s:g}"] = ("zoom", s)
    return grid


def intrinsics(camera: str) -> np.ndarray:
    f = FOCAL[camera]
    return np.array([[f, 0, NATIVE_W / 2.0], [0, f, NATIVE_H / 2.0], [0, 0, 1.0]])


def homography(kind: str, value: float, camera: str) -> np.ndarray | None:
    """Pixel map old -> new for a camera rotated by ``value`` degrees / zoomed by ``value``.

    ``None`` for ``identity`` (no warp at all). Rotation axes in the camera frame: roll
    about the optical axis, tilt about the image x axis, pan about the image y axis.
    """
    if kind == "identity":
        return None
    if kind == "warp":
        return np.eye(3)
    k = intrinsics(camera)
    if kind == "zoom":
        return k @ np.diag([value, value, 1.0]) @ np.linalg.inv(k)
    t = math.radians(value)
    c, s = math.cos(t), math.sin(t)
    if kind == "roll":
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    elif kind == "tilt":
        r = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    elif kind == "pan":
        r = np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    else:
        raise ValueError(kind)
    return k @ r @ np.linalg.inv(k)


class WarpDataset:
    """One item per test frame of a camera: every transform x every fold that tests it."""

    def __init__(self, frames, folds_of, crops, image_size, transforms, camera):
        self.frames = frames  # [(key, Frame)]
        self.folds_of = folds_of  # key -> [fold]
        self.crops = crops  # fold -> Crop
        self.image_size = image_size
        self.transforms = transforms  # name -> (kind, value)
        self.camera = camera

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        import cv2

        from conveyorad.methods.crop import load_object_mask
        from conveyorad.methods.data import _resize, load_anomaly_mask, load_rgb

        cv2.setNumThreads(1)
        key, frame = self.frames[i]
        rgb = load_rgb(frame)
        obj = load_object_mask(frame)
        ano = load_anomaly_mask(frame)
        size = (rgb.shape[1], rgb.shape[0])
        out = []
        for name, (kind, value) in self.transforms.items():
            h = homography(kind, value, self.camera)
            if h is None:
                w_rgb, w_obj, w_ano, valid = rgb, obj, ano, None
            else:
                w_rgb = cv2.warpPerspective(
                    rgb, h, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
                near = {
                    "flags": cv2.INTER_NEAREST,
                    "borderMode": cv2.BORDER_CONSTANT,
                    "borderValue": 0,
                }
                w_obj = cv2.warpPerspective(obj.astype(np.uint8), h, size, **near) > 0
                w_ano = (
                    None
                    if ano is None
                    else cv2.warpPerspective(ano.astype(np.uint8), h, size, **near) > 0
                )
                valid = cv2.warpPerspective(np.ones(rgb.shape[:2], np.uint8), h, size, **near)
            obj_px = int(w_obj.sum())
            y = int(w_ano is not None and bool(w_ano.any()))
            if obj_px == 0:
                out.append((name, None, None, None, y, 0, 1.0))
                continue
            for fold in self.folds_of[key]:
                crop = self.crops[fold]
                left, top, side = crop.window(frame, w_obj)
                img = _resize(
                    np.ascontiguousarray(w_rgb[top : top + side, left : left + side]),
                    self.image_size,
                )
                mm = _resize(w_obj[top : top + side, left : left + side], self.image_size)
                inv = (
                    0.0
                    if valid is None
                    else float(1.0 - valid[top : top + side, left : left + side].mean())
                )
                out.append((name, fold, img, mm, y, obj_px, inv))
        return key, out


def _no_collate(item):
    return item


def score_batch(method, images, masks):
    import torch

    from conveyorad.methods.base import _mask_map
    from conveyorad.methods.data import normalize

    batch = normalize(np.stack(images)).to(method.device)
    weights = torch.from_numpy(np.stack(masks)).float().unsqueeze(1).to(method.device)
    with torch.no_grad():
        maps, scores = method._forward(batch, weights)
        if scores is None:
            scores = method.score_from_map(_mask_map(maps, weights))
    return scores.float().cpu().numpy().tolist()


def flush(group, rows, methods, dumps, fh, id_err) -> int:
    """Score one (transform, fold) batch and write its records; returns how many."""
    name, fold = group
    scores = score_batch(methods[fold], [r[1] for r in rows], [r[2] for r in rows])
    for (img_key, _, _, y, obj_px, inv), s in zip(rows, scores, strict=True):
        base = dumps[(fold, img_key)]
        rec = {k: base[k] for k in RECORD_FIELDS}
        rec.update(
            image=img_key,
            fold=fold,
            transform=name,
            score=s,
            y=y,
            y_orig=base["y"],
            obj_px=obj_px,
            invalid_frac=inv,
        )
        fh.write(json.dumps(rec) + "\n")
        if name in ("identity", "identity_warp"):
            id_err.append(abs(s - base["score"]))
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="one_class_nominal", help="base split (folds appended)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--cameras", nargs="+", default=CAMERAS)
    ap.add_argument("--transforms", nargs="+", help="names from the grid; default all")
    ap.add_argument("--run-dir", default="outputs/runs")
    ap.add_argument("--out", default="outputs/camera_robustness")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N frames per camera (smoke test)")
    args = ap.parse_args()

    import torch

    from conveyorad.index import default_data_root
    from conveyorad.methods import get_method
    from conveyorad.splits import load_split

    grid = transform_grid()
    names = args.transforms or list(grid)
    unknown = [n for n in names if n not in grid]
    if unknown:
        raise SystemExit(f"unknown transforms {unknown}; have {list(grid)}")
    transforms = {n: grid[n] for n in names}

    root = default_data_root()
    out_dir = Path(args.out) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    patchcore = get_method("patchcore")

    for camera in args.cameras:
        methods, crops, dumps = {}, {}, {}
        frames: dict[str, object] = {}
        folds_of: dict[str, list[int]] = defaultdict(list)
        for fold in args.folds:
            run = Path(args.run_dir, "patchcore", f"{args.split}_fold{fold}", "per-camera", camera)
            m = patchcore.load(run / "model.pt", device=args.device)
            methods[fold], crops[fold] = m, m.crop
            by_image = {
                str(f.image.relative_to(root)): f
                # Frames straight from the passages: the dump already holds only frames
                # showing the part, and Split.frames would decode every mask for labels.
                for passage in load_split(f"{args.split}_fold{fold}").passages("test")
                if camera in passage.views
                for f in passage.views[camera].frames
            }
            for line in (run / "predictions" / "predictions.jsonl").open():
                r = json.loads(line)
                frames.setdefault(r["image"], by_image[r["image"]])
                folds_of[r["image"]].append(fold)
                dumps[(fold, r["image"])] = r
        items = sorted(frames.items())
        if args.limit:
            items = items[: args.limit]
        image_size = methods[args.folds[0]].config.image_size

        ds = WarpDataset(items, folds_of, crops, image_size, transforms, camera)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=None,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=_no_collate,
            prefetch_factor=2 if args.workers else None,
            persistent_workers=False,
        )
        path = out_dir / f"{camera}.jsonl"
        tmp = path.with_suffix(".jsonl.tmp")
        pending: dict[tuple[str, int], list] = defaultdict(list)
        n_written = 0
        id_err: list[float] = []
        started = time.time()

        with tmp.open("w") as fh:
            for i, (key, out) in enumerate(loader):
                for name, fold, img, mm, y, obj_px, inv in out:
                    if fold is None:  # part left the field: dropped for every fold
                        for f in folds_of[key]:
                            base = dumps[(f, key)]
                            rec = {k: base[k] for k in RECORD_FIELDS}
                            rec.update(
                                image=key,
                                fold=f,
                                transform=name,
                                score=None,
                                y=y,
                                y_orig=base["y"],
                                obj_px=0,
                                invalid_frac=1.0,
                            )
                            fh.write(json.dumps(rec) + "\n")
                        continue
                    pending[(name, fold)].append((key, img, mm, y, obj_px, inv))
                    if len(pending[(name, fold)]) >= args.batch_size:
                        group = (name, fold)
                        n_written += flush(group, pending.pop(group), methods, dumps, fh, id_err)
                if (i + 1) % 200 == 0:
                    rate = (i + 1) / (time.time() - started)
                    print(f"{camera}: {i + 1}/{len(items)} frames, {rate:.1f}/s", flush=True)
            for group in list(pending):
                n_written += flush(group, pending.pop(group), methods, dumps, fh, id_err)
        tmp.replace(path)
        msg = f"{camera}: {n_written} scores in {time.time() - started:.0f}s -> {path}"
        if id_err:
            msg += f"; identity vs dump max |d score| = {max(id_err):.2e}"
        print(msg, flush=True)
        methods.clear()
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
