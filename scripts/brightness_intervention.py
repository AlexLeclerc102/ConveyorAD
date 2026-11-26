"""Does the part's brightness move the anomaly score? Re-score the test frames with the
fold checkpoints, the pixels inside the object mask multiplied by a per-camera gain.

``scripts/brightness_bias.py`` finds the NOK connectors darker than the OK ones while the
belt around them is not. The gain here is that measured ratio (median NOK / median OK
object colour, per RGB channel, nominal passages): the OK test frames are darkened to the
NOK level (``ok_dark``) and the NOK test frames brightened to the OK level
(``nok_bright``). Nothing is refitted. If brightness is what separates the parts, darkening
the OK frames raises their scores towards the NOK ones, and brightening the NOK frames
lowers theirs, most visibly on the frames where the defect is out of view.

    uv run python scripts/brightness_intervention.py --method dinomaly
    uv run python scripts/brightness_intervention.py --method dinomaly --folds 0 --cameras camera_0

Writes ``outputs/brightness/intervention_<method>_<split>.jsonl``, one row per frame and
setting (``orig`` re-scored unchanged, as a check against the stored scores).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conveyorad.index import Frame  # noqa: E402
from conveyorad.methods import get_method  # noqa: E402
from conveyorad.methods.data import Preprocessor  # noqa: E402

DATA = Path("/home/alexandreleclerc/work/conveyorad_data")
OUT = ROOT / "outputs" / "brightness"
CAMS = ["camera_0", "camera_1", "camera_2"]

#: frame image path -> per-channel gain (shape (3,)) or lookup table (shape (3, 256))
#: applied inside the object mask
GAIN: dict[str, np.ndarray] = {}
_orig_image = Preprocessor.image


def _image_with_gain(self, frame, mask=None):
    out = _orig_image(self, frame, mask)
    g = GAIN.get(str(frame.image))
    if g is None:
        return out
    if isinstance(g, tuple):  # ("ends", gain): only the object's ends, |u| > ENDS_U SD
        _, gain = g
        obj = mask if mask is not None else self.object_mask(frame)
        w = self.mask(ends_mask(obj), frame, obj).astype(np.float32)[..., None]
        scaled = out.astype(np.float32) * (1.0 + (gain - 1.0) * w)
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    w = self.mask(mask, frame, mask).astype(np.float32)[..., None]  # soft, model space
    if g.ndim == 2:  # histogram matching: per-channel lookup table
        mapped = np.stack([g[c][out[..., c]] for c in range(3)], axis=-1)
        scaled = out.astype(np.float32) * (1.0 - w) + mapped * w
    else:
        scaled = out.astype(np.float32) * (1.0 + (g[None, None, :] - 1.0) * w)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


Preprocessor.image = _image_with_gain

ENDS_U = 1.2


def ends_mask(obj: np.ndarray) -> np.ndarray:
    """The object pixels beyond ``ENDS_U`` SD along the mask's long axis (screws, brackets)."""
    ys, xs = np.nonzero(obj)
    pts = np.c_[xs, ys].astype(np.float64)
    sub = pts[:: max(1, len(pts) // 20000)]
    c = sub.mean(0)
    ev, evec = np.linalg.eigh(np.cov((sub - c).T))
    u = (pts - c) @ evec[:, 1] / np.sqrt(ev[1])
    out = np.zeros_like(obj, dtype=bool)
    sel = np.abs(u) > ENDS_U
    out[ys[sel], xs[sel]] = True
    return out


def ends_gains() -> dict[tuple[str, str], float]:
    """(passage, camera) -> scalar gain bringing a NOK passage's end luma to the OK median.

    From ``outputs/brightness/orientation.csv`` (per-frame luma at |u| > 1.2, whole parts);
    the OK reference is the same condition when it has OK passages, nominal otherwise.
    """
    d = pd.read_csv(OUT / "orientation.csv")
    per = d.groupby(["passage", "camera", "label", "cond"]).luma_ends.median().reset_index()
    ok = per[per.label == "OK"].groupby(["cond", "camera"]).luma_ends.median()
    gains = {}
    for r in per[per.label == "NOK"].itertuples():
        ref = ok.get((r.cond, r.camera), ok[("nominal", r.camera)])
        gains[(r.passage, r.camera)] = float(ref / r.luma_ends)
    return gains


def camera_gains() -> dict[str, np.ndarray]:
    d = pd.read_csv(OUT / "frames.csv")
    d = d[d.condition == "nominal"]
    cols = ["obj_r", "obj_g", "obj_b"]
    per = d.groupby(["passage", "camera", "label"])[cols].median().reset_index()
    gains = {}
    for cam, g in per.groupby("camera"):
        nok = g[g.label == "NOK"][cols].median().to_numpy()
        ok = g[g.label == "OK"][cols].median().to_numpy()
        gains[cam] = nok / ok
    return gains


def _hist(jpg: Path) -> tuple[str, str, np.ndarray] | None:
    from PIL import Image as _Image

    mask_path = jpg.with_name(jpg.stem + "_bg.png")
    im = _Image.open(jpg)
    im.draft("RGB", (im.width // 4, im.height // 4))
    rgb = np.asarray(im.convert("RGB"))
    m = np.asarray(_Image.open(mask_path).resize((rgb.shape[1], rgb.shape[0]), _Image.NEAREST)) > 0
    if m.ndim == 3:
        m = m.any(axis=2)
    if m.sum() < 50:
        return None
    rel = jpg.relative_to(DATA).parts
    camera = rel[-2]
    return rel[1], camera, np.stack([np.bincount(rgb[m][:, c], minlength=256) for c in range(3)])


def histogram_luts() -> dict[str, np.ndarray]:
    """Per camera, a (3, 256) table mapping NOK object pixel values onto the OK distribution.

    Pixel histograms inside the object mask, pooled over every frame of the nominal
    passages of each label; the table is the usual CDF match, channel by channel.
    """
    from concurrent.futures import ProcessPoolExecutor

    jpgs = sorted(DATA.glob("connector/NOK/nominal/*/exp_*/camera_*/*.jpg")) + sorted(
        DATA.glob("connector/OK/nominal/exp_*/camera_*/*.jpg")
    )
    acc: dict[tuple[str, str], np.ndarray] = {}
    with ProcessPoolExecutor() as pool:
        for res in pool.map(_hist, jpgs, chunksize=32):
            if res is not None:
                label, cam, h = res
                acc[(label, cam)] = acc.get((label, cam), 0) + h
    luts = {}
    for cam in CAMS:
        lut = np.zeros((3, 256), dtype=np.float32)
        for c in range(3):
            src = np.cumsum(acc[("NOK", cam)][c]) / acc[("NOK", cam)][c].sum()
            ref = np.cumsum(acc[("OK", cam)][c]) / acc[("OK", cam)][c].sum()
            lut[c] = np.interp(src, ref, np.arange(256))
        luts[cam] = lut
    return luts


def frame_of(rec: dict) -> Frame:
    image = DATA / rec["image"]
    return Frame(
        stem=rec["stem"], image=image, object_mask=image.with_name(f"{rec['stem']}_bg.png"),
        anomaly_mask=None, typed_anomaly_mask=None, overlay=None,
    )


def score(method, frames: list[Frame], batch: int) -> list[float]:
    out = []
    for i in range(0, len(frames), batch):
        out += [p.score for p in method.predict(frames[i : i + batch], with_maps=False)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="dinomaly")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--cameras", nargs="+", default=CAMS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--settings", nargs="+", default=["orig", "ok_dark", "nok_bright"],
                    help="orig, ok_dark, nok_bright, nok_match (histogram matching), nok_ends (ends only)")
    args = ap.parse_args()

    gains = camera_gains()
    luts = histogram_luts() if "nok_match" in args.settings else {}
    egains = ends_gains() if "nok_ends" in args.settings else {}
    for cam, g in gains.items():
        print(f"{cam}: NOK/OK gain per channel {np.round(g, 3)}")
    cls = get_method(args.method)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.settings == ["orig", "ok_dark", "nok_bright"] else "_" + "-".join(args.settings)
    out_path = OUT / f"intervention_{args.method}_{args.split}{tag}.jsonl"
    with out_path.open("w") as fh:
        for fold in args.folds:
            for cam in args.cameras:
                run = ROOT / "outputs" / "runs" / args.method / f"{args.split}_fold{fold}" / "per-camera" / cam
                recs = [json.loads(line) for line in (run / "predictions" / "predictions.jsonl").open()]
                recs = [r for r in recs if r.get("score") is not None]
                method = cls.load(run / "model.pt")
                frames = [frame_of(r) for r in recs]
                t0 = time.time()
                for setting in args.settings:
                    GAIN.clear()
                    if setting == "ok_dark":
                        GAIN.update({str(f.image): gains[cam] for f, r in zip(frames, recs) if r["passage_y"] == 0})
                    elif setting == "nok_bright":
                        GAIN.update({str(f.image): 1.0 / gains[cam] for f, r in zip(frames, recs) if r["passage_y"] == 1})
                    elif setting == "nok_ends":
                        for f, r in zip(frames, recs):
                            key = (r["passage"].replace("/-/", "/"), cam)
                            if r["passage_y"] == 1 and key in egains:
                                GAIN[str(f.image)] = ("ends", egains[key])
                        print(f"  nok_ends: {len(GAIN)} frames, gain median "
                              f"{np.median([g for _, g in GAIN.values()]):.3f}", flush=True)
                    elif setting == "nok_match":
                        GAIN.update({str(f.image): luts[cam] for f, r in zip(frames, recs) if r["passage_y"] == 1})
                    # Only the frames the setting changes are re-scored; the others keep orig.
                    todo = [i for i, f in enumerate(frames) if setting == "orig" or str(f.image) in GAIN]
                    scores = score(method, [frames[i] for i in todo], args.batch)
                    for i, s in zip(todo, scores):
                        r = recs[i]
                        fh.write(json.dumps({
                            "fold": fold, "camera": cam, "setting": setting, "passage": r["passage"],
                            "passage_y": r["passage_y"], "y": r["y"], "unseen_defect": r["unseen_defect"],
                            "condition": r["condition"], "frame_index": r["frame_index"],
                            "stored": r["score"], "score": s,
                        }) + "\n")
                    fh.flush()
                print(f"fold {fold} {cam}: {len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
                del method
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
