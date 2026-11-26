"""Example crops for the "defective parts differ off their defect" follow-up.

Writes PNGs to ``outputs/brightness/examples/``:

* ``parts.png``         one frame per passage, camera_1, OK vs NOK, long axis horizontal
* ``ends.png``          the two ends of the same crops, enlarged
* ``paired.png``        OK and NOK passages recorded minutes apart (shutter closed; inc_speed)
* ``interventions.png`` one NOK frame as the model sees it under each intervention, with scores
* ``maps.png``          Dinomaly maps (fold 0) on OK frames and NOK frames whose defect is out of view

    uv run python scripts/brightness_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import brightness_intervention as bi  # noqa: E402  (patches Preprocessor.image)

from conveyorad.methods import get_method  # noqa: E402
from conveyorad.predictions import load_frame  # noqa: E402

DATA = bi.DATA
OUT = ROOT / "outputs" / "brightness" / "examples"
CAM = "camera_1"
H = 150  # height of an aligned part crop, px
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 15)
    SMALL = ImageFont.truetype("DejaVuSans.ttf", 12)
except OSError:
    FONT = SMALL = ImageFont.load_default()


def load(jpg: Path, scale: int = 2) -> tuple[np.ndarray, np.ndarray]:
    im = Image.open(jpg)
    im.draft("RGB", (im.width // scale, im.height // scale))
    rgb = np.asarray(im.convert("RGB"))
    m = np.asarray(Image.open(jpg.with_name(jpg.stem + "_bg.png")).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 0
    return rgb, (m.any(2) if m.ndim == 3 else m)


def whole(m: np.ndarray) -> bool:
    ys, xs = np.nonzero(m)
    return len(xs) > 500 and ys.min() > 0 and xs.min() > 0 and ys.max() < m.shape[0] - 1 and xs.max() < m.shape[1] - 1


def middle_frame(passage_dir: Path) -> Path | None:
    """The whole-part frame closest to the image centre."""
    best, best_d = None, 1e9
    for jpg in sorted((passage_dir / CAM).glob("*.jpg")):
        m = np.asarray(Image.open(jpg.with_name(jpg.stem + "_bg.png")).reduce(8)) > 0
        m = m.any(2) if m.ndim == 3 else m
        if not whole(m):
            continue
        ys, xs = np.nonzero(m)
        d = abs(xs.mean() / m.shape[1] - 0.5) + abs(ys.mean() / m.shape[0] - 0.5)
        if d < best_d:
            best, best_d = jpg, d
    return best


def aligned(rgb: np.ndarray, m: np.ndarray, pad: float = 0.12) -> np.ndarray:
    """Crop rotated so the long axis is horizontal, resized to height H."""
    ys, xs = np.nonzero(m)
    c = np.array([xs.mean(), ys.mean()])
    ev, evec = np.linalg.eigh(np.cov(np.c_[xs, ys].T))
    a = evec[:, 1]
    ang = np.degrees(np.arctan2(a[1], a[0]))
    im = Image.fromarray(rgb).rotate(ang, center=tuple(c), resample=Image.BILINEAR)
    mk = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).rotate(ang, center=tuple(c))) > 127
    ys, xs = np.nonzero(mk)
    w, h = xs.max() - xs.min(), ys.max() - ys.min()
    box = (xs.min() - pad * w, ys.min() - pad * h, xs.max() + pad * w, ys.max() + pad * h)
    crop = im.crop(tuple(int(v) for v in box))
    return np.asarray(crop.resize((int(crop.width * H / crop.height), H), Image.LANCZOS))


def label(img: np.ndarray, text: str, sub: str = "") -> Image.Image:
    im = Image.fromarray(img)
    canvas = Image.new("RGB", (im.width, im.height + 40), "white")
    canvas.paste(im, (0, 40))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), text, fill="black", font=FONT)
    d.text((4, 21), sub, fill=(90, 90, 90), font=SMALL)
    return canvas


def grid(rows: list[list[Image.Image]], titles: list[str], gap: int = 8) -> Image.Image:
    w = max(sum(c.width for c in r) + gap * (len(r) - 1) for r in rows)
    hs = [max(c.height for c in r) for r in rows]
    canvas = Image.new("RGB", (w + 150, sum(hs) + gap * len(rows)), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for r, h, t in zip(rows, hs, titles):
        d.text((6, y + h // 2 - 8), t, fill="black", font=FONT)
        x = 150
        for c in r:
            canvas.paste(c, (x, y))
            x += c.width + gap
        y += h + gap
    return canvas


def passages() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "outputs" / "brightness" / "orientation.csv")
    d = d[d.camera == CAM]
    return d.groupby(["passage", "label", "cond", "part"], dropna=False).luma_ends.median().reset_index()


def fig_parts(p: pd.DataFrame) -> list[tuple[str, np.ndarray, str]]:
    nom = p[p.cond == "nominal"]
    ok = nom[nom.label == "OK"].sort_values("passage").head(7)
    nok = nom[nom.label == "NOK"].sort_values("passage").groupby("part").head(1)
    rows, titles, crops = [], [], []
    for name, sel in (("OK", ok), ("NOK", nok)):
        row = []
        for r in sel.itertuples():
            jpg = middle_frame(DATA / r.passage)
            rgb, m = load(jpg)
            c = aligned(rgb, m)
            t = r.passage[-6:]
            title = f"{t[:2]}:{t[2:4]}:{t[4:]}" + ("" if name == "OK" else f"  part {int(r.part)}")
            row.append(label(c, title, f"ends luma {r.luma_ends:.0f}"))
            crops.append((name, c, title))
        rows.append(row)
        titles.append(f"{name}\n(nominal)")
    grid(rows, ["OK", "NOK"]).save(OUT / "parts.png")
    return crops


def fig_ends(crops: list[tuple[str, np.ndarray, str]]) -> None:
    rows = {"OK": [], "NOK": []}
    for name, c, title in crops:
        w = c.shape[1]
        left, right = c[:, : int(w * 0.28)], c[:, int(w * 0.72):]
        pair = np.concatenate([left, np.full((H, 6, 3), 255, np.uint8), right], 1)
        pair = np.asarray(Image.fromarray(pair).resize((pair.shape[1] * 3 // 2, H * 3 // 2), Image.LANCZOS))
        rows[name].append(label(pair, title, "left end | right end"))
    grid([rows["OK"][:4], rows["NOK"][:4]], ["OK", "NOK"]).save(OUT / "ends.png")


def fig_paired(p: pd.DataFrame) -> None:
    def cell(time: str) -> Image.Image:
        r = p[p.passage.str.endswith(time)].iloc[0]
        rgb, m = load(middle_frame(DATA / r.passage))
        name = r.label + ("" if r.label == "OK" else f" part {int(r.part)}")
        return label(aligned(rgb, m), f"{name}  {time[:2]}:{time[2:4]}:{time[4:]}", f"{r.cond}, ends luma {r.luma_ends:.0f}")

    grid([[cell("154203"), cell("154348"), cell("154421"), cell("154632")],
          [cell("155511"), cell("155542"), cell("155644")]],
         ["shutter\nclosed", "inc_speed"]).save(OUT / "paired.png")


def fig_interventions() -> None:
    run = ROOT / "outputs" / "runs" / "dinomaly" / "one_class_nominal_fold0" / "per-camera" / CAM
    recs = [json.loads(line) for line in (run / "predictions" / "predictions.jsonl").open()]
    # a NOK k=0 frame from a nominal passage, whole part, median score among those
    cand = [r for r in recs if r["passage_y"] == 1 and r["y"] == 0 and r["condition"] == "nominal"]
    cand = [r for r in cand if whole(load(DATA / r["image"], 8)[1])]
    rec = sorted(cand, key=lambda r: r["score"])[len(cand) // 2]
    ok_rec = sorted([r for r in recs if r["passage_y"] == 0 and r["condition"] == "nominal"
                     and whole(load(DATA / r["image"], 8)[1])], key=lambda r: r["score"])
    ok_rec = ok_rec[len(ok_rec) // 2]

    method = get_method("dinomaly").load(run / "model.pt")
    pre = method.preprocessor()
    gains = bi.camera_gains()
    luts = bi.histogram_luts()
    egain = bi.ends_gains()[(rec["passage"], CAM)]

    def scores_of(tag: str, setting: str) -> float | None:
        f = ROOT / "outputs" / "brightness" / f"intervention_dinomaly_one_class_nominal{tag}.jsonl"
        if not f.exists():
            return None
        for line in f.open():
            r = json.loads(line)
            if (r["fold"] == 0 and r["camera"] == CAM and r["setting"] == setting
                    and r["passage"] == rec["passage"] and r["frame_index"] == rec["frame_index"]):
                return r["score"]
        return None

    frame, ok_frame = bi.frame_of(rec), bi.frame_of(ok_rec)
    obj = pre.object_mask(frame)
    settings = [
        ("NOK, original", None, rec["score"]),
        ("brighten whole part", 1.0 / gains[CAM], scores_of("", "nok_bright")),
        ("histogram -> OK", luts[CAM], scores_of("_orig-nok_match", "nok_match")),
        (f"brighten ends only (x{egain:.2f})", ("ends", egain), scores_of("_orig-nok_ends", "nok_ends")),
    ]
    cells = []
    bi.GAIN.clear()
    ok_img = pre.image(ok_frame, pre.object_mask(ok_frame))
    cells.append(label(ok_img, "OK reference", f"score {ok_rec['score']:.3f}"))
    for name, g, s in settings:
        bi.GAIN.clear()
        if g is not None:
            bi.GAIN[str(frame.image)] = g
        img = pre.image(frame, obj)
        cells.append(label(img, name, "score " + ("n/a" if s is None else f"{s:.3f}")))
    bi.GAIN.clear()
    ends = (pre.mask(bi.ends_mask(obj), frame, obj) * 255).astype(np.uint8)
    body = (pre.mask(obj, frame, obj) * 90).astype(np.uint8)
    cells.append(label(np.stack([np.maximum(ends, body)] * 3, -1), "ends mask", "|u| > 1.2 SD"))
    grid([cells[:3], cells[3:]], ["model\ninput", ""]).save(OUT / "interventions.png")
    print(f"interventions: NOK {rec['id']} / OK {ok_rec['id']}")


def overlay(rec: dict, directory: Path, vmax: float) -> np.ndarray:
    rgb, m = load(DATA / rec["image"], 4)
    amap = load_frame(directory, rec)
    a = np.asarray(Image.fromarray(amap.astype(np.float32)).resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
    t = np.clip(a / vmax, 0, 1)
    heat = np.stack([t, 0.2 * t, 1 - t], -1) * 255
    out = rgb * (1 - 0.5 * t[..., None]) + heat * 0.5 * t[..., None]
    out = out.astype(np.uint8)
    ys, xs = np.nonzero(m)
    pad = 40
    return out[max(ys.min() - pad, 0): ys.max() + pad, max(xs.min() - pad, 0): xs.max() + pad]


def fig_maps() -> None:
    recs = []
    for fold in range(4):  # each fold's own test passages, scored by that fold's model
        d = ROOT / "outputs" / "runs" / "dinomaly" / f"one_class_nominal_fold{fold}" / "per-camera" / CAM / "predictions"
        recs += [dict(r, _dir=d) for line in (d / "predictions.jsonl").open()
                 if (r := json.loads(line))["condition"] == "nominal" and r.get("has_map")]
    rows, rng = [], np.random.default_rng(0)
    groups = {"OK": [r for r in recs if r["passage_y"] == 0],
              "NOK, defect\nout of view": [r for r in recs if r["passage_y"] == 1 and r["y"] == 0]}
    vmax = 0.0
    picks = {}
    for k, g in groups.items():
        g = [r for r in g if whole(load(DATA / r["image"], 8)[1])]
        by_pass = {}
        for r in g:
            by_pass.setdefault((r["passage"], str(r["_dir"])), []).append(r)
        sel = [sorted(v, key=lambda r: r["frame_index"])[len(v) // 2] for v in by_pass.values()]
        picks[k] = [sel[i] for i in rng.choice(len(sel), min(6, len(sel)), replace=False)]
        vmax = max(vmax, max(r["map_max"] for r in picks[k]))
    for k, sel in picks.items():
        row = []
        for r in sel:
            img = overlay(r, r["_dir"], vmax)
            img = np.asarray(Image.fromarray(img).resize((max(150, int(img.shape[1] * 260 / img.shape[0])), 260)))
            part = "" if r["passage_y"] == 0 else f"part {r['part_id']}, "
            row.append(label(img, f"{part}score {r['score']:.3f}", r["passage"][-6:]))
        rows.append(row)
    grid(rows, list(picks)).save(OUT / "maps.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    p = passages()
    if not only or "parts" in only:
        crops = fig_parts(p)
        fig_ends(crops)
        fig_paired(p)
    if not only or "maps" in only:
        fig_maps()
    if not only or "interventions" in only:
        fig_interventions()
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
