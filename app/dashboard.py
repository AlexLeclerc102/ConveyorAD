"""ConveyorAD exploration dashboard.

    uv run streamlit run app/dashboard.py

Set ``CONVEYORAD_ROOT`` (or use the sidebar) to point at the dataset root.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import (
    COCO_CATEGORY_ANOMALY,
    COCO_CATEGORY_OBJECT,
    anomaly_types_of,
    index_dataset,
)

DEFAULT_ROOT = os.environ.get("CONVEYORAD_ROOT", "~/buawei/conveyorad_data")

# Distinct hues for anomaly type ids 1..8 (id 6 is unused but kept for stability).
TYPE_COLORS = {
    1: (228, 26, 28),
    2: (55, 126, 184),
    3: (77, 175, 74),
    4: (255, 127, 0),
    5: (152, 78, 163),
    6: (166, 86, 40),
    7: (247, 129, 191),
    8: (255, 215, 0),
}
OBJECT_COLOR = (0, 200, 255)
UNTYPED_COLOR = (200, 200, 200)

st.set_page_config(page_title="ConveyorAD", layout="wide")


# --------------------------------------------------------------------------- data


@st.cache_resource(show_spinner="Indexing dataset…")
def load_passages(root: str):
    return index_dataset(root)


@st.cache_data(show_spinner=False)
def passage_table(root: str) -> pd.DataFrame:
    rows = []
    for p in load_passages(root):
        per_cam = {c: len(v.frames) for c, v in p.views.items()}
        rows.append(
            {
                "key": p.key,
                "item": p.item,
                "label": p.label,
                "type": p.passage_type,
                "part_id": p.part_id or "-",
                "passage_id": p.passage_id,
                "frames": sum(per_cam.values()),
                **{f"n_{c}": n for c, n in sorted(per_cam.items())},
                "anomaly_types": ", ".join(str(t) for t in sorted(p.anomaly_type_ids())) or "-",
                "bad_size_meta": sum(v.has_stale_coordinates() for v in p.views.values()),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def view_annotations(path_str: str) -> dict:
    """Annotations of one camera view, keyed by image file name."""
    with open(path_str) as fh:
        ann = json.load(fh)
    by_id = {img["id"]: img["file_name"] for img in ann["images"]}
    out: dict[str, list[dict]] = defaultdict(list)
    for a in ann["annotations"]:
        fname = by_id.get(a["image_id"])
        if fname is not None:
            out[fname].append(a)
    declared = (ann["images"][0]["width"], ann["images"][0]["height"]) if ann["images"] else None
    return {"by_file": dict(out), "declared_size": declared}


@st.cache_data(show_spinner=False, max_entries=64)
def render_frame(
    image_path: str,
    object_mask_path: str | None,
    anomaly_mask_path: str | None,
    typed_mask_path: str | None,
    ann_path: str,
    image_name: str,
    show_object: bool,
    show_anomaly: bool,
    alpha: float,
    max_width: int,
) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    canvas = np.asarray(img).astype(np.float32)

    if show_object and object_mask_path:
        obj = np.asarray(Image.open(object_mask_path)) > 0
        canvas = _blend(canvas, obj, OBJECT_COLOR, alpha * 0.5)

    if show_anomaly and anomaly_mask_path and Path(anomaly_mask_path).exists():
        anom = np.asarray(Image.open(anomaly_mask_path)) > 0
        # Prefer the shipped per-pixel type mask; fall back to rasterising the polygons.
        if typed_mask_path and Path(typed_mask_path).exists():
            typed = np.asarray(Image.open(typed_mask_path))
        else:
            meta = view_annotations(ann_path)
            typed = _type_map(meta["by_file"].get(image_name, []), anom.shape)
        if typed is None:
            canvas = _blend(canvas, anom, TYPE_COLORS[1], alpha)
        else:
            for t in np.unique(typed):
                if t == 0:
                    continue
                colour = TYPE_COLORS.get(int(t), UNTYPED_COLOR)
                canvas = _blend(canvas, (typed == t) & anom, colour, alpha)
            leftover = anom & (typed == 0)
            if leftover.any():
                canvas = _blend(canvas, leftover, UNTYPED_COLOR, alpha)

    out = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    if out.width > max_width:
        out = out.resize((max_width, round(out.height * max_width / out.width)))
    return out


def _blend(canvas: np.ndarray, mask: np.ndarray, colour, alpha: float) -> np.ndarray:
    if not mask.any():
        return canvas
    canvas = canvas.copy()
    sel = canvas[mask]
    canvas[mask] = sel * (1 - alpha) + np.array(colour, dtype=np.float32) * alpha
    return canvas


def _type_map(annotations: list[dict], shape) -> np.ndarray | None:
    """Rasterise anomaly polygons into a type-id map. None if nothing usable."""
    from PIL import ImageDraw

    anomalies = [a for a in annotations if a.get("category_id") == COCO_CATEGORY_ANOMALY]
    if not anomalies:
        return None
    canvas = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(canvas)
    drew = False
    for a in anomalies:
        types = anomaly_types_of(a)
        value = min(types) if types else 255
        for poly in a.get("segmentation") or []:
            if len(poly) >= 6:
                draw.polygon(
                    [(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=value
                )
                drew = True
    return np.asarray(canvas) if drew else None


# ------------------------------------------------------------------------- sidebar

st.sidebar.title("ConveyorAD")
root = st.sidebar.text_input("Dataset root", DEFAULT_ROOT)
try:
    passages = load_passages(root)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

df = passage_table(root)
page = st.sidebar.radio("Page", ["Browse passages", "Dataset statistics", "Data issues"])


# -------------------------------------------------------------------------- pages


def page_browse() -> None:
    sb = st.sidebar
    sb.markdown("---")
    items = sorted(df["item"].unique())
    item = sb.selectbox("Item", items)
    sub = df[df["item"] == item]

    labels = sb.multiselect("Label", ["OK", "NOK"], default=["OK", "NOK"])
    sub = sub[sub["label"].isin(labels)] if labels else sub

    types = sorted(sub["type"].unique())
    chosen_types = sb.multiselect("Condition", types, default=types)
    sub = sub[sub["type"].isin(chosen_types)] if chosen_types else sub

    parts = sorted(sub["part_id"].unique())
    chosen_parts = sb.multiselect("part_id", parts, default=parts)
    sub = sub[sub["part_id"].isin(chosen_parts)] if chosen_parts else sub

    if sub.empty:
        st.warning("No passage matches the current filters.")
        return

    key = sb.selectbox("Passage", sub["key"].tolist())
    passage = next(p for p in passages if p.key == key)

    sb.markdown("---")
    show_object = sb.checkbox("Object mask overlay", value=False)
    show_anomaly = sb.checkbox("Anomaly mask overlay", value=True)
    alpha = sb.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05)
    max_width = sb.select_slider("Render width (px)", [400, 600, 800, 1200], value=600)
    show_preview = sb.checkbox("Show shipped mask/ overlay instead", value=False)

    st.subheader(key)
    row = sub[sub["key"] == key].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Label", row["label"])
    c2.metric("Frames", int(row["frames"]))
    c3.metric("Anomaly types", row["anomaly_types"])
    c4.metric("Views w/ bad size meta", int(row["bad_size_meta"]))

    # Frame slider over the union of the three cameras' PTP indices.
    all_idx = sorted({f.frame_index for v in passage.views.values() for f in v.frames})
    idx = st.select_slider(
        "Frame (global PTP index — same instant on all three cameras)",
        options=all_idx,
        value=all_idx[len(all_idx) // 2],
    )

    cols = st.columns(len(passage.views))
    for col, (camera_id, view) in zip(cols, sorted(passage.views.items()), strict=True):
        frame = next((f for f in view.frames if f.frame_index == idx), None)
        with col:
            st.markdown(f"**{camera_id}**")
            if frame is None:
                st.info("Object outside this camera's field of view at this instant.")
                continue
            if show_preview and frame.overlay is not None:
                img = Image.open(frame.overlay)
                if img.width > max_width:
                    img = img.resize((max_width, round(img.height * max_width / img.width)))
                st.image(img, width="stretch")
            else:
                st.image(
                    render_frame(
                        str(frame.image),
                        str(frame.object_mask) if frame.object_mask.exists() else None,
                        str(frame.anomaly_mask) if frame.anomaly_mask else None,
                        str(frame.typed_anomaly_mask) if frame.typed_anomaly_mask else None,
                        str(view.annotations_path),
                        frame.image.name,
                        show_object,
                        show_anomaly,
                        alpha,
                        max_width,
                    ),
                    width="stretch",
                )
            meta = view_annotations(str(view.annotations_path))
            anns = meta["by_file"].get(frame.image.name, [])
            n_obj = sum(a["category_id"] == COCO_CATEGORY_OBJECT for a in anns)
            anomalies = [a for a in anns if a["category_id"] == COCO_CATEGORY_ANOMALY]
            tset = sorted({t for a in anomalies for t in anomaly_types_of(a)})
            st.caption(
                f"`{frame.image.name}` · objects: {n_obj} · anomalies: {len(anomalies)}"
                f" · types: {tset or '—'}"
            )
            if view.has_stale_coordinates():
                st.caption(
                    f":orange[annotations.json declares a wrong image size "
                    f"{meta['declared_size']} — metadata only, the polygons themselves are "
                    "correct]"
                )

    with st.expander("Type colour legend"):
        st.markdown(
            " ".join(
                f"<span style='background:rgb{c};padding:2px 8px;margin:2px;"
                f"border-radius:3px;color:#000'>type {t}</span>"
                for t, c in TYPE_COLORS.items()
            )
            + f" <span style='background:rgb{OBJECT_COLOR};padding:2px 8px;"
            "border-radius:3px;color:#000'>object</span>",
            unsafe_allow_html=True,
        )

    with st.expander("Passage table"):
        st.dataframe(sub, width="stretch", hide_index=True)


def page_stats() -> None:
    st.subheader("Dataset statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passages", len(df))
    c2.metric("Camera views", int(sum(len(p.views) for p in passages)))
    c3.metric("Frames", int(df["frames"].sum()))
    c4.metric("Parts", df.loc[df["part_id"] != "-", "part_id"].nunique())

    st.markdown("#### Passages and frames by condition")
    pivot = (
        df.pivot_table(index="type", columns="label", values="key", aggfunc="count", fill_value=0)
        .join(
            df.pivot_table(
                index="type", columns="label", values="frames", aggfunc="sum", fill_value=0
            ),
            rsuffix=" frames",
        )
        .sort_values("type")
    )
    st.dataframe(pivot, width="stretch")

    st.markdown("#### Frames per camera view")
    st.bar_chart(df.set_index("key")[["n_camera_0", "n_camera_1", "n_camera_2"]])

    st.markdown("#### Anomaly types per part")
    counts: dict[str, Counter] = defaultdict(Counter)
    for p in passages:
        if p.label != "NOK":
            continue
        for v in p.views.values():
            for a in v.load_annotations()["annotations"]:
                if a.get("category_id") != COCO_CATEGORY_ANOMALY:
                    continue
                for t in anomaly_types_of(a) or {0}:  # 0 == unlabelled instance
                    counts[p.part_id][t] += 1
    tdf = pd.DataFrame(counts).fillna(0).astype(int).sort_index().sort_index(axis=1)
    tdf.index = [("untyped" if t == 0 else f"type {t}") for t in tdf.index]
    tdf.index.name = "anomaly type"
    tdf.columns.name = "part_id"
    st.dataframe(tdf, width="stretch")
    st.caption(
        "Anomaly *instances*, not frames. A defect is a property of the physical part, so "
        "the type set is near-constant per part_id — which is why splits must be grouped "
        "by part_id."
    )


def page_issues() -> None:
    st.subheader("Data integrity")
    st.markdown(
        "Mirrors README §6. Run `uv run python scripts/check_dataset.py` for the "
        "command-line audit, which exits non-zero on regression."
    )

    n_views = sum(len(p.views) for p in passages)
    stale = [v for p in passages for v in p.views.values() if v.has_stale_coordinates()]
    leftovers = [
        str(child)
        for p in passages
        for v in p.views.values()
        for child in v.root.iterdir()
        if child.is_dir() and child.name != "mask"
    ]
    no_overlay = sum(
        1 for p in passages for v in p.views.values() for f in v.frames if f.overlay is None
    )
    no_typed = sum(
        1
        for p in passages
        if p.label == "NOK"
        for v in p.views.values()
        for f in v.frames
        if f.typed_anomaly_mask is None
    )
    ok_conditions = {p.passage_type for p in passages if p.label == "OK"}
    missing_ok = sorted({p.passage_type for p in passages} - ok_conditions)

    checks = [
        ("Annotation size metadata", len(stale), f"0 / {n_views} views wrong"),
        ("Leftover annotation dirs", len(leftovers), "0 expected"),
        ("Frames without an overlay render", no_overlay, "0 expected"),
        ("NOK frames without a typed mask", no_typed, "0 expected"),
        ("Conditions with no OK passages", 0, ", ".join(missing_ok) or "none"),
    ]
    st.markdown("#### Checks")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "check": name,
                    "failures": n,
                    "status": "ok" if not n else "FAIL",
                    "detail": detail,
                }
                for name, n, detail in checks
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    if missing_ok:
        st.info(
            f"**{', '.join(missing_ok)}** has no OK passages and the rig is no longer "
            "available, so this is permanent — a property of the dataset, not a defect. "
            "It affects only view- and passage-level AUROC for that condition. "
            "Frame-level AUROC is still defined (53 negatives / 164 positives) and pixel "
            "metrics are unaffected. See README §7."
        )

    st.markdown("#### Not defects — correct annotations that look like gaps")

    rows = []
    for p in passages:
        if p.label != "NOK":
            continue
        for camera_id, v in sorted(p.views.items()):
            meta = view_annotations(str(v.annotations_path))
            if not any(
                a["category_id"] == COCO_CATEGORY_ANOMALY
                for anns in meta["by_file"].values()
                for a in anns
            ):
                rows.append({"passage": p.key, "camera": camera_id, "frames": len(v.frames)})
    st.markdown(
        f"**Camera views with no anomaly annotation: {len(rows)}.** The defect is on the "
        "far face of the part and never visible from that camera during the passage."
    )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown(
        "**Frames where the part is out of view.** Empty object mask because the part has "
        "not entered, or has already left, the frame. Phase 1 must skip these "
        "(`Split.frames(require_object=True)`); Phase 2 may keep them as hard negatives."
    )
    st.caption("Listing them requires decoding every object mask; run check_dataset.py.")

    st.markdown("#### A NOK frame is not always an anomalous frame")
    rows = []
    for p in passages:
        if p.label != "NOK":
            continue
        for camera_id, v in sorted(p.views.items()):
            meta = view_annotations(str(v.annotations_path))
            blank = sum(
                not any(
                    a["category_id"] == COCO_CATEGORY_ANOMALY
                    for a in meta["by_file"].get(f.image.name, [])
                )
                for f in v.frames
            )
            if blank:
                rows.append(
                    {
                        "passage": p.key,
                        "camera": camera_id,
                        "frames": len(v.frames),
                        "frames without a visible defect": blank,
                    }
                )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=260)
    st.caption(
        "Frame-level labels must come from the masks, passage-level labels from the "
        "OK/NOK folder — different units, different questions. See README §7."
    )


{"Browse passages": page_browse, "Dataset statistics": page_stats, "Data issues": page_issues}[
    page
]()
