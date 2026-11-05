"""ConveyorAD results explorer — the benchmark dashboard and the failure microscope.

    uv run streamlit run app/results_explorer.py

Two questions, one app. *How do the methods compare?* is answered from the ``result.json``
files any run writes, so every run shows up here for free. *Where does a method fail?*
needs the per-frame scores and anomaly maps a metric throws away, which
``scripts/dump_predictions.py`` writes into ``{run}/predictions/``; the pages that need
one say so when it is missing.

``app/dashboard.py`` browses the **dataset**. This browses the **predictions**, and the
two are deliberately separate: one is about ground truth, the other about what a model did
with it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "src"))

import explorer_lib as lib  # noqa: E402

from conveyorad.index import default_data_root  # noqa: E402
from conveyorad.predictions import (  # noqa: E402
    best_f1_threshold,
    confusion,
    threshold_at_fpr,
)

#: Overridable so a session can be pointed elsewhere without editing the sidebar every
#: time — ``CONVEYORAD_ROOT`` is the same variable ``app/dashboard.py`` reads.
DEFAULT_ROOT = default_data_root()
DEFAULT_RUN_ROOTS = tuple(
    part.strip()
    for part in os.environ.get("CONVEYORAD_RUNS", ",".join(lib.DEFAULT_RUN_ROOTS)).split(",")
    if part.strip()
)
SEGMENTER_ROOTS = tuple(
    part.strip()
    for part in os.environ.get(
        "CONVEYORAD_SEGMENTERS", ",".join(lib.DEFAULT_SEGMENTER_ROOTS)
    ).split(",")
    if part.strip()
)

st.set_page_config(page_title="ConveyorAD results", layout="wide")

# Failure modes, as questions rather than as filters. Each is a way a run can be wrong that
# calls for a different fix, which is the point of separating them: a missed defect is a
# sensitivity problem, a false alarm is a robustness problem, and a hit whose heatmap
# points at the wrong place is neither — the score is right by accident.
FAILURE_MODES = {
    "missed defects (FN)": "worst first: visible defect, scored below the threshold",
    "false alarms (FP)": "worst first: normal frame, scored above the threshold",
    "mislocalised hits": "flagged, but the map's peak is nowhere near the ground truth",
    "weak localisation": "flagged and on target, but the map barely separates the defect",
    "all frames": "no filter",
}


# ------------------------------------------------------------------------- caching


@st.cache_data(show_spinner=False, ttl=30)
def _runs(roots: tuple[str, ...], _stamp: float):
    # The mtime of a root does not change when a result deep inside it is rewritten, so
    # discovery also expires on a timer: a run finishing while the app is open shows up.
    return lib.discover_runs(roots)


@st.cache_data(show_spinner="Loading predictions…")
def _predictions(directory: str, _stamp: float) -> pd.DataFrame:
    return lib.predictions_frame(directory)


@st.cache_data(show_spinner=False, max_entries=64)
def _heatmap(directory: str, record_json: str):
    import json

    return lib.heatmap_for(directory, json.loads(record_json))


def _stamp_of(paths) -> float:
    """A cache key that changes when a run is re-written, without hashing the files."""
    latest = 0.0
    for path in paths:
        path = Path(path)
        if path.exists():
            latest = max(latest, path.stat().st_mtime)
    return latest


def load_runs(roots: tuple[str, ...]):
    return _runs(roots, _stamp_of(roots))


def load_predictions(run: lib.Run) -> pd.DataFrame:
    directory = run.predictions_dir
    return _predictions(str(directory), _stamp_of([directory / "predictions.jsonl"]))


# ------------------------------------------------------------------------- sidebar

st.sidebar.title("ConveyorAD results")
roots_raw = st.sidebar.text_area(
    "Run directories",
    "\n".join(DEFAULT_RUN_ROOTS),
    help="One per line. Anything holding {method}/{split}/{protocol}/result.json.",
)
roots = tuple(line.strip() for line in roots_raw.splitlines() if line.strip())
dataset_root = st.sidebar.text_input("Dataset root", DEFAULT_ROOT)

runs = load_runs(roots)
if not runs:
    st.error(
        "No runs found. Fit one with `scripts/run_benchmark.py`, or point the sidebar at "
        "a directory that holds `result.json` files."
    )
    st.stop()

table = lib.headline_table(runs)
splits = sorted(table["split"].dropna().unique())
chosen_split = st.sidebar.selectbox("Split", ["(all)", *splits])
if chosen_split != "(all)":
    runs = [r for r in runs if r.split == chosen_split]
    table = lib.headline_table(runs)

page = st.sidebar.radio(
    "Page",
    [
        "Leaderboard",
        "Breakdowns",
        "Scores & ROC",
        "Failure explorer",
        "Passage timeline",
        "Segmenter errors",
    ],
)
st.sidebar.caption(
    f"{len(runs)} runs · {sum(r.has_predictions for r in runs)} with a prediction dump"
)

by_id = {r.id: r for r in runs}
with_predictions = [r for r in runs if r.has_predictions]


def needs_dump() -> None:
    st.warning(
        "No run in this selection has a prediction dump. Write one with:\n\n"
        "```\nuv run python scripts/dump_predictions.py --method patchcore "
        "--protocol fused\n```\n\n"
        "or, without a checkpoint, `--baseline oracle --noise 0.5` to see the pages "
        "working."
    )


def select_run(label: str, candidates, key: str, default: int = 0):
    if not candidates:
        return None
    ids = [r.id for r in candidates]
    return by_id[st.selectbox(label, ids, index=min(default, len(ids) - 1), key=key)]


def metric_row(values: dict, columns: int | None = None) -> None:
    cols = st.columns(columns or len(values))
    for col, (name, value) in zip(cols, values.items(), strict=False):
        col.metric(name, value)


def fmt(x, digits: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


# ---------------------------------------------------------------------- leaderboard


def page_leaderboard() -> None:
    st.header("Leaderboard")
    st.caption(
        "Every `result.json` under the run directories. AUROC is rank-based, so scores "
        "from different methods are comparable even though their scales are not."
    )

    view = table.copy()
    methods = sorted(view["method"].unique())
    protocols = sorted(view["protocol"].unique())
    c1, c2 = st.columns(2)
    chosen_methods = c1.multiselect("Method", methods, default=methods)
    chosen_protocols = c2.multiselect("Protocol", protocols, default=protocols)
    view = view[view["method"].isin(chosen_methods) & view["protocol"].isin(chosen_protocols)]
    if view.empty:
        st.info("Nothing matches these filters.")
        return

    metric = st.selectbox("Sort / chart by", list(lib.HEADLINE_METRICS), index=0)
    view = view.sort_values(metric, ascending=False, na_position="last")

    formats = {
        **dict.fromkeys((*lib.HEADLINE_METRICS, "frame_ap", "object_iou"), "{:.3f}"),
        **dict.fromkeys(("latency_ms", "latency_p95_ms", "fps", "params_m"), "{:.1f}"),
        **dict.fromkeys(("gpu_mb", "rss_mb"), "{:.0f}"),
    }
    st.dataframe(
        view.style.format(formats, na_rep="–").apply(
            lambda f: lib.heat_style(f, 0.5, 1.0, "blues", subset=list(lib.HEADLINE_METRICS)),
            axis=None,
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Cost columns are the whole pipeline at batch size 1, JPEG decode to score and map, on "
        "the GPU when one was measured (`device`); `meets_22ms` is the rig's real-time budget, "
        "3 cameras × 15 fps. Latency is only comparable between rows on the same device. "
        "`object_iou` is Phase 2's segmentation against the reference mask."
    )

    chart = (
        alt.Chart(view.dropna(subset=[metric]))
        .mark_bar()
        .encode(
            y=alt.Y("run:N", sort="-x", title=None),
            x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0.4, 1.0]), title=metric),
            color=alt.Color("method:N", legend=alt.Legend(orient="bottom")),
            tooltip=["run", "method", "protocol", "unit", *lib.HEADLINE_METRICS],
        )
        .properties(height=max(140, 26 * len(view)))
    )
    chance = alt.Chart(pd.DataFrame({"x": [0.5]}))
    rule = chance.mark_rule(strokeDash=[4, 4], color="grey").encode(x="x:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Dashed line: chance. A per-camera row is one camera's model on its own frames.")

    st.subheader("Frame → view → passage")
    st.caption(
        "How far pooling carries a method. The coarser units are never predicted directly; "
        "they pool the same frame scores, so a large gap means the evidence is there but "
        "single frames are noisy."
    )
    units = lib.unit_table([by_id[r] for r in view["run"]])
    if not units.empty:
        st.altair_chart(
            alt.Chart(units.dropna(subset=["auroc"]))
            .mark_line(point=True)
            .encode(
                x=alt.X("eval_unit:N", sort=["frame", "view", "passage"], title=None),
                y=alt.Y("auroc:Q", scale=alt.Scale(domain=[0.3, 1.0])),
                color=alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=2)),
                tooltip=["run", "eval_unit", "auroc", "ap", "n_normal", "n_anomalous"],
            )
            .properties(height=320),
            width="stretch",
        )

    with st.expander("Full result.md of one run"):
        run = select_run("Run", [by_id[r] for r in view["run"]], key="md_run")
        if run is not None:
            st.markdown(run.markdown or "_no result.md_")


# ----------------------------------------------------------------------- breakdowns


def page_breakdowns() -> None:
    st.header("Breakdowns")
    st.caption(
        "Robustness is the point of the dataset, so these are the numbers that matter more "
        "than the headline: a mean over a test set that is half nominal hides the "
        "conditions a method cannot handle."
    )

    chosen = st.multiselect(
        "Runs", [r.id for r in runs], default=[r.id for r in runs][: min(4, len(runs))]
    )
    if not chosen:
        st.info("Pick at least one run.")
        return
    selected = [by_id[c] for c in chosen]

    breakdown = st.selectbox("Breakdown", list(lib.BREAKDOWNS))
    frame = lib.breakdown_table(selected, breakdown)
    if frame.empty:
        st.info("The selected runs carry no numbers for this breakdown.")
        return

    metrics = sorted(frame["metric"].unique())
    default = metrics.index("auroc") if "auroc" in metrics else 0
    metric = st.selectbox("Metric", metrics, index=default)
    frame = frame[frame["metric"] == metric].dropna(subset=["value"])
    if frame.empty:
        st.info("No values for that metric.")
        return

    st.altair_chart(
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("group:N", title=None, sort="-y"),
            y=alt.Y("value:Q", title=metric, scale=alt.Scale(domain=[0.0, 1.0])),
            color=alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=2)),
            xOffset="run:N",
            tooltip=["run", "group", "value", "n_normal", "n_anomalous"],
        )
        .properties(height=340),
        width="stretch",
    )

    pivot = frame.pivot_table(index="group", columns="run", values="value")
    st.dataframe(
        pivot.style.format("{:.3f}").apply(
            lambda f: lib.heat_style(f, 0.4, 1.0, "redgreen"), axis=None
        ),
        width="stretch",
    )

    if len(chosen) > 1:
        st.subheader("Difference against a reference run")
        reference = st.selectbox("Reference", chosen, key="delta_ref")
        delta = pivot.sub(pivot[reference], axis=0).drop(columns=[reference])
        st.dataframe(
            delta.style.format("{:+.3f}").apply(
                lambda f: lib.heat_style(f, -0.2, 0.2, "diverging"), axis=None
            ),
            width="stretch",
        )
        st.caption(
            f"Positive = better than `{reference}` on that group. A method that wins on "
            "average while losing on one condition is the failure mode this table exists "
            "to catch."
        )


# --------------------------------------------------------------------- scores & ROC


def page_scores() -> None:
    st.header("Scores & ROC")
    if not with_predictions:
        needs_dump()
        return
    chosen = st.multiselect(
        "Runs (need a prediction dump)",
        [r.id for r in with_predictions],
        default=[with_predictions[0].id],
    )
    if not chosen:
        return

    frames = {}
    for run_id in chosen:
        frame = load_predictions(by_id[run_id])
        if not frame.empty:
            frames[run_id] = frame
    if not frames:
        st.info("The selected dumps are empty.")
        return

    conditions = sorted({c for f in frames.values() for c in f["condition"].unique()})
    cameras = sorted({c for f in frames.values() for c in f["camera"].unique()})
    c1, c2 = st.columns(2)
    keep_conditions = c1.multiselect("Condition", conditions, default=conditions)
    keep_cameras = c2.multiselect("Camera", cameras, default=cameras)

    rows, roc, pr = [], [], []
    for run_id, frame in frames.items():
        subset = frame[
            frame["condition"].isin(keep_conditions) & frame["camera"].isin(keep_cameras)
        ]
        if subset.empty:
            continue
        # Ranked, so two methods on wildly different scales share one axis honestly.
        subset = subset.assign(rank=subset["score"].rank(pct=True), run=run_id)
        rows.append(subset[["run", "rank", "score", "y", "condition", "camera"]])
        roc.append(lib.roc_points(subset["score"], subset["y"]).assign(run=run_id))
        pr.append(lib.pr_points(subset["score"], subset["y"]).assign(run=run_id))
    if not rows:
        st.info("Nothing left after those filters.")
        return
    scores = pd.concat(rows)

    st.subheader("Score distribution, normal vs anomalous")
    st.caption(
        "Scores are rank-normalised within each run. Overlap between the two humps is the "
        "error any threshold has to pay for."
    )
    st.altair_chart(
        alt.Chart(scores)
        .transform_calculate(klass="datum.y == 1 ? 'anomalous' : 'normal'")
        .mark_area(opacity=0.55, interpolate="step")
        .encode(
            x=alt.X("rank:Q", bin=alt.Bin(maxbins=60), title="score percentile within run"),
            y=alt.Y("count():Q", stack=None, title="frames"),
            color=alt.Color(
                "klass:N",
                scale=alt.Scale(domain=["normal", "anomalous"], range=["#4c78a8", "#e45756"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            row=alt.Row("run:N", title=None, header=alt.Header(labelFontSize=11)),
        )
        .properties(height=110),
        width="stretch",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("ROC")
        curves = pd.concat(roc)
        diagonal = (
            alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]}))
            .mark_line(strokeDash=[4, 4], color="grey")
            .encode(x="fpr:Q", y="tpr:Q")
        )
        st.altair_chart(
            diagonal
            + alt.Chart(curves)
            .mark_line()
            .encode(
                x=alt.X("fpr:Q", title="false positive rate"),
                y=alt.Y("tpr:Q", title="true positive rate"),
                color=alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=1)),
                tooltip=["run", "fpr", "tpr", "threshold"],
            )
            .properties(height=320),
            width="stretch",
        )
    with right:
        st.subheader("Precision–recall")
        st.altair_chart(
            alt.Chart(pd.concat(pr))
            .mark_line()
            .encode(
                x=alt.X("recall:Q"),
                y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=1)),
                tooltip=["run", "recall", "precision", "threshold"],
            )
            .properties(height=320),
            width="stretch",
        )

    st.subheader("Per-frame localisation quality")
    st.caption(
        "Pixel AUROC of each *individual* anomalous frame, computed at dump time on the "
        "stored map. The pooled pixel AUROC in the leaderboard is an average over 1.1e10 "
        "pixels and cannot show that a method nails most frames and misses a few entirely."
    )
    localisation = pd.concat(
        f.assign(run=run_id) for run_id, f in frames.items() if "pixel_auroc" in f
    )
    localisation = localisation[(localisation["y"] == 1) & localisation["pixel_auroc"].notna()]
    if localisation.empty:
        st.info("No per-frame localisation numbers — the dumps were written without maps.")
        return
    st.altair_chart(
        alt.Chart(localisation)
        .mark_boxplot(extent="min-max")
        .encode(
            x=alt.X("condition:N", title=None),
            y=alt.Y("pixel_auroc:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=2)),
        )
        .properties(height=320),
        width="stretch",
    )


# ------------------------------------------------------------------ failure explorer


def operating_point(frame: pd.DataFrame) -> float:
    """Pick the threshold the failure lists are defined against."""
    mode = st.radio(
        "Operating point",
        ["target false-positive rate", "best F1", "manual percentile"],
        horizontal=True,
    )
    scores, labels = frame["score"].to_numpy(), frame["y"].to_numpy()
    if mode == "target false-positive rate":
        fpr = st.slider("Allowed FPR on normal frames", 0.01, 0.5, 0.05, 0.01)
        threshold = threshold_at_fpr(scores, labels, fpr)
        st.caption(
            "Set on the normal frames alone — the operating point the one-class splits' "
            "OK-only validation set exists to provide. (Here it is read off the test "
            "normals, which is a diagnostic, not a protocol.)"
        )
    elif mode == "best F1":
        threshold, f1 = best_f1_threshold(scores, labels)
        st.caption(f"F1-maximising cut: {f1:.3f}. An upper bound no deployment can tune to.")
    else:
        percentile = st.slider("Threshold at score percentile", 0.0, 100.0, 80.0, 0.5)
        threshold = float(np.percentile(scores, percentile))
    return float(threshold)


def apply_filters(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    c1, c2, c3, c4 = st.columns(4)
    conditions = sorted(frame["condition"].unique())
    cameras = sorted(frame["camera"].unique())
    classes = sorted(frame["defect_class"].unique())
    parts = sorted(frame["part_id"].unique())
    keep = frame[
        frame["condition"].isin(c1.multiselect("Condition", conditions, conditions, key=f"{key}c"))
        & frame["camera"].isin(c2.multiselect("Camera", cameras, cameras, key=f"{key}cam"))
        & frame["defect_class"].isin(
            c3.multiselect("Defect class", classes, classes, key=f"{key}d")
        )
        & frame["part_id"].isin(c4.multiselect("Part", parts, parts, key=f"{key}p"))
    ]
    return keep


def failure_subset(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """The rows of one failure mode, worst first."""
    if mode == "missed defects (FN)":
        return frame[frame["outcome"] == "FN"].sort_values("margin")
    if mode == "false alarms (FP)":
        return frame[frame["outcome"] == "FP"].sort_values("margin", ascending=False)
    if mode == "mislocalised hits":
        return frame[frame["mislocalised"]].sort_values("margin", ascending=False)
    if mode == "weak localisation":
        hits = frame[(frame["outcome"] == "TP") & frame["pixel_auroc"].notna()]
        return hits.sort_values("pixel_auroc")
    return frame.sort_values("score", ascending=False)


def show_frame(record: dict, run_list, options: dict) -> None:
    """One frame, one column per run, over the same image.

    What is drawn is governed entirely by ``options`` from :func:`viewer_options`, including
    which frames share a colour scale — a display choice that changes what the picture means,
    so it belongs beside the other display controls rather than as a checkbox of its own.
    """
    import json

    paths = lib.frame_paths(record, dataset_root)
    maps, records = {}, {}
    for run in run_list:
        frame = load_predictions(run)
        match = frame[frame["id"] == record["id"]]
        if match.empty:
            continue
        # The caller's record already carries the outcome and margin of the run it came
        # from; refetching would replace them with the un-thresholded row.
        row = record if run is run_list[0] else match.iloc[0].to_dict()
        records[run.id] = row
        maps[run.id] = _heatmap(str(run.predictions_dir), json.dumps(row, default=str))

    # Two maps on their own scales always look equally hot; one scale is the only way to see
    # that a method is uniformly unsure rather than confidently wrong. "the whole run" goes
    # further and makes frames comparable to each other, which is what it takes to see that a
    # defective passage is no hotter overall than a normal one.
    vmin = vmax = None
    scale = options.get("scale", "this frame")
    if scale == "the runs shown":
        values = [m for m in maps.values() if m is not None]
        if values:
            vmin = float(min(float(np.min(m)) for m in values))
            vmax = float(max(float(np.max(m)) for m in values))
    elif scale == "the whole run":
        spans = [lib.run_scale(load_predictions(run)) for run in run_list]
        spans = [span for span in spans if span is not None]
        if spans:
            vmin = min(span[0] for span in spans)
            vmax = max(span[1] for span in spans)

    columns = st.columns(len(run_list) or 1)
    for col, run in zip(columns, run_list, strict=False):
        row = records.get(run.id)
        with col:
            st.markdown(f"**{run.id}**")
            if row is None:
                st.caption("this run did not score this frame")
                continue
            peak = row.get("peak_yx")
            image = lib.compose(
                paths["image"],
                maps.get(run.id),
                truth_path=paths["anomaly"],
                object_path=paths["object"],
                alpha=options["alpha"],
                cmap=options["cmap"],
                vmin=vmin,
                vmax=vmax,
                show_truth=options["show_truth"],
                crop_to_object=options["crop"],
                peak=peak if options["show_peak"] and isinstance(peak, list) else None,
                width=options["width"],
                top_ratio=options.get("top"),
                inside_object_only=options.get("inside_only", False),
            )
            st.image(image, width="stretch")
            st.caption(
                f"score {row['score']:.4f} · percentile {row.get('percentile', float('nan')):.3f}"
                + (f" · {row['outcome']}" if "outcome" in row else "")
                + (
                    f" · frame pixel AUROC {fmt(row.get('pixel_auroc'))}"
                    if pd.notna(row.get("pixel_auroc"))
                    else ""
                )
                + (
                    f" · peak {'inside' if row.get('peak_in_gt') else 'outside'} GT"
                    if pd.notna(row.get("gt_px")) and row.get("gt_px")
                    else ""
                )
            )

    st.caption(
        f"`{record['id']}` — {record['condition']}, {record['passage_label']} part "
        f"{record['part_id']}, defect: {record.get('defect_class', '-')}. "
        "Green outline: ground truth. Cross: the map's hottest pixel."
    )
    bar = "cold → hot"
    if options.get("top"):
        bar += f" · showing the hottest {options['top']:.1%} of the object, rescaled from the cut"
    elif vmin is not None:
        bar += f" · {vmin:.3f} to {vmax:.3f}, shared by {scale}"
    else:
        bar += " · this frame's own range — not comparable between frames"
    st.image(lib.colorbar(cmap=options["cmap"]), caption=bar)


#: What fraction of the map to draw, and why anyone would want less than all of it. ``1 %``
#: is Dinomaly's ``top_ratio``, so at that setting the overlay is exactly the set its image
#: score averages.
TOP_RATIOS = {
    "all of it": None,
    "top 5%": 0.05,
    "top 1% — Dinomaly's score": 0.01,
    "top 0.5%": 0.005,
    "top 0.1%": 0.001,
}

#: Which frames share one colour scale. Per-frame stretching makes a normal part look
#: exactly as hot as a defective one, which is the comparison most people open this page to
#: make; the run-wide scale is read from the dump's stored per-frame extremes.
SCALES = ("this frame", "the runs shown", "the whole run")


def viewer_options(key: str) -> dict:
    with st.expander("Display", expanded=False):
        c1, c2, c3 = st.columns(3)
        options = {
            "alpha": c1.slider("Heatmap opacity", 0.0, 1.0, 0.65, 0.05, key=f"{key}a"),
            "cmap": c1.selectbox("Colour map", list(lib.COLORMAPS), key=f"{key}cm"),
            "top": TOP_RATIOS[c1.selectbox("Show", list(TOP_RATIOS), key=f"{key}top")],
            "width": c2.select_slider(
                "Width (px)", [320, 420, 520, 700, 900], value=520, key=f"{key}w"
            ),
            "crop": c2.checkbox("Crop to the object", True, key=f"{key}cr"),
            "inside_only": c2.checkbox(
                "Only inside the object",
                True,
                key=f"{key}io",
                help="Outside the Phase 1 crop window the map is a per-frame fill, not a "
                "measurement — and it is the region every metric already ignores.",
            ),
            "scale": c3.radio(
                "Colour scale shared by",
                SCALES,
                index=0,
                key=f"{key}sc",
                help="Per frame, every map is stretched to its own range, so a normal part "
                "looks as hot as a defective one. The stored maps are on a common scale, so "
                "'the whole run' compares frames and passages honestly.",
            ),
            "show_truth": c3.checkbox("Outline ground truth", True, key=f"{key}t"),
            "show_peak": c3.checkbox("Mark the map's peak", True, key=f"{key}pk"),
        }
    return options


def page_failures() -> None:
    st.header("Failure explorer")
    if not with_predictions:
        needs_dump()
        return

    c1, c2 = st.columns([2, 3])
    with c1:
        primary = select_run("Run to analyse", with_predictions, key="fail_primary")
    with c2:
        others = st.multiselect(
            "Compare heatmaps against",
            [r.id for r in with_predictions if r.id != primary.id],
            help="Shown side by side for whichever frame is selected below.",
        )
    run_list = [primary] + [by_id[o] for o in others]

    frame = load_predictions(primary)
    if frame.empty:
        st.info("This dump is empty.")
        return

    threshold = operating_point(frame)
    labelled = lib.label_outcomes(frame, threshold)
    counts = confusion(frame["score"], frame["y"], threshold)
    metric_row(
        {
            "threshold": f"{threshold:.4f}",
            "missed (FN)": counts["fn"],
            "false alarms (FP)": counts["fp"],
            "recall": f"{counts['tpr']:.3f}",
            "precision": f"{counts['precision']:.3f}",
            "F1": f"{counts['f1']:.3f}",
        }
    )

    mode = st.selectbox("Failure mode", list(FAILURE_MODES))
    st.caption(FAILURE_MODES[mode])
    if mode == "mislocalised hits":
        tolerance = st.slider(
            "How far the peak may sit from the defect (in object widths)",
            0.0,
            0.5,
            lib.DEFAULT_LOCALISATION_TOLERANCE,
            0.01,
        )
        labelled = lib.label_outcomes(frame, threshold, tolerance)
        st.caption(
            "At 0 this asks the hottest *pixel* to land inside a defect a few pixels wide, "
            "which counts near misses as failures; the default of 0.1 object widths is "
            "about one defect away."
        )
    filtered = apply_filters(labelled, key="fail")
    subset = failure_subset(filtered, mode)

    if subset.empty:
        st.success("No frames of this kind under the current threshold and filters.")
        return

    st.markdown(f"**{len(subset)} frames** — click a row to open it.")
    columns = [
        "id",
        "condition",
        "camera",
        "part_id",
        "defect_class",
        "score",
        "margin",
        "outcome",
        "pixel_auroc",
        "peak_in_gt",
        "peak_distance_rel",
        "gt_px",
    ]
    columns = [c for c in columns if c in subset.columns]
    event = st.dataframe(
        subset[columns].head(400),
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "score": st.column_config.NumberColumn(format="%.4f"),
            "margin": st.column_config.NumberColumn(format="%+.4f"),
            "pixel_auroc": st.column_config.NumberColumn(format="%.3f"),
            "peak_distance_rel": st.column_config.NumberColumn(
                "peak distance", format="%.2f", help="object widths from the ground truth"
            ),
        },
        key="failure_table",
    )

    rows = event.selection.rows if event and event.selection else []
    index = rows[0] if rows else 0
    record = subset.head(400).iloc[index].to_dict()
    options = viewer_options("fail")
    show_frame(record, run_list, options)

    with st.expander("Where these failures are concentrated"):
        pivot = (
            failure_subset(labelled, mode)
            .groupby(["condition", "camera"])
            .size()
            .rename("frames")
            .reset_index()
        )
        st.altair_chart(
            alt.Chart(pivot)
            .mark_rect()
            .encode(
                x=alt.X("camera:N", title=None),
                y=alt.Y("condition:N", title=None),
                color=alt.Color("frames:Q", scale=alt.Scale(scheme="reds")),
                tooltip=["condition", "camera", "frames"],
            )
            .properties(height=200),
            width="stretch",
        )
        st.caption(
            "Counts, not rates — a condition with more frames contributes more. Use the "
            "Breakdowns page for the per-condition AUROC."
        )


# ------------------------------------------------------------------ passage timeline


def page_timeline() -> None:
    st.header("Passage timeline")
    st.caption(
        "A passage is one object crossing the belt, and its score is pooled over frames. "
        "This is the sequence behind that pooling: where in the crossing the defect "
        "becomes visible, and whether the method follows it."
    )
    if not with_predictions:
        needs_dump()
        return

    chosen = st.multiselect(
        "Runs", [r.id for r in with_predictions], default=[with_predictions[0].id]
    )
    if not chosen:
        return
    selected = [by_id[c] for c in chosen]

    frames = {run.id: load_predictions(run) for run in selected}
    frames = {k: v for k, v in frames.items() if not v.empty}
    if not frames:
        st.info("The selected dumps are empty.")
        return

    passages = sorted({p for f in frames.values() for p in f["passage"].unique()})
    nok = [p for p in passages if "/NOK/" in p]
    passage = st.selectbox("Passage", passages, index=passages.index(nok[0]) if nok else 0)

    rows = []
    for run_id, frame in frames.items():
        subset = frame[frame["passage"] == passage]
        if not subset.empty:
            rows.append(subset.assign(run=run_id, rank=subset["score"].rank(pct=True)))
    if not rows:
        st.info("No run scored that passage.")
        return
    timeline = pd.concat(rows)

    normalise_scores = st.checkbox(
        "Rank-normalise scores within each run",
        value=len(chosen) > 1,
        help="Different methods live on different scales; ranks put them on one axis.",
    )
    y_field = "rank" if normalise_scores else "score"

    shared_encoding = {
        "x": alt.X("frame_index:Q", title="PTP frame index (shared by all three cameras)"),
        "y": alt.Y(f"{y_field}:Q", title=y_field),
        "color": alt.Color("run:N", legend=alt.Legend(orient="bottom", columns=2)),
    }
    lines = alt.Chart().mark_line().encode(**shared_encoding)
    # Ground-truth frames marked on the same line, rather than in a second chart: the
    # question is whether the score rises *where* the defect is visible.
    tooltip = ["run", "camera", "frame_index", "score"]
    tooltip += [c for c in ("gt_px", "pixel_auroc") if c in timeline.columns]
    positives = (
        alt.Chart()
        .mark_point(size=45, filled=True, opacity=0.85)
        .encode(**shared_encoding, tooltip=tooltip)
        .transform_filter(alt.datum.y == 1)
    )
    st.altair_chart(
        alt.layer(lines, positives, data=timeline)
        .properties(height=190)
        .facet(row=alt.Row("camera:N", title=None)),
        width="stretch",
    )
    st.caption(
        "Filled points are frames whose ground truth is non-empty. A NOK passage whose "
        "points sit no higher than the line around them is the dataset's defining "
        "difficulty: the defect is there, facing the wrong way."
    )

    camera = st.selectbox("Camera", sorted(timeline["camera"].unique()))
    per_camera = timeline[(timeline["camera"] == camera) & (timeline["run"] == chosen[0])]
    per_camera = per_camera.sort_values("frame_index")
    if per_camera.empty:
        return
    indices = per_camera["frame_index"].tolist()
    index = st.select_slider("Frame", options=indices, value=indices[len(indices) // 2])
    record = per_camera[per_camera["frame_index"] == index].iloc[0].to_dict()
    options = viewer_options("timeline")
    show_frame(record, selected, options)


# ----------------------------------------------------------------- segmenter errors


@st.cache_data(show_spinner="Loading segmentation…")
def _segmentation(directory: str, _stamp: float) -> pd.DataFrame:
    return lib.segmentation_frame(directory)


@st.cache_data(show_spinner=False, max_entries=96)
def _segmentation_overlay(image, predicted, reference, alpha, width, crop):
    return lib.segmentation_overlay(
        image, predicted, reference, alpha=alpha, width=width, crop=crop
    )


def _move_frame(indices: list[int], targets: list[int], step: int) -> None:
    """Button callback: the next / previous of ``targets`` from the slider's frame."""
    current = st.session_state.get("seg_frame", indices[0])
    if step > 0:
        later = [i for i in targets if i > current]
        st.session_state["seg_frame"] = later[0] if later else current
    else:
        earlier = [i for i in targets if i < current]
        st.session_state["seg_frame"] = earlier[-1] if earlier else current


def page_segmenter() -> None:
    st.header("Segmenter errors")
    st.caption(
        "Phase 2's segmenter, frame by frame, against the reference object mask. Pick an "
        "error to open its passage: the three cameras at the same PTP instant, and a slider "
        "through the crossing. Every split shares one test set, so the segmenters of "
        "different splits fail on the same frames and can be compared directly."
    )
    dumps = lib.discover_segmenter_dumps(SEGMENTER_ROOTS)
    if chosen_split != "(all)":
        dumps = [d for d in dumps if d.split == chosen_split]
    if not dumps:
        st.warning(
            "No per-frame segmentation dump in this selection. Write one for every trained "
            "segmenter with:\n\n```\nuv run python scripts/dump_segmentation.py\n```"
        )
        return
    ids = [d.id for d in dumps]
    dump = dumps[ids.index(st.selectbox("Segmenter", ids, key="seg_dump"))]
    records = dump.directory / "segmentation.jsonl"
    frame = _segmentation(str(dump.directory), _stamp_of([records]))
    if frame.empty:
        st.info("This dump is empty.")
        return

    c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
    threshold = c1.slider("Low IoU below", 0.0, 1.0, 0.8, 0.05, key="seg_threshold")
    conditions = sorted(frame["condition"].unique())
    cameras = sorted(frame["camera"].unique())
    keep_conditions = c2.multiselect("Condition", conditions, conditions, key="seg_cond")
    keep_cameras = c3.multiselect("Camera", cameras, cameras, key="seg_cam")
    kinds = c4.multiselect(
        "Error kinds", lib.SEGMENTATION_ERRORS, list(lib.SEGMENTATION_ERRORS), key="seg_kinds"
    )
    labelled = lib.label_segmentation_errors(frame, threshold)
    filtered = labelled[
        labelled["condition"].isin(keep_conditions) & labelled["camera"].isin(keep_cameras)
    ]
    errors = lib.segmentation_errors(filtered, kinds)

    union = filtered["union"].sum()
    metric_row(
        {
            "frames": len(filtered),
            "pooled IoU": fmt(filtered["intersection"].sum() / union if union else None),
            "missed object": int((filtered["error"] == "missed object").sum()),
            "phantom object": int((filtered["error"] == "phantom object").sum()),
            f"IoU < {threshold:.2f}": int((filtered["error"] == "low IoU").sum()),
            "passages affected": errors["passage"].nunique(),
        }
    )

    by_frame, by_passage = st.tabs(["Error frames", "Passages"])
    pick = None
    with by_frame:
        if errors.empty:
            st.success("No error frames under these filters.")
        else:
            columns = [
                "error",
                "iou",
                "condition",
                "camera",
                "frame_index",
                "passage",
                "missed_px",
                "extra_px",
                "centroid_shift_rel",
            ]
            shown = errors.head(500)
            event = st.dataframe(
                shown[columns],
                width="stretch",
                hide_index=True,
                height=260,
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "iou": st.column_config.NumberColumn(format="%.3f"),
                    "centroid_shift_rel": st.column_config.NumberColumn(
                        "crop shift",
                        format="%.2f",
                        help="distance between the predicted and reference centroids, in "
                        "object sizes — how far the Phase 2 crop moved",
                    ),
                },
                key="seg_frame_table",
            )
            if event and event.selection and event.selection.rows:
                row = shown.iloc[event.selection.rows[0]]
                pick = ("frame", row["passage"], int(row["frame_index"]))
    with by_passage:
        passages = lib.passage_error_table(
            filtered.assign(error=filtered["error"].where(filtered["error"].isin(kinds), "ok"))
        )
        event = st.dataframe(
            passages,
            width="stretch",
            hide_index=True,
            height=260,
            on_select="rerun",
            selection_mode="single-row",
            column_config={"worst_iou": st.column_config.NumberColumn(format="%.3f")},
            key="seg_passage_table",
        )
        if event and event.selection and event.selection.rows:
            passage_key = passages.iloc[event.selection.rows[0]]["passage"]
            first = errors[errors["passage"] == passage_key]["frame_index"]
            pick = ("passage", passage_key, int(first.min()) if not first.empty else None)

    # A new pick in either table moves the viewer; otherwise the slider and buttons own it.
    if pick is not None and st.session_state.get("seg_last_pick") != pick:
        st.session_state["seg_last_pick"] = pick
        st.session_state["seg_passage"] = pick[1]
        if pick[2] is not None:
            st.session_state["seg_frame"] = pick[2]

    st.subheader("Passage")
    error_counts = errors.groupby("passage").size()
    all_passages = sorted(labelled["passage"].unique(), key=lambda p: (-error_counts.get(p, 0), p))
    if st.session_state.get("seg_passage") not in all_passages:
        st.session_state["seg_passage"] = all_passages[0]
    passage = st.selectbox(
        "Passage",
        all_passages,
        key="seg_passage",
        format_func=lambda p: f"{p} · {error_counts.get(p, 0)} error frames",
    )
    rows = labelled[labelled["passage"] == passage]
    indices = sorted(int(i) for i in rows["frame_index"].unique())
    error_indices = sorted(
        int(i) for i in errors.loc[errors["passage"] == passage, "frame_index"].unique()
    )
    if st.session_state.get("seg_frame") not in indices:
        st.session_state["seg_frame"] = error_indices[0] if error_indices else indices[0]

    b1, b2, b3, b4 = st.columns(4)
    b1.button("◀ previous error", on_click=_move_frame, args=(indices, error_indices, -1))
    b2.button("◀ previous frame", on_click=_move_frame, args=(indices, indices, -1))
    b3.button("next frame ▶", on_click=_move_frame, args=(indices, indices, 1))
    b4.button("next error ▶", on_click=_move_frame, args=(indices, error_indices, 1))
    index = st.select_slider(
        "Frame (PTP index — the same instant on all three cameras)",
        options=indices,
        key="seg_frame",
    )

    timeline = rows.dropna(subset=["iou"])
    marks = rows[rows["error"].isin(kinds)].assign(iou=lambda f: f["iou"].fillna(0))
    base = alt.Chart(timeline).encode(
        x=alt.X("frame_index:Q", title="PTP frame index", scale=alt.Scale(nice=False)),
        y=alt.Y("iou:Q", scale=alt.Scale(domain=[0, 1]), title="IoU"),
        color=alt.Color("camera:N", legend=alt.Legend(orient="bottom")),
    )
    layers = [
        base.mark_line(point=True).encode(tooltip=["camera", "frame_index", "iou", "error"]),
        alt.Chart(marks)
        .mark_point(size=160, shape="diamond", filled=False, strokeWidth=2)
        .encode(
            x="frame_index:Q",
            y="iou:Q",
            color="camera:N",
            tooltip=["camera", "frame_index", "iou", "error"],
        ),
        alt.Chart(pd.DataFrame({"y": [threshold]}))
        .mark_rule(strokeDash=[4, 4], color="grey")
        .encode(y="y:Q"),
        alt.Chart(pd.DataFrame({"x": [index]})).mark_rule(color="orange").encode(x="x:Q"),
    ]
    st.altair_chart(alt.layer(*layers).properties(height=200), width="stretch")
    st.caption(
        "Diamonds: error frames. Dashed: the low-IoU threshold. Orange: the frame shown below. "
        "A missed or phantom object sits at IoU 0."
    )

    with st.expander("Display", expanded=False):
        d1, d2, d3 = st.columns(3)
        alpha = d1.slider("Fill opacity", 0.0, 1.0, 0.5, 0.05, key="seg_alpha")
        width = d2.select_slider("Width (px)", [320, 420, 520, 700], value=520, key="seg_w")
        crop = d3.checkbox("Zoom on the masks", False, key="seg_crop")

    columns = st.columns(len(cameras))
    for column, camera in zip(columns, cameras, strict=True):
        with column:
            st.markdown(f"**{camera}**")
            match = rows[(rows["camera"] == camera) & (rows["frame_index"] == index)]
            if match.empty:
                st.info("Not in this camera's recorded range at this instant.")
                continue
            record = match.iloc[0].to_dict()
            paths = lib.frame_paths(record, dataset_root)
            st.image(
                _segmentation_overlay(
                    str(paths["image"]),
                    str(dump.directory / record["mask"]),
                    str(paths["object"]),
                    alpha,
                    width,
                    crop,
                ),
                width="stretch",
            )
            verdict = record["error"]
            colour = "green" if verdict == "ok" else "red"
            shift = record.get("centroid_shift_rel")
            st.caption(
                f":{colour}[**{verdict}**] · IoU {fmt(record['iou'])} · "
                f"in view {'yes' if record['object_in_view'] else 'no'} / predicted "
                f"{'yes' if record['predicted_present'] else 'no'} · missed "
                f"{record['missed_px']} px · extra {record['extra_px']} px"
                + (f" · crop shift {shift:.2f}" if pd.notna(shift) else "")
            )

    colours = lib.SEGMENTATION_COLOURS
    st.markdown(
        " ".join(
            f"<span style='background:rgb{colours[k]};padding:2px 8px;margin:2px;"
            f"border-radius:3px;color:#000'>{label}</span>"
            for k, label in (
                ("agreed", "both"),
                ("missed", "missed (reference only)"),
                ("extra", "extra (prediction only)"),
            )
        )
        + " · white outline: reference mask",
        unsafe_allow_html=True,
    )


PAGES = {
    "Leaderboard": page_leaderboard,
    "Breakdowns": page_breakdowns,
    "Scores & ROC": page_scores,
    "Failure explorer": page_failures,
    "Passage timeline": page_timeline,
    "Segmenter errors": page_segmenter,
}
PAGES[page]()
