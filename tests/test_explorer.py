"""The results explorer: run discovery, the tables behind the charts, and the app itself."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

import explorer_lib as lib  # noqa: E402

from conveyorad.baselines import Oracle  # noqa: E402
from conveyorad.evaluate import evaluate  # noqa: E402
from conveyorad.predictions import PredictionWriter  # noqa: E402


@pytest.fixture(scope="module")
def run_tree(toy_split, tmp_path_factory, tiny_dataset):
    """Two runs of the same split under one root — the minimum a comparison needs."""
    root, _ = tiny_dataset
    runs = tmp_path_factory.mktemp("runs")
    for name, noise in (("oracle", 0.0), ("noisy", 0.6)):
        directory = runs / name / "toy" / "fused"
        directory.mkdir(parents=True)
        writer = PredictionWriter(
            directory / "predictions", map_size=32, dataset_root=root, meta={"method": name}
        )
        result = evaluate(toy_split, Oracle(noise=noise), phase=1, recorder=writer, progress=False)
        writer.close()
        (directory / "result.json").write_text(result.to_json())
        (directory / "result.md").write_text(result.to_markdown())
    return runs, root


def test_discovers_runs_from_their_paths(run_tree):
    runs, _ = run_tree
    found = {r.id: r for r in lib.discover_runs([runs])}
    assert set(found) == {f"{runs.name}/oracle/toy/fused", f"{runs.name}/noisy/toy/fused"}
    run = found[f"{runs.name}/oracle/toy/fused"]
    assert (run.method, run.split, run.protocol, run.unit) == ("oracle", "toy", "fused", "fused")
    assert run.has_predictions


def test_a_missing_run_root_is_not_an_error(run_tree, tmp_path):
    runs, _ = run_tree
    assert lib.discover_runs([runs, tmp_path / "nope"])


def test_headline_table_ranks_the_oracle_first(run_tree):
    runs, _ = run_tree
    table = lib.headline_table(lib.discover_runs([runs]))
    table = table.sort_values("frame_auroc", ascending=False)
    assert table.iloc[0]["method"] == "oracle"
    assert table.iloc[0]["frame_auroc"] == pytest.approx(1.0)
    assert table["predictions"].all()


def test_breakdown_and_unit_tables_are_tidy(run_tree):
    runs, _ = run_tree
    found = lib.discover_runs([runs])
    conditions = lib.breakdown_table(found, "condition (frame)")
    assert set(conditions.columns) >= {"run", "group", "metric", "value"}
    assert set(conditions["metric"]) == {"auroc", "ap"}
    assert "nominal" in set(conditions["group"])

    units = lib.unit_table(found)
    assert set(units["eval_unit"]) == {"frame", "view", "passage"}


def test_predictions_frame_adds_the_columns_the_pages_filter_on(run_tree):
    runs, _ = run_tree
    run = next(r for r in lib.discover_runs([runs]) if r.method == "oracle")
    frame = lib.predictions_frame(run.predictions_dir)
    assert {"defect_class", "percentile", "peak_in_gt", "pixel_auroc"} <= set(frame.columns)
    assert frame["percentile"].between(0, 1).all()
    assert set(frame["camera"]) == {"camera_0", "camera_1", "camera_2"}


def test_label_outcomes_names_the_four_quadrants(run_tree):
    runs, _ = run_tree
    run = next(r for r in lib.discover_runs([runs]) if r.method == "noisy")
    frame = lib.predictions_frame(run.predictions_dir)
    labelled = lib.label_outcomes(frame, float(frame["score"].median()))
    assert set(labelled["outcome"]) <= {"TP", "FP", "FN", "TN"}
    assert (labelled.loc[labelled["outcome"] == "FN", "margin"] < 0).all()
    assert (labelled.loc[labelled["outcome"] == "FP", "margin"] >= 0).all()


def test_roc_and_pr_are_monotone_and_end_where_they_should():
    scores = np.array([0.1, 0.2, 0.7, 0.9, 0.95])
    labels = np.array([0, 0, 1, 0, 1])
    roc = lib.roc_points(scores, labels)
    assert roc["fpr"].is_monotonic_increasing and roc["tpr"].is_monotonic_increasing
    assert roc.iloc[-1][["fpr", "tpr"]].tolist() == [1.0, 1.0]
    assert lib.pr_points(scores, labels)["recall"].iloc[-1] == pytest.approx(1.0)


def test_roc_of_a_single_class_is_empty_rather_than_wrong():
    empty = lib.roc_points(np.array([0.1, 0.2]), np.array([0, 0]))
    assert empty.empty


# ------------------------------------------------------------------------ drawing


def test_colorize_spans_the_map_and_stays_in_range():
    values = np.linspace(0, 1, 64).reshape(8, 8)
    rgb = lib.colorize(values)
    assert rgb.shape == (8, 8, 3) and rgb.dtype == np.uint8
    assert rgb[0, 0].sum() < rgb[-1, -1].sum()  # dark at the cold end


def test_normalise_handles_a_constant_map():
    assert lib.normalise(np.full((4, 4), 3.0)).max() == 0.0


def test_shared_limits_make_two_maps_comparable():
    weak = np.linspace(0, 0.1, 16).reshape(4, 4)
    strong = np.linspace(0, 1.0, 16).reshape(4, 4)
    assert lib.normalise(weak).max() == lib.normalise(strong).max()  # each on its own scale
    assert lib.normalise(weak, 0.0, 1.0).max() < lib.normalise(strong, 0.0, 1.0).max()


def test_mask_outline_is_a_boundary_not_a_fill():
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    outline = lib.mask_outline(mask, width=1)
    assert not (outline & mask).any()
    assert outline.sum() < mask.sum()


def test_bbox_pads_around_the_object():
    mask = np.zeros((20, 20), bool)
    mask[8:12, 8:12] = True
    left, top, right, bottom = lib.bbox_of(mask, pad=0.5)
    assert left < 8 and top < 8 and right > 12 and bottom > 12
    assert lib.bbox_of(np.zeros((5, 5), bool)) is None


def test_compose_draws_a_frame_with_its_map(run_tree):
    runs, root = run_tree
    run = next(r for r in lib.discover_runs([runs]) if r.method == "oracle")
    frame = lib.predictions_frame(run.predictions_dir)
    record = frame[frame["y"] == 1].iloc[0].to_dict()
    paths = lib.frame_paths(record, root)
    amap = lib.heatmap_for(run.predictions_dir, record)
    image = lib.compose(
        paths["image"],
        amap,
        truth_path=paths["anomaly"],
        object_path=paths["object"],
        crop_to_object=True,
        peak=record["peak_yx"],
        width=64,
    )
    assert image.width <= 64 and image.mode == "RGB"
    # The ground-truth outline is drawn in a green no camera produced.
    assert (np.asarray(image)[:, :, 1].astype(int) - np.asarray(image)[:, :, 0]).max() > 60


# ---------------------------------------------------------------------------- app


@pytest.mark.parametrize(
    "page", ["Leaderboard", "Breakdowns", "Scores & ROC", "Failure explorer", "Passage timeline"]
)
def test_every_page_runs_without_an_exception(run_tree, monkeypatch, page):
    from streamlit.testing.v1 import AppTest

    runs, root = run_tree
    monkeypatch.setenv("CONVEYORAD_RUNS", str(runs))
    monkeypatch.setenv("CONVEYORAD_ROOT", str(root))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    assert app.header[0].value == page


def test_every_failure_mode_renders(run_tree, monkeypatch):
    """Each mode is its own branch — one of them once shipped a NameError past this file."""
    from streamlit.testing.v1 import AppTest

    runs, root = run_tree
    monkeypatch.setenv("CONVEYORAD_RUNS", str(runs))
    monkeypatch.setenv("CONVEYORAD_ROOT", str(root))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("Failure explorer").run()
    assert not app.exception, app.exception

    picker = next(s for s in app.selectbox if s.label == "Failure mode")
    for mode in list(picker.options):
        next(s for s in app.selectbox if s.label == "Failure mode").set_value(mode).run()
        assert not app.exception, f"{mode}: {app.exception}"
        # Whatever the mode, the viewer below the table still draws a frame.
        assert sum(e.type == "image" for e in app.main) >= 1 or app.success


def test_localisation_tolerance_only_loosens(run_tree):
    """A larger tolerance can only shrink the mislocalised set, never grow it."""
    runs, _ = run_tree
    run = next(r for r in lib.discover_runs([runs]) if r.method == "noisy")
    frame = lib.predictions_frame(run.predictions_dir)
    threshold = float(frame["score"].median())
    counts = [
        lib.label_outcomes(frame, threshold, tolerance)["mislocalised"].sum()
        for tolerance in (0.0, 0.1, 0.5, 10.0)
    ]
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] == 0  # nothing is a full ten object widths away


def test_the_pages_that_need_a_dump_say_so(toy_split, tmp_path, monkeypatch):
    """A run with metrics but no dump must still be browsable, with a clear pointer."""
    from streamlit.testing.v1 import AppTest

    directory = tmp_path / "runs" / "metrics_only" / "toy" / "fused"
    directory.mkdir(parents=True)
    result = evaluate(toy_split, Oracle(with_maps=False), phase=1, progress=False)
    (directory / "result.json").write_text(result.to_json())

    monkeypatch.setenv("CONVEYORAD_RUNS", str(tmp_path / "runs"))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("Failure explorer").run()
    assert not app.exception, app.exception
    assert any("dump_predictions" in w.value for w in app.warning)


def test_no_runs_at_all_is_an_error_not_a_crash(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CONVEYORAD_RUNS", str(tmp_path / "empty"))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert any("No runs found" in e.value for e in app.error)


def test_run_directory_without_a_result_json_is_still_discovered(run_tree, tmp_path):
    """A dump written before the metrics finished should not vanish from the picker."""
    orphan = tmp_path / "orphan" / "method" / "toy" / "fused" / "predictions"
    orphan.mkdir(parents=True)
    (orphan / "predictions.jsonl").write_text(json.dumps({"id": "x", "score": 1.0}) + "\n")
    found = {r.id for r in lib.discover_runs([tmp_path / "orphan"])}
    assert found == {"orphan/method/toy/fused"}


def test_heat_style_shades_only_the_numeric_subset():
    """Table shading is hand-rolled, so that the viz extra need not pull in matplotlib."""
    import pandas as pd

    frame = pd.DataFrame({"auroc": [0.5, 1.0, None], "name": ["a", "b", "c"]})
    styles = lib.heat_style(frame, 0.5, 1.0, "blues", subset=["auroc"])
    assert styles["name"].eq("").all()
    assert styles["auroc"].iloc[2] == ""  # NaN is left unshaded rather than clamped
    assert "rgb(" in styles["auroc"].iloc[0] and "rgb(" in styles["auroc"].iloc[1]
    assert styles["auroc"].iloc[0] != styles["auroc"].iloc[1]


# ----------------------------------------------------------------- segmenter errors


@pytest.fixture(scope="module")
def segmenter_tree(toy_split, tmp_path_factory, tiny_dataset):
    """A segmentation dump with one frame of each error kind, and correct frames otherwise."""
    from conveyorad.evaluate import stream
    from conveyorad.segmentation import (
        Segmentation,
        SegmentationWriter,
        frames_dirname,
        load_reference_mask,
    )

    root, _ = tiny_dataset
    segmenters = tmp_path_factory.mktemp("segmenters")
    writer = SegmentationWriter(
        segmenters / "toy" / "ok" / frames_dirname("test"), dataset_root=root
    )
    for i, (passage, camera, _view, frame) in enumerate(stream(toy_split, "test")):
        reference = load_reference_mask(frame)
        if i == 0:  # missed object
            prediction = Segmentation(np.zeros_like(reference), present=False)
        elif i == 1:  # the right object, half of it
            half = reference.copy()
            half[:, : half.shape[1] // 2 + 4] = False
            prediction = Segmentation(half, present=True)
        else:
            prediction = Segmentation(reference, present=bool(reference.any()))
        writer.add(passage, camera, frame, prediction, reference)
    writer.close()
    return segmenters, root


def test_segmentation_errors_are_named_and_ranked(segmenter_tree):
    segmenters, _ = segmenter_tree
    (dump,) = lib.discover_segmenter_dumps([segmenters])
    assert (dump.split, dump.variant, dump.partition) == ("toy", "ok", "test")
    frame = lib.label_segmentation_errors(lib.segmentation_frame(dump.directory), 0.8)
    assert set(frame["error"]) == {"missed object", "low IoU", "ok"}
    errors = lib.segmentation_errors(frame, lib.SEGMENTATION_ERRORS)
    assert errors["error"].tolist() == ["missed object", "low IoU"]
    missed = errors.iloc[0]
    assert missed["iou"] == 0 and missed["missed_px"] == missed["reference_px"]
    # The pooled counts add up the way SegmentationMetrics pools them.
    assert frame["intersection"].sum() < frame["union"].sum()

    table = lib.passage_error_table(frame)
    assert table.iloc[0]["errors"] == 2 and table["errors"].sum() == 2


def test_segmentation_overlay_colours_missed_and_agreed_pixels(segmenter_tree):
    segmenters, root = segmenter_tree
    (dump,) = lib.discover_segmenter_dumps([segmenters])
    frame = lib.label_segmentation_errors(lib.segmentation_frame(dump.directory), 0.8)
    record = frame[frame["error"] == "low IoU"].iloc[0].to_dict()
    paths = lib.frame_paths(record, root)
    image = np.asarray(
        lib.segmentation_overlay(
            paths["image"], dump.directory / record["mask"], paths["object"], alpha=1.0, width=64
        )
    )
    colours = {tuple(int(v) for v in px) for px in image.reshape(-1, 3)}
    assert lib.SEGMENTATION_COLOURS["missed"] in colours
    assert lib.SEGMENTATION_COLOURS["agreed"] in colours


def test_segmenter_page_opens_a_passage_on_all_three_cameras(run_tree, segmenter_tree, monkeypatch):
    from streamlit.testing.v1 import AppTest

    runs, root = run_tree
    segmenters, _ = segmenter_tree
    monkeypatch.setenv("CONVEYORAD_RUNS", str(runs))
    monkeypatch.setenv("CONVEYORAD_ROOT", str(root))
    monkeypatch.setenv("CONVEYORAD_SEGMENTERS", str(segmenters))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("Segmenter errors").run()
    assert not app.exception, app.exception
    assert app.header[0].value == "Segmenter errors"
    assert sum(e.type == "imgs" or e.type == "image" for e in app.main) >= 1

    for label in ("next frame ▶", "next error ▶", "◀ previous error"):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception, f"{label}: {app.exception}"


def test_segmenter_page_without_a_dump_says_how_to_write_one(run_tree, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    runs, _ = run_tree
    monkeypatch.setenv("CONVEYORAD_RUNS", str(runs))
    monkeypatch.setenv("CONVEYORAD_SEGMENTERS", str(tmp_path / "none"))
    app = AppTest.from_file(str(APP_DIR / "results_explorer.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value("Segmenter errors").run()
    assert not app.exception, app.exception
    assert any("dump_segmentation" in w.value for w in app.warning)


def test_heat_style_clamps_outside_its_range():
    import pandas as pd

    inside = lib.heat_style(pd.DataFrame({"v": [1.0]}), 0.5, 1.0)
    beyond = lib.heat_style(pd.DataFrame({"v": [7.0]}), 0.5, 1.0)
    assert inside.iloc[0, 0] == beyond.iloc[0, 0]
