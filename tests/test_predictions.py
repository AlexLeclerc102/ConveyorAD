"""The per-frame dump: what it stores, and that the metrics are unmoved by storing it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conveyorad.baselines import Chance, Oracle
from conveyorad.evaluate import evaluate
from conveyorad.predictions import (
    PREDICTIONS_DIRNAME,
    PredictionWriter,
    best_f1_threshold,
    confusion,
    load_frame,
    map_diagnostics,
    predictions_dirname,
    read_meta,
    read_records,
    threshold_at_fpr,
)


@pytest.fixture
def oracle_dump(toy_split, tmp_path):
    out = tmp_path / "predictions"
    writer = PredictionWriter(out, map_size=32, meta={"method": "oracle"})
    result = evaluate(toy_split, Oracle(noise=0.3), phase=1, recorder=writer, progress=False)
    writer.close(headline=result.headline)
    return out, result


def test_records_every_scored_frame(oracle_dump):
    out, result = oracle_dump
    records = list(read_records(out))
    assert len(records) == result.n_frames
    assert read_meta(out)["n_records"] == result.n_frames
    assert {r["camera"] for r in records} == {"camera_0", "camera_1", "camera_2"}


def test_recording_does_not_change_the_metrics(toy_split, tmp_path):
    """The recorder is a tap, not a fork: the same run must score the same either way."""
    plain = evaluate(toy_split, Oracle(noise=0.3), phase=1, progress=False)
    writer = PredictionWriter(tmp_path / "p", map_size=32)
    recorded = evaluate(toy_split, Oracle(noise=0.3), phase=1, recorder=writer, progress=False)
    writer.close()
    assert plain.as_dict() == recorded.as_dict()


def test_scores_and_labels_survive_the_round_trip(oracle_dump, toy_split):
    out, _ = oracle_dump
    records = {r["id"]: r for r in read_records(out)}
    oracle = Oracle(noise=0.3)
    for passage, camera, view, _ in toy_split.views("test"):
        for frame in view.frames:
            key = f"{passage.key}/{camera}/{frame.stem}"
            if key not in records:  # phase 1 drops frames with no object
                continue
            assert records[key]["score"] == pytest.approx(oracle(frame).score)


def test_stored_maps_are_recoverable_to_the_quantisation_step(toy_split, tmp_path):
    out = tmp_path / "p"
    writer = PredictionWriter(out, map_size=64)
    evaluate(toy_split, Oracle(), phase=1, recorder=writer, progress=False)
    writer.close()

    positives = [r for r in read_records(out) if r.get("gt_px")]
    assert positives, "the toy split must contain frames with ground truth"
    for record in positives:
        stored = load_frame(out, record)
        span = record["map_vmax"] - record["map_vmin"]
        assert stored.max() == pytest.approx(record["map_vmax"], abs=span / 255 + 1e-6)
        # An oracle's map *is* the ground truth, so its peak has to be inside it.
        assert record["peak_in_gt"] is True
        assert record["pixel_auroc"] == pytest.approx(1.0, abs=1e-6)


def test_image_paths_are_relative_to_the_dataset_root(toy_split, tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    out = tmp_path / "p"
    writer = PredictionWriter(out, map_size=32, store_maps=False, dataset_root=root)
    evaluate(toy_split, Chance(), phase=1, recorder=writer, progress=False)
    writer.close()
    for record in read_records(out):
        assert not record["image"].startswith("/")
        assert (root / record["image"]).exists()
        assert record["has_map"] is False


def test_unseen_defect_frames_are_recorded_but_flagged(toy_split, tmp_path):
    """They leave the metrics under ``exclude_unseen_defects``; the dump keeps them anyway.

    A failure analysis has to be able to look at exactly the frames the sensitivity check
    removed — that is what makes it a check rather than an assertion.
    """
    out = tmp_path / "p"
    writer = PredictionWriter(out, map_size=32, store_maps=False)
    result = evaluate(
        toy_split, Oracle(), phase=1, recorder=writer, exclude_unseen_defects=True, progress=False
    )
    writer.close()
    records = list(read_records(out))
    flagged = [r for r in records if r["unseen_defect"]]
    assert flagged, "the toy split has a blind camera, so unseen-defect frames must exist"
    assert all(r["y"] == 0 and r["passage_y"] == 1 for r in flagged)
    counted = result.frame["all"].n_normal + result.frame["all"].n_anomalous
    assert len(records) - len(flagged) == counted


def test_defect_classes_reach_the_dump(oracle_dump):
    out, _ = oracle_dump
    classes = {c for r in read_records(out) for c in r["defect_classes"]}
    assert classes == {"missing_screw", "ink_mark"}
    assert all(not r["defect_classes"] for r in read_records(out) if r["y"] == 0)


# ------------------------------------------------------------------- diagnostics


def test_map_diagnostics_separate_a_miss_from_a_mislocalisation():
    truth = np.zeros((10, 10), bool)
    truth[2:4, 2:4] = True

    on_target = np.zeros((10, 10), np.float32)
    on_target[2:4, 2:4] = 1.0
    hit = map_diagnostics(on_target, truth)
    assert hit["peak_in_gt"] is True
    assert hit["pixel_auroc"] == pytest.approx(1.0)

    elsewhere = np.zeros((10, 10), np.float32)
    elsewhere[8:10, 8:10] = 1.0
    missed = map_diagnostics(elsewhere, truth)
    assert missed["peak_in_gt"] is False
    assert missed["pixel_auroc"] < 0.5


def test_diagnostics_respect_the_object_mask():
    """Phase 1 scores object pixels only, so a hot background must not count either way."""
    truth = np.zeros((10, 10), bool)
    truth[2:4, 2:4] = True
    valid = np.zeros((10, 10), bool)
    valid[:6, :6] = True

    amap = np.zeros((10, 10), np.float32)
    amap[2:4, 2:4] = 0.5
    amap[8:, 8:] = 1.0  # outside the object: invisible to Phase 1

    inside = map_diagnostics(amap, truth, valid)
    assert inside["peak_in_gt"] is True
    assert inside["map_max"] == pytest.approx(0.5)
    assert inside["object_px"] == 36


# --------------------------------------------------------------- operating points


def test_threshold_at_fpr_holds_the_false_positive_budget():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0, 1, 500), rng.normal(3, 1, 200)])
    labels = np.concatenate([np.zeros(500, int), np.ones(200, int)])
    for target in (0.01, 0.05, 0.2):
        threshold = threshold_at_fpr(scores, labels, target)
        assert confusion(scores, labels, threshold)["fpr"] <= target + 0.01


def test_best_f1_beats_an_arbitrary_cut():
    rng = np.random.default_rng(1)
    scores = np.concatenate([rng.normal(0, 1, 300), rng.normal(2, 1, 100)])
    labels = np.concatenate([np.zeros(300, int), np.ones(100, int)])
    threshold, f1 = best_f1_threshold(scores, labels)
    assert f1 == pytest.approx(confusion(scores, labels, threshold)["f1"])
    assert f1 >= confusion(scores, labels, float(np.median(scores)))["f1"]


def test_confusion_counts_add_up():
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    labels = np.array([0, 1, 0, 1])
    counts = confusion(scores, labels, 0.5)
    assert (counts["tp"], counts["fp"], counts["fn"], counts["tn"]) == (1, 1, 1, 1)
    assert counts["tpr"] == pytest.approx(0.5)
    assert counts["fpr"] == pytest.approx(0.5)


def test_meta_is_json_and_carries_the_run_identity(oracle_dump):
    out, result = oracle_dump
    meta = json.loads((out / "meta.json").read_text())
    assert meta["method"] == "oracle"
    assert meta["headline"]["frame_auroc"] == result.headline["frame_auroc"]


def test_a_dump_with_some_maps_missing_reads_back_cleanly(toy_split, tmp_path):
    """Image-level-only frames come back from pandas as NaN, not as a missing key."""
    import pandas as pd

    out = tmp_path / "p"
    writer = PredictionWriter(out, map_size=32)
    # A predictor that only produces a map for the frames it thinks are interesting.
    oracle = Oracle()

    def sometimes(frame):
        prediction = oracle(frame)
        if frame.stem.endswith(("0", "2")):
            return prediction.score
        return prediction

    evaluate(toy_split, sometimes, phase=1, recorder=writer, progress=False)
    writer.close()

    table = pd.DataFrame(list(read_records(out)))
    assert table["has_map"].nunique() == 2
    for record in table.to_dict("records"):
        stored = load_frame(out, record)
        assert (stored is None) == (not record["has_map"])


def test_peak_distance_grades_a_near_miss_apart_from_a_wild_one():
    """``peak_in_gt`` is binary and a defect is a few pixels wide; the distance is not."""
    truth = np.zeros((40, 40), bool)
    truth[20:22, 20:22] = True

    def peak_at(y, x):
        amap = np.zeros((40, 40), np.float32)
        amap[y, x] = 1.0
        return map_diagnostics(amap, truth)

    near, far = peak_at(23, 23), peak_at(38, 2)
    assert near["peak_in_gt"] is False and far["peak_in_gt"] is False
    assert near["peak_distance"] < far["peak_distance"]
    # Relative to the object's own size, so the three cameras' scales are comparable.
    assert near["peak_distance_rel"] == pytest.approx(near["peak_distance"] / 40)
    assert peak_at(20, 20)["peak_distance"] == 0.0


def test_partitions_do_not_share_a_dump_directory():
    """A val dump must not land on top of the test dump it is meant to calibrate against.

    Both live inside the same run directory, next to one ``result.json`` that describes the
    test pass only. Sharing a path would leave a two-passage val dump under a test result —
    which reproduces nothing, and looks like a finding rather than like a clobbered file.
    """
    assert predictions_dirname("test") == PREDICTIONS_DIRNAME
    others = {predictions_dirname(p) for p in ("train", "val")}
    assert PREDICTIONS_DIRNAME not in others
    assert len(others) == 2
