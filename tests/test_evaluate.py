"""End-to-end harness behaviour, on the synthetic dataset from ``conftest.py``."""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.baselines import Chance, Oracle, WithSegmenter
from conveyorad.evaluate import FramePrediction, evaluate, evaluate_per_camera
from conveyorad.index import CAMERAS
from conveyorad.segmentation import OracleSegmenter


def test_toy_split_has_the_shape_the_tests_assume(toy_split):
    from conveyorad.splits import frame_label

    labels = [label for _, label in toy_split.frames("test")]
    assert 0 < sum(labels) < len(labels)
    # NOK passages must contain appearance-normal frames — the dataset's defining
    # awkwardness, and what separates the frame unit from the passage unit.
    normal_in_nok = sum(
        1
        for passage, label in toy_split.labelled_passages("test")
        if label
        for view in passage.views.values()
        for frame in view.frames
        if not frame_label(frame)
    )
    assert normal_in_nok > 0
    assert toy_split.unevaluable_conditions("test", "passage") == {"half_closed_shutter"}


@pytest.mark.parametrize("phase", [1, 2])
def test_oracle_is_perfect_at_every_unit(toy_split, phase):
    predictor = Oracle() if phase == 1 else WithSegmenter(Oracle(), OracleSegmenter())
    result = evaluate(toy_split, predictor, phase=phase, progress=False)
    assert result.frame["all"].auroc == pytest.approx(1.0)
    assert result.frame["all"].ap == pytest.approx(1.0)
    assert result.pixel["all"].auroc == pytest.approx(1.0, abs=1e-3)
    assert result.pixel["all"].pro == pytest.approx(1.0, abs=1e-3)
    assert result.view["max"]["all"].auroc == pytest.approx(1.0)
    assert result.passage["max"]["all"].auroc == pytest.approx(1.0)


def test_chance_is_uninformative(toy_split):
    result = evaluate(toy_split, Chance(), phase=1, progress=False)
    assert result.frame["all"].auroc == pytest.approx(0.5, abs=0.12)
    assert not result.has_maps  # Chance() defaults to image level only
    assert result.pixel == {}


def test_mean_pooling_dilutes_a_defect_seen_in_few_frames(toy_split):
    """The failure mode ``mean`` — the default — is exposed to, on a detector that fires
    on the wrong thing.

    The defect is visible in a third of a passage's frames, so averaging over the passage
    divides the evidence by three — enough for a mild, constant false-alarm rate on the OK
    passages to overtake it, while the maximum is untouched. This is a real cost and the
    reason ``max`` was the default first; measured across the runs on disk it is simply
    the smaller of the two effects, ``max`` having no defence against a distractor owning
    the maximum of a whole view (README §7.4). Both poolers are always computed, so this
    stays pinned whichever one is the headline.
    """
    from conveyorad.splits import frame_label

    def fires_on_normal_parts(frame):
        if frame_label(frame):
            return 1.0
        return 0.5 if "/OK/" in str(frame.image) else 0.0

    result = evaluate(toy_split, fires_on_normal_parts, phase=1, progress=False)
    assert result.passage["max"]["all"].auroc == pytest.approx(1.0)
    assert result.passage["mean"]["all"].auroc < 1.0


def test_every_pooler_is_reported(toy_split):
    from conveyorad.evaluate import POOLERS

    result = evaluate(toy_split, Oracle(with_maps=False), phase=1, progress=False)
    assert set(result.view) == set(result.passage) == set(POOLERS)
    assert POOLERS["max"](np.array([1.0, 5.0, 2.0])) == 5.0
    assert POOLERS["mean"](np.array([1.0, 5.0])) == 3.0
    assert POOLERS["top5"](np.arange(10.0)) == pytest.approx(7.0)  # mean of 5..9


def test_baseline_scores_do_not_depend_on_the_dataset_location(toy_split):
    """A baseline must be reproducible across machines, so it hashes the path tail only."""
    from conveyorad.baselines import frame_key

    frame = next(iter(toy_split.frames("test")))[0]
    assert frame_key(frame).count("/") == 2
    assert Chance()(frame).score == Chance()(frame).score


def test_phase_1_drops_frames_with_no_object(toy_split, tiny_dataset, monkeypatch):
    """Phase 1 has no region to inspect when the part is out of view; Phase 2 does."""
    from PIL import Image

    root, _ = tiny_dataset
    victim = sorted(root.glob("**/camera_0/*_bg.png"))[0]
    original = np.asarray(Image.open(victim)).copy()
    Image.fromarray(np.zeros_like(original)).save(victim)
    try:
        phase1 = evaluate(toy_split, Chance(), phase=1, progress=False)
        phase2 = evaluate(
            toy_split, WithSegmenter(Chance(), OracleSegmenter()), phase=2, progress=False
        )
    finally:
        Image.fromarray(original).save(victim)
    assert phase2.n_frames == phase1.n_frames + 1


def test_defect_pixels_outside_the_object_mask_still_count(toy_split, tiny_dataset):
    """The reference object mask does not contain every defect (README §6, issue 8).

    Cut the defect out of one frame's object mask, the way the real masks cut out a missing
    screw's socket: the pixel metrics must count exactly the same positives and negatives,
    because the region is the object mask united with the defect.
    """
    from PIL import Image

    from conveyorad.evaluate import pixel_region

    root, _ = tiny_dataset
    victim = next(p for p in sorted(root.glob("**/camera_0/*.png")) if p.stem.isdigit())
    object_path = victim.with_name(f"{victim.stem}_bg.png")
    original = np.asarray(Image.open(object_path)).copy()
    defect = np.asarray(Image.open(victim)) > 0
    before = evaluate(toy_split, Oracle(), phase=1, progress=False).pixel["all"]
    Image.fromarray(np.where(defect, 0, original).astype(np.uint8)).save(object_path)
    try:
        after = evaluate(toy_split, Oracle(), phase=1, progress=False).pixel["all"]
    finally:
        Image.fromarray(original).save(object_path)
    assert (after.n_positive, after.n_negative) == (before.n_positive, before.n_negative)

    obj = np.zeros((4, 4), bool)
    obj[:2] = True
    truth = np.zeros((4, 4), bool)
    truth[1:3, 1] = True
    assert pixel_region(obj, truth).sum() == 9  # 8 object pixels + the one cut off
    assert pixel_region(None, truth) is None


def test_camera_restriction(toy_split):
    result = evaluate(toy_split, Chance(), phase=1, cameras=["camera_1"], progress=False)
    assert set(result.frame_by_camera) == {"camera_1"}
    full = evaluate(toy_split, Chance(), phase=1, progress=False)
    assert result.n_frames * 3 == full.n_frames


def test_per_camera_protocol_runs_three_independent_evaluations(toy_split):
    results = evaluate_per_camera(
        toy_split, lambda camera: Oracle(with_maps=False), phase=1, progress=False
    )
    assert set(results) == set(CAMERAS)
    # camera_2 is blind to group 2's defect, so its passages look normal to it — but the
    # remaining defective passages still separate perfectly.
    assert all(r.frame["all"].auroc == pytest.approx(1.0) for r in results.values())


def test_conditions_without_both_classes_are_reported_as_skipped(toy_split):
    result = evaluate(toy_split, Chance(), phase=1, progress=False)
    assert "half_closed_shutter" in result.skipped["passage"]
    assert "half_closed_shutter" in result.skipped["view"]
    # Frame level still works there: the blind camera supplies the negatives.
    assert "half_closed_shutter" not in result.skipped["frame"]
    assert result.frame_by_condition["half_closed_shutter"].auroc is not None


def test_skipped_conditions_agree_with_the_split(toy_split):
    result = evaluate(toy_split, Chance(), phase=1, progress=False)
    for unit in ("frame", "view", "passage"):
        assert set(result.skipped[unit]) == toy_split.unevaluable_conditions("test", unit)


def test_per_defect_class_breakdown(toy_split):
    result = evaluate(toy_split, Oracle(with_maps=False), phase=1, progress=False)
    assert set(result.frame_by_defect_class) == {"ink_mark", "missing_screw"}
    for metrics in result.frame_by_defect_class.values():
        assert metrics.auroc == pytest.approx(1.0)


def test_anomaly_maps_are_resized_to_ground_truth(toy_split):
    """A method may score at reduced resolution; the harness upsamples rather than fail."""

    def coarse(frame):
        prediction = Oracle()(frame)
        small = prediction.anomaly_map[::2, ::2]
        return FramePrediction(score=prediction.score, anomaly_map=small)

    result = evaluate(toy_split, coarse, phase=1, progress=False)
    assert result.pixel["all"].auroc > 0.9


def test_bare_float_predictions_are_accepted(toy_split):
    result = evaluate(toy_split, lambda frame: 0.5, phase=1, progress=False)
    assert result.frame["all"].auroc == pytest.approx(0.5)
    assert not result.has_maps


def test_reports_and_serialisation(toy_split):
    import json

    result = evaluate(toy_split, Oracle(), phase=1, progress=False)
    markdown = result.to_markdown()
    assert "| frame |" in markdown and "Per condition" in markdown
    payload = json.loads(result.to_json())
    assert payload["headline"]["frame_auroc"] == pytest.approx(1.0)
    assert payload["phase"] == 1


def test_report_tolerates_a_camera_without_training_time(toy_split):
    # ``fused`` reloads three per-camera checkpoints; one written before training time was
    # recorded comes back with None, and the report must still render.
    result = evaluate(toy_split, Oracle(), phase=1, progress=False)
    result.train_seconds = {"camera_0": 12.0, "camera_1": None, "camera_2": None}
    markdown = result.to_markdown()
    assert "camera_0 12.0s" in markdown and "camera_1 –" in markdown


def test_rejects_bad_arguments(toy_split):
    with pytest.raises(ValueError, match="pooling"):
        evaluate(toy_split, Chance(), pooling="median", progress=False)
    with pytest.raises(ValueError, match="phase"):
        evaluate(toy_split, Chance(), phase=3, progress=False)
    with pytest.raises(ValueError, match="no frames"):
        evaluate(toy_split, Chance(), cameras=["camera_9"], progress=False)


def test_exclude_unseen_defects_only_touches_the_frame_and_pixel_units(toy_split):
    """The §7 sensitivity check: drop appearance-normal frames of defective passages.

    They still belong to their passage, so pooling is left alone — only the frame and
    pixel tallies shrink.
    """
    kept = evaluate(toy_split, Oracle(with_maps=False), phase=1, progress=False)
    dropped = evaluate(
        toy_split, Oracle(with_maps=False), phase=1, exclude_unseen_defects=True, progress=False
    )
    assert dropped.frame["all"].n_normal < kept.frame["all"].n_normal
    assert dropped.frame["all"].n_anomalous == kept.frame["all"].n_anomalous
    assert dropped.n_frames == kept.n_frames  # every frame was still scored
    for pooling in ("max", "mean"):
        assert dropped.passage[pooling]["all"].as_dict() == kept.passage[pooling]["all"].as_dict()
        assert dropped.view[pooling]["all"].as_dict() == kept.view[pooling]["all"].as_dict()
    assert dropped.as_dict()["exclude_unseen_defects"] is True


def test_unit_scores_are_serialised_for_every_pooler(toy_split):
    import json

    from conveyorad.evaluate import POOLERS

    result = evaluate(toy_split, Oracle(), phase=1, progress=False)
    payload = json.loads(result.to_json())
    scores = payload["unit_scores"]
    for unit in ("view", "passage"):
        assert set(scores[unit]) == set(POOLERS)
    passages = scores["passage"][result.pooling]
    assert set(passages) == {p.key for p in toy_split.passages("test")}
    # the labels stored with the scores are the ones the unit's AUROC was computed from
    labels = [lab for _, lab in passages.values()]
    assert sum(labels) == result.passage[result.pooling]["all"].n_anomalous
    assert all("|" in k for k in scores["view"][result.pooling])
