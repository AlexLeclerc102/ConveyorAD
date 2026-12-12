"""The segmentation stage: what a segmenter may train on, and how its output is scored."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conveyorad.evaluate import blind
from conveyorad.segmentation import (
    OracleSegmenter,
    SegmentationMetrics,
    compare_masks,
    load_reference_mask,
)


def test_a_supervised_split_trains_the_segmenter_on_ok_and_nok(toy_split):
    """The toy split has a defective passage in train, like the supervised splits."""
    assert toy_split.is_supervised
    frames = toy_split.segmentation_frames()
    assert any("/NOK/" in str(f.image) for f in frames)
    assert any("/OK/" in str(f.image) for f in frames)
    assert all(f.object_mask is not None for f in frames)

    ok_only = toy_split.segmentation_frames(include_defective=False)
    assert ok_only and all("/OK/" in str(f.image) for f in ok_only)


def test_a_one_class_split_trains_the_segmenter_on_ok_only(toy_split):
    one_class = replace(
        toy_split,
        partitions={
            **toy_split.partitions,
            "train": [p for p in toy_split.partitions["train"] if p.label == "OK"],
        },
    )
    assert not one_class.is_supervised
    assert all("/OK/" in str(f.image) for f in one_class.segmentation_frames())
    with pytest.raises(ValueError, match="one-class"):
        one_class.segmentation_frames(include_defective=True)


def test_the_segmenter_never_sees_the_test_partition(toy_split):
    with pytest.raises(ValueError, match="test"):
        toy_split.segmentation_frames("test")
    assert toy_split.segmentation_frames("val")
    one_camera = toy_split.segmentation_frames(camera="camera_1")
    assert one_camera and {f.image.parent.name for f in one_camera} == {"camera_1"}


def test_iou_and_object_present_accounting():
    reference = np.zeros((4, 4), bool)
    reference[:2, :2] = True
    predicted = np.zeros((4, 4), bool)
    predicted[:2, 1:3] = True

    metrics = SegmentationMetrics()
    frame = compare_masks(predicted, reference, True)
    assert (frame.intersection, frame.union) == (2, 6)
    metrics.add(frame)
    metrics.add(compare_masks(np.zeros((4, 4), bool), reference, False))  # missed: IoU 0
    metrics.add(compare_masks(np.zeros((4, 4), bool), np.zeros((4, 4), bool), False))
    metrics.add(compare_masks(predicted, np.zeros((4, 4), bool), True))  # object hallucinated

    assert metrics.present == {"tp": 1, "fn": 1, "tn": 1, "fp": 1}
    assert metrics.n_iou_frames == 3  # the empty/empty frame has no IoU
    assert metrics.iou == pytest.approx(2 / (6 + 4 + 4))
    assert metrics.mean_iou == pytest.approx((2 / 6 + 0 + 0) / 3)
    assert metrics.as_dict()["object_present"]["fp"] == 1

    # A prediction at a lower resolution is resized (nearest) to the reference's first.
    small = compare_masks(reference[::2, ::2], reference, True)
    assert small.iou == pytest.approx(1.0)
    off = compare_masks(np.eye(2, dtype=bool), reference, True)
    assert (off.intersection, off.union) == (4, 8)


def test_the_oracle_segmenter_works_on_a_blind_frame(toy_split):
    frame = next(f for f, _ in toy_split.frames("test"))
    segmentation = OracleSegmenter()(blind(frame))
    np.testing.assert_array_equal(segmentation.mask, load_reference_mask(frame))
    assert segmentation.present


def test_the_baseline_segmenter_fits_saves_and_scores_through_the_harness(toy_split, tmp_path):
    pytest.importorskip("torchvision")
    from conveyorad.baselines import Chance, WithSegmenter
    from conveyorad.evaluate import evaluate
    from conveyorad.methods.segmenter import ObjectSegmenter, SegmenterConfig

    config = SegmenterConfig(
        input_width=64, input_height=48, epochs=2, batch_size=4, pretrained_backbone=False
    )
    segmenter = ObjectSegmenter(config)
    segmenter.fit(toy_split.segmentation_frames(), toy_split.segmentation_frames("val"))
    assert len(segmenter.history) == 2 and "val_iou" in segmenter.history[-1]
    assert segmenter.parameters() > 1_000_000

    frames = [blind(f) for f, _ in toy_split.frames("test")][:3]
    before = segmenter.predict_batch(frames)
    assert before[0].mask.shape == (24, 32) and before[0].mask.dtype == bool

    segmenter.save(tmp_path / "segmenter.pt")
    restored = ObjectSegmenter.load(tmp_path / "segmenter.pt")
    for a, b in zip(before, restored.predict_batch(frames), strict=True):
        np.testing.assert_array_equal(a.mask, b.mask)
        assert a.present == b.present

    result = evaluate(toy_split, WithSegmenter(Chance(), restored), phase=2, progress=False)
    assert result.segmentation["all"].n_frames == result.n_frames
