"""The Phase 1 object window.

The crop is on the critical path of every method — get the geometry wrong and every
anomaly map lands in the wrong place, which the AUROC would report as a bad method rather
than as a bug. So it is tested independently of any model.
"""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.methods.crop import Crop, calibrate, object_bbox


@pytest.fixture
def train_frames(toy_split):
    return [f for f, _ in toy_split.frames("train")]


def test_object_bbox_is_tight():
    mask = np.zeros((24, 32), dtype=bool)
    mask[6:18, 8:24] = True
    assert object_bbox(mask) == (8, 6, 16, 12)


def test_object_bbox_of_empty_mask_is_none():
    assert object_bbox(np.zeros((24, 32), dtype=bool)) is None


def test_calibrate_sizes_one_square_window_per_camera(train_frames):
    crop = calibrate(train_frames)
    # The toy object is 16x12, so the window is round(16 * 1.25) = 20 on every camera.
    assert set(crop.sides) == {"camera_0", "camera_1", "camera_2"}
    assert set(crop.sides.values()) == {20}
    # Frame size is taken from the data, not from the real dataset's constant.
    assert crop.native_size == (32, 24)


def test_calibrate_uses_only_the_frames_it_is_given(toy_split):
    """The window is part of the input geometry, so it must not see the test set."""
    one_camera = [f for f, _ in toy_split.frames("train", camera="camera_1")]
    crop = calibrate(one_camera)
    assert set(crop.sides) == {"camera_1"}
    with pytest.raises(KeyError):
        crop.side_for("camera_0")


def test_window_is_constant_and_inside_the_image(train_frames):
    crop = calibrate(train_frames)
    for frame in train_frames:
        left, top, side = crop.window(frame)
        assert side == 20
        assert 0 <= left <= 32 - side
        assert 0 <= top <= 24 - side


def test_window_is_clamped_not_shrunk():
    """A window that would run off the edge slides back in; the side never changes."""
    crop = Crop(sides={"camera_0": 20}, native_size=(32, 24))

    class _Frame:
        image = type("P", (), {"parent": type("D", (), {"name": "camera_0"})()})()

    mask = np.zeros((24, 32), dtype=bool)
    mask[0:4, 0:4] = True  # object jammed into the top-left corner
    assert crop.window(_Frame(), mask) == (0, 0, 20)

    mask[:] = False
    mask[20:24, 28:32] = True  # and into the bottom-right
    assert crop.window(_Frame(), mask) == (12, 4, 20)


def test_window_falls_back_to_the_centre_when_the_object_is_absent():
    """The 14 frames where the part is out of view must not crash a predictor."""
    crop = Crop(sides={"camera_0": 20}, native_size=(32, 24))

    class _Frame:
        image = type("P", (), {"parent": type("D", (), {"name": "camera_0"})()})()

    left, top, side = crop.window(_Frame(), np.zeros((24, 32), dtype=bool))
    assert (left, top, side) == (6, 2, 20)


def test_apply_returns_a_square_crop(train_frames):
    crop = calibrate(train_frames)
    frame = train_frames[0]
    from conveyorad.methods.data import load_rgb

    cropped = crop.apply(load_rgb(frame), frame)
    assert cropped.shape == (20, 20, 3)


def test_paste_back_lands_on_the_right_native_pixel(train_frames):
    """A peak in crop space must come back at the matching native coordinate."""
    crop = calibrate(train_frames)
    frame = train_frames[0]
    left, top, side = crop.window(frame)

    small = np.zeros((side, side), dtype=np.float32)
    small[7, 11] = 1.0
    full = crop.paste_back(small, frame)

    assert full.shape == (24, 32)
    peak = np.unravel_index(int(np.argmax(full)), full.shape)
    assert peak == (top + 7, left + 11)
    assert full[: top, :].sum() == 0  # nothing leaks outside the window


def test_the_defect_lies_inside_the_window(toy_split):
    """The window has to contain what the method is asked to find."""
    from conveyorad.methods.data import load_anomaly_mask

    frames = [f for f, _ in toy_split.frames("train")]
    crop = calibrate(frames)
    seen = 0
    for frame, label in toy_split.frames("test"):
        if not label:
            continue
        truth = load_anomaly_mask(frame)
        left, top, side = crop.window(frame)
        inside = truth[top : top + side, left : left + side]
        assert inside.sum() == truth.sum()
        seen += 1
    assert seen  # the assertion above must actually have run


def test_mask_background_zeroes_outside_the_object(train_frames):
    from conveyorad.methods.data import load_object_mask, load_rgb

    crop = calibrate(train_frames, mask_background=True)
    frame = train_frames[0]
    cropped = crop.apply(load_rgb(frame), frame)
    left, top, side = crop.window(frame)
    obj = load_object_mask(frame)[top : top + side, left : left + side]
    assert (cropped[~obj] == 0).all()
    assert cropped[obj].any()


def test_crop_round_trips_through_a_dict(train_frames):
    crop = calibrate(train_frames, mask_background=True)
    assert Crop.from_dict(crop.as_dict()) == crop
