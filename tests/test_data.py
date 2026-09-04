"""The preprocessing caches in :mod:`conveyorad.methods.data`.

The object mask is read once per frame on every pass and decoding it dominated the
evaluation loop, so :meth:`Preprocessor.object_mask` keeps a bit-packed copy on disk. A
cache that returns something subtly different from the thing it caches is worse than no
cache at all — the mask decides which pixels a method is scored on — so the round trip is
checked against the uncached loader rather than against itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from conveyorad.methods.crop import load_object_mask
from conveyorad.methods.data import Preprocessor


@pytest.fixture
def frame(toy_split):
    return next(f for f, _ in toy_split.frames("train", require_object=True))


def test_the_object_mask_cache_round_trips_the_uncached_mask(frame, tmp_path):
    pre = Preprocessor(image_size=16, cache_dir=tmp_path)
    expected = load_object_mask(frame)

    fresh = pre.object_mask(frame)  # writes the cache
    cached = pre.object_mask(frame)  # reads it back

    for got in (fresh, cached):
        assert got.dtype == np.bool_
        assert got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)


def test_the_object_mask_cache_is_shared_across_preprocessing_configurations(frame, tmp_path):
    """The mask is native-resolution ground truth, so image_size must not key it."""
    Preprocessor(image_size=16, cache_dir=tmp_path).object_mask(frame)
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.npz"))

    Preprocessor(image_size=32, cache_dir=tmp_path).object_mask(frame)
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.npz")) == written


def test_a_truncated_object_mask_cache_is_rebuilt(frame, tmp_path):
    """An interrupted run leaves a half-written npz, which reads as a broken zip."""
    pre = Preprocessor(image_size=16, cache_dir=tmp_path)
    pre.object_mask(frame)
    path = pre._object_mask_cache_path(frame)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])

    np.testing.assert_array_equal(pre.object_mask(frame), load_object_mask(frame))
    assert path.exists()  # and rewritten, not merely deleted


def test_the_object_mask_works_without_a_cache(frame):
    pre = Preprocessor(image_size=16, cache_dir=None)
    assert pre._object_mask_cache_path(frame) is None
    np.testing.assert_array_equal(pre.object_mask(frame), load_object_mask(frame))
