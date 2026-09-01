"""PatchCore's pieces against brute-force definitions.

The other three methods are checked against their authors' code in
``tests/test_methods_parity.py``. PatchCore has no reference repository here, so its
algorithmic core is checked against the definitions instead: the greedy k-centre selection
against a naive implementation, the nearest-neighbour distance against an exhaustive one,
and the reweighting against Equation 7 written out literally.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conveyorad.methods.patchcore import (
    PatchCore,
    PatchCoreConfig,
    _patchify,
    greedy_coreset,
)


def naive_greedy_coreset(points: np.ndarray, n: int, start: int) -> list[int]:
    """The definition: repeatedly take the point furthest from the selected set."""
    chosen = [start]
    for _ in range(n - 1):
        dist = np.min(
            np.linalg.norm(points[:, None, :] - points[None, chosen, :], axis=2), axis=1
        )
        chosen.append(int(np.argmax(dist)))
    return chosen


def test_greedy_coreset_matches_the_naive_definition():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(50, 8)).astype(np.float32)
    tensor = torch.from_numpy(points)

    # projection_dim=0 disables the sketch, so this compares the selection itself rather
    # than the approximation the sketch introduces.
    selected = greedy_coreset(tensor, 10, projection_dim=0, seed=3).tolist()
    expected = naive_greedy_coreset(points, 10, start=selected[0])
    assert selected == expected


def test_greedy_coreset_is_deterministic_and_starts_from_the_seed():
    points = torch.randn(40, 6, generator=torch.Generator().manual_seed(1))
    a = greedy_coreset(points, 8, projection_dim=0, seed=7)
    b = greedy_coreset(points, 8, projection_dim=0, seed=7)
    assert torch.equal(a, b)
    assert not torch.equal(a, greedy_coreset(points, 8, projection_dim=0, seed=8))


def test_greedy_coreset_spreads_over_separated_clusters():
    """Three tight clusters and three picks: one from each, or the selection is not k-centre."""
    rng = np.random.default_rng(2)
    centres = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]], dtype=np.float32)
    points = np.concatenate([c + rng.normal(scale=0.1, size=(20, 2)) for c in centres])
    selected = greedy_coreset(torch.from_numpy(points.astype(np.float32)), 3, projection_dim=0)
    assert {int(i) // 20 for i in selected} == {0, 1, 2}


def test_greedy_coreset_returns_everything_when_asked_for_more_than_it_has():
    points = torch.randn(5, 3)
    assert greedy_coreset(points, 10).tolist() == list(range(5))


def test_patchify_concatenates_the_neighbourhood():
    features = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
    patches = _patchify(features, 3)
    assert patches.shape == (1, 9, 9)
    # The centre cell's patch is the whole 3x3 window, in row-major order.
    torch.testing.assert_close(patches[0, 4], torch.arange(9, dtype=torch.float32))
    # A corner cell is zero-padded outside the map.
    assert patches[0, 0].tolist() == [0, 0, 0, 0, 0, 1, 0, 3, 4]


def test_nearest_neighbour_distance_matches_an_exhaustive_search():
    bank = torch.randn(32, 12, generator=torch.Generator().manual_seed(0))
    queries = torch.randn(7, 12, generator=torch.Generator().manual_seed(1))

    got = torch.cdist(queries, bank).min(dim=1).values
    expected = torch.stack(
        [torch.linalg.vector_norm(bank - q, dim=1).min() for q in queries]
    )
    torch.testing.assert_close(got, expected)


def test_reweighting_matches_equation_7_written_out():
    """The shifted form used for stability must equal the literal ratio of exponentials."""
    generator = torch.Generator().manual_seed(4)
    method = PatchCore(PatchCoreConfig(reweight_neighbours=4))
    method.bank = torch.randn(20, 5, generator=generator)
    method.bank_neighbours = torch.cdist(method.bank, method.bank).topk(4, largest=False).indices

    queries = torch.randn(2, 6, 5, generator=generator)
    distances = torch.cdist(queries.reshape(-1, 5), method.bank)
    nn_dist, nn_idx = distances.topk(1, largest=False)
    patch_scores = nn_dist.mean(dim=1).reshape(2, 6)

    got = method._reweighted_scores(queries, patch_scores, nn_idx)

    for i in range(2):
        best = int(patch_scores[i].argmax())
        s_star = float(patch_scores[i, best])
        m_test = queries[i, best]
        matched = int(nn_idx.reshape(2, 6, -1)[i, best, 0])
        neighbours = method.bank[method.bank_neighbours[matched]]
        d = torch.linalg.vector_norm(neighbours - m_test, dim=1)
        weight = 1.0 - np.exp(s_star) / float(torch.exp(d).sum())
        assert float(got[i]) == pytest.approx(weight * s_star, rel=1e-5)


def test_reweighting_never_exceeds_the_raw_maximum():
    """Equation 7 is a discount, so it can only pull a score down."""
    generator = torch.Generator().manual_seed(5)
    method = PatchCore(PatchCoreConfig(reweight_neighbours=6))
    method.bank = torch.randn(40, 5, generator=generator)
    method.bank_neighbours = torch.cdist(method.bank, method.bank).topk(6, largest=False).indices

    queries = torch.randn(4, 9, 5, generator=generator) * 3
    distances = torch.cdist(queries.reshape(-1, 5), method.bank)
    nn_dist, nn_idx = distances.topk(1, largest=False)
    patch_scores = nn_dist.mean(dim=1).reshape(4, 9)

    got = method._reweighted_scores(queries, patch_scores, nn_idx)
    raw = patch_scores.max(dim=1).values
    assert (got <= raw + 1e-6).all()
    assert (got >= 0).all()


@pytest.mark.slow
def test_the_memory_bank_locates_an_injected_defect(toy_split):
    """A bright square that was never in the training frames must light up the map there."""
    from conveyorad.methods.data import load_anomaly_mask

    train = [f for f, _ in toy_split.frames("train", require_object=True)]
    method = PatchCore(
        PatchCoreConfig(image_size=64, batch_size=4, cache_dir=None, coreset_ratio=1.0)
    )
    method.fit(train)

    defective = [f for f, label in toy_split.frames("test", require_object=True) if label]
    prediction = method.predict(defective[:1])[0]
    truth = load_anomaly_mask(defective[0])

    amap = prediction.anomaly_map
    assert amap[truth].mean() > amap[~truth].mean()


def test_the_object_mask_dilates_rather_than_erodes_at_feature_resolution():
    """A small object must survive the downsample to the 32x32 feature grid.

    The obvious implementation — bilinearly downsample the mask and threshold at 0.5 —
    erodes the object by half a feature cell, which at a 256 px crop is ~14 native pixels
    and deletes exactly the defects sitting on the object's boundary. On a small enough
    object it deletes the object entirely.
    """
    from conveyorad.methods.patchcore import _mask_patch_scores

    mask = torch.zeros(1, 1, 64, 64)
    mask[0, 0, 30:34, 30:34] = 1.0  # 4 px object, smaller than one 8 px feature cell
    scores = torch.ones(1, 8 * 8)

    kept = _mask_patch_scores(scores, mask, 8, 8)
    assert kept.sum() > 0

    eroding = (
        torch.nn.functional.interpolate(mask, size=(8, 8), mode="bilinear") > 0.5
    ).float()
    assert eroding.sum() == 0  # the approach this replaced


def test_masking_patch_scores_is_a_no_op_in_phase_2():
    from conveyorad.methods.patchcore import _mask_patch_scores

    scores = torch.randn(2, 16)
    assert _mask_patch_scores(scores, None, 4, 4) is scores
