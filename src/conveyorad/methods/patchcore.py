"""PatchCore (Roth et al., CVPR 2022).

Locally aware patch features from a frozen ImageNet backbone, a greedily subsampled
coreset memory bank of *normal* patches, and a nearest-neighbour distance as the anomaly
score. There is no training: :meth:`PatchCore.fit` is one forward pass plus the coreset
selection, which is why it is the first method here to produce real numbers and why it
suits the small training pools (165 / 200 / 160 normal frames per camera).

Written from the paper rather than from a reference repository. Two places where the paper
and the authors' released code differ are called out below.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from conveyorad.index import Frame
from conveyorad.methods import register
from conveyorad.methods.base import Method, MethodConfig
from conveyorad.methods.data import normalize
from conveyorad.methods.nets import GaussianBlur, WideResNetFeatures


@dataclass(frozen=True)
class PatchCoreConfig(MethodConfig):
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    #: Side of the local neighbourhood pooled into each patch feature. 3 is the paper's.
    patch_size: int = 3
    #: Dimensionality each layer is mapped to, and of the aggregated feature.
    embed_dim: int = 1024
    #: Fraction of training patches kept in the memory bank.
    coreset_ratio: float = 0.01
    #: Dimensionality of the random projection used to speed up the greedy selection.
    projection_dim: int = 128
    #: Neighbours in the nearest-neighbour distance (k=1 in the paper's main results).
    n_neighbours: int = 1
    #: Neighbours of the matched bank vector used by the paper's score reweighting.
    reweight_neighbours: int = 9
    #: Equation 7 of the paper. The authors' released code omits it and takes a plain max;
    #: it is on by default here because it is what the paper defines.
    reweight: bool = True
    blur_sigma: float = 4.0


def _patchify(features: torch.Tensor, patch_size: int) -> torch.Tensor:
    """``(B, C, H, W)`` -> ``(B, H*W, C * patch_size**2)``, one locally aware patch per cell.

    The unfold makes each output row the concatenation of a cell and its neighbours, which
    is what makes a patch feature tolerant to small misalignments — the property PatchCore
    relies on when a nominal part is a few pixels off between passages.
    """
    padding = patch_size // 2
    unfolded = F.unfold(features, kernel_size=patch_size, stride=1, padding=padding)
    return unfolded.transpose(1, 2)


def _mean_map(patches: torch.Tensor, dim: int) -> torch.Tensor:
    """Adaptive average pool along the last axis, as in the paper's mean mapper.

    Accepts any number of leading dimensions; only the feature axis is pooled.
    """
    leading = patches.shape[:-1]
    flat = patches.reshape(-1, 1, patches.shape[-1])
    return F.adaptive_avg_pool1d(flat, dim).reshape(*leading, dim)


def greedy_coreset(
    features: torch.Tensor,
    n_samples: int,
    *,
    projection_dim: int = 128,
    seed: int = 0,
) -> torch.Tensor:
    """Greedy k-centre subsampling; returns the indices of the selected rows.

    Each step adds the point furthest from everything already chosen, which is the standard
    2-approximation to the minimax facility location problem the paper cites. The random
    projection is a Johnson-Lindenstrauss sketch used **only** to make the distance updates
    cheap — the bank itself keeps the full-dimensional vectors.
    """
    n = features.shape[0]
    if n_samples >= n:
        return torch.arange(n)

    work = features
    if projection_dim and projection_dim < features.shape[1]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        projection = torch.randn(
            features.shape[1], projection_dim, generator=generator, dtype=torch.float32
        ) / np.sqrt(projection_dim)
        work = features.cpu() @ projection

    work = work.float()
    squared = work.pow(2).sum(dim=1)

    start = int(torch.randint(n, (1,), generator=torch.Generator().manual_seed(seed)).item())
    selected = torch.empty(n_samples, dtype=torch.long)
    selected[0] = start
    # Distance from every point to the nearest selected centre, updated incrementally.
    nearest = squared + squared[start] - 2.0 * (work @ work[start])
    nearest.clamp_(min=0)

    for i in range(1, n_samples):
        nxt = int(torch.argmax(nearest).item())
        selected[i] = nxt
        dist = squared + squared[nxt] - 2.0 * (work @ work[nxt])
        torch.minimum(nearest, dist.clamp_(min=0), out=nearest)
    return selected


def _mask_patch_scores(patch_scores, object_mask, height: int, width: int):
    """Zero the patch scores whose feature cell contains no object pixel.

    Max-pooled, not interpolated-and-thresholded: a cell is kept if *any* of the pixels it
    covers belong to the object, so the mask can only ever dilate. Eroding it here would
    silently discard defects on the object's boundary.
    """
    if object_mask is None:
        return patch_scores
    grid = F.adaptive_max_pool2d(object_mask, (height, width))
    return patch_scores * (grid > 0).float().reshape(patch_scores.shape[0], -1)


@register
class PatchCore(Method):
    name = "patchcore"
    frozen_modules = ("backbone",)
    config_class = PatchCoreConfig

    def __init__(self, config: PatchCoreConfig | None = None) -> None:
        super().__init__(config or PatchCoreConfig())
        self._backbone: WideResNetFeatures | None = None
        self.bank: torch.Tensor | None = None
        self.bank_neighbours: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None
        self.blur = GaussianBlur(sigma=self.config.blur_sigma)

    # -- backbone ---------------------------------------------------------------

    @property
    def backbone(self) -> WideResNetFeatures:
        if self._backbone is None:
            self._backbone = WideResNetFeatures(
                layers=self.config.layers, backbone=self.config.backbone
            ).to(self.device)
        return self._backbone

    def modules(self) -> dict:
        return {"backbone": self.backbone}

    def _embed(self, images: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` -> ``(B, H*W, embed_dim)`` patch features on layer2's grid."""
        cfg = self.config
        maps = self.backbone(images)
        target = maps[0].shape[-2:]

        per_layer = []
        for feature_map in maps:
            patches = _mean_map(_patchify(feature_map, cfg.patch_size), cfg.embed_dim)
            if feature_map.shape[-2:] != target:
                b, _, d = patches.shape
                h, w = feature_map.shape[-2:]
                grid = patches.transpose(1, 2).reshape(b, d, h, w)
                grid = F.interpolate(grid, size=target, mode="bilinear", align_corners=False)
                patches = grid.flatten(2).transpose(1, 2)
            per_layer.append(patches)

        self.grid = (int(target[0]), int(target[1]))
        return _mean_map(torch.cat(per_layer, dim=2), cfg.embed_dim)

    # -- fit --------------------------------------------------------------------

    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        from conveyorad.methods.data import load_object_mask

        cfg = self.config
        self.calibrate_crop(frames)
        self.to_device()
        self.eval()

        pre = self.preprocessor()
        collected: list[torch.Tensor] = []
        for start in range(0, len(frames), cfg.batch_size):
            chunk = frames[start : start + cfg.batch_size]
            images = np.stack([pre.image(f, load_object_mask(f)) for f in chunk])
            with torch.no_grad():
                embedded = self._embed(normalize(images).to(self.device))
            collected.append(embedded.reshape(-1, embedded.shape[-1]).cpu())

        features = torch.cat(collected)
        n_samples = max(1, round(features.shape[0] * cfg.coreset_ratio))
        indices = greedy_coreset(
            features, n_samples, projection_dim=cfg.projection_dim, seed=cfg.seed
        )
        self.bank = features[indices].contiguous().to(self.device)
        if cfg.reweight:
            # Neighbours of every bank vector, precomputed once: the reweighting needs
            # them at test time and the bank is small enough to do it exhaustively.
            k = min(cfg.reweight_neighbours, self.bank.shape[0])
            self.bank_neighbours = torch.cdist(self.bank, self.bank).topk(
                k, largest=False
            ).indices

    # -- inference --------------------------------------------------------------

    def _forward(self, images: torch.Tensor, object_mask: torch.Tensor | None = None):
        if self.bank is None:
            raise RuntimeError("PatchCore.fit must be called before predicting")
        cfg = self.config
        queries = self._embed(images)
        b, p, _ = queries.shape
        flat = queries.reshape(-1, queries.shape[-1])

        distances = torch.cdist(flat, self.bank)
        nn_dist, nn_idx = distances.topk(cfg.n_neighbours, largest=False)
        patch_scores = nn_dist.mean(dim=1).reshape(b, p)

        height, width = self.grid  # type: ignore[misc]
        maps = patch_scores.reshape(b, 1, height, width)
        maps = F.interpolate(
            maps, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        maps = self.blur.to(maps.device)(maps)

        scores = None
        if cfg.reweight:
            # Restrict the maximum to the object *before* reweighting. Without this the
            # score is a maximum over the whole crop, so in ``with_background_objects`` a
            # distractor sitting on the belt beside the part produces a larger
            # nearest-neighbour distance than the defect does and owns the score — the mask
            # is given in Phase 1 precisely so that it does not have to. (Measured: frame
            # AUROC on that condition goes from 0.41 to 0.99.)
            #
            # The map itself is left alone here and masked at full model resolution by
            # ``Method.predict``: a 32x32 feature grid is far coarser than the defects, and
            # thresholding a downsampled mask on it erodes the object by ~14 native pixels,
            # which deletes exactly the defects that sit on its edge.
            scores = self._reweighted_scores(
                flat.reshape(b, p, -1),
                _mask_patch_scores(patch_scores, object_mask, height, width),
                nn_idx,
            )
        return maps, scores

    def _reweighted_scores(
        self, queries: torch.Tensor, patch_scores: torch.Tensor, nn_idx: torch.Tensor
    ) -> torch.Tensor:
        """Equation 7: down-weight a maximum whose neighbourhood in the bank is sparse.

        A patch that is far from the bank but whose matched bank vector is itself isolated
        is more likely to be an under-represented nominal patch than a defect, so its score
        is discounted. Computed in a shifted form — every neighbour distance is at least the
        matched one — so the exponentials cannot overflow.
        """
        b, p, _ = queries.shape
        best = patch_scores.argmax(dim=1)
        s_star = patch_scores.gather(1, best.unsqueeze(1)).squeeze(1)

        rows = torch.arange(b, device=queries.device)
        m_test = queries[rows, best]
        matched = nn_idx.reshape(b, p, -1)[rows, best, 0]
        neighbours = self.bank[self.bank_neighbours[matched]]  # type: ignore[index]

        d = torch.linalg.vector_norm(neighbours - m_test.unsqueeze(1), dim=2)
        weight = 1.0 - 1.0 / torch.exp(d - s_star.unsqueeze(1)).sum(dim=1)
        return weight * s_star

    # -- persistence ------------------------------------------------------------

    def state(self) -> dict:
        return {
            "bank": None if self.bank is None else self.bank.cpu(),
            "bank_neighbours": (
                None if self.bank_neighbours is None else self.bank_neighbours.cpu()
            ),
            "grid": self.grid,
        }

    def load_state(self, state: dict) -> None:
        bank = state.get("bank")
        self.bank = None if bank is None else bank.to(self.device)
        neighbours = state.get("bank_neighbours")
        self.bank_neighbours = None if neighbours is None else neighbours.to(self.device)
        self.grid = state.get("grid")
