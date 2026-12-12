"""SuperSimpleNet (Rolih et al., ICPR 2024, extended in JIMS 2025).

Discriminative rather than reconstructive: features from a frozen backbone are perturbed
with Gaussian noise inside Perlin-shaped regions, and a small segmentation head is trained
to tell perturbed features from clean ones. Because the supervision is a mask, the same
model trains unsupervised (synthetic anomalies only) or supervised (real defect masks as
well) — which makes it the one method here that can use the ``supervised_*`` splits.

Reimplemented from the paper and from the authors' code
(`blaz-r/SuperSimpleNet <https://github.com/blaz-r/SuperSimpleNet>`_, MIT). One deliberate
deviation, in :meth:`SuperSimpleNet._forward`: the reference min-max normalises anomaly maps
and scores across the whole test set before computing metrics. That uses test-set
statistics, so it has no place in a benchmark reference implementation. Every headline
metric here is rank-based, so dropping it changes no AUROC — but it does mean the scores are
raw logits, on no particular scale, which is what :class:`~conveyorad.evaluate.FramePrediction`
asks for anyway.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from conveyorad.index import Frame
from conveyorad.methods import register
from conveyorad.methods.base import Method, MethodConfig
from conveyorad.methods.nets import GaussianBlur, WideResNetFeatures


def rand_perlin_2d(
    shape: tuple[int, int], res: tuple[int, int], generator: torch.Generator | None = None
) -> torch.Tensor:
    """Classic 2-D Perlin noise on a ``shape`` grid with ``res`` gradient cells.

    Perlin rather than random blobs because its regions are contiguous and smoothly
    bounded, which is much closer to the shape of a real defect than i.i.d. noise would be.
    ``shape`` must be divisible by ``res``.
    """
    if shape[0] % res[0] or shape[1] % res[1]:
        raise ValueError(f"perlin shape {shape} is not divisible by resolution {res}")

    def fade(t: torch.Tensor) -> torch.Tensor:
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])

    grid = (
        torch.stack(
            torch.meshgrid(
                torch.arange(0, res[0], delta[0]),
                torch.arange(0, res[1], delta[1]),
                indexing="ij",
            ),
            dim=-1,
        )
        % 1
    )
    angles = 2 * math.pi * torch.rand(res[0] + 1, res[1] + 1, generator=generator)
    gradients = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)

    def tile(slice0, slice1):
        return (
            gradients[slice0[0] : slice0[1], slice1[0] : slice1[1]]
            .repeat_interleave(d[0], 0)
            .repeat_interleave(d[1], 1)
        )

    def dot(grad, shift):
        return (
            torch.stack(
                (
                    grid[: shape[0], : shape[1], 0] + shift[0],
                    grid[: shape[0], : shape[1], 1] + shift[1],
                ),
                dim=-1,
            )
            * grad[: shape[0], : shape[1]]
        ).sum(dim=-1)

    n00 = dot(tile([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile([0, -1], [1, None]), [0, -1])
    n11 = dot(tile([1, None], [1, None]), [-1, -1])
    t = fade(grid[: shape[0], : shape[1]])
    return math.sqrt(2) * torch.lerp(
        torch.lerp(n00, n10, t[..., 0]), torch.lerp(n01, n11, t[..., 0]), t[..., 1]
    )


def focal_loss(inputs, targets, alpha: float = -1.0, gamma: float = 4.0, reduction="mean"):
    """Focal loss on probabilities, gamma 4, alpha disabled — as the reference uses it.

    A high gamma matters here because an anomaly mask is overwhelmingly background: without
    it the easy negatives dominate the gradient and the segmentation head learns to predict
    zero everywhere.
    """
    inputs = inputs.float()
    targets = targets.float()
    ce = F.binary_cross_entropy(inputs, targets, reduction="none")
    p_t = inputs * targets + (1 - inputs) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def truncated_l1(anomaly_map: torch.Tensor, mask: torch.Tensor, th: float = 0.5):
    """Hinged L1 on the raw logits, with the sign flipped per class.

    Normal pixels are pushed below ``-th`` and anomalous ones above ``+th``; once a pixel is
    past its margin the gradient vanishes, so the head is not asked to keep pushing already
    confident pixels further and can spend its capacity on the boundary.
    """
    out = torch.zeros_like(anomaly_map)
    normal = mask == 0
    anomalous = mask > 0
    out[normal] = torch.clip(anomaly_map[normal] + th, min=0)
    out[anomalous] = torch.clip(-anomaly_map[anomalous] + th, min=0)
    return out


class FeatureExtractor(nn.Module):
    """Frozen backbone features, upsampled to twice the first layer's grid and concatenated.

    Upsampling *up* rather than pooling down to the smallest layer is SuperSimpleNet's
    change from SimpleNet, and it is what gives the 64x64 map at a 256 px input — four times
    the localisation resolution, which matters a great deal for defects that occupy ~9 x 9
    pixels of the object crop here.
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        patch_size: int = 3,
    ) -> None:
        super().__init__()
        self.body = WideResNetFeatures(layers=layers, backbone=backbone)
        self.pooler = nn.AvgPool2d(kernel_size=patch_size, stride=1, padding=patch_size // 2)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        maps = self.body(images)
        h, w = maps[0].shape[-2:]
        resized = [
            F.interpolate(m, size=(h * 2, w * 2), mode="bilinear", align_corners=True) for m in maps
        ]
        return self.pooler(torch.cat(resized, dim=1))

    def feature_dim(self, image_size: int) -> tuple[int, int, int]:
        with torch.no_grad():
            out = self(torch.zeros(1, 3, image_size, image_size))
        return int(out.shape[1]), int(out.shape[2]), int(out.shape[3])


class FeatureAdaptor(nn.Module):
    """A single 1x1 convolution — a per-position linear map of the frozen features."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(dim, dim, kernel_size=1, stride=1)
        nn.init.xavier_normal_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


def _conv_block(in_dim: int, out_dim: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel_size=kernel_size, padding="same"),
        nn.BatchNorm2d(out_dim),
        nn.ReLU(inplace=True),
    )


class Discriminator(nn.Module):
    """A segmentation head, and a classification head that reads the segmentation head.

    The classification head takes the feature map *and* the predicted anomaly map as an
    extra channel, plus the map's own max and mean — so it can say "this image is anomalous"
    on the evidence the segmentation head already found. ``stop_grad`` detaches that path in
    the unsupervised setting, so the image-level loss cannot corrupt the map that every
    pixel metric depends on.
    """

    def __init__(self, dim: int, hidden: int = 1024, stop_grad: bool = True) -> None:
        super().__init__()
        self.stop_grad = stop_grad
        self.seg = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1, stride=1),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, stride=1, bias=False),
        )
        self.dec_head = _conv_block(dim + 1, 128, kernel_size=5)
        self.fc_score = nn.Linear(128 * 2 + 2, 1)

    def forward(self, seg_features: torch.Tensor, cls_features: torch.Tensor):
        anomaly_map = self.seg(seg_features)

        map_for_cls = anomaly_map.detach() if self.stop_grad else anomaly_map
        decoded = self.dec_head(torch.cat((cls_features, map_for_cls), dim=1))

        dec_max = F.adaptive_max_pool2d(decoded, 1)
        dec_avg = F.adaptive_avg_pool2d(decoded, 1)
        map_max = F.adaptive_max_pool2d(anomaly_map, 1)
        map_avg = F.adaptive_avg_pool2d(anomaly_map, 1)
        if self.stop_grad:
            map_max, map_avg = map_max.detach(), map_avg.detach()

        pooled = torch.cat((dec_max, dec_avg, map_max, map_avg), dim=1).flatten(1)
        return anomaly_map, self.fc_score(pooled).squeeze(1)


class AnomalyGenerator(nn.Module):
    """Synthesises anomalies in *feature* space, not pixel space.

    Working on features rather than pixels is what lets a single Gaussian perturbation stand
    in for defects that look nothing alike: the head learns "these features are off the
    normal manifold", not "this is what a scratch looks like". The batch is duplicated so
    every step sees each image both perturbed and (usually) clean.
    """

    def __init__(
        self,
        height: int,
        width: int,
        *,
        perlin_thr: float = 0.2,
        noise_mean: float = 0.0,
        noise_std: float = 0.015,
        overlap: bool = True,
        min_scale: int = 0,
        max_scale: int = 6,
    ) -> None:
        super().__init__()
        self.height, self.width = height, width
        self.perlin_height = 1 << (height - 1).bit_length()
        self.perlin_width = 1 << (width - 1).bit_length()
        self.perlin_thr = perlin_thr
        self.noise_mean, self.noise_std = noise_mean, noise_std
        self.overlap = overlap
        # rand_perlin_2d needs the grid to be divisible by the number of gradient cells, so
        # the largest scale cannot exceed the feature map. Upstream hardcodes 6, which is
        # safe only at its own 64x64 grid; the object crop can produce a smaller one.
        largest = min(self.perlin_height, self.perlin_width).bit_length()
        self.min_scale = min_scale
        self.max_scale = max(min_scale + 1, min(max_scale, largest))

    def generate_perlin(self, batches: int, generator: torch.Generator | None = None):
        masks = []
        for _ in range(batches):
            scale_x = 2 ** int(
                torch.randint(self.min_scale, self.max_scale, (1,), generator=generator)
            )
            scale_y = 2 ** int(
                torch.randint(self.min_scale, self.max_scale, (1,), generator=generator)
            )
            noise = rand_perlin_2d(
                (self.perlin_height, self.perlin_width), (scale_x, scale_y), generator
            )
            noise = F.interpolate(
                noise.reshape(1, 1, self.perlin_height, self.perlin_width),
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=False,
            )
            binarized = torch.where(noise > self.perlin_thr, 1, 0)
            # Half the duplicated copies are left clean, so the head keeps seeing negatives
            # rather than being trained on an all-anomalous batch.
            if float(torch.rand(1, generator=generator)) > 0.5:
                binarized = torch.zeros_like(binarized)
            masks.append(binarized)
        return torch.cat(masks)

    def forward(self, features, adapted, mask, labels, generator=None):
        b, _, h, w = mask.shape
        adapted = torch.cat((adapted, adapted))
        mask = torch.cat((mask, mask))
        labels = torch.cat((labels, labels))
        if features is not None:
            features = torch.cat((features, features))

        noise = torch.normal(
            mean=self.noise_mean,
            std=self.noise_std,
            size=adapted.shape,
            device=adapted.device,
        )
        noise_mask = torch.ones(b * 2, 1, h, w, device=adapted.device)
        if not self.overlap:
            noise_mask = noise_mask * (1 - mask)
        perlin = self.generate_perlin(b * 2, generator).to(adapted.device).float()
        noise_mask = noise_mask * perlin

        mask = torch.where(mask + noise_mask > 0, 1.0, 0.0)
        became_anomalous = mask.reshape(b * 2, -1).any(dim=1).float()
        labels = torch.where(labels + became_anomalous > 0, 1.0, 0.0)

        perturbed_adapted = adapted + noise * noise_mask
        perturbed_features = None if features is None else features + noise * noise_mask
        return perturbed_features, perturbed_adapted, mask, labels


@dataclass(frozen=True)
class SuperSimpleNetConfig(MethodConfig):
    backbone: str = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    patch_size: int = 3
    hidden_dim: int = 1024
    epochs: int = 300
    train_batch_size: int = 32
    seg_lr: float = 2e-4
    dec_lr: float = 2e-4
    adapt_lr: float = 1e-4
    weight_decay: float = 1e-5
    gamma: float = 0.4
    noise_std: float = 0.015
    #: 0.2 for MVTec, 0.6 for VisA upstream. The ConveyorAD defects are small relative to
    #: the object crop, and a higher threshold gives smaller synthetic regions.
    perlin_thr: float = 0.2
    stop_grad: bool = True
    clip_grad: bool = False
    overlap: bool = True
    supervised: bool = False
    #: ``cls`` uses the classification head, ``seg`` the map's maximum. Both are reported
    #: upstream; the head is the method's own answer, so it is the default.
    score_source: str = "cls"
    blur_sigma: float = 4.0
    image_size: int = 256


@register
class SuperSimpleNet(Method):
    name = "supersimplenet"
    frozen_modules = ("extractor",)
    config_class = SuperSimpleNetConfig
    #: The one method here that can use a ``supervised_*`` split: its segmentation head
    #: already trains on a mask, so real defect masks simply join the synthetic ones. Still
    #: opt-in per run via ``supervised=true`` — see :class:`SuperSimpleNetConfig`.
    supports_supervision = True

    def __init__(self, config: SuperSimpleNetConfig | None = None) -> None:
        super().__init__(config or SuperSimpleNetConfig())
        cfg: SuperSimpleNetConfig = self.config  # type: ignore[assignment]
        self.extractor = FeatureExtractor(cfg.backbone, cfg.layers, cfg.patch_size)
        dim, height, width = self.extractor.feature_dim(cfg.image_size)
        self.feature_shape = (dim, height, width)
        self.adaptor = FeatureAdaptor(dim)
        self.discriminator = Discriminator(
            dim, hidden=cfg.hidden_dim, stop_grad=cfg.stop_grad and not cfg.supervised
        )
        self.generator = AnomalyGenerator(
            height,
            width,
            perlin_thr=cfg.perlin_thr,
            noise_std=cfg.noise_std,
            overlap=cfg.overlap and not cfg.supervised,
        )
        self.blur = GaussianBlur(sigma=cfg.blur_sigma)

    def modules(self) -> dict:
        return {
            "extractor": self.extractor,
            "adaptor": self.adaptor,
            "discriminator": self.discriminator,
        }

    # -- training ---------------------------------------------------------------

    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        from torch.utils.data import DataLoader

        from conveyorad.methods.data import frame_dataset

        cfg: SuperSimpleNetConfig = self.config  # type: ignore[assignment]
        torch.manual_seed(cfg.seed)
        self.calibrate_crop(frames)
        self.to_device()

        dataset = frame_dataset(
            frames, self.preprocessor(), with_masks=True, augment=cfg.augment, seed=cfg.seed
        )
        loader = DataLoader(
            dataset,
            batch_size=min(cfg.train_batch_size, max(1, len(frames))),
            shuffle=True,
            drop_last=len(frames) > cfg.train_batch_size,
        )

        optimizer = torch.optim.AdamW(
            [
                {"params": self.adaptor.parameters(), "lr": cfg.adapt_lr, "weight_decay": 0.0},
                {
                    "params": self.discriminator.seg.parameters(),
                    "lr": cfg.seg_lr,
                    "weight_decay": cfg.weight_decay,
                },
                {
                    "params": [
                        *self.discriminator.dec_head.parameters(),
                        *self.discriminator.fc_score.parameters(),
                    ],
                    "lr": cfg.dec_lr,
                    "weight_decay": cfg.weight_decay,
                },
            ]
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(cfg.epochs * 0.8), int(cfg.epochs * 0.9)],
            gamma=cfg.gamma,
        )

        self.adaptor.train()
        self.discriminator.train()
        # Mixed precision: the discriminator's dec_head convolves a 1537-channel map at
        # 2x the backbone grid (64x64 for a 256px input, doubled again by the generator's
        # batch duplication) -- full precision peaks at ~14.6 GiB per step at the default
        # batch size, OOMing a 16 GiB card. Halving activation memory here is what lets the
        # default batch size run at all, and is close to free on top of that.
        amp_enabled = self.device.type == "cuda"
        scaler = torch.amp.GradScaler(self.device.type, enabled=amp_enabled)
        for epoch in range(cfg.epochs):
            running = 0.0
            for batch in loader:
                images = batch["image"].to(self.device)
                masks = batch["mask"].unsqueeze(1).to(self.device)
                labels = batch["label"].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=amp_enabled):
                    loss = self._training_step(images, masks, labels)
                scaler.scale(loss).backward()
                if cfg.clip_grad or cfg.supervised:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.detach())
            scheduler.step()
            if cfg.epochs >= 10 and epoch % max(1, cfg.epochs // 10) == 0:
                print(f"    epoch {epoch}/{cfg.epochs} loss {running / max(1, len(loader)):.4f}")

        self.adaptor.eval()
        self.discriminator.eval()

    def _downsample_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Bilinear then threshold at 0.5, the DestSeg recipe the reference adopts.

        Nearest-neighbour would drop a thin defect entirely at a 4x downsample; averaging
        first and thresholding keeps a region that covers half a feature cell.
        """
        _, height, width = self.feature_shape
        out = F.interpolate(mask, size=(height, width), mode="bilinear", align_corners=True)
        return torch.where(out < 0.5, torch.zeros_like(out), torch.ones_like(out))

    def _training_step(self, images, masks, labels) -> torch.Tensor:
        features = self.extractor(images)
        adapted = self.adaptor(features)
        mask = self._downsample_mask(masks)

        # The JJIMS variant adapts only the segmentation features; the classification head
        # sees the raw ones, perturbed with the same noise.
        noised_features, noised_adapted, mask, labels = self.generator(
            features, adapted, mask, labels
        )
        anomaly_map, score = self.discriminator(
            seg_features=noised_adapted, cls_features=noised_features
        )

        # sigmoid+BCE (inside focal_loss) is on autocast's unsafe list -- fp16 there is
        # numerically unreliable, not just slower -- so this part always runs at full
        # precision regardless of the ambient autocast context.
        with torch.autocast(device_type=anomaly_map.device.type, enabled=False):
            anomaly_map, mask, score, labels = (
                anomaly_map.float(),
                mask.float(),
                score.float(),
                labels.float(),
            )
            seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction="none")
            seg_l1 = truncated_l1(anomaly_map, mask)

            # The two halves are averaged separately: a mask is overwhelmingly background,
            # so a single mean over all pixels would make the anomalous term numerically
            # invisible.
            anomalous = seg_l1[mask > 0]
            normal = seg_l1[mask == 0]
            loss = seg_focal.mean()
            if anomalous.numel():
                loss = loss + anomalous.mean()
            if normal.numel():
                loss = loss + normal.mean()
            return loss + focal_loss(torch.sigmoid(score), labels)

    # -- inference --------------------------------------------------------------

    def _forward(self, images: torch.Tensor, object_mask: torch.Tensor | None = None):
        # The classification head is a learned function of the whole crop, so unlike
        # PatchCore's maximum there is nothing meaningful to mask in it: in Phase 1 the mask
        # narrows this method's pixel metrics but not its image score. ``score_source=seg``
        # takes the map's maximum instead, and that one does honour the mask.
        cfg: SuperSimpleNetConfig = self.config  # type: ignore[assignment]
        features = self.extractor(images)
        adapted = self.adaptor(features)
        anomaly_map, score = self.discriminator(seg_features=adapted, cls_features=features)

        anomaly_map = F.interpolate(
            anomaly_map, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        anomaly_map = torch.sigmoid(self.blur.to(anomaly_map.device)(anomaly_map))

        if cfg.score_source == "cls":
            return anomaly_map, torch.sigmoid(score)
        return anomaly_map, None

    def state(self) -> dict:
        return {"feature_shape": self.feature_shape}

    def load_state(self, state: dict) -> None:
        if state.get("feature_shape"):
            self.feature_shape = tuple(state["feature_shape"])  # type: ignore[assignment]
