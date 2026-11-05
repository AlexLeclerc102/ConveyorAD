"""Dinomaly (Guo et al., CVPR 2025).

A frozen DINOv2 encoder, a noisy MLP bottleneck, and a ViT decoder trained to reconstruct
the encoder's own intermediate features on normal images. Everything about it is arranged
to stop the decoder becoming an identity function, which is the failure mode of every
reconstruction-based detector — if it can copy its input, it copies defects too and the
residual vanishes:

* **linear attention** in the decoder, which cannot form a sharp one-to-one mapping;
* a **noisy bottleneck** — dropout at the input, middle and output of one MLP;
* a **loose constraint**: eight encoder layers are fused into two groups rather than
  matched layer by layer, and the reconstruction cosine is taken over the whole flattened
  feature map instead of per token;
* **hard mining**, which down-weights the gradient of points the decoder already fits.

Reimplemented from the paper and from the authors' code
(`guojiajeremy/Dinomaly <https://github.com/guojiajeremy/Dinomaly>`_, Apache-2.0).
The encoder comes from timm, which serves the same Facebook checkpoint the reference
downloads by URL — a backbone, not the method. ``tests/test_methods_parity.py`` pins the
token layout against the reference's own ``prepare_tokens``, because a mismatch there would
be silent and would wreck everything downstream.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from conveyorad.index import Frame
from conveyorad.methods import register
from conveyorad.methods.base import Method, MethodConfig
from conveyorad.methods.nets import GaussianBlur, StableAdamW, WarmCosineSchedule, freeze

DEFAULT_ENCODER = "vit_base_patch14_reg4_dinov2.lvd142m"

#: The decoder's normalisation. eps 1e-8 rather than torch's 1e-5, matching the reference.
DecoderNorm = partial(nn.LayerNorm, eps=1e-8)


class LinearAttention(nn.Module):
    """Linear attention with an ``elu(x) + 1`` feature map.

    Deliberately weak. Softmax attention can learn to attend to exactly the token it is
    reconstructing, which turns the decoder into a copier; the kernel here is strictly
    positive and smooth, so every output is a broad mixture of values and a defect cannot
    be routed through untouched. Computing ``k^T v`` first also makes it linear in the
    token count rather than quadratic.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # The reference's README recommends adding this after NaN reports; it costs
        # nothing and the normaliser is a sum of positive terms that can underflow.
        self.eps = eps

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        b, n, c = x.shape
        qkv = (
            self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0

        kv = torch.einsum("...sd,...se->...de", k, v)
        z = 1.0 / (torch.einsum("...sd,...d->...s", q, k.sum(dim=-2)) + self.eps)
        out = torch.einsum("...de,...sd,...s->...se", kv, q, z)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out)), kv


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class NoisyMlp(nn.Module):
    """The bottleneck: one MLP with dropout applied three times.

    Input, middle and output — not the usual once. This is Dinomaly's entire noise
    injection: the decoder never sees the encoder's features cleanly, so it cannot learn to
    pass them through, and it is pushed to reconstruct what is *typical* rather than what is
    present.
    """

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(x)
        x = self.act(self.fc1(x))
        x = self.drop(x)
        return self.drop(self.fc2(x))


class DecoderBlock(nn.Module):
    """A pre-norm transformer block using :class:`LinearAttention`."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer=DecoderNorm,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = LinearAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=nn.GELU, drop=drop)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        y, _ = self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + y
        return x + self.mlp(self.norm2(x))


def modify_grad(x: torch.Tensor, inds: torch.Tensor, factor: float = 0.0) -> torch.Tensor:
    inds = inds.expand_as(x)
    out = x.clone()
    out[inds] *= factor
    return out


def global_cosine_hard_mining(
    encoded: Sequence[torch.Tensor],
    decoded: Sequence[torch.Tensor],
    p: float = 0.9,
    factor: float = 0.0,
) -> torch.Tensor:
    """Dinomaly's loose reconstruction loss with hard mining.

    Two separate relaxations, both load-bearing:

    * the cosine is taken over the **whole flattened feature map**, not per token, so the
      decoder is asked to reproduce the map's overall direction rather than each position
      exactly — a point-wise constraint is what lets a decoder overfit to identity;
    * a backward hook scales down the gradient of every point already closer than the
      ``1 - p`` quantile, so training keeps working on the points it gets wrong instead of
      driving the easy ones' residual to zero (which would also drive a defect's residual
      down at test time).
    """
    cos = nn.CosineSimilarity()
    loss = torch.zeros((), device=decoded[0].device)
    for a, b in zip(encoded, decoded, strict=True):
        a = a.detach()  # the encoder is the target, never a gradient path
        with torch.no_grad():
            point_dist = 1 - cos(a, b).unsqueeze(1)
        k = max(1, int(point_dist.numel() * (1 - p)))
        threshold = torch.topk(point_dist.reshape(-1), k=k)[0][-1]

        loss = loss + torch.mean(1 - cos(a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)))
        if b.requires_grad:
            b.register_hook(partial(modify_grad, inds=point_dist < threshold, factor=factor))
    return loss / len(encoded)


class ViTill(nn.Module):
    """Frozen encoder, noisy bottleneck, linear-attention decoder."""

    def __init__(
        self,
        encoder: nn.Module,
        bottleneck: nn.ModuleList,
        decoder: nn.ModuleList,
        *,
        target_layers: Sequence[int] = (2, 3, 4, 5, 6, 7, 8, 9),
        fuse_layer_encoder: Sequence[Sequence[int]] = ((0, 1, 2, 3), (4, 5, 6, 7)),
        fuse_layer_decoder: Sequence[Sequence[int]] = ((0, 1, 2, 3), (4, 5, 6, 7)),
        num_prefix_tokens: int = 5,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = list(target_layers)
        self.fuse_layer_encoder = [list(g) for g in fuse_layer_encoder]
        self.fuse_layer_decoder = [list(g) for g in fuse_layer_decoder]
        self.num_prefix_tokens = num_prefix_tokens

    @staticmethod
    def fuse(features: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.stack(list(features), dim=1).mean(dim=1)

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Patch embedding, class and register tokens, positional embedding.

        timm's ``_pos_embed`` inserts the register tokens straight after the class token,
        which is the layout the reference's vendored DINOv2 produces. The parity test pins
        that rather than trusting it.
        """
        x = self.encoder.patch_embed(x)
        x = self.encoder._pos_embed(x)
        return self.encoder.norm_pre(x)

    def forward(self, x: torch.Tensor):
        x = self.prepare_tokens(x)

        encoded = []
        for i, block in enumerate(self.encoder.blocks):
            if i > self.target_layers[-1]:
                break  # layers past the last target are never needed, so never run
            with torch.no_grad():
                x = block(x)
            if i in self.target_layers:
                encoded.append(x)

        side = int(math.sqrt(encoded[0].shape[1] - self.num_prefix_tokens))

        x = self.fuse(encoded)
        for block in self.bottleneck:
            x = block(x)

        decoded = []
        for block in self.decoder:
            x = block(x)
            decoded.append(x)
        decoded = decoded[::-1]  # decoder block k reconstructs encoder layer k

        en = [self.fuse([encoded[i] for i in group]) for group in self.fuse_layer_encoder]
        de = [self.fuse([decoded[i] for i in group]) for group in self.fuse_layer_decoder]
        en = [e[:, self.num_prefix_tokens :, :] for e in en]
        de = [d[:, self.num_prefix_tokens :, :] for d in de]

        batch = x.shape[0]
        en = [e.permute(0, 2, 1).reshape(batch, -1, side, side).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape(batch, -1, side, side).contiguous() for d in de]
        return en, de


def anomaly_map(encoded, decoded, out_size: int) -> torch.Tensor:
    """Mean over the fused groups of ``1 - cosine`` between encoder and decoder features."""
    maps = []
    for a, b in zip(encoded, decoded, strict=True):
        a_map = 1 - F.cosine_similarity(a, b)
        a_map = F.interpolate(
            a_map.unsqueeze(1), size=out_size, mode="bilinear", align_corners=True
        )
        maps.append(a_map)
    return torch.cat(maps, dim=1).mean(dim=1, keepdim=True)


@dataclass(frozen=True)
class DinomalyConfig(MethodConfig):
    encoder: str = DEFAULT_ENCODER
    #: 392 is 28x28 patches of 14 px, the reference's geometry.
    image_size: int = 392
    target_layers: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9)
    fuse_groups: tuple[tuple[int, ...], ...] = ((0, 1, 2, 3), (4, 5, 6, 7))
    decoder_depth: int = 8
    mlp_ratio: float = 4.0
    bottleneck_dropout: float = 0.2
    steps: int = 5000
    train_batch_size: int = 16
    lr: float = 2e-3
    final_lr: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    #: Hard-mining ratio, ramped from 0 to this over ``hm_warmup`` steps.
    hm_p: float = 0.9
    hm_factor: float = 0.1
    hm_warmup: int = 1000
    #: Image score is the mean of the top fraction of map pixels, not the maximum: a single
    #: hot pixel is noise, and the reference found 1 % more stable.
    top_ratio: float = 0.01
    blur_sigma: float = 4.0
    blur_kernel: int = 5
    train_batch_size_eval: int = 8


@register
class Dinomaly(Method):
    name = "dinomaly"
    #: The encoder is frozen and comes from timm, so it is moved and evaluated like any
    #: other module but kept out of the checkpoint.
    frozen_modules = ("encoder",)
    config_class = DinomalyConfig

    def __init__(self, config: DinomalyConfig | None = None) -> None:
        super().__init__(config or DinomalyConfig())
        cfg: DinomalyConfig = self.config  # type: ignore[assignment]
        self.model = build_vitill(cfg)
        self.blur = GaussianBlur(sigma=cfg.blur_sigma, kernel_size=cfg.blur_kernel)

    def modules(self) -> dict:
        return {
            "encoder": self.model.encoder,
            "bottleneck": self.model.bottleneck,
            "decoder": self.model.decoder,
        }

    def trainable(self) -> list[nn.Parameter]:
        return [
            *self.model.bottleneck.parameters(),
            *self.model.decoder.parameters(),
        ]

    # -- training ---------------------------------------------------------------

    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        from torch.utils.data import DataLoader

        from conveyorad.methods.data import frame_dataset

        cfg: DinomalyConfig = self.config  # type: ignore[assignment]
        torch.manual_seed(cfg.seed)
        self.calibrate_crop(frames)
        self.to_device()

        dataset = frame_dataset(frames, self.preprocessor(), augment=cfg.augment, seed=cfg.seed)
        loader = DataLoader(
            dataset,
            batch_size=min(cfg.train_batch_size, max(1, len(frames))),
            shuffle=True,
            drop_last=len(frames) > cfg.train_batch_size,
        )

        optimizer = StableAdamW(
            self.trainable(),
            lr=cfg.lr,
            betas=(0.9, 0.999),
            weight_decay=cfg.weight_decay,
            amsgrad=True,
            eps=1e-10,
        )
        schedule = WarmCosineSchedule(optimizer, cfg.lr, cfg.final_lr, cfg.steps, cfg.warmup_steps)

        self.model.bottleneck.train()
        self.model.decoder.train()
        self.model.encoder.eval()

        step = 0
        while step < cfg.steps:
            for batch in loader:
                if step >= cfg.steps:
                    break
                images = batch["image"].to(self.device)
                encoded, decoded = self.model(images)
                # The mining ratio ramps up: at step 0 every point counts, so the decoder
                # first learns the easy bulk, and only then is pushed onto the tail.
                p = min(cfg.hm_p * step / max(1, cfg.hm_warmup), cfg.hm_p)
                loss = global_cosine_hard_mining(encoded, decoded, p=p, factor=cfg.hm_factor)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.trainable(), max_norm=cfg.grad_clip)
                schedule.step()
                optimizer.step()
                if cfg.steps >= 100 and step % max(1, cfg.steps // 10) == 0:
                    print(f"    step {step}/{cfg.steps} loss {float(loss):.4f} p={p:.2f}")
                step += 1

        self.model.eval()

    # -- inference --------------------------------------------------------------

    def _forward(self, images: torch.Tensor, object_mask: torch.Tensor | None = None):
        encoded, decoded = self.model(images)
        maps = anomaly_map(encoded, decoded, images.shape[-1])
        return self.blur.to(maps.device)(maps), None

    def score_from_map(self, maps: torch.Tensor) -> torch.Tensor:
        """Mean of the hottest ``top_ratio`` of pixels, the reference's pooling."""
        cfg: DinomalyConfig = self.config  # type: ignore[assignment]
        flat = maps.flatten(1)
        k = max(1, int(flat.shape[1] * cfg.top_ratio))
        return torch.topk(flat, k, dim=1).values.mean(dim=1)


def build_vitill(cfg: DinomalyConfig) -> ViTill:
    import timm

    encoder = timm.create_model(
        cfg.encoder, pretrained=True, img_size=cfg.image_size, num_classes=0
    )
    freeze(encoder)
    embed_dim = encoder.embed_dim
    num_heads = encoder.blocks[0].attn.num_heads
    num_prefix = getattr(encoder, "num_prefix_tokens", 1)

    # The two fusion groups index encoder layers and decoder blocks by position, so a
    # mismatch shows up much later as an opaque IndexError inside the forward pass.
    flat = [i for group in cfg.fuse_groups for i in group]
    if flat and max(flat) >= len(cfg.target_layers):
        raise ValueError(
            f"fuse_groups index {max(flat)} exceeds {len(cfg.target_layers)} target layers"
        )
    if flat and max(flat) >= cfg.decoder_depth:
        raise ValueError(f"fuse_groups index {max(flat)} exceeds decoder_depth {cfg.decoder_depth}")
    if len(cfg.target_layers) != cfg.decoder_depth:
        raise ValueError(
            f"decoder_depth {cfg.decoder_depth} must match the {len(cfg.target_layers)} "
            "target layers it reconstructs"
        )

    bottleneck = nn.ModuleList(
        [NoisyMlp(embed_dim, embed_dim * 4, embed_dim, drop=cfg.bottleneck_dropout)]
    )
    decoder = nn.ModuleList(
        DecoderBlock(embed_dim, num_heads, mlp_ratio=cfg.mlp_ratio, qkv_bias=True)
        for _ in range(cfg.decoder_depth)
    )
    for module in list(bottleneck) + list(decoder):
        module.apply(_init_weights)

    return ViTill(
        encoder,
        bottleneck,
        decoder,
        target_layers=cfg.target_layers,
        fuse_layer_encoder=cfg.fuse_groups,
        fuse_layer_decoder=cfg.fuse_groups,
        num_prefix_tokens=num_prefix,
    )


def _init_weights(module: nn.Module) -> None:
    """Small truncated-normal init, as the reference uses.

    std 0.01 clipped to +-0.03 — much tighter than the usual 0.02 unclipped. With lr 2e-3
    on a decoder trained from scratch, a normal init takes a first step large enough to
    matter, and this plus the 0.1 gradient clip is what keeps the run stable.
    """
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
