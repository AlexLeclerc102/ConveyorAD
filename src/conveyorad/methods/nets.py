"""Building blocks shared by more than one reference method.

Three of the four methods want a frozen WideResNet-50-2 over ``layer2``/``layer3``, all four
want a Gaussian blur on the anomaly map, and two want an optimiser or schedule that is not
in ``torch.optim``. Keeping those here means each method module contains only what is
actually specific to that method.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def pick_device(device: str = "auto") -> torch.device:
    if device != "auto":
        resolved = torch.device(device)
        if resolved.type == "cuda":
            _disable_conv_tf32()
        return resolved
    if torch.cuda.is_available():
        _disable_conv_tf32()
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _disable_conv_tf32() -> None:
    """Make cuDNN convolutions full fp32, matching torch's own matmul default.

    torch already defaults matmul to ``highest`` precision, but leaves cuDNN's TF32 on, so
    convolutions silently run at ~10 mantissa bits while matmuls run at 24. That asymmetry
    is not free here: TF32 makes a score depend on the shape of the batch it was computed
    in. Measured on EfficientAD, the same frame scores 0.0025040 in a batch of six and
    0.0025109 alone — 2.7e-3 relative, against the 1e-4 that
    ``test_the_batch_predictor_matches_direct_prediction`` requires. A benchmark number
    that moves with the eval batch size is not a benchmark number, so convolutions are
    held to the same precision as everything else.
    """
    torch.backends.cudnn.allow_tf32 = False


def freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def gaussian_kernel1d(sigma: float, kernel_size: int | None = None) -> torch.Tensor:
    if kernel_size is None:
        kernel_size = 2 * math.ceil(3 * sigma) + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    x = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


class GaussianBlur(nn.Module):
    """Separable Gaussian smoothing of an anomaly map.

    Every one of the four methods blurs its map before scoring; the kernel differs (5x5 at
    sigma 4 for Dinomaly, 25x25 at sigma 4 for SuperSimpleNet), so both are expressible.
    Separable rather than a single 2-D convolution because at 25x25 that is a 12x saving and
    the map is at full input resolution.
    """

    def __init__(self, sigma: float = 4.0, kernel_size: int | None = None) -> None:
        super().__init__()
        k = gaussian_kernel1d(sigma, kernel_size)
        self.padding = (k.numel() - 1) // 2
        self.register_buffer("weight", k.view(1, 1, 1, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        w = self.weight.expand(c, 1, 1, -1)
        x = F.conv2d(F.pad(x, (self.padding, self.padding, 0, 0), mode="reflect"), w, groups=c)
        w = w.transpose(-1, -2)
        x = F.conv2d(F.pad(x, (0, 0, self.padding, self.padding), mode="reflect"), w, groups=c)
        return x


class WideResNetFeatures(nn.Module):
    """Frozen ImageNet WideResNet-50-2, returning the named intermediate blocks.

    Used by PatchCore and SuperSimpleNet. The two combine the maps differently — PatchCore
    brings ``layer3`` down to ``layer2``'s grid, SuperSimpleNet takes both up to twice
    ``layer2``'s — so this returns the raw list and lets the caller decide.
    """

    def __init__(
        self, layers: Sequence[str] = ("layer2", "layer3"), backbone: str = "wide_resnet50_2"
    ) -> None:
        super().__init__()
        from torchvision.models import get_model
        from torchvision.models.feature_extraction import create_feature_extractor

        model = get_model(backbone, weights="IMAGENET1K_V1")
        self.layers = list(layers)
        self.body = create_feature_extractor(model, return_nodes=self.layers)
        freeze(self.body)

    def train(self, mode: bool = True) -> WideResNetFeatures:
        # The backbone is frozen for good: letting an enclosing .train() flip its
        # BatchNorm layers back into batch-statistics mode would quietly change every
        # feature it produces, and with batches of 8 normal frames that is not a small
        # effect.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.body(x)
        return [out[name] for name in self.layers]


class StableAdamW(torch.optim.Optimizer):
    """AdamW with Adafactor-style update clipping, as used by Dinomaly.

    The update is divided by ``max(1, RMS(update) / clip_threshold)``, which bounds the
    step's root-mean-square regardless of how small the second-moment estimate has become.
    Dinomaly runs at lr 2e-3 on a decoder trained from scratch, where plain AdamW is prone
    to a single huge step early on; this and the 0.1 gradient clip are what keep it stable.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        clip_threshold: float = 1.0,
    ) -> None:
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "amsgrad": amsgrad,
            "clip_threshold": clip_threshold,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                if group["amsgrad"]:
                    torch.maximum(state["max_exp_avg_sq"], exp_avg_sq, out=state["max_exp_avg_sq"])
                    denom_sq = state["max_exp_avg_sq"]
                else:
                    denom_sq = exp_avg_sq

                bias1 = 1 - beta1**step
                bias2 = 1 - beta2**step
                denom = (denom_sq / bias2).sqrt_().add_(group["eps"])
                update = (exp_avg / bias1) / denom

                rms = update.pow(2).mean().sqrt()
                update.div_(max(1.0, float(rms) / group["clip_threshold"]))

                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss


class WarmCosineSchedule:
    """Linear warmup then cosine decay to a non-zero floor, stepped per iteration.

    Not a ``torch.optim.lr_scheduler`` subclass: it is a precomputed array indexed by step,
    which is exactly how Dinomaly does it and makes the schedule trivially inspectable.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_value: float,
        final_value: float,
        total_iters: int,
        warmup_iters: int = 0,
        start_warmup_value: float = 0.0,
    ) -> None:
        import numpy as np

        warmup_iters = min(warmup_iters, total_iters)
        warmup = np.linspace(start_warmup_value, base_value, warmup_iters)
        steps = np.arange(max(total_iters - warmup_iters, 1))
        cosine = final_value + 0.5 * (base_value - final_value) * (
            1 + np.cos(np.pi * steps / len(steps))
        )
        self.schedule = np.concatenate((warmup, cosine))
        self.optimizer = optimizer
        self.step_count = 0

    def step(self) -> float:
        lr = float(self.schedule[min(self.step_count, len(self.schedule) - 1)])
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.step_count += 1
        return lr
