"""EfficientAD (Batzner et al., WACV 2024).

A student-teacher pair of Patch Description Networks plus an autoencoder. The student
regresses the frozen teacher's features on normal images; a defect is where it fails. The
autoencoder branch adds a global, low-capacity reconstruction, and the student is also asked
to predict *the autoencoder's* output — so the combined score separates "the student cannot
match the teacher here" (local, structural) from "the autoencoder and the student disagree"
(global, logical).

Reimplemented from the paper and from the unofficial reference implementation
(`nelson1425/EfficientAD <https://github.com/nelson1425/EfficientAD>`_, Apache-2.0);
``tests/test_methods_parity.py`` checks module by module that it matches tensor for tensor.

**Teacher weights.** The PDN teachers are distilled from a WideResNet-101-2 over 60 000
ImageNet iterations. That is not reproducible here (and would dominate this project's
compute), so the architecture is ours and the published ``teacher_small.pth`` /
``teacher_medium.pth`` state dicts are loaded into it — weights, not code, and they map onto
these modules one to one. They ship in that repository's ``models/`` directory; put them in
``outputs/weights/efficientad/``, or clone the repository under the reference root
(:func:`conveyorad.index.default_reference_root`), or pass ``--set teacher_weights=...``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from conveyorad.index import Frame, default_reference_root
from conveyorad.methods import register
from conveyorad.methods.base import Method, MethodConfig
from conveyorad.methods.data import normalize

#: Where the reference checkouts live (``CONVEYORAD_REFERENCE_ROOT``, else next to this repo).
REFERENCE_ROOT = default_reference_root()

#: Where the published teacher state dicts are looked for, in order.
TEACHER_SEARCH_PATHS = (
    Path("outputs/weights/efficientad"),
    REFERENCE_ROOT / "EfficientAD" / "models",
)

#: The PDN's total downsampling, and the receptive-field crop it costs at each border.
PDN_STRIDE = 4
PDN_BORDER = 4

#: ``torch.quantile`` refuses tensors beyond roughly 2**24 elements. The hard-feature loss
#: takes a quantile over the whole (N, 384, H, W) distance tensor, which passes at the
#: reference's batch size of 1 and fails at the batch sizes a GPU makes worth using.
QUANTILE_INPUT_LIMIT = 2**24


def large_quantile(values: torch.Tensor, q: float, *, generator=None) -> torch.Tensor:
    """``torch.quantile`` with a random subsample when the tensor is too large for it.

    Subsampling rather than sorting: the quantile is used as a threshold on 10^7 values, so
    a few million samples pin it far more precisely than the loss needs, and an exact sort
    of the full tensor every iteration would cost more than the forward pass.
    """
    flat = values.flatten()
    if flat.numel() <= QUANTILE_INPUT_LIMIT:
        return torch.quantile(flat, q=q)
    index = torch.randint(
        flat.numel(), (QUANTILE_INPUT_LIMIT,), device=flat.device, generator=generator
    )
    return torch.quantile(flat[index], q=q)


def get_pdn_small(out_channels: int = 384, padding: bool = False) -> nn.Sequential:
    pad = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 128, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad),
        nn.Conv2d(128, 256, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad),
        nn.Conv2d(256, 256, kernel_size=3, padding=1 * pad),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, out_channels, kernel_size=4),
    )


def get_pdn_medium(out_channels: int = 384, padding: bool = False) -> nn.Sequential:
    pad = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(3, 256, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad),
        nn.Conv2d(256, 512, kernel_size=4, padding=3 * pad),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad),
        nn.Conv2d(512, 512, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, 512, kernel_size=3, padding=1 * pad),
        nn.ReLU(inplace=True),
        nn.Conv2d(512, out_channels, kernel_size=4),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
    )


def pdn_output_size(image_size: int) -> int:
    """Side of the feature map an unpadded PDN produces for a square input."""
    return image_size // PDN_STRIDE - 2 * PDN_BORDER


#: The reference autoencoder's decoder upsample ladder, valid only at a 256 px input.
REFERENCE_UPSAMPLE_SIZES = (3, 8, 15, 32, 63, 127)
REFERENCE_IMAGE_SIZE = 256


def autoencoder_upsample_sizes(image_size: int) -> list[int]:
    """The decoder's six intermediate sizes for a given input size.

    The reference hardcodes ``[3, 8, 15, 32, 63, 127]``, which silently restricts it to
    256 px inputs — and this benchmark needs other sizes, because the object crop and
    Dinomaly's 392 px grid pull the input around. The ladder is *not* a clean derivation:
    each decoder block's ``Conv2d(kernel_size=4, padding=2)`` adds one pixel, so the
    post-convolution sizes come out as 4, 9, 16, 33, 64, 128 — a doubling sequence with two
    stray increments that no formula reproduces. Rather than invent a different ladder and
    call it the same method, this scales the reference proportionally, which is exact at
    256 (pinned in ``tests/test_methods_parity.py``) and monotonic everywhere else.
    """
    if image_size == REFERENCE_IMAGE_SIZE:
        return list(REFERENCE_UPSAMPLE_SIZES)
    scale = image_size / REFERENCE_IMAGE_SIZE
    return [max(1, round(size * scale)) for size in REFERENCE_UPSAMPLE_SIZES]


class Autoencoder(nn.Module):
    """Convolutional encoder to a 1x1x64 bottleneck, decoder back to the PDN's grid.

    The bottleneck is the point: it is far too small to reconstruct a defect, so a defect
    survives as a discrepancy rather than being copied through.
    """

    def __init__(self, out_channels: int = 384, image_size: int = 256) -> None:
        super().__init__()
        final = pdn_output_size(image_size)
        self.sizes = autoencoder_upsample_sizes(image_size)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=max(1, image_size // 32), stride=1, padding=0),
        )
        blocks: list[nn.Module] = []
        for _ in range(6):
            blocks += [
                nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
            ]
        self.decoder_blocks = nn.ModuleList(
            nn.Sequential(*blocks[i * 3 : i * 3 + 3]) for i in range(6)
        )
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1),
        )
        self.final_size = final

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        for size, block in zip(self.sizes, self.decoder_blocks, strict=True):
            x = block(F.interpolate(x, size=(size, size), mode="bilinear"))
        x = F.interpolate(x, size=(self.final_size, self.final_size), mode="bilinear")
        return self.head(x)


def find_teacher_weights(model_size: str, explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"teacher weights not found: {path}")
        return path
    name = f"teacher_{model_size}.pth"
    for directory in TEACHER_SEARCH_PATHS:
        candidate = directory / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"no {name} under {[str(d) for d in TEACHER_SEARCH_PATHS]}. The PDN teacher is "
        "distilled from ImageNet over 60k iterations, which this repository does not redo: "
        "download the published teacher_small.pth / teacher_medium.pth from "
        "https://github.com/nelson1425/EfficientAD/tree/main/models into "
        "outputs/weights/efficientad/."
    )


@dataclass(frozen=True)
class EfficientADConfig(MethodConfig):
    model_size: str = "small"
    out_channels: int = 384
    steps: int = 70000
    lr: float = 1e-4
    weight_decay: float = 1e-5
    #: The reference trains at batch size 1; larger is faster on a GPU and changes the
    #: hard-loss quantile's meaning slightly, so it is explicit rather than implied.
    train_batch_size: int = 1
    #: Only the top 0.1 % of squared distances are penalised, so the student is not pushed
    #: to imitate the teacher everywhere — that is what keeps a *normal* image's residual
    #: from being driven to zero along with everything else.
    hard_quantile: float = 0.999
    #: Quantiles of the validation maps used to put the two branches on one scale.
    quantile_start: float = 0.9
    quantile_end: float = 0.995
    teacher_weights: str | None = None
    imagenet_dir: str | None = None
    image_size: int = 256


@register
class EfficientAD(Method):
    name = "efficientad"
    config_class = EfficientADConfig

    def __init__(self, config: EfficientADConfig | None = None) -> None:
        super().__init__(config or EfficientADConfig())
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        builder = get_pdn_small if cfg.model_size == "small" else get_pdn_medium
        self.teacher = builder(cfg.out_channels, padding=False)
        self.student = builder(2 * cfg.out_channels, padding=False)
        self.autoencoder = Autoencoder(cfg.out_channels, image_size=cfg.image_size)
        self.teacher_mean: torch.Tensor | None = None
        self.teacher_std: torch.Tensor | None = None
        self.quantiles: dict[str, float] = {}
        self._teacher_loaded = False

    def modules(self) -> dict:
        return {
            "teacher": self.teacher,
            "student": self.student,
            "autoencoder": self.autoencoder,
        }

    def load_teacher(self) -> None:
        if self._teacher_loaded:
            return
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        path = find_teacher_weights(cfg.model_size, cfg.teacher_weights)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.teacher.load_state_dict(state)
        self._teacher_loaded = True

    # -- training ---------------------------------------------------------------

    def _batches(self, frames: Sequence[Frame], pre, batch_size: int):

        for start in range(0, len(frames), batch_size):
            chunk = frames[start : start + batch_size]
            masks = [pre.object_mask(f) if pre.crop is not None else None for f in chunk]
            images = np.stack([pre.image(f, m) for f, m in zip(chunk, masks, strict=True)])
            yield images

    @torch.no_grad()
    def _teacher_normalization(self, frames, pre) -> None:
        """Per-channel mean and std of the teacher's features over the training set.

        Two passes, as in the reference: the mean first, then the variance around it. It is
        what puts the teacher's raw activations on a scale the student's fresh weights can
        reach, and it must be recomputed for every training pool — a mean carried over from
        another camera would bias every distance.
        """
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        means = []
        for images in self._batches(frames, pre, cfg.batch_size):
            out = self.teacher(normalize(images).to(self.device))
            means.append(out.mean(dim=(0, 2, 3)))
        mean = torch.stack(means).mean(dim=0)[None, :, None, None]

        variances = []
        for images in self._batches(frames, pre, cfg.batch_size):
            out = self.teacher(normalize(images).to(self.device))
            variances.append(((out - mean) ** 2).mean(dim=(0, 2, 3)))
        var = torch.stack(variances).mean(dim=0)[None, :, None, None]

        self.teacher_mean = mean
        self.teacher_std = torch.sqrt(var)

    def _normalized_teacher(self, images: torch.Tensor) -> torch.Tensor:
        out = self.teacher(images)
        return (out - self.teacher_mean) / self.teacher_std

    def loss(
        self, image_st: torch.Tensor, image_ae: torch.Tensor, image_penalty: torch.Tensor | None
    ) -> tuple[torch.Tensor, dict]:
        """The paper's three unweighted terms, plus the optional ImageNet penalty."""
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        c = cfg.out_channels

        with torch.no_grad():
            teacher_st = self._normalized_teacher(image_st)
        student_st = self.student(image_st)[:, :c]
        distance_st = (teacher_st - student_st) ** 2
        # torch.quantile has no half-precision kernel, and a threshold on a squared
        # difference is exactly the kind of statistic that wants full range anyway --
        # always compute it at full precision regardless of the ambient autocast context.
        with torch.autocast(device_type=distance_st.device.type, enabled=False):
            distance_st_fp32 = distance_st.float()
            d_hard = large_quantile(distance_st_fp32, cfg.hard_quantile)
            loss_hard = torch.mean(distance_st_fp32[distance_st_fp32 >= d_hard])

        loss_st = loss_hard
        loss_penalty = None
        if image_penalty is not None:
            # Keeps the student from generalising to images the teacher was trained on but
            # this class never contains: without it the student can learn a mapping that
            # happens to work off-distribution, which shrinks the residual on real defects.
            loss_penalty = torch.mean(self.student(image_penalty)[:, :c] ** 2)
            loss_st = loss_hard + loss_penalty

        ae_output = self.autoencoder(image_ae)
        with torch.no_grad():
            teacher_ae = self._normalized_teacher(image_ae)
        student_ae = self.student(image_ae)[:, c:]
        loss_ae = torch.mean((teacher_ae - ae_output) ** 2)
        loss_stae = torch.mean((ae_output - student_ae) ** 2)

        total = loss_st + loss_ae + loss_stae
        parts = {
            "hard": round(float(loss_hard.detach()), 5),
            "ae": round(float(loss_ae.detach()), 5),
            "stae": round(float(loss_stae.detach()), 5),
        }
        if loss_penalty is not None:
            parts["penalty"] = round(float(loss_penalty.detach()), 5)
        return total, parts

    def fit(self, frames: Sequence[Frame], val_frames: Sequence[Frame] | None = None) -> None:
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        torch.manual_seed(cfg.seed)
        self.load_teacher()
        self.calibrate_crop(frames)
        self.to_device()
        self.teacher.eval()

        pre = self.preprocessor()
        self._teacher_normalization(frames, pre)

        optimizer = torch.optim.Adam(
            itertools.chain(self.student.parameters(), self.autoencoder.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, int(0.95 * cfg.steps)), gamma=0.1
        )
        penalty = _penalty_images(cfg, self.device)

        self.student.train()
        self.autoencoder.train()
        # Measured GPU-bound, not data-bound (45ms/step forward+backward vs 0.8ms/step
        # batch prep) -- mixed precision is the lever that actually helps here.
        amp_enabled = self.device.type == "cuda"
        scaler = torch.amp.GradScaler(self.device.type, enabled=amp_enabled)
        order = _infinite_batches(frames, pre, cfg, seed=cfg.seed)
        for step in range(cfg.steps):
            image_st, image_ae = next(order)
            image_st = image_st.to(self.device)
            image_ae = image_ae.to(self.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=amp_enabled):
                total, parts = self.loss(image_st, image_ae, next(penalty))
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if cfg.steps >= 100 and step % max(1, cfg.steps // 10) == 0:
                print(f"    step {step}/{cfg.steps} loss {float(total):.4f} {parts}")

        self.student.eval()
        self.autoencoder.eval()
        self._calibrate_quantiles(val_frames or frames, pre)

    @torch.no_grad()
    def _calibrate_quantiles(self, frames: Sequence[Frame], pre) -> None:
        """Put the two branches on a common scale using anomaly-free maps.

        Without this the combination ``0.5 * map_st + 0.5 * map_ae`` is dominated by
        whichever branch happens to have the larger raw magnitude. The quantiles come from
        normal images only, which is why the one-class splits ship an OK-only validation set.
        """
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        st_maps, ae_maps = [], []
        for images in self._batches(frames, pre, cfg.batch_size):
            _, map_st, map_ae = self._raw_maps(normalize(images).to(self.device))
            st_maps.append(map_st.flatten())
            ae_maps.append(map_ae.flatten())
        st = torch.cat(st_maps)
        ae = torch.cat(ae_maps)
        self.quantiles = {
            "st_start": float(large_quantile(st, cfg.quantile_start)),
            "st_end": float(large_quantile(st, cfg.quantile_end)),
            "ae_start": float(large_quantile(ae, cfg.quantile_start)),
            "ae_end": float(large_quantile(ae, cfg.quantile_end)),
        }

    # -- inference --------------------------------------------------------------

    def _raw_maps(self, images: torch.Tensor):
        cfg: EfficientADConfig = self.config  # type: ignore[assignment]
        c = cfg.out_channels
        teacher = self._normalized_teacher(images)
        student = self.student(images)
        ae = self.autoencoder(images)
        map_st = torch.mean((teacher - student[:, :c]) ** 2, dim=1, keepdim=True)
        map_ae = torch.mean((ae - student[:, c:]) ** 2, dim=1, keepdim=True)
        return None, map_st, map_ae

    def _forward(self, images: torch.Tensor, object_mask: torch.Tensor | None = None):
        _, map_st, map_ae = self._raw_maps(images)
        q = self.quantiles
        if q:
            map_st = 0.1 * (map_st - q["st_start"]) / (q["st_end"] - q["st_start"])
            map_ae = 0.1 * (map_ae - q["ae_start"]) / (q["ae_end"] - q["ae_start"])
        combined = 0.5 * map_st + 0.5 * map_ae
        # The unpadded PDN drops PDN_BORDER cells at each edge; padding them back before
        # the upsample keeps the map aligned with the input instead of stretching it.
        combined = F.pad(combined, (PDN_BORDER,) * 4)
        combined = F.interpolate(
            combined, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        return combined, None

    # -- persistence ------------------------------------------------------------

    def state(self) -> dict:
        return {
            "teacher_mean": None if self.teacher_mean is None else self.teacher_mean.cpu(),
            "teacher_std": None if self.teacher_std is None else self.teacher_std.cpu(),
            "quantiles": self.quantiles,
        }

    def load_state(self, state: dict) -> None:
        mean, std = state.get("teacher_mean"), state.get("teacher_std")
        self.teacher_mean = None if mean is None else mean.to(self.device)
        self.teacher_std = None if std is None else std.to(self.device)
        self.quantiles = state.get("quantiles", {})
        self._teacher_loaded = True  # the checkpoint carries the teacher's state dict


def _infinite_batches(frames: Sequence[Frame], pre, cfg: EfficientADConfig, seed: int):
    """Endless shuffled batches of ``(image_st, image_ae)``.

    The two views differ only in the colour jitter applied to the autoencoder's input: the
    student-teacher branch sees the clean image, the autoencoder a jittered one, so the
    reconstruction branch cannot lean on exact colours.
    """

    rng = np.random.default_rng(seed)
    cached = [pre.image(f, pre.object_mask(f) if pre.crop is not None else None) for f in frames]
    while True:
        order = rng.permutation(len(cached))
        for start in range(0, len(order), cfg.train_batch_size):
            picked = [cached[i] for i in order[start : start + cfg.train_batch_size]]
            if not picked:
                continue
            batch = np.stack(picked)
            yield normalize(batch), normalize(_colour_jitter(batch, rng))


def _colour_jitter(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One of brightness / contrast / saturation at 0.2, as the reference does."""
    out = images.astype(np.float32)
    choice = int(rng.integers(3))
    factor = float(rng.uniform(0.8, 1.2))
    if choice == 0:
        out = out * factor
    elif choice == 1:
        mean = out.mean(axis=(1, 2, 3), keepdims=True)
        out = (out - mean) * factor + mean
    else:
        grey = out.mean(axis=3, keepdims=True)
        out = (out - grey) * factor + grey
    return np.clip(out, 0, 255).astype(np.uint8)


def _penalty_images(cfg: EfficientADConfig, device):
    """Endless ImageNet batches for the penalty term, or endless None when disabled."""
    if not cfg.imagenet_dir:
        return itertools.repeat(None)
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.datasets import ImageFolder

    transform = transforms.Compose(
        [
            transforms.Resize((2 * cfg.image_size, 2 * cfg.image_size)),
            transforms.RandomGrayscale(0.3),
            transforms.CenterCrop(cfg.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    loader = DataLoader(
        ImageFolder(Path(cfg.imagenet_dir).expanduser(), transform=transform),
        batch_size=cfg.train_batch_size,
        shuffle=True,
        drop_last=True,
    )

    def stream():
        while True:
            for images, _ in loader:
                yield images.to(device)

    return stream()
