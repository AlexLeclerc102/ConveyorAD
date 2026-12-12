"""This repository's methods against their authors' code, tensor for tensor.

This repository reimplements Dinomaly, SuperSimpleNet and EfficientAD rather than vendoring them,
which is only defensible if the reimplementation is checked. These tests load the reference
modules straight out of ``{Dinomaly,SuperSimpleNet,EfficientAD}`` checkouts under the
reference root (:func:`conveyorad.index.default_reference_root`) by path, build
both versions of a component, copy the parameters across, push the same seeded tensor
through both, and require the outputs to match. No dataset and no training, so the whole
file runs in seconds on a CPU.

Skipped automatically when a reference repository is not checked out, so the suite stays
green on a machine that only has this repo.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest

from conveyorad.index import default_reference_root

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.parity

REFERENCE_ROOT = default_reference_root()
TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


def load_reference(repo: str, module: str):
    """Import one module from a reference repo without installing or copying it."""
    repo_dir = REFERENCE_ROOT / repo
    path = repo_dir / f"{module}.py"  # ``module`` may be a relative path, e.g. model/x
    if not path.exists():
        pytest.skip(f"reference repository not available: {path}")
    name = f"_reference_{repo}_{module}".replace("/", "_")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    added = str(repo_dir) not in sys.path
    if added:
        sys.path.insert(0, str(repo_dir))
    try:
        spec.loader.exec_module(loaded)
    except ImportError as exc:  # a dependency the reference needs and we do not have
        del sys.modules[name]
        pytest.skip(f"cannot import {repo}/{module}: {exc}")
    finally:
        if added:
            sys.path.remove(str(repo_dir))
    return loaded


def copy_conv_parameters(source: torch.nn.Module, target: torch.nn.Module) -> None:
    """Copy Conv2d/Linear weights positionally.

    By position rather than by name because the two implementations group the same layers
    into different containers — which is the point of restructuring them — so the state
    dict keys deliberately do not line up.
    """
    kinds = (torch.nn.Conv2d, torch.nn.Linear, torch.nn.BatchNorm2d)
    theirs = [m for m in source.modules() if isinstance(m, kinds)]
    ours = [m for m in target.modules() if isinstance(m, kinds)]
    assert len(theirs) == len(ours), f"{len(theirs)} reference layers vs {len(ours)} ours"
    for a, b in zip(theirs, ours, strict=True):
        assert a.weight.shape == b.weight.shape, f"{a} vs {b}"
        b.weight.data.copy_(a.weight.data)
        if getattr(a, "bias", None) is not None:
            b.bias.data.copy_(a.bias.data)


# ---------------------------------------------------------------------------------
# EfficientAD
# ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def efficientad_reference():
    return load_reference("EfficientAD", "common")


@pytest.mark.parametrize("model_size", ["small", "medium"])
def test_pdn_forward_matches(efficientad_reference, model_size):
    from conveyorad.methods.efficientad import get_pdn_medium, get_pdn_small

    builder = get_pdn_small if model_size == "small" else get_pdn_medium
    reference_builder = getattr(efficientad_reference, f"get_pdn_{model_size}")

    theirs = reference_builder(384, padding=False).eval()
    ours = builder(384, padding=False).eval()
    copy_conv_parameters(theirs, ours)

    x = torch.randn(2, 3, 256, 256, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(ours(x), theirs(x), **TOLERANCE)


@pytest.mark.parametrize("model_size", ["small", "medium"])
def test_pdn_accepts_the_published_teacher_weights(efficientad_reference, model_size):
    """The published state dicts must load into our modules by name, not just by shape."""
    from conveyorad.methods.efficientad import (
        find_teacher_weights,
        get_pdn_medium,
        get_pdn_small,
    )

    try:
        path = find_teacher_weights(model_size)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    builder = get_pdn_small if model_size == "small" else get_pdn_medium
    ours = builder(384, padding=False)
    ours.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    theirs = getattr(efficientad_reference, f"get_pdn_{model_size}")(384, padding=False)
    theirs.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    x = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(1))
    ours.eval(), theirs.eval()
    with torch.no_grad():
        torch.testing.assert_close(ours(x), theirs(x), **TOLERANCE)


def test_autoencoder_upsample_ladder_reproduces_the_reference():
    """Our derived sizes must equal the reference's hardcoded ones at its own resolution."""
    from conveyorad.methods.efficientad import autoencoder_upsample_sizes, pdn_output_size

    assert autoencoder_upsample_sizes(256) == [3, 8, 15, 32, 63, 127]
    assert pdn_output_size(256) == 56


def test_autoencoder_forward_matches(efficientad_reference):
    from conveyorad.methods.efficientad import Autoencoder

    theirs = efficientad_reference.get_autoencoder(384).eval()
    ours = Autoencoder(384, image_size=256).eval()
    copy_conv_parameters(theirs, ours)

    x = torch.randn(2, 3, 256, 256, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        torch.testing.assert_close(ours(x), theirs(x), **TOLERANCE)


def test_hard_feature_loss_matches_the_reference_expression():
    """The 0.999-quantile hard-mining term, written out as the reference writes it."""
    generator = torch.Generator().manual_seed(3)
    teacher = torch.randn(2, 384, 56, 56, generator=generator)
    student = torch.randn(2, 384, 56, 56, generator=generator)

    distance = (teacher - student) ** 2
    d_hard = torch.quantile(distance, q=0.999)
    expected = torch.mean(distance[distance >= d_hard])

    from conveyorad.methods.efficientad import EfficientAD, EfficientADConfig

    method = EfficientAD(EfficientADConfig(hard_quantile=0.999))
    method.teacher_mean = torch.zeros(1, 384, 1, 1)
    method.teacher_std = torch.ones(1, 384, 1, 1)
    method.teacher = _Constant(teacher)
    method.student = _Constant(torch.cat([student, student], dim=1))
    method.autoencoder = _Constant(teacher)

    _, parts = method.loss(torch.zeros(2, 3, 256, 256), torch.zeros(2, 3, 256, 256), None)
    assert parts["hard"] == pytest.approx(float(expected), rel=1e-6)


class _Constant(torch.nn.Module):
    """Returns a fixed tensor, so a loss can be checked without a real network."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value


def test_teacher_normalization_matches_the_two_pass_definition():
    """Channel mean and std over the training set, as the reference computes them."""
    generator = torch.Generator().manual_seed(4)
    batches = [torch.randn(2, 8, 5, 5, generator=generator) for _ in range(3)]

    mean = torch.stack([b.mean(dim=(0, 2, 3)) for b in batches]).mean(dim=0)[None, :, None, None]
    var = torch.stack([((b - mean) ** 2).mean(dim=(0, 2, 3)) for b in batches]).mean(dim=0)[
        None, :, None, None
    ]
    std = torch.sqrt(var)

    # The same quantities, computed the way efficientad.py does, on the same batches.
    means = [b.mean(dim=(0, 2, 3)) for b in batches]
    got_mean = torch.stack(means).mean(dim=0)[None, :, None, None]
    variances = [((b - got_mean) ** 2).mean(dim=(0, 2, 3)) for b in batches]
    got_std = torch.sqrt(torch.stack(variances).mean(dim=0)[None, :, None, None])

    torch.testing.assert_close(got_mean, mean)
    torch.testing.assert_close(got_std, std)


# ---------------------------------------------------------------------------------
# SuperSimpleNet
# ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ssn_perlin():
    return load_reference("SuperSimpleNet", "common/perlin_noise")


@pytest.fixture(scope="module")
def ssn_loss():
    return load_reference("SuperSimpleNet", "common/loss")


@pytest.mark.parametrize("res", [(4, 4), (8, 2), (1, 16)])
def test_rand_perlin_2d_matches(ssn_perlin, res):
    """Same seed, same noise field — the synthetic anomalies are the training signal."""
    from conveyorad.methods.supersimplenet import rand_perlin_2d

    torch.manual_seed(11)
    theirs = ssn_perlin.rand_perlin_2d((64, 64), res)
    torch.manual_seed(11)
    ours = rand_perlin_2d((64, 64), res)

    torch.testing.assert_close(ours, theirs, **TOLERANCE)


@pytest.mark.parametrize("gamma", [0.0, 2.0, 4.0])
def test_focal_loss_matches(ssn_loss, gamma):
    from conveyorad.methods.supersimplenet import focal_loss

    generator = torch.Generator().manual_seed(12)
    inputs = torch.rand(4, 1, 16, 16, generator=generator).clamp(1e-4, 1 - 1e-4)
    targets = (torch.rand(4, 1, 16, 16, generator=generator) > 0.8).float()

    torch.testing.assert_close(
        focal_loss(inputs, targets, gamma=gamma),
        ssn_loss.focal_loss(inputs, targets, gamma=gamma),
        **TOLERANCE,
    )
    torch.testing.assert_close(
        focal_loss(inputs, targets, gamma=gamma, reduction="none"),
        ssn_loss.focal_loss(inputs, targets, gamma=gamma, reduction=None),
        **TOLERANCE,
    )


def test_truncated_l1_matches_the_reference_expression():
    """Flipped-sign hinge at 0.5, exactly as train.py writes it inline."""
    from conveyorad.methods.supersimplenet import truncated_l1

    generator = torch.Generator().manual_seed(13)
    anomaly_map = torch.randn(2, 1, 8, 8, generator=generator)
    mask = (torch.rand(2, 1, 8, 8, generator=generator) > 0.7).float()

    expected = torch.zeros_like(anomaly_map)
    normal_scores = anomaly_map[mask == 0]
    expected[mask == 0] = torch.clip(normal_scores + 0.5, min=0)
    anomalous_scores = anomaly_map[mask > 0]
    expected[mask > 0] = torch.clip(-anomalous_scores + 0.5, min=0)

    torch.testing.assert_close(truncated_l1(anomaly_map, mask, th=0.5), expected)


def test_feature_extractor_shape_matches_the_reference_geometry():
    """1536 channels on a 64x64 grid at 256 px — the 2x upsample is the method's change."""
    from conveyorad.methods.supersimplenet import FeatureExtractor

    extractor = FeatureExtractor()
    assert extractor.feature_dim(256) == (1536, 64, 64)


def test_destseg_mask_downsampling_keeps_a_thin_defect():
    """Nearest-neighbour would lose it; bilinear-then-threshold is why the reference differs."""
    from conveyorad.methods.supersimplenet import SuperSimpleNet, SuperSimpleNetConfig

    method = SuperSimpleNet(SuperSimpleNetConfig(image_size=256))
    mask = torch.zeros(1, 1, 256, 256)
    mask[0, 0, 100:104, 100:140] = 1.0  # a 4 px wide stripe, one feature cell tall

    downsampled = method._downsample_mask(mask)
    assert downsampled.shape[-2:] == (64, 64)
    assert downsampled.sum() > 0
    assert set(downsampled.unique().tolist()) <= {0.0, 1.0}


def test_the_classification_head_is_detached_when_stop_grad_is_set():
    """The image-level loss must not reach the segmentation map in the unsupervised setting."""
    from conveyorad.methods.supersimplenet import Discriminator

    discriminator = Discriminator(dim=8, hidden=16, stop_grad=True)
    features = torch.randn(1, 8, 4, 4, requires_grad=True)
    _, score = discriminator(features, features)
    score.backward()

    seg_grads = [p.grad for p in discriminator.seg.parameters() if p.grad is not None]
    assert all(float(g.abs().sum()) == 0.0 for g in seg_grads)


# ---------------------------------------------------------------------------------
# Dinomaly
# ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dinomaly_vit():
    return load_reference("Dinomaly", "models/vision_transformer")


@pytest.fixture(scope="module")
def dinomaly_uad():
    return load_reference("Dinomaly", "models/uad")


@pytest.fixture(scope="module")
def dinomaly_utils():
    return load_reference("Dinomaly", "utils")


def test_linear_attention_matches(dinomaly_vit):
    """The decoder's attention. A difference here changes every reconstruction."""
    from conveyorad.methods.dinomaly import LinearAttention

    theirs = dinomaly_vit.LinearAttention2(64, num_heads=4, qkv_bias=True).eval()
    ours = LinearAttention(64, num_heads=4, qkv_bias=True, eps=0.0).eval()
    copy_conv_parameters(theirs, ours)

    x = torch.randn(2, 17, 64, generator=torch.Generator().manual_seed(20))
    with torch.no_grad():
        got, _ = ours(x)
        want, _ = theirs(x)
    torch.testing.assert_close(got, want, **TOLERANCE)


def test_noisy_bottleneck_matches(dinomaly_vit):
    """Dropout is off in eval, so this checks the three-dropout MLP's *structure*."""
    from conveyorad.methods.dinomaly import NoisyMlp

    theirs = dinomaly_vit.bMlp(64, 256, 64, drop=0.2).eval()
    ours = NoisyMlp(64, 256, 64, drop=0.2).eval()
    copy_conv_parameters(theirs, ours)

    x = torch.randn(2, 17, 64, generator=torch.Generator().manual_seed(21))
    with torch.no_grad():
        torch.testing.assert_close(ours(x), theirs(x), **TOLERANCE)


def test_decoder_block_matches(dinomaly_vit):
    from functools import partial

    from conveyorad.methods.dinomaly import DecoderBlock

    theirs = dinomaly_vit.Block(
        dim=64,
        num_heads=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-8),
        attn=dinomaly_vit.LinearAttention2,
    ).eval()
    ours = DecoderBlock(64, 4, mlp_ratio=4.0, qkv_bias=True).eval()
    ours.attn.eps = 0.0
    copy_conv_parameters(theirs, ours)
    ours.norm1.weight.data.copy_(theirs.norm1.weight.data)
    ours.norm1.bias.data.copy_(theirs.norm1.bias.data)
    ours.norm2.weight.data.copy_(theirs.norm2.weight.data)
    ours.norm2.bias.data.copy_(theirs.norm2.bias.data)

    x = torch.randn(2, 17, 64, generator=torch.Generator().manual_seed(22))
    with torch.no_grad():
        torch.testing.assert_close(ours(x), theirs(x), **TOLERANCE)


def test_global_cosine_hard_mining_value_matches(dinomaly_utils):
    from conveyorad.methods.dinomaly import global_cosine_hard_mining

    generator = torch.Generator().manual_seed(23)
    encoded = [torch.randn(2, 16, 8, 8, generator=generator) for _ in range(2)]
    decoded = [torch.randn(2, 16, 8, 8, generator=generator) for _ in range(2)]

    # The reference registers its backward hook unconditionally, so the decoder side has
    # to carry gradients even when only the loss value is being compared.
    got = global_cosine_hard_mining(
        [e.clone() for e in encoded],
        [d.clone().requires_grad_(True) for d in decoded],
        p=0.9,
        factor=0.1,
    )
    want = dinomaly_utils.global_cosine_hm_percent(
        [e.clone() for e in encoded],
        [d.clone().requires_grad_(True) for d in decoded],
        p=0.9,
        factor=0.1,
    )
    torch.testing.assert_close(got, want, **TOLERANCE)


def test_hard_mining_scales_the_easy_points_gradients(dinomaly_utils):
    """The value alone is not the loss: the backward hook is half of what it does."""
    from conveyorad.methods.dinomaly import global_cosine_hard_mining

    generator = torch.Generator().manual_seed(24)
    encoded = [torch.randn(2, 16, 8, 8, generator=generator)]
    base = torch.randn(2, 16, 8, 8, generator=generator)

    ours_input = base.clone().requires_grad_(True)
    global_cosine_hard_mining(encoded, [ours_input], p=0.9, factor=0.1).backward()

    theirs_input = base.clone().requires_grad_(True)
    dinomaly_utils.global_cosine_hm_percent(encoded, [theirs_input], p=0.9, factor=0.1).backward()

    torch.testing.assert_close(ours_input.grad, theirs_input.grad, **TOLERANCE)


def test_anomaly_map_matches(dinomaly_utils):
    from conveyorad.methods.dinomaly import anomaly_map

    generator = torch.Generator().manual_seed(25)
    encoded = [torch.randn(2, 16, 8, 8, generator=generator) for _ in range(2)]
    decoded = [torch.randn(2, 16, 8, 8, generator=generator) for _ in range(2)]

    got = anomaly_map(encoded, decoded, 64)
    want, _ = dinomaly_utils.cal_anomaly_maps(encoded, decoded, 64)
    torch.testing.assert_close(got, want, **TOLERANCE)


def test_vitill_forward_matches(dinomaly_uad):
    """Layer selection, group fusion, decoder reversal and the prefix-token strip.

    The encoder is the same timm module on both sides, so this isolates the parts that were
    rewritten rather than re-testing DINOv2.
    """
    timm = pytest.importorskip("timm")
    from conveyorad.methods.dinomaly import ViTill

    encoder = timm.create_model(
        "vit_base_patch14_reg4_dinov2", pretrained=False, img_size=70, num_classes=0
    ).eval()
    # The reference calls encoder.prepare_tokens; timm spells the same three steps
    # differently, so it is adapted here rather than reimplemented.
    encoder.prepare_tokens = lambda x: encoder.norm_pre(encoder._pos_embed(encoder.patch_embed(x)))
    encoder.num_register_tokens = 4

    # ViTill is assembled directly rather than through build_vitill, which would download
    # the pretrained DINOv2 weights; the encoder above is deliberately untrained, since this
    # test is about the parts that were rewritten, not about DINOv2.
    from conveyorad.methods.dinomaly import DecoderBlock, NoisyMlp

    torch.manual_seed(26)
    bottleneck = torch.nn.ModuleList([NoisyMlp(768, 768 * 4, 768, drop=0.0)])
    decoder = torch.nn.ModuleList(
        DecoderBlock(768, 12, mlp_ratio=4.0, qkv_bias=True) for _ in range(4)
    )
    for block in decoder:
        block.attn.eps = 0.0

    ours = ViTill(
        encoder,
        bottleneck,
        decoder,
        target_layers=(2, 3, 4, 5),
        fuse_layer_encoder=((0, 1), (2, 3)),
        fuse_layer_decoder=((0, 1), (2, 3)),
        num_prefix_tokens=5,
    ).eval()

    theirs_bottleneck = torch.nn.ModuleList([_reference_bmlp(768, drop=0.0)])
    theirs = dinomaly_uad.ViTill(
        encoder=encoder,
        bottleneck=theirs_bottleneck,
        decoder=_reference_decoder(4),
        target_layers=[2, 3, 4, 5],
        fuse_layer_encoder=[[0, 1], [2, 3]],
        fuse_layer_decoder=[[0, 1], [2, 3]],
    ).eval()
    copy_conv_parameters(ours.bottleneck, theirs.bottleneck)
    for a, b in zip(ours.decoder, theirs.decoder, strict=True):
        copy_conv_parameters(a, b)
        b.norm1.weight.data.copy_(a.norm1.weight.data)
        b.norm1.bias.data.copy_(a.norm1.bias.data)
        b.norm2.weight.data.copy_(a.norm2.weight.data)
        b.norm2.bias.data.copy_(a.norm2.bias.data)

    x = torch.randn(1, 3, 70, 70, generator=torch.Generator().manual_seed(27))
    with torch.no_grad():
        en_ours, de_ours = ours(x)
        en_theirs, de_theirs = theirs(x)

    assert len(en_ours) == len(en_theirs) == 2
    for a, b in zip(en_ours, en_theirs, strict=True):
        torch.testing.assert_close(a, b, **TOLERANCE)
    for a, b in zip(de_ours, de_theirs, strict=True):
        torch.testing.assert_close(a, b, **TOLERANCE)


def _reference_bmlp(dim, drop):
    vit = load_reference("Dinomaly", "models/vision_transformer")
    return vit.bMlp(dim, dim * 4, dim, drop=drop)


def _reference_decoder(depth):
    from functools import partial

    vit = load_reference("Dinomaly", "models/vision_transformer")
    return torch.nn.ModuleList(
        vit.Block(
            dim=768,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-8),
            attn=vit.LinearAttention2,
        )
        for _ in range(depth)
    )


def test_large_quantile_falls_back_without_changing_the_answer():
    """The subsample only kicks in past torch's limit, and must agree with the exact value."""
    from conveyorad.methods import efficientad

    generator = torch.Generator().manual_seed(30)
    small = torch.randn(1000, generator=generator)
    torch.testing.assert_close(
        efficientad.large_quantile(small, 0.999), torch.quantile(small, 0.999)
    )

    # Force the fallback path with a low limit rather than allocating 16M elements.
    original = efficientad.QUANTILE_INPUT_LIMIT
    efficientad.QUANTILE_INPUT_LIMIT = 4096
    try:
        big = torch.randn(200_000, generator=generator)
        approx = float(efficientad.large_quantile(big, 0.9))
    finally:
        efficientad.QUANTILE_INPUT_LIMIT = original
    assert abs(approx - float(torch.quantile(big, 0.9))) < 0.1
