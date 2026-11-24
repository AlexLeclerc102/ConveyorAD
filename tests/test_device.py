"""Every registered module must actually sit on ``config.device`` after fit and after load.

Guards against the Dinomaly bug from Phase 4.6: its frozen timm encoder was left off
``modules()``, so ``to_device()`` skipped it and the first conv saw a CPU weight against a
CUDA input. Nothing in the CPU smoke suite could have caught that -- "not moved to the
device" is a no-op on CPU, since everything already lives there. CUDA-only; skipped
elsewhere.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
]

#: Mirrors test_methods_smoke.TINY/METHOD_CONFIGS -- smallest config that still builds
#: every module a method registers.
TINY = {"image_size": 64, "batch_size": 4, "cache_dir": None, "device": "cuda"}
METHOD_CONFIGS = {
    "patchcore": {"coreset_ratio": 0.25, "reweight_neighbours": 4},
    "efficientad": {"steps": 2, "train_batch_size": 2},
    "supersimplenet": {"epochs": 2, "train_batch_size": 4, "hidden_dim": 16},
    "dinomaly": {
        "image_size": 70,
        "steps": 2,
        "train_batch_size": 2,
        "target_layers": (2, 3),
        "fuse_groups": ((0,), (1,)),
        "decoder_depth": 2,
    },
}


def _build(name):
    from conveyorad.methods import get_method

    cls = get_method(name)
    return cls(cls.config_class(**{**TINY, **METHOD_CONFIGS.get(name, {})}))


def _assert_on_cuda(method, when: str) -> None:
    for name, module in method.modules().items():
        for pname, tensor in {
            **dict(module.named_parameters()),
            **dict(module.named_buffers()),
        }.items():
            assert tensor.device.type == "cuda", (
                f"{method.name}.{name}.{pname} sits on {tensor.device} {when}, not cuda"
            )


@pytest.mark.parametrize("name", ["patchcore", "efficientad", "supersimplenet", "dinomaly"])
def test_every_module_is_on_device_after_fit(name, toy_split):
    method = _build(name)
    method.fit([f for f, _ in toy_split.frames("train", require_object=True)])
    _assert_on_cuda(method, "after fit")


@pytest.mark.parametrize("name", ["patchcore", "efficientad", "supersimplenet", "dinomaly"])
def test_every_module_is_on_device_after_load(name, toy_split, tmp_path):
    method = _build(name)
    method.fit([f for f, _ in toy_split.frames("train", require_object=True)])
    path = tmp_path / "model.pt"
    method.save(path)

    restored = type(method).load(path, device="cuda")
    _assert_on_cuda(restored, "after load")
