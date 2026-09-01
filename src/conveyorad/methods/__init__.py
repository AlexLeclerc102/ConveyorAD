"""Reference methods for the ConveyorAD benchmark.

Each of PatchCore, EfficientAD, SuperSimpleNet and Dinomaly is implemented here from its
paper and its authors' reference code, not vendored or wrapped: no upstream repository is a
dependency. ``tests/test_methods_parity.py`` checks module by module that this
reimplementation matches the originals tensor for tensor, which is what makes that safe.

Requires the ``methods`` optional dependency group (torch, torchvision, timm); the harness
in :mod:`conveyorad.evaluate` stays pure NumPy and does not.
"""

from __future__ import annotations

from conveyorad.methods.base import Method, MethodConfig, SequentialBatchPredictor
from conveyorad.methods.crop import Crop, calibrate

#: Registered methods, filled in by each module at import. Kept as a plain dict for the
#: same reason ``conveyorad.baselines.BASELINES`` is one: a registry decorator would be
#: more machinery than four entries justify.
METHODS: dict[str, type[Method]] = {}


def register(cls: type[Method]) -> type[Method]:
    METHODS[cls.name] = cls
    return cls


def available_methods() -> list[str]:
    _load_all()
    return sorted(METHODS)


def get_method(name: str) -> type[Method]:
    _load_all()
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(f"no method named {name!r}; available: {sorted(METHODS)}") from None


def build(name: str, **kwargs) -> Method:
    cls = get_method(name)
    return cls(cls.config_class(**kwargs))


def _load_all() -> None:
    from importlib import import_module

    for module in ("patchcore", "efficientad", "supersimplenet", "dinomaly"):
        try:
            import_module(f"conveyorad.methods.{module}")
        except ImportError:  # a method whose optional backbone dep is missing
            continue


__all__ = [
    "METHODS",
    "Crop",
    "Method",
    "MethodConfig",
    "SequentialBatchPredictor",
    "available_methods",
    "build",
    "calibrate",
    "get_method",
    "register",
]
