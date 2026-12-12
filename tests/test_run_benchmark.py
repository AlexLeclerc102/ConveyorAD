"""The runner's guards — the checks that stop a run producing a plausible wrong number.

``scripts/run_benchmark.py`` is a script rather than a library, but one thing it does is
load-bearing for the benchmark's correctness: it decides whether a (method, split) pair is
a legitimate experiment at all. ``train_frames`` hands ``fit`` a bare list of frames with
the labels dropped, so nothing downstream can notice that a "normal" training set is half
defective.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmark  # noqa: E402


class _OneClass:
    """Stand-ins, so the guard is tested without importing torch."""

    name = "patchcore"
    supports_supervision = False


class _Supervisable:
    name = "supersimplenet"
    supports_supervision = True


def _with_train(split, passages):
    """A copy of ``split`` with a different train partition.

    A copy because ``toy_split`` is session-scoped: mutating its ``partitions`` in place
    would leak into every other test module that asks for it.
    """
    return replace(split, partitions={**split.partitions, "train": passages})


@pytest.fixture
def defective_train(toy_split):
    """The toy split as shipped: its training partition already holds a NOK passage."""
    assert any(p.label == "NOK" for p in toy_split.partitions["train"])
    return toy_split


@pytest.fixture
def one_class_train(toy_split):
    """The same split with the defective training passage removed."""
    return _with_train(toy_split, [p for p in toy_split.partitions["train"] if p.label == "OK"])


def test_a_one_class_split_needs_no_opt_in(one_class_train):
    run_benchmark.check_supervision(_OneClass, one_class_train, {}, False)


def test_a_one_class_method_is_refused_a_training_set_containing_defects(defective_train):
    """Otherwise the memory bank is built out of the defects it is meant to detect."""
    with pytest.raises(SystemExit) as excinfo:
        run_benchmark.check_supervision(_OneClass, defective_train, {}, False)
    assert "cannot consume defect labels" in str(excinfo.value)


def test_supersimplenet_is_allowed_only_when_it_will_actually_use_the_labels(defective_train):
    run_benchmark.check_supervision(_Supervisable, defective_train, {"supervised": True}, False)

    # Supporting supervision is not the same as being configured to use it: the same split
    # can be run one-class, and then the defects are learned as normal exactly as above.
    with pytest.raises(SystemExit) as excinfo:
        run_benchmark.check_supervision(_Supervisable, defective_train, {}, False)
    assert "--set supervised=true" in str(excinfo.value)


def test_the_noisy_one_class_setting_can_be_opted_into(defective_train, capsys):
    """Training on unlabelled data that contains defects is a real setting, not a mistake.

    It is roughly Real-IAD's *fully unsupervised* protocol. The guard exists to stop it
    happening silently, so opting in must be possible — and must say so in the output.
    """
    run_benchmark.check_supervision(_OneClass, defective_train, {}, True)
    assert "NOISY ONE-CLASS" in capsys.readouterr().out


def test_phase_2_runs_need_a_segmenter_and_phase_1_refuses_one(monkeypatch):
    """Phase 2 is no longer refused outright; it is refused without its segmentation stage."""
    pytest.importorskip("torch")  # the methods register only when torch is installed
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--method", "patchcore", "--phase", "2"])
    with pytest.raises(SystemExit, match="--segmenter"):
        run_benchmark.main()
    monkeypatch.setattr(
        sys, "argv", ["run_benchmark.py", "--method", "patchcore", "--segmenter", "oracle"]
    )
    with pytest.raises(SystemExit, match="Phase 2 only"):
        run_benchmark.main()


def test_only_supersimplenet_declares_supervision_support():
    """If this fails, the guard above is now wrong about which methods are affected."""
    pytest.importorskip("torch")
    from conveyorad.methods import available_methods, get_method

    supervisable = {m for m in available_methods() if get_method(m).supports_supervision}
    assert supervisable == {"supersimplenet"}
