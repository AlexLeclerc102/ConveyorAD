"""The connector-grouped CV folds ``scripts/build_splits.py`` writes, and the files on disk."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import build_splits  # noqa: E402

from conveyorad.splits import default_data_root, load_split  # noqa: E402


def test_ok_connectors_follow_the_table_and_refuse_gaps():
    keys = [f"connector/OK/nominal/-/exp_20250812_{a}" for c in ("x", "y") for a in ("1", "2")]
    keys = sorted(set(keys))
    table = {"ok1": ("1",), "ok2": ("2",)}
    assert build_splits.ok_connectors(keys, table) == {keys[0]: "ok1", keys[1]: "ok2"}
    with pytest.raises(ValueError, match="no OK passage"):
        build_splits.ok_connectors(keys[:1], table)
    with pytest.raises(ValueError, match="in no connector"):
        build_splits.ok_connectors(keys, {"ok1": ("1",)})


def test_connector_table_pairs_every_ok_passage_of_the_dataset():
    from conveyorad.index import OK_CONNECTOR_TURNED, OK_CONNECTORS

    stamps = [s for pair in OK_CONNECTORS.values() for s in pair]
    assert len(stamps) == len(set(stamps)) == 14
    assert all(len(pair) == 2 for pair in OK_CONNECTORS.values())
    assert set(OK_CONNECTOR_TURNED) == set(OK_CONNECTORS)


def test_cv_assignments_hold_each_connector_out_once_and_never_split_one():
    conn = {f"p{i}": f"ok{i // 2 + 1}" for i in range(14)}
    folds = build_splits.cv_assignments(conn)
    assert sorted(k for _, _, test in folds for k in test) == sorted(conn)
    for train, val, test in folds:
        sides = [{conn[k] for k in part} for part in (train, val, test)]
        assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])
        assert len(sides[1]) == 1


def test_cv_assignments_reject_a_bad_fold_table():
    conn = {f"p{i}": f"ok{i // 2 + 1}" for i in range(4)}
    with pytest.raises(ValueError):  # ok2 never in test
        build_splits.cv_assignments(conn, folds=((("ok1",), "ok2"),))
    with pytest.raises(ValueError):  # validation connector also in test
        build_splits.cv_assignments(conn, folds=((("ok1",), "ok1"), (("ok2",), "ok1")))


def _load(name):
    return json.loads((REPO / "splits" / f"{name}.json").read_text())


@pytest.mark.parametrize("base", sorted(build_splits.SPLITS))
def test_shipped_folds_keep_the_nok_side_and_score_every_ok_passage_once(base):
    ref = _load(base)["splits"]
    n_folds = len(build_splits.CV_FOLDS)
    folds = [_load(f"{base}_fold{k}") for k in range(n_folds)]
    ok_tested = []
    for k, doc in enumerate(folds):
        assert doc["cv"]["base"] == base and doc["cv"]["fold"] == k
        s = doc["splits"]
        for part in ("train", "val", "test"):
            assert [x for x in s[part] if "/NOK/" in x] == [x for x in ref[part] if "/NOK/" in x]
        ok_tested += [x for x in s["test"] if "/OK/" in x]
    # Every OK passage of the dataset, including the two the *_nominal base splits leave
    # unused (a closed_shutter and a with_background_objects pass): a fold tests both
    # passes of its held-out connectors whatever their condition.
    all_ok = set(folds[0]["cv"]["ok_connectors"])
    assert len(all_ok) == 14
    assert sorted(ok_tested) == sorted(all_ok)


def test_loader_refuses_a_fold_that_splits_a_connector(tmp_path):
    root = Path(default_data_root())
    if not root.is_dir():
        pytest.skip(f"needs the dataset at {root} (set CONVEYORAD_ROOT)")
    doc = _load("one_class_nominal_fold0")
    train_ok = [k for k in doc["splits"]["train"] if "/OK/" in k]
    doc["splits"]["test"].append(train_ok[0])  # one pass of a training connector into test
    doc["splits"]["train"].remove(train_ok[0])
    (tmp_path / "bad.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="OK connector"):
        load_split("bad", root=root, splits_dir=tmp_path)
