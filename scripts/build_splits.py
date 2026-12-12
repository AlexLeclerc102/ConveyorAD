"""Generate the ConveyorAD benchmark splits into ``splits/*.json``.

Design (README, Protocol): one **fixed test set** shared by every split, so the splits differ
only in how much supervision the training data carries and the numbers stay comparable.

The test object groups are forced by the data, not chosen freely: each nuisance condition
exists for exactly one object group on the NOK side, so a condition can only be evaluated
if its group is held out. Group 3 is the only source of ``half_closed_shutter`` and
``with_background_objects``, group 7+8 the only source of ``inc_speed``, and
``closed_shutter`` needs group 2 or 4. Holding out {2, 3, 7+8} covers all five conditions
and leaves group 4's terminal slots in train, which is what creates the seen-class /
unseen-object axis.

Selection is deterministic: passages are taken in sorted order, so re-running reproduces
the same files.

**OK connectors.** The 14 OK passages are 7 physical connectors, each passed twice and
placed by hand in between, usually turned 180 degrees so that the side cameras (0 and 2)
see the other face (recording notes). Which passages belong together is the table
:data:`conveyorad.index.OK_CONNECTORS`: consecutive passages in recording order, except the
last four, where the two ``closed_shutter`` passages are one connector and the
``with_background_objects`` and ``inc_speed`` passages recorded half an hour apart are the
other. The side-camera faces agree (SIFT matching of camera_0 / camera_2 against one
reference of each face, checked by eye; recorded as
:data:`conveyorad.index.OK_CONNECTOR_TURNED`): the turned pass is always the *second* of
its pair, and two connectors (``ok2``, ``ok7``) were not turned. Appearance
alone cannot confirm an individual connector -- they are identical products -- so the
table rests on the recording notes plus that consistency.

A connector is therefore an object group like a NOK part, and the base splits above
predate knowing it: they put connector ``ok4``'s two passages in val and test, and
``one_class_all_conditions`` / ``supervised_all`` train on the other pass of two OK test
connectors (``ok5`` via 152432, ``ok6`` via 154203). They are kept unchanged so that
existing results stay reproducible.

**Grouped cross-validation** (``{split}_fold{k}.json``). Every OK passage is scored exactly
once, by a model that never saw its connector -- 14 OK test passages over the folds
instead of 5. Each fold holds one or two connectors out for test and one fully nominal
connector for validation; train is the rest, filtered by the split's conditions. The NOK
side, the object groups and the supervision are the base split's. The fold table
:data:`CV_FOLDS` is written by hand so that each connector is in test exactly once, the two
``with_background_objects`` connectors never share a fold, and the nominal training set
stays at the base split's five passages wherever the data allows (4 in one fold). One
constraint cannot hold: ``closed_shutter`` has a single OK connector (``ok6``), so the fold
that tests it trains ``one_class_all_conditions`` without that condition. The fold records
it under ``cv.missing_train_conditions``. ``scripts/cv_summary.py`` combines the folds.

Usage::

    uv run python scripts/build_splits.py --root data
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import OK_CONNECTORS, PART_GROUPS, default_data_root, index_dataset

TEST_GROUPS = ("2", "3", "7+8")
TRAIN_GROUPS = ("1", "4", "5")

#: How many OK passages of each condition go to train / val. The remainder go to test.
#: ``inc_speed`` has a single OK passage, so it can only sit in test.
OK_TRAIN = {"nominal": 5, "closed_shutter": 1, "with_background_objects": 1}
OK_VAL = {"nominal": 2}

#: Grouped cross-validation: ``(test connectors, validation connector)`` per fold. Train is
#: every other connector, filtered by the split's conditions.
CV_FOLDS = (
    (("ok1", "ok6"), "ok2"),
    (("ok2", "ok7"), "ok3"),
    (("ok3", "ok5"), "ok4"),
    (("ok4",), "ok1"),
)

#: NOK passages held out of training for validation, one per train group so that both the
#: screw and the terminal-slot classes are represented. Used by the supervised splits
#: only — a one-class split gets an OK-only validation set. Test groups are untouched.
N_VAL_NOK_PER_GROUP = {"1": 1, "4": 1}

SPLITS = {
    "one_class_nominal": {
        "description": (
            "Classic unsupervised AD: train on normal nominal frames only. No defective "
            "data is available at any point, validation included."
        ),
        "train_ok_conditions": ["nominal"],
        "train_nok": False,
        "train_nok_conditions": [],
        "val_nok": False,
    },
    "one_class_all_conditions": {
        "description": (
            "One-class, but the normal training data spans every condition available in "
            "train. Compare against one_class_nominal to isolate the value of condition "
            "diversity in the normal set."
        ),
        "train_ok_conditions": ["nominal", "closed_shutter", "with_background_objects"],
        "train_nok": False,
        "train_nok_conditions": [],
        "val_nok": False,
    },
    "supervised_nominal": {
        "description": (
            "Supervised: normal nominal frames plus labelled defective frames from the "
            "train object groups, nominal condition only."
        ),
        "train_ok_conditions": ["nominal"],
        "train_nok": True,
        "train_nok_conditions": ["nominal"],
        "val_nok": True,
    },
    "supervised_all": {
        "description": (
            "Most supervision available: all train-group normal and defective passages, "
            "every condition. Upper bound for the benchmark."
        ),
        "train_ok_conditions": ["nominal", "closed_shutter", "with_background_objects"],
        "train_nok": True,
        "train_nok_conditions": ["nominal", "closed_shutter"],
        "val_nok": True,
    },
}


def ok_connectors(keys: list[str], table=OK_CONNECTORS) -> dict[str, str]:
    """``{passage key: connector}`` from :data:`OK_CONNECTORS`, matched on the trailing stamp.

    Raises unless every key belongs to exactly one connector and every stamp in the table
    is one of ``keys`` -- a renamed or missing passage must not silently drop out.
    """
    by_stamp = {k.rsplit("_", 1)[-1]: k for k in keys}
    out: dict[str, str] = {}
    for conn, stamps in table.items():
        for stamp in stamps:
            if stamp not in by_stamp:
                raise ValueError(f"{conn}: no OK passage with stamp {stamp}")
            if by_stamp[stamp] in out:
                raise ValueError(f"OK passage {stamp} is in two connectors")
            out[by_stamp[stamp]] = conn
    if unassigned := sorted(set(keys) - set(out)):
        raise ValueError(f"OK passages in no connector: {unassigned}")
    return out


def cv_assignments(connectors: dict[str, str], folds=CV_FOLDS) -> list[tuple[list, list, list]]:
    """``(train, val, test)`` OK passage keys per fold, from the connector table.

    Raises unless every connector is held out for test in exactly one fold and no fold
    names a connector twice.
    """
    names = sorted(set(connectors.values()))
    held_out = [c for test, _ in folds for c in test]
    if sorted(held_out) != names:
        raise ValueError(f"each connector must be in test exactly once; got {held_out}")
    out = []
    for test, val in folds:
        if val in test:
            raise ValueError(f"connector {val} is both validation and test")
        side = {c: "test" if c in test else "val" if c == val else "train" for c in names}
        parts = {"train": [], "val": [], "test": []}
        for key, conn in sorted(connectors.items()):
            parts[side[conn]].append(key)
        out.append((parts["train"], parts["val"], parts["test"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--out-dir", default="splits")
    args = ap.parse_args()

    passages = index_dataset(args.root)
    by_key = {p.key: p for p in passages}

    # ---- partition OK passages by condition, deterministically -------------------
    ok_by_cond: dict[str, list[str]] = defaultdict(list)
    for p in passages:
        if p.label == "OK":
            ok_by_cond[p.passage_type].append(p.key)
    for keys in ok_by_cond.values():
        keys.sort()

    ok_train, ok_val, ok_test = [], [], []
    for cond, keys in sorted(ok_by_cond.items()):
        n_tr, n_va = OK_TRAIN.get(cond, 0), OK_VAL.get(cond, 0)
        ok_train += keys[:n_tr]
        ok_val += keys[n_tr : n_tr + n_va]
        ok_test += keys[n_tr + n_va :]

    # ---- partition NOK passages by object group ---------------------------------
    nok_by_group: dict[str, list[str]] = defaultdict(list)
    for p in passages:
        if p.label == "NOK":
            nok_by_group[PART_GROUPS[p.part_id]].append(p.key)
    for keys in nok_by_group.values():
        keys.sort()

    nok_test = sorted(k for g in TEST_GROUPS for k in nok_by_group[g])
    nok_train, nok_val = [], []
    for g in TRAIN_GROUPS:
        keys = nok_by_group[g]
        n_val = N_VAL_NOK_PER_GROUP.get(g, 0)
        # Take validation passages from the end so train keeps the earlier ones.
        nok_val += keys[len(keys) - n_val :] if n_val else []
        nok_train += keys[: len(keys) - n_val] if n_val else keys

    # ---- leakage guards ----------------------------------------------------------
    def groups_of(keys):
        return {PART_GROUPS[by_key[k].part_id] for k in keys if by_key[k].part_id}

    assert not (set(ok_train) & set(ok_val) & set(ok_test)), "OK passage in two partitions"
    assert not set(nok_train) & set(nok_test), "NOK passage in both train and test"
    assert not set(nok_val) & set(nok_test), "NOK passage in both val and test"
    leaked = groups_of(nok_train + nok_val) & groups_of(nok_test)
    assert not leaked, f"object group present on both sides: {leaked}"
    assert groups_of(nok_test) == set(TEST_GROUPS), groups_of(nok_test)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    def cond_of(keys, conds):
        return [k for k in keys if by_key[k].passage_type in conds]

    def frames(keys):
        return sum(by_key[k].n_frames for k in keys)

    def write(name, spec, ok_train, ok_val, ok_test, cv=None):
        train = cond_of(ok_train, spec["train_ok_conditions"])
        if spec["train_nok"]:
            train += cond_of(nok_train, spec["train_nok_conditions"])
        train.sort()
        # A one-class split must not see defective data anywhere, validation included:
        # threshold-free metrics (AUROC, AP, PRO) need no anomalies, and an operating
        # point can be taken as a percentile of the normal validation scores.
        val = sorted(ok_val + (nok_val if spec["val_nok"] else []))
        test = sorted(ok_test + nok_test)
        assert not (set(train) & set(val) | set(train) & set(test) | set(val) & set(test))

        doc = {
            "name": name,
            "description": spec["description"],
            "grouping": (
                "Passages are grouped by physical object. part_id 7 and 8 are the same "
                "connector, so they share the group '7+8'."
            ),
            "train_groups": list(TRAIN_GROUPS),
            "test_groups": list(TEST_GROUPS),
            "novel_defect_classes_in_test": ["ink_mark"],
            "phases": {
                "phase_1_masked": "the object mask {frame}_bg.png is given at inference",
                "phase_2_end_to_end": "no mask is provided",
            },
            "val_contains_defects": spec["val_nok"],
            "splits": {"train": train, "val": val, "test": test},
            "counts": {
                part: {
                    "passages": len(keys),
                    "frames": frames(keys),
                    "ok_passages": sum(by_key[k].label == "OK" for k in keys),
                    "nok_passages": sum(by_key[k].label == "NOK" for k in keys),
                }
                for part, keys in (("train", train), ("val", val), ("test", test))
            },
        }
        if cv is not None:
            doc["cv"] = cv
        (out_dir / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")
        c = doc["counts"]
        print(
            f"{name:<30} train {c['train']['passages']:>2}p/{c['train']['frames']:>4}f  "
            f"val {c['val']['passages']:>2}p/{c['val']['frames']:>4}f  "
            f"test {c['test']['passages']:>2}p/{c['test']['frames']:>4}f"
        )

    for name, spec in SPLITS.items():
        write(name, spec, ok_train, ok_val, ok_test)

    # ---- grouped cross-validation over the OK connectors ------------------------------
    connectors = ok_connectors(ok_train + ok_val + ok_test)
    print()
    for name, spec in SPLITS.items():
        for fold, (cv_train, cv_val, cv_test) in enumerate(cv_assignments(connectors)):
            test_conn, val_conn = CV_FOLDS[fold]
            # A condition may be absent from train only when every connector that has it
            # is held out for test in this fold.
            have = {by_key[k].passage_type for k in cv_train}
            missing = sorted(set(spec["train_ok_conditions"]) - have)
            for cond in missing:
                owners = {connectors[k] for k in connectors if by_key[k].passage_type == cond}
                assert owners <= set(test_conn), (name, fold, cond, owners)
            cv = {
                "base": name,
                "fold": fold,
                "n_folds": len(CV_FOLDS),
                "test_connectors": list(test_conn),
                "val_connector": val_conn,
                "ok_connectors": connectors,
                "missing_train_conditions": missing,
                "description": (
                    f"Fold {fold} of {len(CV_FOLDS)} of {name}: OK connectors "
                    f"{', '.join(test_conn)} in test, {val_conn} in validation; the NOK "
                    "side is the base split's."
                ),
            }
            write(f"{name}_fold{fold}", spec, cv_train, cv_val, cv_test, cv=cv)

    print("\ntest set composition by condition:")
    for cond, n in sorted(Counter(by_key[k].passage_type for k in ok_test + nok_test).items()):
        ok_n = sum(
            by_key[k].passage_type == cond and by_key[k].label == "OK" for k in ok_test + nok_test
        )
        f_ok = sum(by_key[k].n_frames for k in ok_test if by_key[k].passage_type == cond)
        f_nok = sum(by_key[k].n_frames for k in nok_test if by_key[k].passage_type == cond)
        flag = "" if ok_n else "   <- no OK passages: image-level AUROC undefined"
        print(f"  {cond:<26} {n:>2} passages   OK {f_ok:>4}f / NOK {f_nok:>4}f{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
