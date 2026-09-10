"""Move repair-script backups out of the dataset tree.

The repair scripts leave a ``*.bak`` beside each file they edit. They are the recovery
path if a relabelling turns out to be wrong, so they are worth keeping — but they must not
ship with the release. This moves them to a sibling directory, preserving the relative
layout, so the move is reversible and nothing is destroyed.

Usage::

    uv run python scripts/collect_backups.py --root ~/work/conveyorad_data
    uv run python scripts/collect_backups.py --root ~/work/conveyorad_data --apply
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import default_data_root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument(
        "--dest",
        default=None,
        help="destination (default: <root>_backups, a sibling of the dataset)",
    )
    ap.add_argument("--apply", action="store_true", help="move files (default: dry run)")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    dest = Path(args.dest).expanduser() if args.dest else root.parent / f"{root.name}_backups"
    if dest.resolve() == root or root in dest.resolve().parents:
        print(f"ABORT: destination {dest} is inside the dataset")
        return 1

    backups = sorted(root.rglob("*.bak"))
    kinds = Counter(p.name.split(".json.")[-1] for p in backups)
    print(f"{len(backups)} backup files under {root}")
    for kind, n in sorted(kinds.items()):
        print(f"  {n:>3}  *.{kind}")
    print(f"destination: {dest}")

    for src in backups:
        target = dest / src.relative_to(root)
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))

    print("\nmoved" if args.apply else "\ndry run — rerun with --apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
