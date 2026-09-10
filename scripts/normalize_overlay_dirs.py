"""Rename the misnamed overlay directories to ``mask/``.

Five camera views store their visualisation overlays in ``masks/`` or ``masks_corrected/``
instead of ``mask/``. The contents are the same kind of render as everywhere else — the
frame with the object contour drawn in red — and they account for exactly the 171 frames
that otherwise appear to have no overlay. So this is a rename, not a deletion.

The script refuses to touch a view that already has a ``mask/`` directory, and checks that
the directory holds one render per frame before renaming.

Usage::

    uv run python scripts/normalize_overlay_dirs.py --root ~/work/conveyorad_data
    uv run python scripts/normalize_overlay_dirs.py --root ~/work/conveyorad_data --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import default_data_root, index_dataset

ALIASES = ("masks", "masks_corrected")
CANONICAL = "mask"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=default_data_root())
    ap.add_argument("--apply", action="store_true", help="rename (default: dry run)")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    renamed = skipped = 0

    for passage in index_dataset(root):
        for _, view in sorted(passage.views.items()):
            for alias in ALIASES:
                src = view.root / alias
                if not src.is_dir():
                    continue
                dst = view.root / CANONICAL
                rel = view.root.relative_to(root)
                stems = {p.stem for p in src.glob("*.jpg")}
                frame_stems = {f.stem for f in view.frames}

                if dst.exists():
                    print(f"SKIP  {rel}: both {alias}/ and {CANONICAL}/ exist")
                    skipped += 1
                    continue
                if stems != frame_stems:
                    missing, extra = frame_stems - stems, stems - frame_stems
                    print(
                        f"SKIP  {rel}/{alias}: contents do not match the frames "
                        f"({len(missing)} missing, {len(extra)} extra)"
                    )
                    skipped += 1
                    continue

                print(f"RENAME {rel}: {alias}/ -> {CANONICAL}/  ({len(stems)} renders)")
                renamed += 1
                if args.apply:
                    src.rename(dst)

    mode = "applied" if args.apply else "dry run — rerun with --apply"
    print(f"\n{renamed} renamed, {skipped} skipped ({mode})")
    return 1 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
