"""Run the evaluation harness on a split.

    uv run python scripts/evaluate.py --split one_class_nominal --baseline oracle
    uv run python scripts/evaluate.py --split supervised_all --baseline chance --phase 2
    uv run python scripts/evaluate.py --baseline oracle --noise 0.6 --json results/oracle.json

With a baseline this is the harness's own smoke test: ``oracle`` must come out at 1.000
everywhere and ``chance`` at ~0.5. Real methods import :func:`conveyorad.evaluate.evaluate`
directly rather than going through this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.baselines import BASELINES  # noqa: E402
from conveyorad.evaluate import POOLERS, evaluate  # noqa: E402
from conveyorad.splits import available_splits, load_split  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="one_class_nominal", choices=available_splits())
    parser.add_argument("--partition", default="test", choices=("train", "val", "test"))
    parser.add_argument("--root", default="~/buawei/conveyorad_data")
    parser.add_argument("--baseline", default="oracle", choices=sorted(BASELINES))
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=(1, 2),
        help="1 = object mask given (pixel metrics on object pixels only); 2 = end to end",
    )
    parser.add_argument("--noise", type=float, default=0.0, help="oracle only: 0 = perfect")
    parser.add_argument("--no-maps", action="store_true", help="image level only, much faster")
    parser.add_argument("--cameras", nargs="*", default=None, help="restrict to these cameras")
    parser.add_argument("--pooling", default="max", choices=sorted(POOLERS))
    parser.add_argument(
        "--exclude-ambiguous",
        action="store_true",
        help="frame/pixel sensitivity check: drop the appearance-normal frames of NOK passages",
    )
    parser.add_argument("--json", type=Path, default=None, help="also write the full result here")
    args = parser.parse_args()

    split = load_split(args.split, root=args.root)

    factory = BASELINES[args.baseline]
    kwargs = {}
    if args.baseline == "oracle":
        kwargs = {"noise": args.noise, "with_maps": not args.no_maps}
    elif args.baseline == "chance":
        kwargs = {"with_maps": not args.no_maps}
    predictor = factory(**kwargs)

    result = evaluate(
        split,
        predictor,
        phase=args.phase,
        partition=args.partition,
        cameras=args.cameras,
        pooling=args.pooling,
        exclude_ambiguous=args.exclude_ambiguous,
    )
    print()
    print(result.to_markdown())

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(result.to_json())
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
