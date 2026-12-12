"""Reproduce the reference methods' published MVTec AD numbers with this implementation.

    uv run python scripts/mvtec_parity.py --method efficientad --categories bottle cable
    uv run python scripts/mvtec_parity.py --method supersimplenet --device cuda

``tests/test_methods_parity.py`` checks that each module matches its reference tensor for
tensor; that catches a wrong layer or a wrong constant, but not a wrong *training* setup —
a schedule stepped per epoch instead of per iteration produces correct tensors and a bad
model. This closes that gap by training on MVTec categories and comparing image AUROC to
the numbers the authors published, read from the reference checkouts
(:func:`conveyorad.index.default_reference_root`):

* ``EfficientAD/results/mvtec_ad_small.json``
* ``SuperSimpleNet/paper_results/{icpr,jims}/results_avg_std.json``
* Dinomaly: 99.6 mean image AUROC on MVTec (its README's multi-class table)

Needs MVTec AD downloaded (~5 GB) and, realistically, a GPU. Everything runs at Phase 2 —
MVTec ships no object mask, and its objects already fill the frame, so the ConveyorAD crop
does not apply.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conveyorad.index import Frame, default_reference_root
from conveyorad.methods import available_methods, get_method
from conveyorad.metrics import PixelAccumulator, average_precision, roc_auc

REFERENCE_ROOT = default_reference_root()

#: Published mean image AUROC on MVTec AD, for the headline comparison.
PUBLISHED_MEAN = {
    "efficientad": 0.990,
    "supersimplenet": 0.983,
    "dinomaly": 0.996,
    "patchcore": 0.991,
}

#: How far a single-seed reproduction may drift before it counts as a mismatch. Wider than
#: the papers' own seed spread because this is one run, not the five they average.
TOLERANCE = 0.02


def published_per_category(method: str) -> dict[str, float]:
    """Per-class image AUROC from the authors' own result files, where they ship them."""
    if method == "efficientad":
        path = REFERENCE_ROOT / "EfficientAD/results/mvtec_ad_small.json"
        if not path.exists():
            return {}
        doc = json.loads(path.read_text())
        out = {}
        for key, value in doc.items():
            if isinstance(value, dict) and "classification_au_roc" in value:
                out[key] = float(value["classification_au_roc"]) / 100.0
        return out
    if method == "supersimplenet":
        for variant in ("jims", "icpr"):
            path = REFERENCE_ROOT / f"SuperSimpleNet/paper_results/{variant}/results_avg_std.json"
            if path.exists():
                doc = json.loads(path.read_text())
                return _flatten_ssn(doc)
    return {}


def _flatten_ssn(doc: dict) -> dict[str, float]:
    """SuperSimpleNet's result file nests dataset -> category -> metric -> (mean, std)."""
    out: dict[str, float] = {}
    mvtec = doc.get("mvtec", doc)
    for category, metrics in mvtec.items():
        if not isinstance(metrics, dict):
            continue
        for name in ("I-AUROC", "i_auroc", "image_auroc"):
            value = metrics.get(name)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                value = value[0]
            out[category] = float(value) / (100.0 if float(value) > 1.5 else 1.0)
            break
    return out


def mvtec_frames(root: Path, category: str, partition: str) -> list[tuple[Frame, int]]:
    """MVTec files as :class:`Frame` objects, so the methods need no dataset-specific path.

    ``object_mask`` points at a file that does not exist: MVTec has no object mask, which is
    exactly why this runs at Phase 2.
    """
    base = root / category / partition
    frames: list[tuple[Frame, int]] = []
    for defect_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        label = 0 if defect_dir.name == "good" else 1
        for image in sorted(defect_dir.glob("*.png")):
            mask = root / category / "ground_truth" / defect_dir.name / f"{image.stem}_mask.png"
            frames.append(
                (
                    Frame(
                        stem=image.stem,
                        image=image,
                        object_mask=image.with_name(f"{image.stem}_no_object_mask.png"),
                        anomaly_mask=mask if mask.exists() else None,
                        typed_anomaly_mask=None,
                        overlay=None,
                    ),
                    label,
                )
            )
    return frames


def run_category(
    cls, kwargs, root: Path, category: str, *, with_maps: bool, time_inference: bool = True
) -> dict:
    from PIL import Image

    train = [f for f, _ in mvtec_frames(root, category, "train")]
    test = mvtec_frames(root, category, "test")

    method = cls(cls.config_class(**kwargs))
    print(f"  fitting on {len(train)} normal images")
    started = time.time()
    method.fit(train)
    method.train_seconds = time.time() - started
    print(f"  fitted in {method.train_seconds:.1f}s")

    inference_seconds_per_frame: dict[str, float] = {}
    if time_inference:
        from run_benchmark import TIMING_FRAMES, measure_inference_timing

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            method.save(checkpoint)
            timing_sample = [f for f, _ in test[: TIMING_FRAMES + 1]]
            inference_seconds_per_frame = measure_inference_timing(
                cls, checkpoint, timing_sample, with_maps=with_maps
            )

    scores, labels = [], []
    pixels = PixelAccumulator()
    batch = method.config.batch_size
    for start in range(0, len(test), batch):
        chunk = test[start : start + batch]
        predictions = method.predict([f for f, _ in chunk], with_maps=with_maps)
        for (frame, label), prediction in zip(chunk, predictions, strict=True):
            scores.append(prediction.score)
            labels.append(label)
            if with_maps and prediction.anomaly_map is not None:
                # Phase 2 has no crop to paste the map back through, so it comes back at
                # model-input resolution while MVTec's ground truth is native-resolution
                # (and varies by category) — resize the mask down to the map instead.
                height, width = prediction.anomaly_map.shape
                if frame.anomaly_mask is not None:
                    truth_img = Image.open(frame.anomaly_mask).resize(
                        (width, height), Image.NEAREST
                    )
                    truth = np.asarray(truth_img) > 0
                else:
                    truth = np.zeros((height, width), dtype=bool)
                pixels.add(prediction.anomaly_map, truth)

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    out = {
        "category": category,
        "n_train": len(train),
        "n_test": len(test),
        "image_auroc": roc_auc(scores, labels),
        "image_ap": average_precision(scores, labels),
        "train_seconds": method.train_seconds,
        "inference_seconds_per_frame": inference_seconds_per_frame,
    }
    if with_maps and pixels.n_positive:
        metrics = pixels.compute()
        out["pixel_auroc"] = metrics.auroc
        out["pro"] = metrics.pro
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=available_methods())
    parser.add_argument("--mvtec-root", default="./mvtec_anomaly_detection")
    parser.add_argument("--categories", nargs="+", default=["bottle", "cable"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-maps", action="store_true")
    parser.add_argument(
        "--no-time-inference", action="store_true", help="skip the per-device latency benchmark"
    )
    parser.add_argument("--out", default=None, help="write the full comparison here")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="ignore any existing --out results and rerun every category from scratch",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    root = Path(args.mvtec_root).expanduser()
    if not root.is_dir():
        raise SystemExit(
            f"MVTec AD not found at {root}. Download it from "
            "https://www.mvtec.com/company/research/datasets/mvtec-ad and pass --mvtec-root."
        )

    if args.device in ("auto", "cuda"):
        # Every image here is resized to a fixed square, so cuDNN can safely autotune and
        # reuse the fastest convolution algorithm instead of picking conservatively every call.
        import torch

        torch.backends.cudnn.benchmark = True

    from run_benchmark import parse_overrides

    cls = get_method(args.method)
    kwargs = {"phase": 2, "device": args.device, **parse_overrides(args.set)}
    # Every MVTec category shares the same on-disk layout (train/good/000.png,
    # test/<defect>/000.png, ...), and the preprocessing cache keys off that relative path
    # without the category name (see frame_key) -- sharing one cache_dir across categories
    # makes them silently steal each other's cached, wrong images. Namespace it per category.
    base_cache_dir = kwargs.pop("cache_dir", "outputs/cache")
    published = published_per_category(args.method)

    # Each category is an independent, expensive run (training + inference). Persist a row to
    # --out as soon as it finishes so a crash or interruption partway through a --categories list
    # doesn't force redoing the categories that already completed -- rerunning just re-reads them
    # from disk and picks up where it left off, unless --restart says to throw them away.
    rows: list[dict] = []
    out_path = Path(args.out).expanduser() if args.out else None
    if out_path is not None and out_path.exists() and not args.restart:
        existing = json.loads(out_path.read_text())
        if existing.get("method") == args.method:
            rows = existing.get("rows", [])

    done = {row["category"] for row in rows}
    if done:
        print(f"resuming: {len(done)} category(ies) already in {out_path}: {sorted(done)}")

    def save() -> None:
        if out_path is None:
            return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"method": args.method, "rows": rows}, indent=2))

    for category in args.categories:
        if category in done:
            print(f"[{category}] already done, skipping")
            continue
        print(f"[{category}]")
        category_kwargs = {
            **kwargs,
            "cache_dir": None if base_cache_dir is None else f"{base_cache_dir}/mvtec-{category}",
        }
        row = run_category(
            cls,
            category_kwargs,
            root,
            category,
            with_maps=not args.no_maps,
            time_inference=not args.no_time_inference,
        )
        row["published"] = published.get(category)
        rows.append(row)
        done.add(category)
        save()
        print(f"  image AUROC {row['image_auroc']:.4f}", end="")
        if row["published"] is not None:
            delta = row["image_auroc"] - row["published"]
            verdict = "OK" if abs(delta) <= TOLERANCE else "MISMATCH"
            print(f"  published {row['published']:.4f}  delta {delta:+.4f}  {verdict}")
        else:
            print("  (no published per-class number on disk)")
        print(f"  train {row['train_seconds']:.1f}s", end="")
        if row["inference_seconds_per_frame"]:
            infer = ", ".join(
                f"{d} {s * 1000:.1f} ms/frame"
                for d, s in row["inference_seconds_per_frame"].items()
            )
            print(f"  inference {infer}")
        else:
            print()

    requested = [r for r in rows if r["category"] in set(args.categories)]
    ours = float(np.mean([r["image_auroc"] for r in requested]))
    print(f"\nmean image AUROC over {len(requested)} categories: {ours:.4f}")
    reference = PUBLISHED_MEAN.get(args.method)
    if reference is not None:
        print(f"published mean over all 15 categories: {reference:.4f} (not the same subset)")

    if out_path is not None:
        print(f"wrote {out_path}")
    # A mismatch is a real failure, so it belongs in the exit code.
    rows = requested
    mismatched = [
        r
        for r in rows
        if r["published"] is not None and abs(r["image_auroc"] - r["published"]) > TOLERANCE
    ]
    return 1 if mismatched else 0


if __name__ == "__main__":
    raise SystemExit(main())
