"""The Phase 1 object crop.

Phase 1 hands the model the object mask ``{frame}_bg.png``. The obvious reading is "mask
the anomaly map with it", but that alone throws away the point. Measured on the real data,
the connector covers **5.0 % / 2.5 % / 9.8 %** of the frame on cameras 0 / 1 / 2, and a
defect covers ~0.35 % of the object's own bounding box. Resize a 2456x1842 frame to 256 px
and the median defect lands on **1.5 x 1.5 pixels** — Phase 1 would be unwinnable for
reasons that have nothing to do with anomaly detection.

So the mask is used to *crop*. The window is a **fixed square per camera**, calibrated from
training frames only and centred on the object's centroid:

* a constant side keeps the object's apparent scale intact within a camera, so a memory
  bank or a reconstruction decoder sees one consistent scale rather than a zoom sequence;
* it makes the crop square, which removes the 4:3-vs-square-input question entirely — every
  method gets its native square input with no aspect distortion;
* the frames where the part is entering or leaving the field of view (bounding boxes as
  thin as 18 px) degrade into a mostly-belt crop instead of a wildly stretched sliver;
* and because the calibration is per camera, a median defect comes out at ~9 x 9 px at a
  256 px crop on *all three* cameras. Equalising defect scale across views is what makes a
  joint 3-camera model coherent at all.

Non-object pixels inside the window are deliberately **kept**. Zeroing them leaves a hard
silhouette edge that reconstruction methods rebuild badly and that SuperSimpleNet's
synthetic anomalies fire on; the object mask is applied to the anomaly *map* instead, at
scoring time. :class:`Crop` still supports the alternative for the ablation.

**Phase 2: the same window on a predicted mask.** Every method here takes the mask as an
argument (``mask=``) rather than reading it itself, and a Phase 2 pipeline passes its
segmenter's prediction there. The window side is still the one calibrated from the
*reference* masks of the training frames and stored in the checkpoint — training data may
use the reference masks, only inference may not — so a Phase 1 checkpoint sees the scale it
was trained on, and the only change is where the window is centred. A mask that is too
large (a distractor segmented with the part) moves the centre, never the side.

**When no object is predicted**, :meth:`Crop.window` falls back to the image centre, as it
always has for an empty mask. The pipeline decides what mask to pass before that happens:
:class:`conveyorad.methods.pipeline.Pipeline` holds the last mask its view predicted with
the object present, and only reaches the image-centre fallback when there is none yet. Its
docstring gives the reasons.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from conveyorad.index import NATIVE_SIZE, Frame

#: Multiplier on the calibration percentile. 1.25 leaves a quarter of the object's extent
#: as context on the long axis — enough for a method to see the belt it sits on without
#: letting the object shrink into the middle of a mostly-empty crop.
DEFAULT_MARGIN = 1.25

#: Which percentile of the per-frame extent the window is sized from. Not the maximum: one
#: outlier frame would inflate the window for the whole camera. p95 with the margin above
#: still contains every training frame's object on all three cameras.
DEFAULT_PERCENTILE = 95.0


def object_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """``(x0, y0, width, height)`` of the True region, or None if the mask is empty."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def load_object_mask(frame: Frame) -> np.ndarray:
    """The object/background mask ``{frame}_bg.png`` as a boolean array."""
    from PIL import Image

    arr = np.asarray(Image.open(frame.object_mask))
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    return arr > 0


@dataclass(frozen=True)
class Crop:
    """A fixed square window per camera, centred on the object.

    ``sides`` maps ``camera_id`` to the window's side length in native pixels. It is
    produced by :func:`calibrate` from training frames and then stored in the checkpoint,
    so inference reproduces the geometry the model was trained on exactly — recalibrating
    at test time would silently change the input scale.
    """

    sides: dict[str, int]
    native_size: tuple[int, int] = NATIVE_SIZE  # (width, height)
    mask_background: bool = False

    def side_for(self, camera: str) -> int:
        try:
            return self.sides[camera]
        except KeyError:  # pragma: no cover - guarded by the callers
            raise KeyError(
                f"no calibrated window for {camera!r}; have {sorted(self.sides)}"
            ) from None

    def window(self, frame: Frame, mask: np.ndarray | None = None) -> tuple[int, int, int]:
        """``(x0, y0, side)`` of the crop for one frame, in native pixels.

        Centred on the centre of the mask's bounding box and clamped to the image bounds.
        Clamped, not shrunk: the side is what keeps the scale constant, so a window that
        would run off the edge slides back inside instead of getting smaller. If the mask is
        empty — the part out of view (the 14 frames of README §6), or a Phase 2 segmenter
        predicting no object — the window falls back to the image centre. Phase 1 drops
        those frames; Phase 2 scores them, and a predictor must not crash on one.

        ``mask`` is the reference mask read from disk when omitted, which only Phase 1 may
        do; a Phase 2 pipeline always passes its predicted mask.
        """
        camera = frame.image.parent.name
        side = self.side_for(camera)
        width, height = self.native_size
        side = min(side, width, height)

        if mask is None:
            mask = load_object_mask(frame)
        box = object_bbox(mask)
        if box is None:
            cx, cy = width / 2.0, height / 2.0
        else:
            x0, y0, w, h = box
            cx, cy = x0 + w / 2.0, y0 + h / 2.0

        left = round(cx - side / 2.0)
        top = round(cy - side / 2.0)
        left = max(0, min(left, width - side))
        top = max(0, min(top, height - side))
        return left, top, side

    def apply(self, image: np.ndarray, frame: Frame, mask: np.ndarray | None = None) -> np.ndarray:
        """Crop ``image`` (H, W[, C], native resolution) to this frame's window."""
        if mask is None:
            mask = load_object_mask(frame)
        left, top, side = self.window(frame, mask)
        out = image[top : top + side, left : left + side]
        if self.mask_background:
            sub = mask[top : top + side, left : left + side]
            out = out * (sub[..., None] if out.ndim == 3 else sub)
        return out

    def paste_back(
        self, anomaly_map: np.ndarray, frame: Frame, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Put a crop-space map back into a native-resolution frame.

        The harness scores maps against full-resolution ground truth, so a map computed on
        the crop has to be returned in native coordinates. Pixels outside the window are
        filled with the map's **own minimum**, not with zero: an anomaly map is on an
        arbitrary scale and EfficientAD's is partly negative, so a zero fill would rank the
        belt above the object. Phase 1 restricts pixel metrics to the object mask, which
        lies inside the window by construction, so the fill never reaches a metric — but it
        keeps the returned map honest for anything that looks at it directly.
        """
        from PIL import Image

        left, top, side = self.window(frame, mask)
        width, height = self.native_size
        resized = np.asarray(
            Image.fromarray(np.asarray(anomaly_map, dtype=np.float32)).resize(
                (side, side), Image.BILINEAR
            ),
            dtype=np.float32,
        )
        full = np.full((height, width), float(resized.min()), dtype=np.float32)
        full[top : top + side, left : left + side] = resized
        return full

    def as_dict(self) -> dict:
        return {
            "sides": dict(self.sides),
            "native_size": list(self.native_size),
            "mask_background": self.mask_background,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> Crop:
        return cls(
            sides={str(k): int(v) for k, v in doc["sides"].items()},
            native_size=tuple(doc.get("native_size", NATIVE_SIZE)),  # type: ignore[arg-type]
            mask_background=bool(doc.get("mask_background", False)),
        )


def calibrate(
    frames: Iterable[Frame],
    *,
    margin: float = DEFAULT_MARGIN,
    percentile: float = DEFAULT_PERCENTILE,
    native_size: tuple[int, int] = NATIVE_SIZE,
    mask_background: bool = False,
) -> Crop:
    """Size one square window per camera from ``frames``.

    Pass **training frames only**. The window is part of the model's input geometry, so
    measuring it on test frames would leak the test set's object positions into the
    protocol, however mildly.

    Empty masks contribute nothing (there is no object to measure). A camera with no usable
    frame at all is left out of the result, and asking :meth:`Crop.window` for it raises
    rather than guessing a size.
    """
    extents: dict[str, list[int]] = {}
    seen_sizes: set[tuple[int, int]] = set()
    for frame in frames:
        mask = load_object_mask(frame)
        seen_sizes.add((mask.shape[1], mask.shape[0]))
        box = object_bbox(mask)
        if box is None:
            continue
        _, _, w, h = box
        extents.setdefault(frame.image.parent.name, []).append(max(w, h))

    # Take the frame size from the data rather than trusting the constant: it keeps the
    # test suite's 32x24 toy dataset working, and it would catch a future release whose
    # frames are not all NATIVE_SIZE instead of silently cropping at the wrong scale.
    if len(seen_sizes) > 1:
        raise ValueError(f"frames have mixed sizes {sorted(seen_sizes)}; cannot calibrate one crop")
    if seen_sizes:
        native_size = seen_sizes.pop()

    limit = min(native_size)
    sides = {
        camera: int(min(limit, round(np.percentile(values, percentile) * margin)))
        for camera, values in extents.items()
        if values
    }
    return Crop(sides=sides, native_size=native_size, mask_background=mask_background)
