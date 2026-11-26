# ConveyorAD

**A multi-view, PTP-synchronised video dataset and benchmark for visual anomaly detection
on a moving conveyor belt.**

Most industrial anomaly detection (AD) benchmarks — MVTec AD, VisA, MVTec LOCO — are
collections of *still images* of a *static, centred* object. Real inspection lines are not
like that: the part moves, it is seen from several angles, lighting drifts, and the useful
signal is spread across a short burst of frames rather than concentrated in one canonical
shot. ConveyorAD is built to expose exactly that gap.

Each **passage** is one physical part crossing the belt, filmed simultaneously by **three
hardware-synchronised cameras** (IEEE-1588 / PTP). Passages are recorded under controlled
nuisance conditions — reduced lighting, increased belt speed, distractor objects — so that
robustness can be measured rather than guessed at.

**Data:** [huggingface.co/datasets/ALeclerc/ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) (CC-BY-4.0, ~9.6 GB)

---

## 1. Dataset at a glance

| | |
|---|---|
| Items (object classes) | 1 (`connector` — an industrial terminal block) |
| Passages | 46 (14 OK, 32 NOK) |
| Camera views (passage × camera) | 138 |
| Frames | 4 629 (1 447 OK, 3 182 NOK) |
| Cameras | 3 × Basler ace U acA2440-20gc, PTP-synchronised (`camera_0`, `camera_1`, `camera_2`); lenses not recorded |
| Image resolution | 2456 × 1842, JPEG |
| Frame rate | 15 fps, identical on all three cameras |
| Camera calibration | **none recorded**; a calibration and part poses fitted afterwards ship in `geometry/` (paper appendix) — see §7.4 |
| Physical parts (`part_id`) | 7 `part_id`s over **6 physical objects** — 7 and 8 are the same connector (§6.2) |
| Annotated anomaly types | 7 distinct ids in use (`2`–`8`; id `1` unused) |
| Ground truth | per-frame object mask + per-frame anomaly mask + COCO polygons |
| On-disk size | ~9.6 GB |

### Passages by condition

| Passage type | OK passages | NOK passages | OK frames | NOK frames |
|---|---:|---:|---:|---:|
| `nominal` | 9 | 23 | 940 | 2 309 |
| `half_closed_shutter` | **0** | 2 | 0 | 217 |
| `closed_shutter` | 2 | 4 | 217 | 431 |
| `inc_speed` | 1 | 2 | 66 | 130 |
| `with_background_objects` | 2 | 1 | 224 | 95 |
| **Total** | **14** | **32** | **1 447** | **3 182** |

> ⚠️ There are **no OK passages under `half_closed_shutter`**. Any split that trains a
> one-class model per lighting condition cannot cover that condition; see
> [§6 Known issues](#6-known-issues).

### Condition definitions

| Type | Meaning |
|---|---|
| `nominal` | Standard acquisition: normal room lighting, nominal belt speed, only the target object on the belt. |
| `half_closed_shutter` | A window shutter in the room is half closed — noticeably less ambient light. |
| `closed_shutter` | The shutter is fully closed — substantially darker, higher sensor noise. |
| `inc_speed` | Conveyor belt speed increased to **1.55× nominal**. Fewer frames per passage (≈21/25/20 per camera vs ≈33/40/31) and more motion blur. |
| `with_background_objects` | Random distractor objects share the belt with the target part, to break segmentation and reconstruction models that assume a single foreground blob. |

---

## 2. Directory layout

```
conveyorad_data/
└── {item}/                              # e.g. "connector"
    ├── OK/
    │   └── {type}/                      # nominal | closed_shutter | inc_speed | ...
    │       └── {passage_id}/            # "exp_YYYYMMDD_HHMMSS"
    │           └── {camera_id}/         # camera_0 | camera_1 | camera_2
    │               ├── {frame}.jpg          # RGB image, 2456×1842
    │               ├── {frame}_bg.png       # object/background mask (binary)
    │               ├── annotations.json     # COCO polygons for this camera view
    │               └── mask/{frame}.jpg     # rendered visualisation overlay
    └── NOK/
        └── {type}/
            └── {part_id}/               # physical part number: 1..5, 7, 8
                └── {passage_id}/
                    └── {camera_id}/
                        ├── {frame}.jpg
                        ├── {frame}.png      # anomaly mask, binary (NOK only)
                        ├── {frame}_type.png # anomaly mask, pixel = type id (NOK only)
                        ├── {frame}_bg.png
                        ├── annotations.json
                        └── mask/{frame}.jpg
```

> **The OK and NOK trees differ in depth, by design.** `part_id` identifies a *defective*
> part and exists only to keep track of which physical defects are which, so OK passages
> carry no `part_id` level (`OK/{type}/{passage_id}/`) while NOK passages do
> (`NOK/{type}/{part_id}/{passage_id}/`). `conveyorad.index_dataset()` normalises this:
> OK passages get `part_id = None`.

### `passage_id` and `part_id`

* `passage_id` is `exp_` + the acquisition timestamp (`exp_20250812_152819`). It is unique
  across the dataset and identifies one crossing of the belt.
* `part_id` is the **physical defective object**, not the passage, and exists only under
  `NOK/`. The same part is recorded several times, under several conditions. Because a
  defect is a property of the part, *the anomaly types of a part are constant across its
  passages* — so **splits must be grouped by `part_id`**, never by passage, or the same
  physical defect leaks between train and test.

### Frame numbering and synchronisation

`{frame}` is a zero-padded **global frame counter shared by all three cameras**: frame
`000037` in `camera_0` and frame `000037` in `camera_1` were captured at the same instant
(PTP hardware sync). Each camera directory only stores the sub-range in which the part is
inside that camera's field of view, so the three ranges start and end at different indices
but overlap. Example (`NOK/nominal/1/exp_20250812_152819`):

| Camera | Frames | Range |
|---|---:|---|
| `camera_0` | 34 | 000029 – 000062 |
| `camera_1` | 40 | 000026 – 000065 |
| `camera_2` | 32 | 000028 – 000059 |

To assemble a synchronised multi-view tuple, **join on the frame index**, not on position
within the sequence.

### Motion

At 15 fps the part moves a substantial fraction of its own size between consecutive
frames, so this is not small-baseline video — temporal models cannot assume near-static
content:

| Camera | Median object bbox | Inter-frame motion | Frames per passage (nominal / `inc_speed`) |
|---|---|---|---|
| `camera_0` | 430 × 690 px | 78 px — 11% of object height | 33 / 21 |
| `camera_1` | 241 × 524 px | 59 px — 11% of object height | 40 / 25 |
| `camera_2` | 985 × 612 px | 109 px — 18% of object height | 31 / 20 |

Absolute belt speed is unrecoverable — no calibration was recorded — but the *ratio*
between conditions is, and it is camera-invariant. It was measured two independent ways
that agree to within 3%: the object's centroid displacement, and the conveyor pattern's
own inter-frame shift (with the object masked out). `conveyorad.index.RELATIVE_BELT_SPEED`
holds it: `inc_speed` runs at **1.55×** nominal (measured independently as 1.54, 1.55 and
1.55 on the three cameras), and every other condition is within 5% of nominal, confirming
that the lighting and clutter conditions vary only what they are meant to vary.

---

## 3. Ground truth files

### `{frame}.jpg` — image
The raw RGB capture. Every image in the dataset is 2456 × 1842 (verified over all 4 629
frames).

### `{frame}.png` — anomaly mask
Present for **NOK frames only** (3 182 files). OK frames have no `.png`; treat a missing
file as an all-zero mask.

The shipped masks are **binary**: pixel value `0` = normal, `100` = anomalous. They do
**not** encode the anomaly type, despite the value not being 1. Of the 3 182 NOK frames,
**2 441 contain anomalous pixels** and **741 do not**. Of those 741, **594** are frames
where the defect is genuinely not visible from that camera at that instant, and **147**
belong to the four unannotated part-7 views of §6. This is the single most important
property of the dataset for benchmark design:

> **A frame from a NOK passage is not necessarily an anomalous frame.**
> Frame-level labels must come from the mask (or from `annotations.json`), not from the
> `NOK/` folder. Passage-level labels come from the folder.

### `{frame}_type.png` — typed anomaly mask
Per-pixel anomaly **type** ground truth, rasterised from the polygons: pixel value is the
anomaly type id (`2`–`8`), `0` normal. Shipped for all 3 182 NOK frames; it reproduces the
binary mask exactly (0 frames disagree at IoU 0.9). Regenerate with
`scripts/rasterize_typed_masks.py`.

### `{frame}_bg.png` — object / background mask
Present for **every** frame (4 629 files). Binary: `0` = background, `255` = object.

This is a **semi-automatic** segmentation produced with SAM 2 and manually corrected in
places. **It is not exact**, and it is deliberately treated as an *input* (Phase 1 of the
benchmark) rather than as an evaluated target. 14 frames have an entirely empty object
mask — the part is out of frame or the propagation failed.

**It does not contain every defect.** It follows the part's visible silhouette, so a defect
on the outline pokes out of it and the empty socket of a missing screw can be cut out of it
entirely. The pixel
metrics therefore score over the object mask **united with** the anomaly mask — see §6,
issue 8.

### `annotations.json` — COCO polygons
One file per camera view (138 files), in COCO instance-segmentation format. Polygon
coordinates are in full-image (2456 × 1842) pixel space and agree with the rasterised PNG
masks at IoU 1.0; but see [§6 Known issues](#6-known-issues) — 60 of the files declare a
**wrong `width`/`height`** in their `images` entries.

* `categories`: `1 = object`, `2 = anomaly`.
* `object` annotations carry CVAT attributes `Rotation`, `rot90`, `rotationnumber`, `occluded`.
* `anomaly` annotations carry the **anomaly type one-hot** as boolean attributes named
  `"1"` … `"8"`, plus `occluded` / `keyframe`. Exactly one is `true` for a labelled
  instance; 26 instances have none set (unlabelled).

Use `conveyorad.index.anomaly_types_of(annotation)` to read the type robustly — it filters
out the non-type attribute names.

### `mask/{frame}.jpg` — visualisation overlay
A *rendered preview*, not ground truth: the original image with the object contour drawn in
red and anomaly boxes in magenta. Present for all 4 629 frames. Safe to ignore for
training; useful for eyeballing annotations.

---

## 4. Anomaly types

Types are one-hot attributes `"1"`…`"8"` on anomaly polygons. Every camera view of a
part contains the same fixed set of anomaly **tracks** — one per physical defect, followed
across all frames of that view — because a defect is a property of the part:

| `part_id` | Defects | Type ids | Views with annotations | Anomaly instances |
|---|---:|---|---:|---:|
| 1 | 2 | 5, 7 | 12 / 12 | 646 |
| 2 | 1 | 7 | 18 / 18 | 436 |
| 3 | 2 | 3, 4 | 24 / 24 | 1 167 |
| 4 | 2 | 2, 4 | 18 / 18 | 938 |
| 5 | 2 | 5, 7 | 6 / 6 | 303 |
| 7 | 1 | 8 | 2 / 6 † | 51 |
| 8 | 2 | 6, 8 | 12 / 12 | 589 |

† Part 7's only defect is a pen stripe on one face; on the other four views it faces away
from the camera and is correctly annotated as absent. See §6.2.

Totals per type:

| Type id | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anomaly instances | 469 | 585 | 1 051 | 473 | 511 | 912 | 129 |
| Frames containing it | 469 | 585 | 1 051 | 473 | 305 | 912 | 129 |

A view may show only *some* of its part's defects — one on the far face is invisible from
a given camera — so a view's type set is a subset of its part's, never a different set.

This regularity is what made the four annotation slips easy to spot — they were the only
camera views whose type set deviated from its part's — and it is asserted on every run by
`scripts/check_dataset.py` (`inconsistent_type_set_within_part`).

Correcting them removed type `1` from the dataset entirely: its only 50 instances were the
mislabelled part-3 track. Id `6` was then reused for part 8's dots (§6.2), so the label
space is seven types, `2`–`8`, with **id `1` unused**.

### Defect taxonomy

| Id | Name | Defect class | Parts | Instances |
|---|---|---|---|---:|
| 2 | broken terminal slot | `broken_terminal_slot` | 4 | 469 |
| 3 | broken terminal slot | `broken_terminal_slot` | 3 | 585 |
| 4 | broken terminal slot | `broken_terminal_slot` | 3, 4 | 1 051 |
| 5 | missing central screw | `missing_screw` | 1, 5 | 473 |
| 6 | small ink dots | `ink_mark` | 8 | 511 |
| 7 | missing corner screw | `missing_screw` | 1, 2, 5 | 912 |
| 8 | large ink blot | `ink_mark` | 7, 8 | 129 |
| 1 | *(unused)* | — | — | 0 |

Ids `2`, `3` and `4` are **the same defect class on different terminal slots**, so a
per-*type* metric over them measures location rather than defect kind. Results should be
reported per `DEFECT_CLASSES` as well — three classes: `broken_terminal_slot`,
`missing_screw`, `ink_mark`.

The polygon areas corroborate the taxonomy independently: type 5 (central screw) is about
ten times the area of type 7 (corner screw), and type 8 (blot) about five times type 6
(dots).

---

## 5. Quick start

```bash
git clone https://github.com/AlexLeclerc102/ConveyorAD.git conveyorad && cd conveyorad
uv sync --extra viz

# Download the dataset (~9.6 GB) from Hugging Face
hf download ALeclerc/ConveyorAD --repo-type dataset --local-dir conveyorad_data

# Point at the dataset. Every script and both apps read this; the built-in fallback is
# data/ at the root of the checkout (a symlink works), and `--root` overrides it per command.
export CONVEYORAD_ROOT=/path/to/conveyorad_data

# Build a frame-level manifest
uv run python scripts/build_manifest.py --out manifest.json

# Explore it
uv run streamlit run app/dashboard.py

# Sanity-check the evaluation harness (§8): the oracle must score 1.000 everywhere
uv run python scripts/evaluate.py --split one_class_nominal --baseline oracle

# Run a reference method (§9)
uv sync --extra methods
uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal
uv run python scripts/results_table.py --split one_class_nominal

# Compare runs and look at what they got wrong (§9)
uv run python scripts/dump_predictions.py --method patchcore --protocol fused
uv run streamlit run app/results_explorer.py

# Phase 2: which frames the segmenter gets wrong, per frame, for the explorer's
# "Segmenter errors" page (the three cameras side by side, scrolled through a passage)
uv run python scripts/dump_segmentation.py

# Geometry appendix (scripts/geometry/): the fitted calibration and poses are in the
# dataset's geometry/ folder. Scripts that render the part also need the CAD model, which is
# not redistributed: download Harting 09 20 010 3101's 3D model, export it as OBJ in mm.
export CONVEYORAD_CAD=/path/to/harting.obj

# Tests
uv run --extra dev pytest
```

Programmatic access:

```python
from conveyorad import index_dataset

passages = index_dataset("data")
p = passages[0]
print(p.key, p.label, p.part_id, p.n_frames, p.anomaly_type_ids())

view = p.views["camera_0"]
for frame in view.frames:
    frame.image         # {frame}.jpg
    frame.object_mask   # {frame}_bg.png
    frame.anomaly_mask  # {frame}.png, or None for OK frames
    frame.frame_index   # PTP-synchronised global index
```

---

## 6. Known issues

All the annotation defects found in the audit have been repaired. `scripts/check_dataset.py`
re-asserts every one of them and exits non-zero on regression; the repair scripts are
idempotent, verify their preconditions, and were applied with backups (now held outside
the dataset tree in `conveyorad_data_backups/`).

| # | Issue | Status | Fixed by |
|---|---|---|---|
| 1 | Wrong `width`/`height` in 60 of 138 `annotations.json` (metadata only — the polygon coordinates were always correct, median IoU 1.0000 against the masks) | **fixed** | `repair_annotation_coords.py` |
| 2 | Four mislabelled anomaly tracks + 26 untyped instances (§6.1) | **fixed** | `fix_anomaly_types.py` |
| 3 | Type `8` conflated the pen stripe and part 8's dots (§6.2) | **fixed** | `relabel_part8_dots.py` |
| 4 | Overlay renders misnamed `masks/` / `masks_corrected/` in 5 views — the 171 frames that appeared to have no overlay | **fixed** | `normalize_overlay_dirs.py` |
| 5 | No per-pixel anomaly *type* ground truth | **fixed** — `{frame}_type.png` now shipped | `rasterize_typed_masks.py` |
| 6 | Repair backups left inside the dataset | **fixed** — moved to a sibling directory | `collect_backups.py` |
| 7 | **No OK passages for `half_closed_shutter`** | **permanent** — the rig is no longer available | — |
| 8 | **Object masks do not contain every defect** (§6.3) | **open** — handled in evaluation | `evaluate.pixel_region` |

Issue 7 cannot be fixed and should be treated as a property of the dataset rather than a
defect to be resolved. It affects only view- and passage-level metrics for that one
condition; frame-level and pixel-level evaluation are unaffected. See §7.

Issue 8 is left in the data and absorbed by the protocol rather than repaired: the masks
are SAM 2 output (§3), and redrawing them by hand would make the Phase 1 input a different
object from the one every existing run was given.

Two further findings are **not** defects, and the checker reports them as notes so they do
not get "fixed" by mistake:

* **4 camera views of part 7 carry no anomaly polygons** (147 frames). Its pen stripe is
  on one face and faces away from those cameras throughout, so "no anomaly" is the correct
  annotation. See §6.2.
* **14 frames have an empty `{frame}_bg.png`** — 13 at the start of one OK
  `with_background_objects` passage and 1 at the end of a NOK view. The part has not
  entered, or has already left, the field of view; the segmentation correctly tracks the
  target and ignores the distractor objects that are present. Phase 1 must skip these
  frames (there is no region to inspect): pass `require_object=True` to `Split.frames`.
  Phase 2 hands them over — the pipeline must report that no object is there (§7), and a
  distractor with no target present is a useful hard negative for its segmenter — but does
  not score them for anomalies, since there is still nothing to inspect.

### 6.1 How the mislabelled tracks were identified

Each anomaly is a track followed across every frame of a camera view, so a slip affects a
whole track at once and never a scattering of frames. To identify the correct type, the
defect's centroid was normalised into the object's bounding box (from `{frame}_bg.png`)
and compared against the same part's other passages.

**Part 3** — the defects are the two adjacent terminal slots at one end of the block. In
every `nominal` and `half_closed_shutter` passage they sit, in camera 0 and camera 1
alike, at normalised *x* ≈ 0.14 (type 4) and *x* ≈ 0.37 (type 3). In
`with_background_objects` the same two slots are labelled 1 and 2 — and the two cameras
disagree with each other:

| Passage | camera_0 | camera_1 | camera_2 |
|---|---|---|---|
| `nominal/exp_20250812_153807` | type4 @ x=0.14, type3 @ x=0.37 | type4 @ x=0.27, type3 @ x=0.64 | type3 @ x=0.83, type4 @ x=0.84 |
| `with_background_objects/exp_20250812_154044` | type**1** @ x=0.14, type**2** @ x=0.37 | type**2** @ x=0.28, type**1** @ x=0.65 | type3 @ x=0.83, type4 @ x=0.84 |

`camera_2` is already correct and matches `nominal` position-for-position, which confirms
the part lay in the same orientation in both passages. So on `camera_0` the id `1` sits
where type 4 always sits, while on `camera_1` it sits where type 3 always sits: the
annotator swapped the two ids between the two cameras. The distractor objects are *not*
involved — all 100 type-1/2 polygons fall **entirely inside the object mask**
(median fraction inside = 1.000), so none of them is a background object.

**Part 4** — 17 of its 18 camera views carry exactly the tracks `{2, 4}`. The single
deviation, `nominal/exp_20250812_151522/camera_0`, carries `{3, 4}` with the type-3 track
at (0.37, 0.83) — precisely where the type-2 track sits in
`nominal/exp_20250812_152708/camera_0` (0.36, 0.83), same median area. It is one track
typed `3` instead of `2`.

**Part 1** — 11 of its 12 views carry `{5, 7}`. In `nominal/exp_20250812_152819/camera_0`
the second track is untyped. Type 5 and type 7 are an order of magnitude apart in size
(median polygon area ≈ 8 250 vs ≈ 700 px), and the untyped track's median area is 855 px,
matching type 7.

### 6.2 Parts 7 and 8: nested defects on one object

Parts 7 and 8 are the same physical connector at two stages of a progressive
defect-adding protocol:

* **part 7** — a black pen stripe was drawn on one face. Labelled type `8`.
* **part 8** — *the same object, stripe still present*, plus two dots added on the top
  face. Also labelled type `8`.

The annotations bear this out. Part 7 carries exactly one anomaly per annotated frame,
median area 1 696 px on `camera_0` and 3 490 px on `camera_2`. Part 8 carries two small
instances per frame (median 110–340 px — the dots, visible from all three cameras) plus,
in some frames, a third instance in exactly part 7's size range:

| Camera | Small instances (dots) | Stripe-sized instances | Annotated frames |
|---|---:|---:|---:|
| `camera_0` | 159 | 40 | 94 |
| `camera_1` | 204 | **0** | 120 |
| `camera_2` | 148 | 38 | 91 |

The stripe never appears on `camera_1`, on either part — it faces `camera_0` or
`camera_2` depending on which way the part landed on the belt. That is also why four of
part 7's six camera views carry no anomaly polygons at all: on those views the stripe is
simply on the far side. Those 147 frames are **correctly** annotated as showing no
anomaly, and `check_dataset.py` reports them as a note rather than a failure.

Two consequences:

1. **Grouping splits by `part_id` is not sufficient.** Parts 7 and 8 share a physical
   defect, so they must be assigned to the same side of every split — the dataset has
   7 `part_id`s but only **6 independent objects**. Parts 1–5 are confirmed distinct
   connectors that merely share defect *classes*.
2. **Type `8` was not a single defect class.** It covered both the stripe and the dots.
   `scripts/relabel_part8_dots.py` split them: the dots moved to the free id `6`
   (511 instances), and type `8` now means the stripe alone (129 instances, 51 on part 7
   and 78 on part 8). The two populations are separated by a wide empty area band —
   dots reach at most 459 / 290 / 778 px on cameras 0 / 1 / 2, the stripe starts at
   1 181 / — / 1 921 px — and the script asserts that band is empty before editing.

### 6.3 Defects outside the object mask

Measured over all 3 182 frames with an anomaly mask: the fraction of anomaly pixels
(`{frame}.png`) that fall outside the object mask (`{frame}_bg.png`), by defect class, taken
from `{frame}_type.png`.

| class | camera_0 | camera_1 | camera_2 | test set only (0 / 1 / 2) |
|---|---:|---:|---:|---:|
| `broken_terminal_slot` | **4.10 %** | 0.003 % | **4.10 %** | 4.13 / 0.004 / 4.35 % |
| `missing_screw` | 0.07 % | 0.20 % | **2.13 %** | 0 / 0.43 / 0 % |
| `ink_mark` | 0.02 % | 0.06 % | 0.08 % | same — test only |

Six camera_1 frames also carry 1–47 anomaly pixels with no type (91 in all, 3 of them
outside the mask); they are left out of the table.

Two causes, found by looking at the worst frames:

* **Terminal slots straddle the outline.** The slots sit on the connector's edge, and
  the polygon runs a few pixels past the mask. 78–100 % of the outside pixels are within
  5 px of the mask, all within 25 px. Parts 3 and 4, cameras 0 and 2; small, spread over
  ~400 frames, and **in the test set**.
* **The mask cuts out a missing screw's socket.** On part 1 (passages `…152838` and
  `…152917`, camera_2) the defect box covers the empty socket at the end of the part, and
  the mask follows the silhouette around it: 15–27 % of the defect is outside over the last
  frames of the passage. This is the failure the Phase 2 rules worry about in a *predicted*
  mask (§7), present in the reference. Part 1 is train-only in every split.
**What the harness does about it.** Pixel metrics are computed over **object mask ∪ anomaly
mask** in both phases (`conveyorad.evaluate.pixel_region`). Every negative is the same as
over the object mask alone; the union adds back only the defect pixels the mask cut off.
Frame labels come from the anomaly mask and were never affected.

**Consequences worth knowing.**

* Pixel numbers computed before this change counted those pixels as outside the region.
  The per-camera tables of §9 have been rescored with the union, which lowers pixel AUROC
  by up to 0.014 and PRO by up to 0.014, mostly on cameras 0 and 2 where
  `broken_terminal_slot` straddles the outline. Frame, view and passage metrics did not
  change.
* A method that suppresses its map outside the given object mask — all four reference
  methods do, before taking the image score (§9) — scores those added positives at its
  floor. That is the honest cost of trusting the mask, and it now shows in pixel AUROC and
  PRO instead of being hidden by the region.
* A segmenter trained on these masks (Phase 2) learns to cut a missing screw's socket out
  of the part. That is what the reference does, so segmentation IoU does not penalise it;
  the anomaly metrics do.

Reproduce with `scripts/defect_outside_object.py`.

---

## 7. Benchmark design

Splits live in `splits/*.json` and are loaded with `conveyorad.splits.load_split`.

### Two phases

* **Phase 1 — given mask.** The object mask `{frame}_bg.png` is given at inference time.
  The model only has to decide whether the segmented part is defective and where. Isolates
  anomaly detection from segmentation.
* **Phase 2 — predicted mask.** No mask is given at inference time. The pipeline has to
  find the part itself — typically a segmentation stage in front of the anomaly model — and
  its errors propagate into the anomaly decision. The Phase 1 → Phase 2 gap, on the same
  test set, is the cost of not being handed the segmentation.

**Why Phase 2 is not "full frame, no object information".** The connector covers 2.5–10 %
of the frame (§9), so a model fed the whole resized frame sees a median defect on ~1.5 px
and loses for reasons unrelated to anomaly detection. No inspection line is built that way:
the part is located first. Phase 2 measures that realistic pipeline instead, and it is where
`with_background_objects` (pick the target, not the distractor) and the low-light
conditions (noisier mask edges) stress the segmentation as well as the anomaly model.

**Phase 2 rules.**

| | Phase 1 | Phase 2 |
|---|---|---|
| object mask at inference | given | predicted by the pipeline |
| segmenter training data | — | any frame of the split's **train** partition, with its object mask: OK only on the one-class splits, OK + NOK on the supervised ones |
| pretrained / foundation models | allowed | allowed (SAM 2, Grounding DINO, …) — but every prompt must come from the pipeline, never from ground truth or a human |
| temporal access | streaming | **streaming**: frame *t* may use frames ≤ *t* of its passage, never later ones |
| "no object here" | — | required: the pipeline outputs an object-present decision for every frame; a frame it finds empty is not scored for anomalies, and a view or passage in which it never finds the part is anomalous |
| pixel-metric region | ground-truth object mask | ground-truth object mask, so Phase 1 and Phase 2 pixel numbers are comparable |
| always reported | anomaly metrics + cost | anomaly metrics + segmentation IoU per condition and camera + object-present decisions + cost |

Notes on the rules:

* **Streaming, because latency is the deployment constraint.** A pipeline that waits for
  the end of a passage before inferring wastes the whole passage duration. Per-frame work
  must happen as frames arrive; the passage decision is then a running pool (`mean` is one
  addition per frame) and is available as soon as the last frame is scored.
* **Pretrained models are not forbidden, they are costed.** SAM 2 needs a prompt (points, a
  box or a mask), so a SAM 2 pipeline is really a detector plus SAM 2 — legitimate as long
  as that detector is part of the pipeline. Be aware the shipped object masks were made
  with SAM 2, so such a pipeline starts close to the reference. What keeps it honest is the
  cost report below, not a ban.
* **Training the segmenter on defective passages** is allowed on the supervised splits
  because they already carry defect labels; it also teaches the segmenter that a part with
  a missing screw or a broken slot is still the whole part, rather than cutting the defect
  out of the mask. The consequence: on Phase 2 the one-class → supervised gap mixes anomaly
  supervision with a segmenter that has seen defects. Train the segmenter on the OK frames
  of a supervised split to separate the two, as an ablation.
* **"No object" is required but barely testable.** Each camera directory stores only the
  frames where the part is in view; the only empty frames are the 14 of §6, 13 of them from
  one passage. Report the decisions; do not rank on them.
* **No object, no anomaly score.** When the segmenter finds no object, the anomaly model
  does not run and the frame is left out of every anomaly metric — any score would describe
  whatever the crop fell on, not the part. The only fallback is at the pooled unit: a view
  (or, fused or joint, a passage) in which no frame was found is scored as anomalous, so a
  part the pipeline never finds cannot pass as normal. A miss mid-passage is not patched
  over with an earlier mask; it shows as object-present false negatives and as frames
  missing from the frame metrics.
* **The Phase 1 "ground truth" is itself semi-automatic** (SAM 2 + manual correction, §3),
  so Phase 1 means *given the reference mask*, not *given a perfect mask*.

### Cost of the pipeline

Every result, in both phases, reports what the **whole pipeline** costs at inference —
segmenter, anomaly model, pre- and post-processing:

| field | definition |
|---|---|
| peak GPU memory | `torch.cuda.max_memory_allocated` over the inference pass |
| peak host memory | peak resident set size of the inference process |
| latency | seconds per frame at batch size 1, JPEG decode to score + map, mean and p95 |
| throughput | frames per second at the pipeline's own batching |
| parameters | total, all stages — the only hardware-independent number |
| hardware | device name; latency is only comparable on the same device |

The real-time budget on this rig is **3 cameras × 15 fps = 45 frames/s**, i.e. about
**22 ms per frame** on one device. Results state whether a pipeline meets it; an accurate
pipeline that does not is a different claim from one that does.

Implemented in `conveyorad.cost` and stored under `cost` in every `result.json`, one entry
per device. The timed call is the whole `Pipeline` on a JPEG on disk with the preprocessing
cache off; each device is measured in a fresh `spawn` process, so peak RSS is the pipeline's
and not the evaluation's. `meets_realtime` is judged on the **mean** latency (a device that
averages inside the budget keeps up with the line); p95 is reported beside it for jitter.
40 frames are timed per device after 3 warm-up frames, taken from the start of the test
stream in harness order. `scripts/results_table.py` and the results explorer's leaderboard
show the columns.

### Cost of training

What training needs matters as much on a small card: a method that fits at inference may not
fit while it trains. `scripts/measure_training_memory.py` reports, per method, split and
camera, the peak GPU memory held by tensors (`max_memory_allocated`), the peak taken by
PyTorch's allocator (`max_memory_reserved`, closer to "does it fit"; the CUDA context comes
on top), and the peak host RSS, each fit in a fresh process. `train_segmenter.py` records
the same fields under `train_memory` in `segmentation.json`.

The runs are **shortened**: every training loop here has fixed tensor shapes, so the peak
is reached at the first optimiser step and in the passes made once over the data
(validation, EfficientAD's teacher normalisation and quantile calibration), which still run
in full. The segmenter and SuperSimpleNet run 2 epochs, EfficientAD 200 steps, Dinomaly 50;
PatchCore, whose peak is its memory bank and grows with the training set, runs in full
(`conveyorad.cost.TRAINING_MEMORY_BUDGETS`). `--full` runs the real schedule, to confirm a
shortened number.

### The constraint that shapes the splits

Passages must be grouped by *physical object* — parts 7 and 8 are the same connector
(§6.2), giving **6 independent groups**, not 7. But the grouping is not free, because
each nuisance condition exists for exactly one group on the NOK side:

| Group | nominal | half_closed | closed_shutter | inc_speed | w/ bg objects |
|---|---|---|---|---|---|
| 1 | 4p / 422f | – | – | – | – |
| 2 | 4p / 374f | – | 2p / 216f | – | – |
| 3 | 5p / 473f | **2p / 217f** | – | – | **1p / 95f** |
| 4 | 4p / 421f | – | 2p / 215f | – | – |
| 5 | 2p / 200f | – | – | – | – |
| 7+8 | 4p / 419f | – | – | **2p / 130f** | – |
| **OK** | 9p / 940f | **0** | 2p / 217f | 1p / 66f | 2p / 224f |

A condition can only be evaluated if its group is in test, so test **must** contain
group 3 (the sole source of `half_closed_shutter` and `with_background_objects`),
group 7+8 (the sole source of `inc_speed`), and one of groups 2 / 4 for `closed_shutter`.

### Test set: fixed across every split

**Test groups `{2, 3, 7+8}`, train-eligible `{1, 4, 5}`.** This covers all five
conditions and keeps group 4's terminal slots in training, which creates the
seen-class / unseen-object axis. Holding the test set fixed means the splits differ only
in how much supervision the training data carries, so their numbers are comparable.

| Test group | Defect classes | Status w.r.t. training |
|---|---|---|
| 2 | `missing_screw` | class **seen** (groups 1, 5) |
| 3 | `broken_terminal_slot` | class **seen** (group 4) |
| 7+8 | `ink_mark` | **never seen in training** |

Novel-class generalisation therefore falls out of the same test set, with no second split
needed: `Split.novel_defect_classes()` returns `{"ink_mark"}`.

### The four splits

| Split | Train | Val | Defects in val? | Test |
|---|---|---|---|---|
| `one_class_nominal` | 5p / 525f (OK nominal) | 2p / 210f | **no** | 25p / 2 422f |
| `one_class_all_conditions` | 7p / 739f (OK, all train conditions) | 2p / 210f | **no** | 25p / 2 422f |
| `supervised_nominal` | 13p / 1 357f (+ NOK nominal) | 4p / 421f | yes | 25p / 2 422f |
| `supervised_all` | 17p / 1 786f (+ NOK, all conditions) | 4p / 421f | yes | 25p / 2 422f |

**A one-class split sees no defective data anywhere, validation included** — otherwise it
would not be one-class. Its validation set is 2 OK nominal passages. That is sufficient
because the headline metrics (AUROC, AP, PRO) are threshold-free; where an operating point
is required, take a percentile of the normal validation scores. The supervised splits add
one NOK passage from each of groups 1 and 4, so a threshold can be calibrated on both
classes without ever touching a test object.

Regenerate with `uv run python scripts/build_splits.py`; `load_split` re-checks on every
load that no object group straddles train/val and test.

### Three evaluation units — and why the labels differ between them

A frame from a NOK passage is not necessarily an anomalous frame: **546 of the 1 924 NOK
test frames show no defect**, because it faces away from that camera. What those frames
*are* is not a free choice — it follows from the question being asked:

| Unit | Question | Label source | Those 546 frames |
|---|---|---|---|
| **frame** | does this image contain a visible defect? | the frame's GT mask | **normal** |
| **view** | does this camera ever see the defect during the passage? | any frame of the view | depends on the view |
| **passage** | is this part defective? | the OK/NOK folder | inside a **defective** passage |

There is no contradiction between the first and last rows — they are different questions.
A frame-level label must never come from the OK/NOK folder (it would ask a detector to
fire on an image with nothing to see), and a passage-level label must never come from a
mask (a part is defective whether or not any one frame shows it). The API enforces this:

```python
split.frames("test")             # (frame, label)                  image-level
split.views("test")              # (passage, camera_id, view, label) view-level
split.labelled_passages("test")  # (passage, label)                passage-level
```

Test-set sizes for each:

| Unit | Normal | Defective |
|---|---:|---:|
| frame | 1 044 | 1 378 |
| frame, `exclude_unseen_defects=True` | 498 | 1 378 |
| view | 19 | 56 |
| passage | 5 | 20 |

The 546 excluded frames are **ordinary negatives** from defective passages — same part,
same scene, defect merely out of view, so there is genuinely nothing to see. Including
them takes the negative pool from 498 to 1 044, which is both more balanced and more
demanding. `frames(exclude_unseen_defects=True)` drops them as a sensitivity check, to
confirm a result is not an artefact of that decision — the default protocol keeps them,
since visually they are indistinguishable from any other normal frame.

The 19 normal views are the 5 OK passages (15 views) plus part 7's 4 views where the pen
stripe faces away from the camera throughout (§6.2).

**Passage level is the industrially meaningful one** — did the system flag this part at
all, pooling scores over all frames and all three cameras. It is also the bridge to the
video track: those 546 frames are precisely why no single frame is sufficient while the
passage is.

### `half_closed_shutter`: no OK passages, permanently

This condition has 2 NOK passages (217 frames) and no normal ones. **The rig is no longer
available, so this cannot be fixed** — it is a permanent property of the dataset, not an
outstanding task.

It does *not* follow that the condition is unevaluable. Whether AUROC is defined depends
on the unit, and only the two coarser ones are affected:

| Unit | Negatives | Positives | AUROC |
|---|---:|---:|---|
| frame | 53 | 164 | **defined** |
| view | 0 | 6 | undefined |
| passage | 0 | 2 | undefined |

The 53 frame-level negatives are frames of the defective part in which the defect is not
visible from that camera. They are negatives under *exactly* the rule applied everywhere
else in the benchmark — "does this image contain a visible defect?" — so this is not a
workaround, it is the same protocol. Report frame-level AUROC for this condition, **with
the caveat** that its negatives come from a single physical part across 2 passages, so
they are far less diverse than the other conditions' and the number is noisier. Do not
rank it directly against the others.

Everything else remains available:

* **Pixel-level metrics (AUROC, PRO, AP) are fully valid and unaffected.** Every anomalous
  frame contains both normal and anomalous pixels *of the object*, so the negatives live
  inside the positives. For Phase 1 this is the primary metric anyway.
* **Frame recall** at a threshold calibrated on the nominal validation set — measures
  directly how much the reduced light suppresses detections.
* **Passage detection rate** over the 2 passages; reportable, but n=2.

`Split.unevaluable_conditions(unit=...)` returns exactly which conditions to skip for a
given unit, so evaluation code branches on it rather than silently producing a
meaningless number, and `Split.class_counts(unit=...)` gives the underlying tallies.

### Test set composition

| Condition | OK frames | NOK, defect visible | NOK, appearance-normal |
|---|---:|---:|---:|
| `nominal` | 205 | 863 | 403 |
| `half_closed_shutter` | **0** | 164 | 53 |
| `closed_shutter` | 108 | 161 | 55 |
| `inc_speed` | 66 | 119 | 11 |
| `with_background_objects` | 119 | 71 | 24 |
| **Total** | **498** | **1 378** | **546** |

### 7.4 Reference methods and the video track

Four reference methods ship with the benchmark, under `src/conveyorad/methods/`:
**PatchCore**, **EfficientAD**, **SuperSimpleNet** and **Dinomaly**. See §9.

**No camera calibration was recorded, and the rig is no longer available**, so intrinsics
and extrinsics cannot be recovered. Multi-view fusion is therefore limited to score- or
feature-level fusion; geometric fusion (triangulation, cross-view warping) is out of
reach. This is worth stating as a deliberate framing rather than a limitation: a
calibration-free multi-view method is the one that transfers to a new line without a
calibration step.

**Per-camera or joint?** The three views differ substantially in scale and angle, so the
default protocol trains one model per camera and reports per-camera plus mean; a single
joint model over all three is the harder variant. Note the training pool is small —
`one_class_nominal` gives 165 / 200 / 160 normal frames for cameras 0 / 1 / 2. Ample for
PatchCore's memory bank, thin for Dinomaly and SuperSimpleNet, so augmentation or
cross-camera pooling will matter.

The final contribution is multi-frame inference over a passage: **pooling per-image
scores** across frames and cameras versus **video-native** models consuming the temporal
and multi-view stack directly, evaluated at the passage unit above.

**How much the pooling rule is worth.** `scripts/pooling_sweep.py` reads the prediction
dumps and sweeps every aggregation offline — the whole `top-k` family that `max` and `mean`
are the two ends of, plus percentile and trimmed rules — so comparing poolers costs
seconds rather than a training campaign per candidate. Across all ten runs on disk, view
AUROC against the former default `max`:

| split | runs | `mean` wins-losses | mean delta |
|---|---:|---:|---:|
| `one_class_nominal` | 12 | 10-2 | +0.055 |
| `one_class_all_conditions` | 12 | 10-1 | +0.055 |
| `supervised_nominal` | 3 | 2-1 | +0.027 |
| `supervised_all` | 3 | 3-0 | +0.101 |

The two one-class splits are an independent replication — different training data, same
+0.055 to three decimals. A 10% trimmed mean was swept alongside and is statistically
indistinguishable from `mean` (10 wins, 11 losses, 9 ties over the 30 run x camera pairs;
95% CI on the mean delta [-0.004, +0.004]), so the finding is *keep more of the frame
evidence than the maximum*, not any particular rule; `mean` is chosen over the trimmed
variant on simplicity alone. §8 has the mechanism and the one case where `max` still wins.

Two caveats on reading those numbers. The passage unit is 5 normal x 20 anomalous = 100
pairs, so its resolution is 0.01 AUROC and a 0.05 difference is five swapped pairs; every
figure the sweep prints carries a passage-level bootstrap interval for that reason. And
the bootstrap resamples passages, not object groups — the test set has three groups, which
is too few to resample — so the intervals are optimistic to that extent.

**Reliability-weighted fusion — measured, and it does not have anywhere to help.** The idea
is to weight each camera by its own validation-measured separability instead of pooling
equally (`conveyorad.methods.fusion.reliability_weights`, `scripts/reliability_fusion.py`).
That weight needs a validation set with real defects in it, and almost none of the four
splits has one: the one-class splits' validation is OK-only by design, precisely so an
operating point can be set without touching a defect (§7.4 above). Only the supervised
splits carry validation labels, and only SuperSimpleNet has a supervised path (§7) — so
`supersimplenet` / `supervised_all` is the one configuration where the weight is not a leak.
And there, passage is already saturated (1.000 on every camera, §9), so the only units left
to test it on are frame and pixel, pooling all three cameras' test scores into one ROC / one
pixel accumulator rather than averaging three separate per-camera numbers:

| fusion | frame AUROC | pixel AUROC |
|---|---:|---:|
| unweighted (raw pool) | **0.879** | **0.896** |
| zscored (equal vote after calibration) | 0.840 | 0.876 |
| reliability-weighted | 0.840 | 0.876 |

Every camera's validation AUROC on this split is 0.997-1.000, so the weight it implies is
0.997-1.002 per camera — indistinguishable from equal, and reliability-weighted fusion
collapses to the z-scored baseline. That baseline is worse than raw pooling at both units,
the same effect the calibration finding above describes: there is no weak camera here to
down-weight, so standardising the scale just hands full-strength influence to noise it used
to suppress. The methods this would actually help — PatchCore and EfficientAD, both near
chance on camera_2 — have no supervised split, so their reliability cannot be measured this
way without scoring the weight against the same test defects the fusion is graded on. The
honest conclusion is not "needs a better weight function": the one case where the weight is
measurable has nothing to fix, and the case with something to fix has no legitimate way to
measure it from this dataset's splits.

All of this is scored by the harness in §8, which every method plugs into by returning one
score (and optionally one anomaly map) per image.

## 8. Evaluation harness

`conveyorad.evaluate.evaluate` scores a split in one pass and produces every number the
benchmark reports. A method only ever has to score a **single image** — the view and
passage units are obtained by pooling those scores, so nothing about the harness assumes a
video model.

```python
from conveyorad import load_split
from conveyorad.evaluate import FramePrediction, evaluate

split = load_split("one_class_nominal")

def my_method(frame):
    image = load(frame.image)                       # your model here
    return FramePrediction(score=..., anomaly_map=...)  # map optional

result = evaluate(split, my_method, phase=1)
print(result.to_markdown())
result.headline    # frame_auroc, pixel_auroc, pro, passage_auroc
result.to_json()
```

From the command line, with a built-in baseline:

```bash
uv run python scripts/evaluate.py --split one_class_nominal --baseline oracle
uv run python scripts/evaluate.py --split supervised_all --baseline chance --phase 2 --no-maps
```

### What it reports

| Family | Metrics | Broken down by |
|---|---|---|
| frame (image) | AUROC, AP | condition, camera, defect class |
| pixel | AUROC, AP, PRO | condition |
| view | AUROC, AP | condition, pooling |
| passage | AUROC, AP | condition, pooling |
| object segmentation (Phase 2) | IoU, mean IoU, object-present TP/FP/FN/TN | condition, camera |
| cost (set by the runner) | latency mean/p95, throughput, peak GPU/RSS, parameters, device, 22 ms flag | device |

**Per-condition breakdowns are not optional.** Robustness to the nuisance conditions is
the reason this dataset exists, and 61 % of the test frames are `nominal`, so a single
mean over them hides exactly what is being measured. Conditions with only one class at a given unit
are reported under `result.skipped[unit]` rather than given a meaningless AUROC — this is
`Split.unevaluable_conditions(unit=...)` (§7), applied automatically, so
`half_closed_shutter` appears at frame level and is skipped at view and passage level.

Defect-class AUROC scores that class's positives against **all** negatives, so
`ink_mark` — never seen in training under any split (§7) — is directly comparable to the
seen classes.

**Every AUROC carries a 95% bootstrap interval** in `auroc_ci`, resampling whole passages
rather than frames — 33 frames of one passage are one observation of one physical part, and
treating them as 33 would understate the width by roughly √33. With 25 test passages the
intervals are wide enough to matter (see §9), which is the point of publishing them.
`conveyorad.metrics.bootstrap_auroc_ci` is the implementation; pixel AUROC and PRO have
none, because the streaming histogram they come from has already discarded the per-pixel
scores an interval would resample. Runs written before this existed report `null`;
`scripts/backfill_intervals.py` fills them in from the per-frame dump without a GPU pass.

### Keeping the per-frame predictions

The harness reduces a run to AUROCs and drops the per-frame scores and anomaly maps it
consumed, which are precisely what a failure analysis needs. `evaluate(..., recorder=...)`
taps them on the way past — the metrics are computed from the same values either way, and
the test suite asserts that a recorded run and a plain one produce an identical
`result.json`. The recorder that ships is
`conveyorad.predictions.PredictionWriter`; §9 covers what it writes and the tool that
reads it.

```python
from conveyorad.evaluate import evaluate
from conveyorad.predictions import PredictionWriter

writer = PredictionWriter("outputs/runs/mine/predictions")
result = evaluate(split, my_predictor, phase=1, recorder=writer)
writer.close(headline=result.headline)
```

### `phase` is a required part of the protocol

* **`phase=1`** passes the object mask as the region of interest: pixel metrics are
  computed over object pixels plus any defect pixel the mask misses (§6.3), and the 14
  frames whose object mask is empty are dropped, since there is nothing to inspect. The
  test set is 2 408 frames.
* **`phase=2`** implements the §7 protocol. The predictor is handed the frame with
  `object_mask` (and the overlay drawing it) set to `None` — `conveyorad.evaluate.blind` —
  and must return `object_mask` and `object_present` in every `FramePrediction`, or the
  harness raises. The 14 frames without an object are handed over too: the test set is
  2 422 frames. A frame the pipeline reports as having no object comes back with
  `score=None` — allowed only then — and is counted in the segmentation metrics but left
  out of every anomaly metric; a view or passage none of whose frames was scored pools to
  `inf`, so a part the pipeline never finds ranks as anomalous.
  Pixel metrics use the **reference** object mask ∪ anomaly mask as their region, exactly as
  in Phase 1, so Phase 1 and Phase 2 pixel numbers are comparable.

`result.json` of a Phase 2 run additionally carries `segmentation`,
`segmentation_by_condition` and `segmentation_by_camera`: pooled IoU (Σ intersection /
Σ union, so a large object weighs more than a sliver entering the view), per-frame mean IoU,
and object-present confusion counts with "object present" as the positive class — reported,
not ranked, since only 14 test frames have no object. The harness is checked the way Phase 1
is: with the reference masks as its segmenter (`conveyorad.segmentation.OracleSegmenter`),
a Phase 2 run reproduces the Phase 1 `result.json` exactly, for the baselines and for a real
PatchCore pipeline alike (`tests/test_phase2.py`, `tests/test_pipeline.py`).

With the oracle segmenter the frames Phase 2 leaves unscored are exactly the 14 Phase 1
drops, so every anomaly number matches, frame count aside. On the real benchmark runs
there is one known exception: a frame whose 6-pixel mask vanishes at model resolution is
scored differently by Phase 1's batched path (§9, "Phase 2 — the predicted mask"). A real
segmenter's errors move the numbers. Always report which phase a number comes from.

```python
from conveyorad.baselines import Oracle, WithSegmenter
from conveyorad.segmentation import OracleSegmenter

result = evaluate(split, WithSegmenter(Oracle(), OracleSegmenter()), phase=2)
result.segmentation["all"].iou          # 1.0
```

### Streaming, by construction

Both phases feed frames **one at a time, in the order the line receives them**: passage by
passage, and within a passage by PTP frame index with the three cameras interleaved
(`conveyorad.evaluate.stream`). When frame *t* is scored, no later frame on any camera has
been handed over. View and passage scores are **running statistics** (`RunningPool`: a
running sum, a running maximum, a five-element heap), so a passage decision exists the
moment its last frame is scored. `max` and `top5` are bit-identical to the whole-array
`POOLERS`; `mean` can differ from `np.mean` in the last bit.

What the harness cannot see is a predictor that holds frames it was not asked about. A
predictor that does must declare `sees_future = True`, and Phase 2 refuses it.
`SequentialBatchPredictor` — the reference methods' prefetching wrapper — declares it, so
Phase 1 runs keep their batching (their per-frame scores are independent of the batch) and
Phase 2 runs go through `conveyorad.methods.pipeline.Pipeline`, one frame at a time. Clearing
`object_mask` closes the API, not the disk: a predictor that goes looking for `_bg.png` next
to the image can find it, and the protocol forbids it.

### Pooling frames into views and passages

`POOLERS` gives `max`, `mean` and `top5` (mean of the five highest); all three are
computed and reported on every run, and `pooling=` selects which one the headline and the
skip lists use. **`mean` is the default.**

`max` held that place first, on an argument that still sounds right: a passage is
defective if the defect is visible in any frame, and 546 of the 1 924 NOK test frames show
nothing at all (§7), so a mean over them dilutes the evidence by construction. Measured
across ten runs, that argument is wrong — `mean` beats `max` by **+0.055 view AUROC**
(10 wins, 1 loss over 12 method x camera runs) on `one_class_all_conditions`, and by the
same +0.055 on `one_class_nominal`. The dilution is real; it is simply the smaller of the
two effects. `max` has no defence at all against the other tail, where a distractor
entering the belt for two frames owns the maximum of an entire view — the dilution is
bounded by how many frames miss the defect, and the distractor is not bounded by anything.

The gain grows with supervision, which is consistent with that reading: on
`supervised_all`, where the model is trained to fire on real defects, `mean` is +0.101 and
wins 3-0, taking SuperSimpleNet's camera_0 from 0.781 to 0.947.

**The any-frame argument sounds even better one level up**, where the three cameras are
fused: a defect one camera sees is genuine evidence about the part, and a camera that
cannot see it has nothing to contribute. It does not survive there either. Fused passage
AUROC, `mean` frame pooling, no calibration:

| camera rule | split | PatchCore | EfficientAD | SuperSimpleNet | Dinomaly |
|---|---|---:|---:|---:|---:|
| `max` | `one_class_nominal` | 0.810 | 0.810 | 0.750 | 1.000 |
| `mean` | `one_class_nominal` | **0.920** | **0.940** | 0.740 | 1.000 |
| `max` | `one_class_all_conditions` | 0.810 | 1.000 | 0.820 | 1.000 |
| `mean` | `one_class_all_conditions` | **0.920** | 1.000 | 0.790 | 1.000 |

`max` across cameras ties where the method has no weak camera (Dinomaly on both splits,
EfficientAD on `one_class_all_conditions`) and loses by 0.11-0.13 where it has one — the
same asymmetry as at frame level, for the same reason: one camera that fires on the wrong
thing owns the maximum. The only rows where `max` wins are SuperSimpleNet's, by 0.01-0.03,
and it is the weakest method here by a distance. So the answer is the same at both levels,
and the earlier claim that camera fusion takes the opposite one was generalised from
`one_class_all_conditions` alone.

In the harness this is not a separate knob: a fused run pools *all* of a passage's frames,
across all three cameras, with the same `pooling=` rule, which equals the two-stage
`mean`/`mean` of the table whenever the cameras contribute equal frame counts — PTP
synchronisation makes that nearly true. The two-stage decomposition exists in
`pooling_sweep.py`, offline, so the rules can be compared independently.

`top5` remains the middle ground, and is the one to report if isolated single-frame false
positives dominate. `scripts/pooling_sweep.py` sweeps the whole `top-k` family plus
percentile and trimmed rules offline from the prediction dumps, in seconds and without
refitting anything — see §7.4.

### Pixel metrics at this scale

The test set has 1.1e10 pixels, 4.7e8 of them on the object, so no pixel metric can be
computed by sorting every score. The harness exploits an asymmetry instead: the *positive*
pixels number only ~1.4e6, because a defect covers around 600 px of a 4.5 Mpx frame. So
positives are kept exactly and negatives go into a streaming histogram (`ScoreHistogram`,
2^16 bins) whose range doubles to fit whatever scale a method's maps happen to be on.
AUROC and AP are then the exact positives against an interpolated negative CDF; PRO
samples the curve at fixed FPR targets, reading the thresholds that realise them off that
same histogram. `tests/test_metrics.py` checks the whole path against exact ranked metrics
on data small enough to hold.

### Baselines, and what a perfect method can actually score

`conveyorad.baselines` provides `chance` (AUROC 0.5), `oracle` (reads the ground truth;
`noise=` degrades it continuously), and `mean_intensity`, which scores a frame by its
brightness and therefore responds to the lighting conditions rather than to defects — a
method that does not beat it on `closed_shutter` is detecting illumination.

The oracle is also how the harness is checked: it must return exactly 1.000 at every unit
and every condition. Run per camera, it does not:

| Oracle, Phase 1 | frame AUROC | view AUROC | passage AUROC |
|---|---:|---:|---:|
| camera_0 only | 1.000 | 1.000 | **0.975** |
| camera_1 only | 1.000 | 1.000 | **0.950** |
| camera_2 only | 1.000 | 1.000 | **0.975** |
| all three | 1.000 | 1.000 | 1.000 |

This is not a harness artefact. Part 7's ink stripe faces away from camera_0 and camera_2
for one whole NOK test passage each, and away from camera_1 for two, so a *perfect*
single-camera detector still cannot separate those passages from the normal ones. The gap
to 1.000 is exactly what multi-view fusion has to recover — and with all three cameras
every NOK test passage does have visible evidence somewhere, so the fused ceiling is a real
1.000.

> **These ceilings bound a defect detector, not any method.** They assume a score that
> depends only on visible defect evidence, which is what the oracle is. A real method can
> exceed them, and the first one measured here does: PatchCore reaches passage AUROC 1.000
> on camera_1 against a 0.950 ceiling. The reason is §7's grouping seen from the other
> side — parts 2, 3, 7 and 8 are *never* in training, so an **unfamiliar object** is
> anomalous to a one-class model everywhere on its surface, defect or no defect. See
> "Object novelty versus the defect" in §9 for the measurement, and report the `view` unit
> alongside the passage unit: it asks the same single-camera question with the label that
> camera can actually justify, and is not inflated this way.

## 9. Reference methods

Four methods ship with the benchmark, in `src/conveyorad/methods/`. They are **implemented
in this repository**, not vendored, wrapped, or imported from their authors' repositories —
so the benchmark has no dependency on four separate research codebases, each with its own
pinned and mutually incompatible environment.

| Method | Paradigm | Backbone | Trains? |
|---|---|---|---|
| PatchCore (CVPR 2022) | memory bank of normal patches, k-NN distance | WideResNet-50-2, frozen | no — one forward pass |
| EfficientAD (WACV 2024) | student–teacher on PDN features + autoencoder | PDN, distilled from WRN-101-2 | yes |
| SuperSimpleNet (ICPR 2024) | discriminative, synthetic anomalies in feature space | WideResNet-50-2, frozen | yes |
| Dinomaly (CVPR 2025) | feature reconstruction through a noisy bottleneck | DINOv2 ViT-B/14 (+registers), frozen | yes |

Reimplementing rather than vendoring is only defensible if it is checked, so
`tests/test_methods_parity.py` loads the reference modules from the authors' repositories,
copies the parameters across, and requires the outputs to match tensor for tensor: the PDN
and autoencoder forwards and every EfficientAD loss term; SuperSimpleNet's Perlin
generator, focal loss, truncated L1 and mask downsampling; Dinomaly's linear attention,
noisy bottleneck, decoder block, full `ViTill` forward, and the hard-mining loss **and its
backward hook**. It needs no dataset and no training, and skips itself when the reference
repositories are not checked out. They are looked for under `$CONVEYORAD_REFERENCE_ROOT`,
which defaults to the directory containing this checkout, so cloning them next to
`conveyorad/` is enough. PatchCore has no reference implementation to compare
against, so `tests/test_patchcore.py` checks its greedy coreset and k-NN against
brute-force definitions instead.

### Running them

```bash
uv sync --extra methods

uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal
uv run python scripts/run_benchmark.py --method dinomaly --protocol joint --device cuda
uv run python scripts/results_table.py --split one_class_nominal
```

`--protocol per-camera` (the default) fits one model per camera; `--protocol joint` fits one
on all three. Checkpoints and per-run `result.json` / `result.md` land under
`outputs/runs/{method}/{split}/{protocol}/`. Any method config field can be overridden with
`--set key=value`.

Every run also measures the whole-pipeline cost of §7 on each available device after
evaluation (`--cost-devices cuda` restricts it, `--no-time-inference` skips it). Runs written
before that carry only `inference_seconds_per_frame`, which timed `predict` with the cache
serving decoded inputs; `scripts/backfill_cost.py` adds the cost to them from their
checkpoints without touching any metric.

SuperSimpleNet is the only one of the four that can *use* the `supervised_*` splits — its
segmentation head trains on a mask, so real defect masks simply join the synthetic ones. It
is opt-in rather than automatic, since the same split can also be run one-class:

```bash
uv run python scripts/run_benchmark.py --method supersimplenet \
    --split supervised_all --set supervised=true
```

### The Phase 1 object crop

Phase 1 hands the model the object mask, and the obvious reading — "mask the anomaly map
with it" — throws away most of its value. The connector covers only **5.0 % / 2.5 % / 9.8 %**
of the frame on cameras 0 / 1 / 2, and a defect covers ~0.35 % of the object's own bounding
box. At a 256 px full-frame resize a median defect would land on **1.5 × 1.5 pixels**, and
Phase 1 would be unwinnable for reasons that have nothing to do with anomaly detection.

So in Phase 1 the mask defines a **crop**: a fixed square window per camera, sized from
training frames only as `p95(max(bbox_w, bbox_h)) × 1.25` and centred on the object's
centroid.

| | camera_0 | camera_1 | camera_2 |
|---|---:|---:|---:|
| window side (native px) | 876 | 663 | 1247 |
| downscale to a 256 px crop | 3.4× | 2.6× | 4.9× |
| median defect at 256 px | ~9 × 9 px | ~9 × 9 px | ~9 × 9 px |

A *constant* side per camera preserves the object's apparent scale rather than normalising
it away, keeps the crop square so no method sees a distorted aspect ratio, and degrades
gracefully on the frames where the part is entering or leaving the field of view (bounding
boxes as thin as 18 px). Because it is calibrated per camera, the median defect comes out
at the same ~9 × 9 px on all three views — which is what makes a joint three-camera model
coherent at all.

Non-object pixels inside the window are deliberately **kept**: a hard silhouette edge is an
artefact reconstruction methods rebuild badly and that SuperSimpleNet's synthetic anomalies
fire on. The mask is applied to the **anomaly map** instead, before the image score is
derived — which matters beyond the pixel metrics, since the harness restricts pixel metrics
to the object mask anyway but takes the image score as given. PatchCore therefore receives
the mask at feature resolution and zeroes the patches outside the object *before* its
maximum is taken; otherwise a distractor sitting on the belt in `with_background_objects`
can own the maximum. SuperSimpleNet's classification head is a learned function of the whole
crop, so nothing there can be masked — in Phase 1 the mask narrows its pixel metrics but not
its image score, unless `--set score_source=seg` is used.

**Phase 2 reuses the Phase 1 checkpoints.** Under the §7 protocol the crop is centred on the
*predicted* mask instead of the given one, with the same per-camera window — the side
calibrated from the training frames' reference masks and stored in the checkpoint — so a
Phase 1 anomaly checkpoint sees the same input distribution up to segmentation error, and
only the segmenter needs training. `Method.predict(..., object_masks=)` takes the predicted
masks; the preprocessing cache is bypassed for them, since a cached crop was cut around the
reference mask. `conveyorad.methods.pipeline.Pipeline` puts a segmenter in front.

**When no object is predicted, nothing is scored.** The anomaly model does not run, and the
pipeline returns the segmentation with `object_present=False` and no score or map (§7).
This replaces an earlier fallback that still ran the model — on the view's last mask, or on
the image centre when there was none. That scored whatever the crop fell on, and each method
turned an empty mask into a different number: PatchCore scored it exactly 0, Dinomaly and
EfficientAD scored the unmasked centre crop. On `one_class_all_conditions` that alone moved
PatchCore's camera_2 view AUROC by about 0.12 between the oracle and a real segmenter. A
part never found in a whole view is still not passed: the harness scores that view as
anomalous.

**The segmentation baseline** is `conveyorad.methods.segmenter.ObjectSegmenter`: LR-ASPP on
MobileNetV3-Large, 3.2 M parameters, one model for all three cameras, whole frame at
640 × 480 with DCT-scaled JPEG decode, strong brightness augmentation (a nominal-only
training set is tested under `closed_shutter`), and object-present as a threshold on the
predicted foreground fraction. It trains on `Split.segmentation_frames()` — the train
partition with its reference masks, OK only on the one-class splits, OK + NOK on the
supervised ones, `include_defective=False` for the ablation — and keeps the checkpoint with
the best validation IoU.

```bash
uv run python scripts/train_segmenter.py --split one_class_nominal
uv run python scripts/run_benchmark.py --method dinomaly --phase 2 \
    --segmenter outputs/segmenters/one_class_nominal/ok/segmenter.pt
uv run python scripts/run_benchmark.py --method dinomaly --phase 2 --segmenter oracle \
    --out outputs/runs_phase2_oracle      # the reference masks: attributes the gap
uv run python scripts/results_table.py --phase 2 --split one_class_nominal
```

Phase 2 results go under `outputs/runs_phase2` so they never overwrite Phase 1's; anomaly
checkpoints are read from `--checkpoints` (default `outputs/runs`). Results for the full
per-camera grid are in "Phase 2 — the predicted mask" below.

### First results — `one_class_nominal`, Phase 1

All four reference methods now have Phase 1 results, one model per camera. PatchCore is
training-free (40-70 s per camera on CPU); the other three trained on GPU. `fused` and
`joint` protocol runs exist so far only for PatchCore — see the caveat below the table.

| Method | frame AUROC | pixel AUROC | PRO | view AUROC |
|---|---:|---:|---:|---:|
| **Dinomaly** | **0.813** | **0.932** | **0.745** | **0.955** |
| EfficientAD | 0.745 | 0.874 | 0.616 | 0.824 |
| PatchCore | 0.725 | 0.856 | 0.542 | 0.849 |
| SuperSimpleNet | 0.733 | 0.796 | 0.449 | 0.753 |

Mean of the three per-camera runs, `mean`-pooled (§8). **The coarse column is `view`, not
`passage`, and that is deliberate.** A mean of three per-camera passage AUROCs averages
three numbers with three *different* unattainable ceilings (0.975 / 0.950 / 0.975, §8), so
it estimates the score of a randomly chosen single camera — a deployment nobody builds —
and it is inflated by the object-novelty shortcut besides. `view` asks the same
single-camera question with the label that camera can justify, and averaging over cameras
is legitimate at that unit. `passage` is the headline for `fused` and `joint`, where one
predictor spans the cameras and the ceiling is a real 1.000; the per-camera passage numbers
are still in the breakdown below, next to the ceilings that bound them.

Dinomaly leads on every headline metric, by a wide margin on PRO and view AUROC in
particular — its DINOv2 features generalise across camera views better than a frozen
WideResNet or a from-scratch student network does. Note that the second place changes with
the unit: PatchCore (0.849) is ahead of EfficientAD (0.824) at view level and behind it at
frame level (0.725 vs 0.745).

Frame AUROC per condition, per-camera mean:

| Method | `closed_shutter` | `half_closed_shutter` | `inc_speed` | `nominal` | `with_background_objects` |
|---|---:|---:|---:|---:|---:|
| Dinomaly | 0.966 | 0.541 | 0.983 | 0.774 | 0.880 |
| EfficientAD | 0.776 | 0.470 | 0.914 | 0.755 | 0.756 |
| PatchCore | 0.797 | 0.503 | 0.956 | 0.695 | 0.821 |
| SuperSimpleNet | 0.899 | 0.791 | 0.978 | 0.754 | 0.769 |

`half_closed_shutter` is the outlier: every method drops toward chance there (no split has
OK passages under that condition — see §7.4), except SuperSimpleNet, whose synthetic
anomaly training makes it markedly more robust to the lighting drop (0.791 vs 0.47-0.54 for
the other three) even though it trails on every other metric.

Per camera, against the oracle ceiling of §8:

| Method | camera | frame AUROC | pixel AUROC | PRO | view AUROC | passage AUROC | ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| Dinomaly | camera_0 | 0.826 [0.72, 0.91] | 0.939 | 0.770 | 0.956 [0.86, 1.00] | 0.970 [0.89, 1.00] | 0.975 |
| Dinomaly | camera_1 | 0.774 [0.63, 0.88] | 0.906 | 0.636 | 0.944 [0.83, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| Dinomaly | camera_2 | 0.839 [0.74, 0.91] | 0.952 | 0.830 | 0.965 [0.88, 1.00] | 0.980 [0.91, 1.00] † | 0.975 |
| EfficientAD | camera_0 | 0.806 [0.70, 0.90] | 0.907 | 0.739 | 0.912 [0.75, 1.00] | 0.920 [0.72, 1.00] | 0.975 |
| EfficientAD | camera_1 | 0.750 [0.63, 0.84] | 0.825 | 0.428 | 0.929 [0.78, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| EfficientAD | camera_2 | 0.679 [0.54, 0.81] | 0.889 | 0.680 | 0.632 [0.24, 0.97] | 0.550 [0.09, 0.94] | 0.975 |
| PatchCore | camera_0 | 0.798 [0.70, 0.88] | 0.891 | 0.629 | 0.930 [0.80, 1.00] | 0.920 [0.76, 1.00] | 0.975 |
| PatchCore | camera_1 | 0.776 [0.66, 0.86] | 0.812 | 0.434 | 0.984 [0.93, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| PatchCore | camera_2 | 0.602 [0.47, 0.72] | 0.867 | 0.563 | 0.632 [0.31, 0.92] | 0.570 [0.22, 0.92] | 0.975 |
| SuperSimpleNet | camera_0 | 0.781 [0.66, 0.89] | 0.830 | 0.537 | 0.807 [0.53, 1.00] | 0.750 [0.42, 0.98] | 0.975 |
| SuperSimpleNet | camera_1 | 0.738 [0.60, 0.86] | 0.748 | 0.353 | 0.778 [0.50, 0.98] | 0.760 [0.36, 1.00] | 0.950 |
| SuperSimpleNet | camera_2 | 0.682 [0.55, 0.80] | 0.810 | 0.459 | 0.675 [0.36, 0.94] | 0.640 [0.27, 0.96] | 0.975 |

† Above the ceiling, and not by detecting the defect — see the §8 caveat. Under `max`
pooling only PatchCore exceeded it; under `mean` three of the four methods do, and
Dinomaly's camera_2 (0.980) now sits above its 0.975 ceiling too. The object-novelty
inflation of §8 was always there — `max` was hiding it behind a weaker passage score.

**Every AUROC is printed with a 95% bootstrap interval, and they are wide.** The test set
is 5 OK and 20 NOK passages, so a passage AUROC is a rank statistic over 100 pairs: its
resolution is 0.01 and a 0.05 gap is five swapped pairs. The interval resamples whole
**passages**, not frames — the 33 frames of one passage are 33 views of one physical part
under one condition, and resampling them independently would treat them as 33 trials and
shrink the interval by roughly √33. That is why the frame-level intervals here are ±0.1
rather than the ±0.02 an unclustered bootstrap would report. Even the honest version is
optimistic: the right unit is arguably the physical *part*, and 25 passages are about six
objects, but the test split has three object groups — too few to resample.

Read them as a warning about **single** numbers, not about every comparison. No two
methods' intervals separate at any unit here — Dinomaly's 0.956 [0.86, 1.00] on camera_0
view overlaps PatchCore's 0.930 [0.80, 1.00] almost entirely — and yet the `max` → `mean`
pooling result of §8, a difference of the same 0.05 size, holds 10-1 over paired runs on
those same passages. A marginal interval asks "how well does this method score", which 25
passages genuinely cannot pin down; a paired comparison on the same passages asks a much
better-determined question. Both belong in a results table, and neither substitutes for the
other. `scripts/backfill_intervals.py` adds intervals to a `result.json` written before the
harness computed them, recomputing the units from the per-frame dump and refusing any run
whose dump and result disagree.

One artefact worth naming: a saturated score gives a degenerate interval. Dinomaly's
camera_1 passage AUROC of 1.000 [1.00, 1.00] does not mean it is known exactly — it means
every resample was also perfect, which is what perfect separation on 5 × 20 pairs looks
like. It is a statement about the unit's resolution, and about the object-novelty shortcut
sitting in it, not about certainty.

PatchCore's fused (3-camera score pooling) run: frame AUROC 0.689, passage AUROC 0.890
(`mean`-pooled and z-scored; 0.800 under the former `max` default), against a fused ceiling
of **1.000**. Its pixel AUROC and PRO predate the object ∪ anomaly pixel region of §6.3 and
are not quoted; the run has to be redone to get them. That is the only method run end to end in
`fused` protocol — but fusion for all four was swept offline from the per-frame dumps, over
40 (frame pooler x camera rule x calibration) configurations, and the bullet below reports
that instead. `scripts/run_benchmark.py --protocol fused` reuses the same per-camera
checkpoints if you want the full pass.

Four things this first cross-method table already says about the benchmark:

* **The conditions separate methods, which is the point of the dataset.** Every method's
  `inc_speed` score sits near-solved (0.91-0.98) while `half_closed_shutter` sits at or near
  chance for three of the four (0.47-0.54). A single mean over the test set would have
  reported neither, and would have hidden SuperSimpleNet's one clear advantage.
* **No method wins everywhere.** Dinomaly leads every headline metric and three of five
  conditions, but SuperSimpleNet beats it on `half_closed_shutter` by 0.25 AUROC, and
  three of the four methods hit a camera_1 passage AUROC of 1.000 — which says more about
  the ceiling caveat than about the methods, since that unit has 100 pairs and an object
  novelty shortcut sitting in it. A leaderboard that reports only the headline mean would
  miss both.
* **Equal-weight score fusion reaches the 1.000 ceiling — for the method that has no weak
  camera.** With `mean` frame pooling, `mean` across cameras and no calibration — the best
  of the 40 configurations swept — Dinomaly fuses to a passage AUROC of **1.000**, up from
  0.970 / 1.000 / 0.980 per camera. EfficientAD reaches 0.940, PatchCore 0.920,
  SuperSimpleNet 0.740.

  | method | fused | camera_0 | camera_1 | camera_2 | fused − camera_0 |
  |---|---:|---:|---:|---:|---:|
  | **Dinomaly** | **1.000** | 0.970 | 1.000 † | 0.980 | **+0.030** |
  | EfficientAD | 0.940 | 0.920 | 1.000 † | 0.550 | +0.020 |
  | PatchCore | 0.920 | 0.920 | 1.000 † | 0.570 | +0.000 |
  | SuperSimpleNet | 0.740 | 0.750 | 0.760 | 0.640 | −0.010 |

  († above camera_1's own 0.950 ceiling — the object-novelty shortcut, not detection.)

  **This retracts a claim earlier versions of this section made**, that recovering the gap
  to 1.000 needs weighted or feature-level fusion rather than pooling. It does not; plain
  equal-weight pooling gets there. That claim was measured on PatchCore alone, which is one
  of the two methods whose camera_2 is near chance, and it was scored against "the best
  single camera" — always camera_1, whose passage number is the confounded one sitting
  above its own ceiling for three of four methods. Against camera_0, the best *unconfounded*
  single camera, fusion is level or better for three of the four.

  The honest open problem is narrower: **fusion is dominated by its weakest member exactly
  when there is one.** Reliability-weighted fusion (§7.4) was the candidate fix, and it is
  now measured, not open: it needs a validation set with real defects to measure
  "reliability" from, which only the supervised splits have, and the one supervised method
  (SuperSimpleNet) is not the one with a broken camera_2 — so on the only split where the
  weight is not a leak, there is nothing for it to fix, and it loses to plain pooling for
  the same reason z-scoring does two bullets up. See §7.4 for the numbers. Note also what
  *not* to conclude from the earlier sweep: `min` across cameras scores well for PatchCore
  (0.940) because demanding all three cameras agree suppresses camera_2's false positives —
  but a defect visible to one camera only is what this dataset is built around, and "do all
  cameras find this part odd?" is the object-identity question wearing a fusion rule as a
  hat.
* **Pooling choice matters most where the method is weakest.** For PatchCore on camera_2 the
  passage AUROC rises monotonically from `max` 0.500 to `top5` 0.530 to `mean` 0.570, the
  single-frame-false-positive regime §8 warns about; on camera_0 all three agree at 0.920.
  This observation is what prompted the full sweep of §7.4, which measured the same effect
  across all ten runs and moved the harness default from `max` to `mean`.

### The rest of the grid — `one_class_all_conditions` and the supervised splits

The other three splits of §7 ("The four splits"), Phase 1, on the same 25-passage /
2 422-frame test set throughout. **The grid is ten runs, not sixteen:** SuperSimpleNet is the only reference
method with a supervised path, and the other three cannot run the supervised splits at all
— not because they would score badly, but because they would silently train on defects.
`run_benchmark.py` refuses that combination now (§7.4).

**`one_class_all_conditions`** — the same OK training passages plus the four non-nominal
conditions, so the model sees the lighting drop and the clutter during training but still
never sees a defect.

| Method | frame AUROC | pixel AUROC | PRO | view AUROC |
|---|---:|---:|---:|---:|
| Dinomaly (mean of 3) | 0.824 | 0.934 | 0.752 | 0.961 |
| EfficientAD (mean of 3) | 0.785 | 0.894 | 0.671 | 0.888 |
| PatchCore (mean of 3) | 0.728 | 0.869 | 0.561 | 0.846 |
| SuperSimpleNet (mean of 3) | 0.761 | 0.782 | 0.427 | 0.804 |

| Method | closed_shutter | half_closed_shutter | inc_speed | nominal | with_background_objects |
|---|---|---|---|---|---|
| Dinomaly | 0.959 | 0.564 | 0.979 | 0.789 | 0.895 |
| EfficientAD | 0.854 | 0.530 | 0.919 | 0.777 | 0.860 |
| PatchCore | 0.795 | 0.542 | 0.958 | 0.692 | 0.837 |
| SuperSimpleNet | 0.907 | 0.712 | 0.980 | 0.771 | 0.798 |

| Method | camera | frame AUROC | pixel AUROC | PRO | view AUROC | passage AUROC | ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| Dinomaly | camera_0 | 0.841 [0.74, 0.92] | 0.941 | 0.784 | 0.965 [0.88, 1.00] | 0.980 [0.91, 1.00] † | 0.975 |
| Dinomaly | camera_1 | 0.781 [0.64, 0.89] | 0.906 | 0.638 | 0.952 [0.83, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| Dinomaly | camera_2 | 0.849 [0.76, 0.92] | 0.954 | 0.834 | 0.965 [0.87, 1.00] | 0.990 [0.94, 1.00] † | 0.975 |
| EfficientAD | camera_0 | 0.833 [0.73, 0.92] | 0.912 | 0.751 | 0.930 [0.78, 1.00] | 0.930 [0.75, 1.00] | 0.975 |
| EfficientAD | camera_1 | 0.793 [0.68, 0.88] | 0.847 | 0.483 | 0.944 [0.83, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| EfficientAD | camera_2 | 0.728 [0.61, 0.83] | 0.922 | 0.780 | 0.789 [0.56, 0.96] | 0.710 [0.45, 0.92] | 0.975 |
| PatchCore | camera_0 | 0.776 [0.68, 0.86] | 0.891 | 0.622 | 0.921 [0.80, 1.00] | 0.920 [0.79, 1.00] | 0.975 |
| PatchCore | camera_1 | 0.771 [0.64, 0.86] | 0.836 | 0.463 | 0.968 [0.90, 1.00] | 0.990 [0.94, 1.00] † | 0.950 |
| PatchCore | camera_2 | 0.638 [0.51, 0.76] | 0.882 | 0.598 | 0.649 [0.35, 0.92] | 0.580 [0.24, 0.90] | 0.975 |
| SuperSimpleNet | camera_0 | 0.787 [0.68, 0.88] | 0.821 | 0.486 | 0.842 [0.61, 1.00] | 0.830 [0.55, 1.00] | 0.975 |
| SuperSimpleNet | camera_1 | 0.766 [0.64, 0.87] | 0.726 | 0.303 | 0.833 [0.58, 1.00] | 0.810 [0.45, 1.00] | 0.950 |
| SuperSimpleNet | camera_2 | 0.731 [0.62, 0.83] | 0.799 | 0.492 | 0.737 [0.47, 0.95] | 0.700 [0.38, 0.95] | 0.975 |

Against `one_class_nominal`, on the identical test set, view AUROC moves **EfficientAD
+0.064, SuperSimpleNet +0.051, Dinomaly +0.006, PatchCore −0.003**. Two things are worth
reading out of that spread:

* **The methods that gain are the ones that were failing on camera_2.** EfficientAD's
  camera_2 view AUROC goes 0.632 → 0.789 and its passage 0.550 → 0.710, the largest single
  movement anywhere in the grid. PatchCore's camera_2 barely moves (0.632 → 0.649) and
  stays the worst number in the table. So the camera_2 collapse is not one phenomenon: part
  of EfficientAD's was a training-distribution gap that condition diversity closes, and
  PatchCore's is not that.
* **Dinomaly was already there.** +0.006 on a method at 0.955 says the extra conditions
  taught it nothing it had not generalised to from nominal frames alone — the same
  DINOv2-transfers claim the per-camera spread makes, arrived at from a different direction.

`half_closed_shutter` stays the hard condition for everyone (0.53-0.71 against 0.69-0.98
for every other condition) and SuperSimpleNet keeps the lead there, but **its lead shrinks by more than the
others gain**: 0.791 under nominal-only training against 0.712 here, while the other three
all improve. Training on the dark frames makes SuperSimpleNet *worse* at them. Nothing in
the condition breakdown explains that, and it is not interval noise — it is consistent on
all three cameras.

**`supervised_nominal` and `supervised_all`** — SuperSimpleNet only,
`--set supervised=true`, adding NOK training passages to the two one-class splits
respectively. Same OK passages, same test set; the splits differ only in supervision, by
design, which is what makes the comparison below a controlled one.

| Method | frame AUROC | pixel AUROC | PRO | view AUROC |
|---|---:|---:|---:|---:|
| SuperSimpleNet (mean of 3) | 0.822 | 0.871 | 0.583 | 0.777 |

| Method | frame AUROC | pixel AUROC | PRO | view AUROC |
|---|---:|---:|---:|---:|
| SuperSimpleNet (mean of 3) | 0.880 | 0.892 | 0.640 | 0.917 |

Per condition, then per camera, `supervised_nominal` first:

| Method | closed_shutter | half_closed_shutter | inc_speed | nominal | with_background_objects |
|---|---|---|---|---|---|
| SuperSimpleNet | 0.965 | 0.929 | 0.998 | 0.832 | 0.763 |

| Method | closed_shutter | half_closed_shutter | inc_speed | nominal | with_background_objects |
|---|---|---|---|---|---|
| SuperSimpleNet | 0.945 | 0.933 | 0.993 | 0.848 | 0.928 |

| Method | camera | frame AUROC | pixel AUROC | PRO | view AUROC | passage AUROC | ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| SuperSimpleNet | camera_0 | 0.861 [0.74, 0.95] | 0.860 | 0.567 | 0.886 [0.67, 1.00] | 0.880 [0.61, 1.00] | 0.975 |
| SuperSimpleNet | camera_1 | 0.805 [0.68, 0.93] | 0.856 | 0.554 | 0.698 [0.38, 1.00] | 0.890 [0.64, 1.00] | 0.950 |
| SuperSimpleNet | camera_2 | 0.800 [0.67, 0.91] | 0.899 | 0.628 | 0.746 [0.39, 1.00] | 0.810 [0.39, 1.00] | 0.975 |

| Method | camera | frame AUROC | pixel AUROC | PRO | view AUROC | passage AUROC | ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| SuperSimpleNet | camera_0 | 0.883 [0.81, 0.95] | 0.906 | 0.674 | 0.947 [0.80, 1.00] | 1.000 [1.00, 1.00] † | 0.975 |
| SuperSimpleNet | camera_1 | 0.858 [0.73, 0.96] | 0.842 | 0.508 | 0.865 [0.64, 1.00] | 1.000 [1.00, 1.00] † | 0.950 |
| SuperSimpleNet | camera_2 | 0.900 [0.83, 0.95] | 0.927 | 0.739 | 0.939 [0.79, 1.00] | 1.000 [1.00, 1.00] † | 0.975 |

* **Supervision is worth far more with the conditions than without them.** Against its
  one-class counterpart, `supervised_nominal` buys **+0.024** view AUROC and
  `supervised_all` buys **+0.113**. Labels and condition diversity are not two independent
  improvements: knowing which frames are defective is most useful when the training set
  also shows what a *non*-defect looks like under five conditions. This is the strongest
  argument in the benchmark for shipping the condition axis rather than a nominal-only set.
* **`half_closed_shutter` is solved by supervision — 0.712 unsupervised, 0.929 / 0.933
  with labels.** The hardest condition for every one-class method stops being hard the
  moment the model is told which frames are defective. Worth stating precisely: the
  lighting drop does not destroy the evidence, it destroys a *one-class* model's ability to
  tell the evidence from the lighting.
* **`supervised_all` exhausts the passage unit.** 1.000 on all three cameras, above every
  ceiling. There is nothing left to measure there, which makes passage AUROC useless for
  ranking supervised methods on this dataset and pushes the question down to frame and
  pixel level — where the same run scores 0.880 and 0.892, and PRO is 0.640.
* **One number goes the wrong way**: `supervised_nominal` camera_1 view AUROC is 0.698
  against 0.778 for one-class training on the same camera. It is the only camera that
  drops, and camera_1 is the confounded one — the camera whose passage AUROC sits above its
  ceiling for three of four methods. A plausible reading is that supervision removes the
  object-novelty shortcut that was inflating it, which would make 0.698 the more honest
  number rather than a worse one. Not established: the interval on it ([0.38, 1.00]) is far
  too wide to carry that, and it wants the identity control of "Object novelty versus the
  defect" below run on both splits.

### Phase 2 — the predicted mask

The same ten per-camera runs as above, with the object mask predicted by the LR-ASPP
segmenter of "The Phase 1 object crop" instead of given. The anomaly checkpoints are the
Phase 1 ones, unchanged; each split has its own segmenter, trained on that split's train
partition (OK frames on the one-class splits, OK + NOK on the supervised ones). `fused`
and `joint` have not been run in Phase 2. All runs follow the "no object, no anomaly score"
rule of §7.

```bash
uv run python scripts/results_table.py --phase 2 --split one_class_nominal
uv run python scripts/results_table.py --phase 2 --split one_class_nominal --out outputs/runs_phase2_oracle
```

**The oracle control reproduces Phase 1.** Every run was repeated with the reference masks
fed through the same Phase 2 pipeline (`--segmenter oracle`, `outputs/runs_phase2_oracle`).
Every oracle mask scores IoU 1.000 with no object-present error, and the frames it leaves
unscored are exactly the 14 Phase 1 skips. On all 30 per-camera runs, view and passage
AUROC match Phase 1 exactly, and pixel AUROC and PRO match to within 3×10<sup>-4</sup>.
Frame AUROC matches too. So the preprocessing-cache bypass, the streaming `Pipeline` and the
crop placement reproduce Phase 1, and the oracle → predicted gap is segmentation error. The
gaps below are measured from the oracle, which here is the same as measuring them from
Phase 1.

View AUROC, per-camera mean, oracle → predicted:

| Split | segmenter IoU | Dinomaly | EfficientAD | PatchCore | SuperSimpleNet |
|---|---:|---:|---:|---:|---:|
| `one_class_nominal` | 0.929 | 0.955 → **0.810** | 0.824 → 0.727 | 0.849 → 0.761 | 0.753 → 0.748 |
| `one_class_all_conditions` | 0.973 | 0.961 → 0.955 | 0.888 → 0.888 | 0.846 → 0.837 | 0.804 → 0.784 |
| `supervised_nominal` | 0.932 | | | | 0.777 → 0.749 |
| `supervised_all` | 0.977 | | | | 0.917 → 0.920 |

Frame AUROC moves the same way. It stays within 0.013 on both `_all` splits (PatchCore
0.728 → 0.715 is the largest) and falls by up to 0.08 on the `_nominal` ones (Dinomaly
0.814 → 0.733, PatchCore 0.725 → 0.657). Pixel AUROC drops by at most 0.014 and PRO by at
most 0.022 (both EfficientAD on `one_class_nominal`), since both are scored over the same
reference object ∪ anomaly region in both phases.

Segmentation IoU against the reference mask, by condition. It is one segmenter per split,
so every method on a split shares these numbers:

| Split (segmenter data) | `closed_shutter` | `half_closed_shutter` | `inc_speed` | `nominal` | `with_background_objects` | present FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| `one_class_nominal` (OK) | 0.970 | 0.970 | 0.975 | 0.972 | **0.633** | 13 / 4 |
| `one_class_all_conditions` (OK) | 0.977 | 0.974 | 0.977 | 0.973 | 0.965 | 4 / 5 |
| `supervised_nominal` (OK + NOK) | 0.975 | 0.976 | 0.979 | 0.976 | **0.626** | 13 / 3 |
| `supervised_all` (OK + NOK) | 0.981 | 0.979 | 0.980 | 0.977 | 0.966 | 12 / 3 |

And the anomaly metric on the condition that breaks it, frame AUROC per-camera mean,
oracle → predicted:

| `with_background_objects` | Dinomaly | EfficientAD | PatchCore | SuperSimpleNet |
|---|---:|---:|---:|---:|
| `one_class_nominal` | 0.880 → **0.521** | 0.756 → 0.528 | 0.821 → 0.545 | 0.769 → 0.598 |
| `one_class_all_conditions` | 0.895 → 0.887 | 0.860 → 0.872 | 0.837 → 0.843 | 0.798 → 0.779 |
| `supervised_nominal` | | | | 0.763 → 0.483 |
| `supervised_all` | | | | 0.928 → 0.916 |

On the other four conditions, 36 of the 40 per-condition frame AUROCs (method × split,
per-camera mean) move by at most 0.02 from the oracle. The four larger moves are all
`half_closed_shutter`, a condition with no OK passages and so no reliable number. The
largest is PatchCore on `one_class_nominal`, 0.503 → 0.459.

* **With every condition in the segmenter's training data, Phase 2 is nearly free.** On
  `supervised_all` and `one_class_all_conditions`, view AUROC stays within 0.009 of the
  oracle for every method except SuperSimpleNet on `one_class_all_conditions` (−0.020,
  mostly camera_0: 0.842 → 0.798). Centring the calibrated per-camera window on a 0.97-IoU
  mask gives a Phase 1 checkpoint effectively the input it was trained on. Single cameras
  move further, in both directions (−0.044 to +0.027), and those moves largely cancel in
  the mean; they sit well inside intervals ±0.1–0.3 wide. The PatchCore camera_2 loss this
  section used to report (view 0.772 → 0.623) came from the old empty-mask fallback, which
  inflated the oracle view. Under the current rule it is 0.649 → 0.623.
* **Nearly the whole `_nominal` gap is one condition.** A segmenter that never saw distractors
  loses a third of its IoU on `with_background_objects` and nothing elsewhere. The
  anomaly score on that condition then falls to chance, for all four methods. The
  darkness conditions do not hurt the nominal-only segmenter (0.970 on `closed_shutter`),
  so the brightness augmentation is doing its job. Distractors are the segmentation
  problem here, not lighting. The mechanism is presumably that distractors enter the
  predicted mask, which shifts the crop centre and, for PatchCore, admits distractor
  patches to the masked maximum — the failure the Phase 2 rules anticipated. That is
  inferred from the IoU and the false object-present decisions, not yet measured frame by
  frame — the Phase 2 per-frame dumps (`dump_predictions.py --phase 2`) now make that
  possible.
* **Defective training frames do not help the segmenter with distractors.** The OK + NOK
  segmenter of `supervised_nominal` is no better on that condition (0.626) than the OK-only
  one (0.633). What fixes it is condition coverage, not defects. So, at least for this
  segmenter, the "one-class → supervised gap mixes in a segmenter that has seen defects"
  caveat of §7 does not matter much. The anomaly metric follows: SuperSimpleNet loses 0.028
  view AUROC on `supervised_nominal` and gains 0.003 on `supervised_all`.
* **The stronger methods lose the most.** View AUROC on `one_class_nominal` falls by 0.145
  for Dinomaly, 0.097 for EfficientAD, 0.088 for PatchCore and 0.005 for SuperSimpleNet.
  Dinomaly still leads, but its margin over the runner-up, PatchCore, halves from 0.106 to
  0.049, and SuperSimpleNet moves from last to third, ahead of EfficientAD. A ranking made
  with the reference mask therefore overstates the gaps a deployed pipeline would see when
  segmentation is weak.
* **Cost.** The segmenter adds 3.2 M parameters. On the GPU it adds 8–16 ms per frame for
  Dinomaly, EfficientAD and PatchCore (e.g. PatchCore 46 → 59 ms, Dinomaly 59 → 75 ms on
  `one_class_nominal`) and 35–39 ms for SuperSimpleNet. Phase 2 timing covers only frames
  with an object. SuperSimpleNet's `one_class_nominal` Phase 1 figure of 116 ms is an
  outlier against its 57–59 ms on the other splits, so that split is left out of its range.
  No pipeline met the 22 ms budget in either phase. Training the segmenter takes
  400–540 s on the OK-only splits and 1 000–1 300 s on the OK + NOK ones.
* **"No object" remains untestable**, as §7 predicted: 1–10 true negatives per split,
  against 2 400+ positives.

The intervals are as wide as in Phase 1 (Dinomaly's `one_class_nominal` camera_0 view
AUROC is 0.807 [0.48, 1.00]). But the comparison is paired on identical frames and
checkpoints. On the `_nominal` splits the drop sits in one condition with a matching
segmentation failure, so its direction is well established even though its size is not.
The moves on the `_all` splits have no segmentation failure behind them and are within
noise; read them as no measurable loss.

Still open: `fused` and `joint` in Phase 2; a look at the predicted masks on
`with_background_objects`, to confirm that distractors entering the mask is how the
segmentation error does its damage; and a per-image fix for `_mask_map`'s empty-mask
fallback, so a Phase 1 score no longer depends on its batch.

### Looking at what failed — `app/results_explorer.py`

Every number in the table above is a rank statistic over 2 408 frames, and none of them
says *which* frames. The two results that most shaped this section — that fusion propagates
camera_2's false positives, and that the appearance-normal frames of a defective part are
mostly frames where the object is half out of view — are both statements about identifiable
frames, and each was quantified only after the frames in question had been looked at.

```bash
uv run python scripts/dump_predictions.py --method patchcore --protocol fused
uv run python scripts/dump_predictions.py --method patchcore --protocol per-camera
uv run streamlit run app/results_explorer.py
```

`app/dashboard.py` browses the **dataset**; this browses the **predictions**. Five pages:

| Page | Question |
|---|---|
| Leaderboard | every `result.json` under `outputs/runs*`, sorted, plus frame → view → passage |
| Breakdowns | per condition / camera / defect class, and the difference against a reference run |
| Scores & ROC | where the normal and anomalous score distributions overlap, and by how much |
| Failure explorer | which frames are wrong at a chosen operating point, and what their heatmaps show |
| Passage timeline | the per-frame scores behind a pooled passage score, against where the defect is visible |

**Three display controls decide what a heatmap means**, and the defaults are not the
honest-looking ones:

* **Colour scale shared by** — *this frame* (default) stretches every map to its own range,
  so a normal part looks exactly as hot as a defective one. *the whole run* puts every frame
  on one scale, read from the dump's stored `map_vmin`/`map_vmax`, and is what it takes to
  see that a defective passage is no hotter overall than a normal one. It uses the median
  frame's range, so ordinary frames use the full ramp and the hottest saturate.
* **Show** — draw only the hottest fraction of the map. At *top 1 %* the overlay is exactly
  the set Dinomaly's image score averages (`top_ratio=0.01`), about 40 of 4 000 object
  pixels. A defect that lifts a region without owning the single hottest pixel shows up
  here and does not under the peak marker.
* **Only inside the object** — outside the Phase 1 crop window the map is a per-frame fill
  (`Crop.paste_back`), not a measurement, and it is the region every metric already ignores.
  With a fixed colour scale that fill repaints the background frame to frame, which reads as
  the map changing when nothing has.

The leaderboard and breakdowns need nothing but the `result.json` a run already writes. The
other three need the per-frame dump, which `scripts/dump_predictions.py` produces by
reloading a run's checkpoints and replaying the test pass with a recorder attached — it
refits nothing, so the numbers stay the ones already reported.

**Four failure modes, kept apart.** A threshold turns a ranking into decisions, and the
explorer separates the ways a decision can be wrong, because they call for different fixes:

* **missed defects (FN)** — a visible defect scored below the cut. A sensitivity problem.
* **false alarms (FP)** — a normal frame scored above it. A robustness problem, and the one
  that decides whether fusion helps or hurts.
* **mislocalised hits** — flagged, but the map's hottest pixel is nowhere near the ground
  truth. The image score is right by accident; on a line this is not a detection.
* **weak localisation** — flagged and on target, but the map barely separates the defect
  from the object around it, ranked by the frame's own pixel AUROC.

The last two exist because a pooled pixel AUROC over 1.1e10 pixels cannot show that a
method nails most frames and misses a few entirely. Each anomalous frame is graded
individually at dump time, on the stored map: its own pixel AUROC, whether the peak lands
inside the ground truth, and **how far** the peak is from it in units of the object's own
width. The distance matters because a defect is a few pixels wide at the stored
resolution, so "hottest pixel inside the mask" alone counts a near miss as a failure; the
page's tolerance defaults to 0.1 object widths and is a slider.

**Two honesty notes.** The stored maps are downscaled to a 320 px long side and quantised
to 8 bits between their own extremes — a float32 map at native resolution is 18 MB, and a
full run would be 43 GB — so a dump is roughly 15 MB and is *for looking at*; headline
numbers still come from `result.json`. And the operating point offered by the failure page
is read off the test set's own normal frames, which is a diagnostic and not a protocol: a
deployable threshold comes from a percentile of the OK-only **validation** scores, which is
what that partition exists for (§7).

### Object novelty versus the defect

A caveat that applies to every one-class result on this benchmark, not just to PatchCore.

Splits are grouped by physical object (§6.2, §7), so the NOK test passages are parts 2, 3,
7 and 8 — none of which any split trains on — while the OK passages are the familiar ones.
A one-class model can therefore separate the test set by recognising an **unseen object**,
without ever locating a defect, and a headline AUROC cannot tell the two apart.

Measuring this is harder than it looks, because two confounds have to be removed first.

* **Condition.** Part 7 appears only under `nominal`, so comparing it against a
  mixed-condition OK group measures lighting as much as identity.
* **Object completeness.** Within a defective passage, the frames where the defect is *not*
  visible are overwhelmingly the first and last frames, where the part is still entering or
  already leaving the field of view. Measured on camera_1, for parts 2, 3 and 8 those
  frames are **100 % border-touching**, at 0.10–0.47 of the object's full area, against
  26–38 % and 0.81–0.88 for the frames where the defect is visible. Comparing "defect
  visible" with "defect hidden" inside those passages therefore compares whole objects with
  half objects, and says nothing about defects.

Part 7 is the one case free of both. Its defect is hidden for a *viewpoint* reason rather
than a framing one, so its frames are full objects (0.77 of full area, 44 % border-touching)
statistically indistinguishable from OK test frames (0.78, 42 %). And part 7 and part 8 are
**the same physical connector** — part 8 is part 7 with two extra ink dots (§6.2) — which
controls identity exactly. On camera_1, `nominal`, full-object frames:

| comparison | n | mean score | effect | AUROC |
|---|---:|---:|---:|---:|
| OK test | 78 | 1.720 | | |
| part 7, defect never in view | 81 | 1.812 | **identity +0.092** | **0.785** |
| part 8 = part 7 + 2 ink dots, dots in view | 73 | 1.838 | **defect +0.026** | **0.599** |

**Recognising an unfamiliar part is worth about 3.5× more than seeing the defect on it.**
An identity AUROC of 0.785 between two groups that both show no defect is most of what the
0.776 headline frame AUROC on this camera is made of.

**Three limits on that number, and the third is the serious one.**

*The defect term is measured on the ink dots*, the smallest defect class. A missing screw
or a broken terminal slot may well be more detectable, and this pair is the only one where
object identity can be held fixed at all.

*It is one method on one camera.* `scripts/diagnose_identity.py` reruns it for any method,
camera or split.

*Neither step controls where the part sat on the belt.* Parts are placed by hand, so parts
7 and 8 are not two states of one recording — they are two separate passages, differing in
position and rotation as well as in the two ink dots. Both parts happen to have been
recorded **twice** under `nominal`, which makes that nuisance measurable: two passages of
the same part in the same defect state differ by placement alone. Over the twelve
method × camera runs of `one_class_nominal`, in mean frame score:

| quantity | mean | range |
|---|---:|---|
| placement, part 7 (2 passages, same defect state) | 0.069 | 0.005 – 0.180 |
| placement, part 8 (2 passages, same defect state) | 0.043 | 0.006 – 0.087 |
| **defect step**, part 7 → part 8 | **0.031** | 0.004 – 0.102 |
| **identity step**, OK test → part 7 | **0.054** | 0.010 – 0.107 |

`one_class_all_conditions` replicates it on twelve more runs — floors 0.085 and 0.051
against a defect step of 0.037, which goes *negative* on one of them.
`scripts/placement_floor.py` prints both tables from the dumps, with no model reloading.

**The defect step is smaller on average than the placement floor**, and clears both floors
in only 3 of the 12 runs; the identity step clears them in 3 of 12 as well. PatchCore on
camera_1 — the row in the table above — is one of the clean ones, its floors being 0.005
and 0.011 against a 0.026 defect step, which is why that row reads as cleanly as it does.
It is not representative.

Two things follow, and the second is the one that changes plans. The floor rests on two
passages per part, so it is a crude estimate and the comparison above is somewhat harsh —
each step averages two passages a side, so its own noise is about a factor √2 smaller than
the raw gap between them. And **running the diagnostic on more methods does not fix this**:
every method and every camera scores the *same four passages*, so a placement draw that
flatters part 8 flatters it for all of them. More runs sharpen the estimate of the model's
response; they cannot average away a nuisance that is common to every run. Separating the
defect from placement needs either passages that do not exist (more recordings of parts 7
and 8, and the rig is gone) or a placement-invariant statistic — the obvious candidate
being whether the anomaly map's peak lands on the ink dots, which `peak_in_gt` already
records per frame in every dump.

So: read the 3.5× as an **order-of-magnitude claim**, not a measurement of the defect
signal to two decimal places.

#### The placement-invariant answer

The step between two passages cannot be rescued, but the question it was asked to settle
can be answered another way. Every quantity below is computed **inside a single frame**,
ranking that frame's defect pixels against its own object pixels, so nothing in it can be
moved by where the part sat, how it was rotated, or what the frame's overall score was. A
model that separates the test set purely by recognising an unseen object scores 0.500 here
however large its score gap is. `scripts/defect_response.py` computes it from the dumps.

Part 8's ink dots — the identity-controlled half of the pair, on the same passages:

| method | camera | pixel AUROC, `one_class_nominal` | peak on the dots | lift over chance | pixel AUROC, `one_class_all_conditions` |
|---|---|---:|---:|---:|---:|
| Dinomaly | camera_0 | 0.960 [0.94, 0.97] | 0.255 | 46.8× | 0.962 [0.94, 0.98] |
| Dinomaly | camera_1 | 0.866 [0.84, 0.89] | 0.083 | 29.5× | 0.874 [0.85, 0.90] |
| Dinomaly | camera_2 | 0.968 [0.95, 0.98] | 0.319 | 55.7× | 0.965 [0.95, 0.97] |
| EfficientAD | camera_0 | 0.943 [0.92, 0.96] | 0.691 | 126.7× | 0.928 [0.91, 0.96] |
| EfficientAD | camera_1 | 0.786 [0.75, 0.81] | 0.033 | 11.8× | 0.807 [0.77, 0.83] |
| EfficientAD | camera_2 | 0.920 [0.89, 0.95] | 0.593 | 103.7× | 0.917 [0.89, 0.95] |
| PatchCore | camera_0 | 0.956 [0.93, 0.97] | 0.362 | 66.3× | 0.942 [0.91, 0.97] |
| PatchCore | camera_1 | 0.768 [0.72, 0.79] | 0.117 | 41.2× | 0.811 [0.76, 0.85] |
| PatchCore | camera_2 | 0.922 [0.89, 0.95] | 0.495 | 86.5× | 0.940 [0.93, 0.95] |
| SuperSimpleNet | camera_0 | 0.927 [0.89, 0.96] | 0.149 | 27.3× | 0.927 [0.90, 0.95] |
| SuperSimpleNet | camera_1 | 0.773 [0.71, 0.81] | 0.042 | 14.7× | 0.690 [0.62, 0.73] |
| SuperSimpleNet | camera_2 | 0.897 [0.86, 0.93] | 0.121 | 21.1× | 0.899 [0.88, 0.92] |

**The defect mask has to be undilated first, and it changes one column.** The dump
downscales masks to ~320 px by area-averaging and keeping any overlap, which inflates the
dots' share of the object by **1.6×** against the native masks. That leaves a rank over
thousands of object pixels alone — pixel AUROC is unchanged, in fact slightly better
(0.947 → 0.960), since the dropped border pixels were labelled defect but look like
background. It does not leave a single argmax alone: the peak rate roughly halves
(0.532 → 0.255 for Dinomaly on camera_0). The table above is the strict version;
`defect_response.py --strict` reproduces it, and the dumped column overstates.

**The models do find the defect, and it is not placement.** Every one of the 24 runs is far
above chance, pixel AUROC 0.690-0.968 with no interval near 0.500, and the second split
reproduces the first. Nothing in a within-frame rank can be moved by where the part sat.

**But the maximum is usually not on the dots** — a minority of frames in 19 of the 24 runs,
as low as 0.033. It is still 12-129× likelier to land there than the dots' 0.5 % share of
the object would give, so the map is not pointing at random. The accurate sentence is
therefore *the model ranks the defect well above the rest of the object, while its single
hottest pixel is usually somewhere else on the part* — not "the model points at the defect".

**That gap is the finding, and it repeats at every level.** The same ink dots that the map
ranks at 0.74-0.96 within the frame move the mean frame score by +0.031 over the twelve
runs — less than the 0.043-0.069 that placement alone moves it. A defect that a map ranks
correctly but does not peak on cannot survive a max-style reduction to one number per
frame; §8 shows the same thing one level up, where `max` over a view's frames loses to
`mean`. **The defect evidence is present in the map and is mostly destroyed by aggregation**
— a scoring failure, not a detection failure, and it is the same claim three times over.

**camera_1 is worst at localising the dots for all four methods on both splits** — 8 of 8,
0.690-0.874 against 0.897-0.968 for the other two cameras. camera_1 is also the camera whose
*passage* AUROC is 1.000 for three of the four methods, above its own 0.950 oracle ceiling.
The camera that ranks passages perfectly is the one that finds the defect worst. Those two
facts are one phenomenon rather than a paradox, and this is the object-novelty shortcut
caught from the other side, with no part pair and no placement assumption in it anywhere.

One class is localised much worse than the rest. On the dumped mask —
so, generously — `broken_terminal_slot` sits at 0.62-0.91 pixel AUROC, and its peak lands
on the defect **exactly never** in 5 of the 12 runs (PatchCore and SuperSimpleNet on
camera_1 and camera_2, EfficientAD on camera_1); undilating can only lower that. It is also
the hardest class at frame level (§9). A map that ranks the defect above background but
never once peaks on it is a specific, diagnosable failure, and a better target for a Phase 5
method than another fusion rule.

This is a property of the benchmark, not a bug in the method: grouping by physical object
is required to stop defect leakage (§6.2), and with six objects there is no way to have
unseen defects on seen objects. Three ways to read a one-class result honestly:

* report the **`view` unit**, which does not reward recognising a part on which the camera
  cannot see a defect;
* prefer the **within-frame localisation statistics** above to the part 7 → part 8 score
  step, which placement noise swamps (`defect_response.py --strict`); quote the step only
  with the floor `diagnose_identity.py` now prints beside it;
* prefer the **supervised splits** for claims about defect detection specifically, since
  their training sets contain defects rather than only nominal parts.

An open question for the dataset: OK passages carry no `part_id`, so it cannot be checked
from the layout whether the OK *test* passages are the same physical connectors as the OK
*training* ones. The small held-out gap above (val 1.688 vs test 1.720, against +0.092 for
part 7) suggests they are similar, which is what makes the OK side familiar.

### MVTec AD parity check

`tests/test_methods_parity.py` matches tensors against the reference modules, which catches
a wrong layer or constant but not a wrong *training* setup — a schedule stepped per epoch
instead of per iteration produces correct tensors and a bad model. `scripts/mvtec_parity.py`
closes that gap: it trains each method on all 15 MVTec AD categories (Phase 2 — MVTec ships
no object mask and its objects already fill the frame, so the ConveyorAD crop does not
apply) and compares mean image AUROC to the number each paper publishes for that method.
Run 2026-09-09; results in `outputs/mvtec_parity/{method}.json`. No per-category reference
file was found on disk for any of the four methods here, so parity is checked at the mean
level only, not per class:

| Method | mean image AUROC (ours) | published mean | delta | train wall-time (15 categories) |
|---|---:|---:|---:|---:|
| PatchCore | 0.9859 | 0.9910 | -0.0051 | 2h26m |
| EfficientAD | 0.9866 | 0.9900 | -0.0034 | 4h01m |
| SuperSimpleNet | 0.9772 | 0.9830 | -0.0058 | 3h55m |
| **Dinomaly** | **0.9970** | 0.9960 | **+0.0010** | 24h52m |

Dinomaly matches (and slightly beats) its published mean; the other three sit within
~0.5-0.6 points under. Weakest categories: PatchCore on `toothbrush` (0.9083 image AUROC),
Dinomaly on `transistor` (its hardest category on both localisation metrics — pixel AUROC
0.9495, PRO 0.815).

```bash
uv run python scripts/mvtec_parity.py --method dinomaly --mvtec-root <path> \
    --out outputs/mvtec_parity/dinomaly.json
```

### Deliberate deviations from the reference implementations

* **EfficientAD's teacher weights are the published ones.** The PDN teachers are distilled
  from a WideResNet-101-2 over 60 000 ImageNet iterations, which is not reproducible within
  this project's compute. The architecture here is ours and the published
  `teacher_small.pth` / `teacher_medium.pth` state dicts load into it one to one — weights,
  not code, and `tests/test_methods_parity.py` verifies that both implementations produce
  identical features from them. Put them in `outputs/weights/efficientad/`.
* **EfficientAD's autoencoder upsample ladder is no longer hardcoded.** The reference fixes
  it at `[3, 8, 15, 32, 63, 127]`, which silently restricts it to 256 px inputs; here it
  scales with the input size, and is pinned to the reference list at 256.
* **SuperSimpleNet's test-set min–max normalisation is dropped.** The reference min-max
  normalises maps and scores over the whole test set before computing metrics, which uses
  test-set statistics. Every metric here is rank-based, so this changes no AUROC — but it
  has no place in a benchmark reference implementation.
* **Dinomaly's encoder comes from timm** (`vit_base_patch14_reg4_dinov2.lvd142m`) rather
  than a vendored copy of the DINOv2 package. It is the same Facebook checkpoint the
  reference downloads by URL; a parity test pins the token layout, because a mismatch there
  would be silent and would wreck everything downstream.

## 10. Citation

If you use ConveyorAD, please cite it. GitHub reads [`CITATION.cff`](CITATION.cff) and shows a
"Cite this repository" button; the same entry in BibTeX:

```bibtex
@misc{conveyorad2026,
  title  = {ConveyorAD: Multi-View Video Anomaly Detection on a Moving Conveyor Belt},
  author = {Leclerc, Alexandre},
  year   = {2026},
  url    = {https://github.com/AlexLeclerc102/ConveyorAD}
}
```

## 11. License and acknowledgements

* **Code** — everything in this repository — is released under the
  [Apache License 2.0](LICENSE). Third-party credits are in [`NOTICE`](NOTICE).
* **Dataset** — the images, masks and annotations — is released under
  [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
  (CC-BY-4.0): reuse, modify and redistribute it for any purpose, citing ConveyorAD (§10).

The reference methods of §9 are reimplementations, checked against their authors' code.
No file is copied from those repositories, but they are followed closely, and are credited
here with their licences:

| Method | Paper | Reference code | Licence |
|---|---|---|---|
| PatchCore | Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022 | — (written from the paper) | — |
| EfficientAD | Batzner et al., *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*, WACV 2024 | [nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD) (unofficial) | Apache-2.0 |
| SuperSimpleNet | Rolih et al., *SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection*, ICPR 2024 | [blaz-r/SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) | MIT |
| Dinomaly | Guo et al., *Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection*, CVPR 2025 | [guojiajeremy/Dinomaly](https://github.com/guojiajeremy/Dinomaly) | Apache-2.0 |

Pretrained weights are downloaded at use time and are not redistributed: EfficientAD's PDN
teachers from the nelson1425 repository, WideResNet-50-2 from torchvision, and DINOv2
ViT-B/14 from timm, each under its own licence.
