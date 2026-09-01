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

---

## 1. Dataset at a glance

| | |
|---|---|
| Items (object classes) | 1 (`connector` — an industrial terminal block) |
| Passages | 46 (14 OK, 32 NOK) |
| Camera views (passage × camera) | 138 |
| Frames | 4 629 (1 447 OK, 3 182 NOK) |
| Cameras | 3, PTP-synchronised (`camera_0`, `camera_1`, `camera_2`) |
| Image resolution | 2456 × 1842, JPEG |
| Frame rate | 15 fps, identical on all three cameras |
| Camera calibration | **none recorded** — see §7.4 |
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
git clone <repo-url> conveyorad && cd conveyorad
uv sync --extra viz

# Point at the dataset (default: ~/buawei/conveyorad_data)
export CONVEYORAD_ROOT=~/buawei/conveyorad_data

# Build a frame-level manifest
uv run python scripts/build_manifest.py --root "$CONVEYORAD_ROOT" --out manifest.json

# Explore it
uv run streamlit run app/dashboard.py

# Sanity-check the evaluation harness (§8): the oracle must score 1.000 everywhere
uv run python scripts/evaluate.py --split one_class_nominal --baseline oracle

# Tests
uv run --extra dev pytest
```

Programmatic access:

```python
from conveyorad import index_dataset

passages = index_dataset("~/buawei/conveyorad_data")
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

Issue 7 cannot be fixed and should be treated as a property of the dataset rather than a
defect to be resolved. It affects only view- and passage-level metrics for that one
condition; frame-level and pixel-level evaluation are unaffected. See §7.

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
  Phase 2 may keep them — an empty belt is a legitimate normal frame, and a distractor
  with no target present is a useful hard negative.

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

---

## 7. Benchmark design

Splits live in `splits/*.json` and are loaded with `conveyorad.splits.load_split`.

### Two phases

* **Phase 1 — masked.** The object mask `{frame}_bg.png` is given at inference time. The
  model only has to decide whether the segmented part is defective and where. Isolates
  anomaly detection from segmentation.
* **Phase 2 — end to end.** No mask is provided. The model sees the full frame, belt,
  background and (in `with_background_objects`) distractors.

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
| frame, `exclude_ambiguous=True` | 498 | 1 378 |
| view | 19 | 56 |
| passage | 5 | 20 |

The 546 ambiguous frames are **hard negatives** at frame level — same part, same scene,
defect merely out of view — and including them takes the negative pool from 498 to 1 044,
which is both more balanced and more demanding. `frames(exclude_ambiguous=True)` drops
them as a sensitivity check, to confirm a result is not an artefact of that decision.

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

To be vendored under `methods/`: **PatchCore**, **Dinomaly**, **SuperSimpleNet**, and
image-level baselines.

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

**Per-condition breakdowns are not optional.** Robustness to the nuisance conditions is
the reason this dataset exists, and 61 % of the test frames are `nominal`, so a single
mean over them hides exactly what is being measured. Conditions with only one class at a given unit
are reported under `result.skipped[unit]` rather than given a meaningless AUROC — this is
`Split.unevaluable_conditions(unit=...)` (§7), applied automatically, so
`half_closed_shutter` appears at frame level and is skipped at view and passage level.

Defect-class AUROC scores that class's positives against **all** negatives, so
`ink_mark` — never seen in training under any split (§7) — is directly comparable to the
seen classes.

### `phase` is a required part of the protocol

* **`phase=1`** passes the object mask as the region of interest: pixel metrics are
  computed over object pixels only, and the 14 frames whose object mask is empty are
  dropped, since there is nothing to inspect. The test set is 2 408 frames.
* **`phase=2`** scores the whole frame, belt and distractors included, and keeps those
  frames — an empty belt is a legitimate normal image. The test set is 2 422 frames.

Phase 1 and Phase 2 pixel numbers are **not comparable**: Phase 1's negatives are the hard
ones (normal pixels *of the object*), Phase 2's are dominated by belt background. Always
report which phase a number comes from.

### Pooling frames into views and passages

`POOLERS` gives `max`, `mean` and `top5` (mean of the five highest); all three are
computed and reported, and `pooling=` selects which one the headline and the skip lists
use. **`max` is the default**, because a passage is defective if the defect is visible in
any frame of any camera, and 546 of the 1 924 NOK test frames show nothing at all (§7) —
a mean over them dilutes the evidence by construction. `top5` is the robust middle ground
and is the one to report if isolated single-frame false positives dominate.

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
single-camera detector still cannot separate those passages from the normal ones. **These
are the ceilings a per-camera method is competing against**, and the gap to 1.000 is
exactly what multi-view fusion has to recover.

## 9. Citation

```bibtex
@misc{conveyorad2026,
  title  = {ConveyorAD: Multi-View Video Anomaly Detection on a Conveyor Belt},
  author = {TODO},
  year   = {2026},
  note   = {TODO}
}
```

## 10. License

TODO — dataset and code licensing to be confirmed before release.
