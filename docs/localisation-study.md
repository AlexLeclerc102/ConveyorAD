# What the anomaly maps actually do — a localisation and aggregation study

**2026-09-10.** A record of every test run while asking one question: when a method scores a
passage correctly, is it because it found the defect? Written down because three of these
came out negative, two corrected numbers already published in the README, and a negative
result nobody wrote down gets re-run by the next person.

Everything here is offline, from the per-frame dumps under `outputs/runs/**/predictions`.
No model was retrained. Unless stated otherwise the subject is
`dinomaly / one_class_all_conditions / camera_0`, chosen because it has the best pixel AUROC
and PRO of any run in the grid, so it is the most favourable case for the methods.

Scripts on `main`: `scripts/{pooling_sweep,backfill_intervals,placement_floor,defect_response,peak_position,overlay_video}.py`.
Exploratory ones that did not earn a place in the pipeline are on the branch
`experiments/localisation-probes` under `experiments/`.

---

## 1. Frame pooling: `max` loses to `mean` — CONFIRMED, in the README

Swept all ten runs; `mean` beats `max` by **+0.055 view AUROC**, replicated independently on
`one_class_nominal` and `one_class_all_conditions`, 10 wins to 1 over 12 method × camera
runs. `trimmed10` is indistinguishable from `mean`. The default moved from `max` to `mean`
(§8). The a-priori argument for `max` — a passage is defective if the defect shows in any
frame — is sound and empirically wrong: it counts the dilution and ignores the tail where a
distractor owns the maximum of a whole view.

**Camera fusion takes the same answer, not the opposite one.** An earlier claim that the
any-frame argument survives at the camera level held only on `one_class_all_conditions`. On
`one_class_nominal`, `mean` across cameras beats `max` by 0.11 (PatchCore) and 0.13
(EfficientAD).

## 2. Bootstrap intervals on every AUROC — DONE, in the harness

`metrics.bootstrap_auroc_ci`, resampling whole **passages**, not frames: 33 frames of one
passage are one observation of one physical part, and resampling them independently shrinks
the interval by about √33. Widths are ±0.10 at frame level and ±0.10-0.25 at view and
passage level, on 25 test passages. Still optimistic — the right unit is the physical part,
and the test split has three object groups, too few to resample.

The practical consequence, and it bit later in this document: **a 0.010 difference in passage
AUROC is a fraction of one swapped pair and is not evidence of anything.**

## 3. The identity-controlled defect estimate is swamped by placement — NEGATIVE

README §9 estimated the defect signal by stepping from part 7 to part 8, the same physical
connector plus two ink dots. But those are two *passages*, and parts are placed on the belt
by hand, so the step carries position and rotation as well as the dots.

Both parts happen to have been recorded twice under `nominal`, which makes the nuisance
measurable — two passages of the same part in the same defect state differ by placement
alone (`placement_floor.py`):

| quantity | mean | range |
|---|---:|---|
| placement floor, part 7 (2 passages) | 0.069 | 0.005 - 0.180 |
| placement floor, part 8 (2 passages) | 0.043 | 0.006 - 0.087 |
| defect step, part 7 → part 8 | **0.031** | 0.004 - 0.102 |
| identity step, OK test → part 7 | 0.054 | 0.010 - 0.107 |

The defect step is smaller than the floor and clears both floors in 3 of 12 runs.
`one_class_all_conditions` replicates: floors 0.085 and 0.051 against a step of 0.037, which
goes negative on one run. PatchCore/camera_1, the run quoted in the README, is one of the
clean ones and is not representative.

**More methods cannot fix this.** Every method and camera scores the same four passages, so
a placement draw that flatters part 8 flatters all of them. This retired a planned task
("run `diagnose_identity.py` on all four methods to make it a paradigm-level finding").

## 4. A placement-invariant defect statistic — POSITIVE

Ask the question inside a single frame instead: rank that frame's defect pixels against its
own object pixels (`defect_response.py`). Nothing in a within-frame rank can be moved by
where the part sat. A pure novelty detector scores 0.500 however large its score gap.

Part 8's ink dots, 24 runs over two splits: **pixel AUROC 0.690-0.968**, no interval near
0.500, second split reproducing the first. The models do find the defect.

**The defect mask must be undilated first.** The dump downscales masks to ~320 px by
area-averaging and keeping any overlap, which inflates the dots' share of the object by
**1.6×**. That leaves pixel AUROC alone — slightly improves it, 0.947 → 0.960, since the
dropped border pixels look like background — but roughly halves the peak-in-defect rate,
0.532 → 0.255. `defect_response.py --strict` is the corrected version.

## 5. Where the maximum lands — the screws own it

Tracking the peak needs the **object's own frame**, not the image's and not a bounding
box's: parts are placed at random orientations, so a box coordinate does not mean the same
thing across passages, and a box over a part half out of view describes the fragment.
`peak_position.py` builds the frame from the mask (centroid, principal axes, per-axis
spread) and drops border-touching frames.

Two bugs found and fixed here, both by watching the video rather than reading numbers:

* **The axes flipped on 33-51% of frames.** An eigenvector is defined up to sign and the
  major/minor labelling swaps when the eigenvalues come close. Passages are now aligned
  sequentially against the previous frame. Distances were unaffected (a distance is
  invariant to a sign flip) but every per-axis mean and spread reported before it was wrong.
* **Peak-to-defect used the defect's CENTROID.** Part 8 carries two separate ink dots whose
  centroid is the gap between them, so a peak sitting squarely on one dot scored as a 0.8 SD
  miss. Corrected to the nearest defect pixel, and the correction is large:

  | part | defect | camera_0 | camera_1 | camera_2 |
  |---|---|---:|---:|---:|
  | 2 | `missing_screw` | 0.04 | 0.08 | 0.03 |
  | 7 | `ink_mark` stripe | 0.00 | — | 0.00 |
  | 8 | `ink_mark` dots | 0.00 | 0.86 | 0.00 |
  | 3 | `broken_terminal_slot` | 0.73 | 2.70 | 0.75 |

  (median SD units; part 7's defect is never visible on camera_1)

**What owns the maximum on a normal part: the loose metallic screws at the two ends of the
connector**, identified by Alexandre from the video and then measured. Peak position along
the part's long axis, as a percentile of that frame's own object pixels (0.50 = anywhere on
the part, 1.00 = at an end):

| group | camera_0 | camera_1 | camera_2 |
|---|---:|---:|---:|
| OK passages | 0.94 (99% in the outer fifth) | 0.87 (86%) | 0.56 (15%) |
| part 3, terminal slots | 0.84 (80%) | 0.87 (77%) | 0.87 (74%) |
| part 8, ink dots | 0.42 (18%) | 0.79 (45%) | 0.24 (15%) |

So **whether the max finds a defect turns on whether that defect out-responds the screws,
not on whether it was detected.** The ink dots do and take the peak. The terminal slots do
not, and the peak stays at the ends — even though the map ranks the slots at 0.90 pixel
AUROC. The screws are genuinely hard to reconstruct (metallic, free to move), so this is a
physically justified hotspot, not an artefact to be masked away.

**Caveat for any per-class localisation claim:** `missing_screw` sits at the ends too, so
its high peak-on-defect rate is partly the model's default hotspot coinciding with where
that defect happens to be.

**camera_2's OK passages are not end-loaded** (0.56, 15%) unlike the other two cameras.
Unexplained.

## 6. Per-position z-scoring of the map — NEGATIVE, and instructively so

*Idea (Alexandre): score a map by how far it is from the normal map at that position on the
part, so a permanently hot region contributes nothing.* Every map resampled into the
object's frame on a 40×40 canvas, normal mean and SD fitted per cell on the **OK-only
validation** dump (66 frames, 2 passages), test maps scored as `(value - mu) / sd`.

Pooled numbers looked like a win — view 0.947 → 0.965, passage 0.970 → 0.980 against
`raw_max` on the same canvas. **They are not.** Per defect class, frame AUROC:

| defect class | n | `raw_max` | `z_max` | delta |
|---|---:|---:|---:|---:|
| `missing_screw` | 137 | 0.937 | 0.744 | **−0.193** |
| `broken_terminal_slot` | 180 | 0.701 | 0.677 | −0.024 |
| `ink_mark` | 119 | 0.927 | 0.912 | −0.015 |

Every class degrades, and the one whose defect *is* a screw collapses — separation from
normal frames falls from +2.12 SD to +0.91 SD. The pooled gain is 0.010 passage AUROC, which
§2 says is a fraction of one swapped pair.

**The lesson generalises past this experiment.** Per-position normalisation and defect
detection want opposite things wherever a component is genuinely variable: the normal model
learns "expect anything at the screws", which is exactly the licence a missing screw needs
to pass. A dataset whose defects never coincide with a nuisance region would score this
method as uniformly fine and never see the blind spot.

Also confirmed by video: the z-corrected maximum does not move onto the defect. It moves to
the *other* screw.

## 7. Spatial aggregation is not temporal aggregation

Worth stating because it was conflated mid-study. §1's `mean` is over a **passage's frames**.
Over a **map's pixels** the answer is opposite: spatial `mean` over the whole object gives
0.556 frame AUROC against 0.837 for spatial `max`, because a defect covers ~1% of the part.

The good spatial statistic is a **top-k mean** — sensitive to area within the tail, not
diluted by the 99% that is fine. **The four methods differ here, and it is probably part of
why the ranking flips between frame and passage units:**

* **Dinomaly**: mean of the hottest 1% of map pixels (`dinomaly.py:316`, top_ratio=0.01,
  "a single hot pixel is noise"). Area-sensitive in the tail, and the method that wins.
* **PatchCore**: a maximum, masked to the object (`patchcore.py:226`). Exactly the statistic
  the screws capture. A comment there records frame AUROC on `with_background_objects`
  going 0.41 → 0.99 once the max was restricted to the object.
* **SuperSimpleNet**: a classification head, not the map at all (`score_source="cls"`).

## 8. Video tooling

`scripts/overlay_video.py` draws every claim onto the frames it is made from: object mask,
ground-truth defect, the map's maximum inside the object mask, the object frame, and the
per-frame numbers recomputed in a HUD. It paid for itself immediately — the centroid bug of
§5, the axis flips, and two display bugs of its own were all caught by looking at it.

Two display bugs worth remembering, because both made the picture lie:

* **Per-frame colour normalisation.** Every map stretched to its own range, so a normal part
  looked exactly as hot as a defective one. The stored maps support a shared scale
  (`map_vmin`/`map_vmax` travel with each map and `load_frame` restores the method's scale).
* **Colouring the crop fill.** `Crop.paste_back` fills outside the crop window with the crop
  map's own minimum — a per-frame constant that moves as the object enters and leaves. Under
  a per-frame stretch it was always black; under a shared scale it repainted the background
  every frame. The renderer now paints everything outside the object mask flat, which is
  also the region every statistic already ignores.

On the branch: `top1_video.py` shows *only* the top 1% of map pixels, the set Dinomaly's
score averages — about 41 of 4068 object pixels.

---

## Open questions

1. **Does the top-1% set ever contain the terminal slot?** On the frame checked it was 41 px
   at 0% on the defect, while the map ranked the slot at 0.90 pixel AUROC. If the slot is
   never in the top 1%, the score cannot see it at all, and the class's poor frame AUROC
   (0.701) has a complete explanation.
2. **Would a rank against the normal distribution at each position behave better than a
   z-score?** It assumes nothing about the spread and does not blow up where the SD is
   small. The `missing_screw` failure of §6 would probably persist — it is inherent to
   per-position normalisation — but the other classes might gain.
3. **Why is camera_2 not end-loaded on OK passages** when the other two cameras are?
4. **Fitting on 2 validation passages** is the binding constraint on anything in §6. There is
   no more normal data and the rig is gone.
