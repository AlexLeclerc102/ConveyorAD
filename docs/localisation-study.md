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

An exploratory probe, kept out of the main branch (`experiments/localisation-probes`,
not part of the release), shows *only* the top 1% of map pixels, the set Dinomaly's
score averages — about 41 of 4068 object pixels.

## 9. The terminal slot is inside the top 1 % and worth nothing there — POSITIVE, and it replaces open question 1

**2026-09-10**, `scripts/topk_coverage.py`, offline from the dumps. Open question 1 asked
whether the top-1 % set — the pixels Dinomaly's score averages — ever contains a
`broken_terminal_slot`, on the theory that if it never did, the class's poor frame AUROC
(0.701) would have a complete explanation. **It does contain it, often, and the theory is
wrong.** Share of frames whose best slot pixel is inside the top 1 % of the object,
`one_class_nominal`:

| method | image score | camera_0 | camera_1 | camera_2 |
|---|---|---:|---:|---:|
| Dinomaly | mean of the hottest 1 % | **0.422** | 0.169 | **0.594** |
| EfficientAD | max | 0.228 | 0.000 | 0.276 |
| PatchCore | max, masked | 0.056 | 0.008 | 0.071 |
| SuperSimpleNet | a `cls` head | 0.122 | 0.013 | 0.059 |

Only Dinomaly's score *is* a top-1 % mean, so it is the row the question was about, and its
set contains the slot in 42-59 % of frames on two of three cameras. `one_class_all_conditions`
replicates at 0.489 / 0.225 / 0.618. **It is not one passage**: on camera_0 and camera_2 all
eight slot passages have a non-zero rate (0.16-0.76), across `nominal`, `half_closed_shutter`
and `with_background_objects` alike.

**What is true instead is a question of weight.** ``dscore`` deletes the defect pixels and
refills the set from the next-hottest object pixels — what the frame would have scored had
the defect been invisible — and expresses it as a share of that run's mean
defective-minus-clean frame score, the separation frame AUROC is built from:

| defect class | Dinomaly cam_0 | cam_1 | cam_2 |
|---|---:|---:|---:|
| `ink_mark` | 55.0 % | 2.0 % | 48.7 % |
| `missing_screw` | 14.4 % | 15.5 % | 26.7 % |
| `broken_terminal_slot` | **1.1 %** | **0.4 %** | **2.4 %** |

The slot supplies 1-2 % of the signal the score separates on, in the method that localises it
best, while sitting inside the set that produces that score.

**The mechanism, in one frame.** Medians over the frames where the slot is in the set,
Dinomaly / camera_0, k = 42 pixels:

| | defect px in set | set spans | defect px sit at |
|---|---:|---|---:|
| `broken_terminal_slot` | 4 / 42 | 0.141 - 0.166 | 0.148 |
| `missing_screw` | 8 / 42 | 0.171 - 0.202 | 0.185 |
| `ink_mark` | 16 / 42 | 0.225 - 0.296 | 0.260 |

A mean over k pixels moves by roughly `(pixels in set / k) x (height above the pixels that
replace them)`, and for the slot **both factors are small at once**: 4 pixels of 42, sitting
0.007 above a cut of 0.141 — *below the set's own mean of 0.151*. That product is
`4 x 0.007 / 42 = 0.0005`, which is the measured raw `dscore` exactly. The ink dots put four
times as many pixels in and place them above their set's mean.

So **the slot is admitted to the top 1 %, not promoted within it.** The third column says
why: for the slot that set is a *plateau*, ~42 pixels spanning 0.141-0.166, which is the
ordinary hot structure of §5 — the end screws — that the slot merely joins at the bottom.
For the ink dots the same set spans 0.225-0.296 and the defect owns its top.

**This also dissolves the apparent contradiction with the 0.90 pixel AUROC.** That is a rank
over all ~4 200 object pixels, where clearing the cold 99 % is easy. Inside the top 1 % the
slot ranks *below average*. A rank over the whole object and a mean over the hot tail are
different questions and only the second one is the score — the same gap between a good map
and a bad scalar as §1 and §4, now with a per-pixel account of where it opens.

**A maximum is worse than a top-1 % mean at this, which is the other half of §7.** At `k=1`
(`--q 0`, the cut PatchCore and EfficientAD actually use) the same counterfactual on
Dinomaly's own maps falls from 55.0 % to 7.2 % of the gap for `ink_mark` on camera_0. The
top-k mean is not merely more stable than the max; it converts several times more of the
defect's evidence into score.

**The slot's raw `dscore` is about one quantisation step of the stored map (0.00053 against
0.00055), and that is not the objection it looks like.** Both terms are computed from the
same stored map, so the 38 of 42 pixels the two sets share are bit-identical and cancel
exactly; only the 4 defect pixels and the 4 that replace them carry error, divided by k=42.
The residual is at most ~10 % of the measured value and typically ~2 %. What the coincidence
does say is that the slot's whole contribution to the score is the size of the dump's
storage resolution, which is another way of stating the finding.

Two things the table will not support:

* **`of gap` is comparable across classes within a run, not across runs.** Its denominator
  is that run's own score separation, so PatchCore/camera_2's 69.5 % on `ink_mark` reflects
  a small denominator as much as a large numerator.
* **`q` is a share of the object; Dinomaly's 1 % is a share of the whole 392x392 crop**, a
  larger set — the object is roughly a third of its crop, so the method's real cut is nearer
  `q=0.03`. The sweep is there for that, and it does not rescue the slot: camera_0 goes
  0.422 -> 0.828 hit rate between q=0.01 and q=0.03, so a wider cut admits *more* slot
  pixels to a *larger* plateau, which is the direction that dilutes further.

---

## Open questions

1. ~~**Does the top-1% set ever contain the terminal slot?**~~ **Answered in §9 — yes, in
   42-59% of frames for Dinomaly on two of three cameras, and it is worth 1-2% of the score
   gap once there.** The single frame checked by eye was not representative of the set's
   membership, though it was representative of the *outcome*. The replacement question:
   **what aggregator gives a small, dim, plateau-joining region weight without giving the
   screws more?** §9 rules out both ends of the top-k family — the max sees the slot in
   0-12% of frames, and widening to q=0.03 admits more slot pixels to a larger plateau. An
   area-aware or contrast-to-surround statistic is the untested direction, and this is now
   the sharpest target the benchmark has for a Phase 5 method.
2. **Would a rank against the normal distribution at each position behave better than a
   z-score?** It assumes nothing about the spread and does not blow up where the SD is
   small. The `missing_screw` failure of §6 would probably persist — it is inherent to
   per-position normalisation — but the other classes might gain.
3. **Why is camera_2 not end-loaded on OK passages** when the other two cameras are?
4. **Fitting on 2 validation passages** is the binding constraint on anything in §6. There is
   no more normal data and the rig is gone.
