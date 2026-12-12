# ConveyorAD

Code for **ConveyorAD**, a multi-view video dataset for anomaly detection on a conveyor belt:
the evaluation harness, the splits, the four reference methods and the scripts behind every
table and figure of the paper.

* Dataset: <https://huggingface.co/datasets/ALeclerc/ConveyorAD> (CC BY 4.0, ~9.6 GB)
* Paper: *ConveyorAD: Multi-View Video Anomaly Detection on a Moving Conveyor Belt* (preprint)

The dataset has 46 passages of a connector on a moving belt (14 normal, 32 defective, six
defective parts, three defect classes), each filmed by three synchronised cameras at 15 fps:
138 views and 4,629 frames, with per-frame object masks and defect masks. Five recording
conditions vary the light, the belt speed and the presence of other objects.

## Install

```bash
git clone https://github.com/AlexLeclerc102/ConveyorAD.git && cd ConveyorAD
uv sync                     # the harness: NumPy and Pillow only
uv sync --extra methods     # + PyTorch, for the reference methods
uv sync --extra analysis    # + matplotlib and pandas, for the figures and analyses
uv run --extra dev pytest   # tests; a miniature dataset is built on the fly
```

## Data

```bash
hf download ALeclerc/ConveyorAD --repo-type dataset --local-dir conveyorad_data
export CONVEYORAD_ROOT=/path/to/conveyorad_data
```

Every script reads `CONVEYORAD_ROOT`; the fallback is `data/` at the root of the checkout
(a symlink works), and `--root` overrides both. The layout of the files is described on the
dataset card.

```python
from conveyorad import index_dataset

passages = index_dataset("data")
p = passages[0]
print(p.key, p.label, p.part_id, p.n_frames, p.anomaly_type_ids())

view = p.views["camera_0"]
for frame in view.frames:
    frame.image         # {frame}.jpg
    frame.object_mask   # {frame}_bg.png
    frame.anomaly_mask  # {frame}.png, or None for frames without a visible defect
    frame.frame_index   # PTP-synchronised global index
```

### Dataset notes

Four properties of the data that the code handles explicitly:

* **Parts 7 and 8 are one object.** Part 8 is part 7 with two extra ink dots, so the two
  count as one physical object in every split.
* **Some views of a defective part show no defect.** Part 7's pen stripe faces away from
  four of its camera views throughout (147 frames), which therefore carry no anomaly mask.
  These views are normal at the view unit.
* **14 frames contain no object.** Their `{frame}_bg.png` is empty: the part has not yet
  entered, or has already left, the field of view. Phase 1 skips them
  (`Split.frames(require_object=True)`); Phase 2 hands them over and expects an
  object-present decision.
* **Object masks do not contain every defect.** Terminal slots lie on the connector's
  outline, and about 4 % of their defect pixels fall just outside the object mask on
  cameras 0 and 2; on some views the mask also cuts out a missing screw's socket. Pixel
  metrics are computed over the union of the object mask and the defect mask
  (`conveyorad.evaluate.pixel_region`).

## Protocol

The protocol is described in the paper; this section gives what the code enforces.

### Splits

Splits live in `splits/*.json` and are loaded with `conveyorad.splits.load_split`.
Parts 7 and 8 are the same physical connector and count as one object. The defective parts
`{2, 3, 7+8}` are always in test: together they cover every recording condition, and part
7+8 carries the only defect class (`ink_mark`) that no split trains on.

| split | trained on |
|---|---|
| `one_class_nominal` | normal passages, `nominal` condition |
| `one_class_all_conditions` | normal passages, every condition |
| `supervised_nominal` | normal and defective passages, `nominal` condition |
| `supervised_all` | normal and defective passages, every condition |

Each split comes in four folds, `{split}_fold{0..3}`, which hold the seven normal
connectors out of training in turn, so that every normal passage is tested by a model that
never saw that connector. The paper reports these folds; `scripts/cv_summary.py` combines
them (OK and defective units are paired within a fold, never across folds).
`scripts/build_splits.py` regenerates the files, and `load_split` checks on every load that
no object is both in training and in test.

### Evaluation units

| unit | question | label |
|---|---|---|
| frame | does this image show a defect? | the frame's defect mask |
| view | does this camera see the defect during the passage? | any frame of the view |
| passage | is this part defective? | the OK/NOK folder |

A frame of a defective passage in which the defect is out of view is a normal frame. View
and passage scores are pooled from frame scores. Every AUROC carries a 95 % bootstrap
interval that resamples whole passages. Conditions with a single class at a given unit
(`half_closed_shutter` has no normal passage) are reported as skipped.

### Multi-view protocols

`per-camera` fits one model per camera, `fused` averages the three per-camera models' frame
scores into a passage score, and `joint` fits one model on the frames of all three cameras.

### Phase 1 and Phase 2

* **Phase 1, given mask.** The object mask `{frame}_bg.png` is given at inference.
* **Phase 2, predicted mask.** No mask is given at inference: the pipeline must find the
  part itself, typically with a segmenter in front of the anomaly model.

| | Phase 1 | Phase 2 |
|---|---|---|
| object mask at inference | given | predicted by the pipeline |
| segmenter training data | — | any frame of the split's **train** partition with its object mask: normal frames only on the one-class splits, normal and defective on the supervised ones |
| pretrained and foundation models | allowed | allowed, but every prompt must come from the pipeline, never from the ground truth or a person |
| temporal access | streaming | **streaming**: frame *t* may use frames ≤ *t* of its passage, never later ones |
| "no object here" | — | required: the pipeline outputs an object-present decision for every frame |
| pixel-metric region | ground-truth object mask | ground-truth object mask, so that both phases are comparable |
| always reported | anomaly metrics and cost | anomaly metrics, segmentation IoU per condition and camera, object-present decisions and cost |

* When the pipeline finds no object in a frame, the anomaly model does not run and the
  frame is left out of the anomaly metrics. A view (or, in the fused and joint protocols, a
  passage) in which no frame was found is scored as anomalous, so that a part the pipeline
  never finds cannot pass as normal.
* Pretrained models are costed, not forbidden. The shipped object masks were made with
  SAM 2 and corrected by hand, so a SAM 2 pipeline starts close to the reference.
* On the supervised splits the segmenter may train on defective passages. The one-class to
  supervised gap of Phase 2 then mixes anomaly supervision with a segmenter that has seen
  defects; `train_segmenter.py --ok-only` separates the two.
* Only 14 frames of the dataset contain no object, so object-present decisions are
  reported but not ranked.

### Cost

Every result reports what the whole pipeline costs at inference, segmenter included: peak
GPU memory, peak host memory, latency per frame at batch size 1 (JPEG decoding to score and
map, mean and p95), throughput, parameters and device. The real-time budget of the rig is
3 cameras × 15 fps, about **22 ms per frame** on one device. Implemented in
`conveyorad.cost` and stored under `cost` in every `result.json`. Training memory is
measured by `scripts/measure_training_memory.py`.

## Evaluating a method

A method only has to score one image; the harness does the rest.

```python
from conveyorad import load_split
from conveyorad.evaluate import FramePrediction, evaluate

split = load_split("one_class_nominal_fold0")

def my_method(frame):
    image = load(frame.image)                           # your model here
    return FramePrediction(score=..., anomaly_map=...)  # the map is optional

result = evaluate(split, my_method, phase=1)
print(result.to_markdown())
```

From the command line, with a built-in baseline (the oracle must score 1.000):

```bash
uv run python scripts/evaluate.py --split one_class_nominal --baseline oracle
```

## Reference methods

PatchCore, EfficientAD, SuperSimpleNet and Dinomaly are reimplemented under
`src/conveyorad/methods/`, with the Phase 2 segmenter (LR-ASPP MobileNetV3). Their
settings are in the paper's implementation appendix; `scripts/mvtec_parity.py` checks them
against the published MVTec AD numbers.

```bash
uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal_fold0 \
    --protocol per-camera
uv run python scripts/train_segmenter.py --split one_class_nominal_fold0     # Phase 2
uv run python scripts/run_benchmark.py --method patchcore --split one_class_nominal_fold0 \
    --phase 2 --segmenter outputs/segmenters/one_class_nominal_fold0/ok/segmenter.pt
```

EfficientAD uses the published PDN teacher, which is not redistributed here: download
`teacher_small.pth` from <https://github.com/nelson1425/EfficientAD/tree/main/models> into
`outputs/weights/efficientad/`. The other methods download their ImageNet or DINOv2
backbones on first use.

Checkpoints and `result.json` land under `outputs/runs/{method}/{split}/{protocol}/`.
`--set key=value` overrides any method setting. `--frame-score object-top1` replaces the
method's own frame score by the mean of the top 1 % of the anomaly map inside the object
mask (the paper's "top-1 % score").

## Reproducing the paper

Training everything takes a few days on one GPU; every grid script is resumable and reuses
any checkpoint already on disk.

| paper | command |
|---|---|
| main results, per-camera and fused (Phase 1) | `bash scripts/run_cv_grid.sh`, then `scripts/cv_summary.py` |
| Phase 2 | `PHASES="1 2" bash scripts/run_cv_grid.sh`, then `scripts/cv_summary.py --root outputs/runs_phase2` |
| seed variation | `bash scripts/run_seed_grid.sh`, then `scripts/cv_summary.py --root outputs/runs_seed1` |
| inference and training cost | `scripts/results_table.py`, `scripts/measure_training_memory.py`, `scripts/training_time_report.py` |
| visibility curves (pooling over frames) | `bash scripts/run_pooling_visibility.sh`, then `scripts/pooling_sweep_cv.py` |
| figures | `scripts/paper_figures.py [triplet strip maps visibility identity]` |
| per-camera appendix table | `scripts/paper_appendix_table.py` |
| frame AUROC against normal parts only, hard folds | `scripts/frame_negatives.py [--exclude-border]` |
| operating point | `scripts/validation_passage_scores.py`, then `scripts/operating_point.py` |
| position of the map maximum | `scripts/peak_position.py` |
| per-position z-score, spatial pooling | `scripts/position_zscore_cv.py` |
| broken slot in the top 1 % | `scripts/topk_coverage.py`, `scripts/defect_response.py` |
| placement of the part | `scripts/placement_floor.py one_class_nominal --cv` |
| MVTec AD parity | `scripts/mvtec_parity.py` |

The analyses read the per-frame predictions that `scripts/dump_predictions.py` writes
next to each run (`predictions.jsonl` and the anomaly maps).

## Citation

```bibtex
@misc{conveyorad2026,
  title  = {ConveyorAD: Multi-View Video Anomaly Detection on a Moving Conveyor Belt},
  author = {Leclerc, Alexandre},
  year   = {2026},
  url    = {https://github.com/AlexLeclerc102/ConveyorAD}
}
```

## Acknowledgements

ConveyorAD was produced at the Laboratoire de Mathématiques de l'INSA Rouen Normandie (LMI,
UR 3226) within the **POKAIOK IIoT** project (Work Package 1, Generative AI), an *i-Démo
régionalisé* collaborative project (2025–2026), under agreement (*convention*) no. 00173908
with the Région Normandie.

The project is supported by France 2030, Bpifrance, the Banque des Territoires, the Région
Normandie and the Région Hauts-de-France. Project partners: INSA Rouen Normandie, Buawei
(POKAIOK) and Technovatis.

![Région Normandie, France 2030, Bpifrance, Banque des Territoires, Région Hauts-de-France, INSA Rouen Normandie, LMI, POKAIOK by Buawei, Technovatis](assets/pokaiok_partners.png)

The logos belong to their respective owners and are not covered by the licences of the code
or of the dataset.

## License

The code is under the Apache License 2.0 (`LICENSE`, `NOTICE`); the dataset is under
CC BY 4.0.
