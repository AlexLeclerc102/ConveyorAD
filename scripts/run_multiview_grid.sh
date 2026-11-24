#!/usr/bin/env bash
# The fused and joint protocols for every method the per-camera grid has, in both phases.
#
#   bash scripts/run_multiview_grid.sh 2>&1 | tee outputs/logs/multiview_grid_$(date +%Y%m%d_%H%M).log
#
# Resumable: run_benchmark.py reuses any checkpoint already on disk, so a rerun after a crash
# only refits the joint models that never finished. Order matters — Phase 1 first, because
# Phase 2 reuses the Phase 1 checkpoints (per-camera for fused, joint/model.pt for joint).
#
#   fused  — the three existing per-camera models, scores pooled across cameras. No training.
#   joint  — one model fitted on all three cameras' training frames. Trains.
#
#   object-top1 — each of per-camera, fused and joint again with `--frame-score object-top1`
#   (frame score = top 1 % of the map inside the object; src/conveyorad/frame_score.py).
#   Inference only: checkpoints are shared, results go to <protocol>-object-top1/. The
#   default per-camera results already exist, so per-camera runs here in object-top1 only.
#   Skip the whole set with FRAME_SCORES=method.
#
# Phase 2 runs twice per cell: on the split's trained segmenter, and on `oracle` (the
# reference masks through the same pipeline), which attributes the Phase 1 -> 2 gap.
set -u
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-cuda}"
read -r -a FRAME_SCORES <<< "${FRAME_SCORES:-method object-top1}"

RUNS=(
  "patchcore one_class_nominal"
  "efficientad one_class_nominal"
  "supersimplenet one_class_nominal"
  "dinomaly one_class_nominal"
  "patchcore one_class_all_conditions"
  "efficientad one_class_all_conditions"
  "supersimplenet one_class_all_conditions"
  "dinomaly one_class_all_conditions"
  "supersimplenet supervised_nominal --set supervised=true"
  "supersimplenet supervised_all --set supervised=true"
)

segmenter_for() {
  case "$1" in
    one_class_*) echo "outputs/segmenters/$1/ok/segmenter.pt" ;;
    supervised_*) echo "outputs/segmenters/$1/ok+nok/segmenter.pt" ;;
  esac
}

failed=()
run() {
  echo "=== $*  BEGIN $(date '+%F %T') ==="
  uv run python scripts/run_benchmark.py --device "$DEVICE" "$@"
  rc=$?
  echo "=== $*  END   $(date '+%F %T') rc=$rc ==="
  [ $rc -eq 0 ] || failed+=("$*")
}

for phase in 1 2; do
  for protocol in per-camera fused joint; do
    for entry in "${RUNS[@]}"; do
      # shellcheck disable=SC2086
      set -- $entry
      method=$1; split=$2; shift 2
      # default score first: for joint it trains the model the object-top1 pass reuses
      for score in "${FRAME_SCORES[@]}"; do
        [ "$protocol" = per-camera ] && [ "$score" = method ] && continue
        common=(--method "$method" --split "$split" --protocol "$protocol"
                --frame-score "$score" "$@")
        if [ "$phase" -eq 1 ]; then
          run "${common[@]}"
        else
          run "${common[@]}" --phase 2 --segmenter "$(segmenter_for "$split")"
          run "${common[@]}" --phase 2 --segmenter oracle --out outputs/runs_phase2_oracle
        fi
      done
    done
  done
done

echo "GRID COMPLETE $(date '+%F %T') — ${#failed[@]} failed"
for f in "${failed[@]}"; do echo "  FAILED: $f"; done
