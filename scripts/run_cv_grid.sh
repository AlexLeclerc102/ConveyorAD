#!/usr/bin/env bash
# The multi-view grid again, on the connector-grouped CV splits ({split}_fold{0..3}).
#
#   bash scripts/run_cv_grid.sh 2>&1 | tee outputs/logs/cv_grid_$(date +%Y%m%d_%H%M).log
#   uv run python scripts/cv_summary.py                          # Phase 1
#   uv run python scripts/cv_summary.py --root outputs/runs_phase2
#
# Each fold trains its own models (the training set differs per fold), so this is about
# four times the training of the base grid. Resumable like run_multiview_grid.sh: any
# checkpoint already on disk is reused. Cheapest cells first, so partial results come early.
#
# Knobs (environment):
#   FOLDS="0 1 2 3"                   which folds
#   PHASES="1"                        add 2 for Phase 2 (trains one segmenter per fold, ~7 min)
#   PROTOCOLS="per-camera fused joint"
#   FRAME_SCORES="method object-top1"
#   ONLY="patchcore efficientad"      restrict to these methods (default: all)
#   SPLITS="one_class_nominal ..."    restrict to these base splits (default: all)
#
# The Phase 2 oracle runs of the base grid are not repeated: they reproduced Phase 1 to
# 1e-5 on all 100 result files, so they would only re-confirm the pipeline.
set -u
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-cuda}"
read -r -a FOLDS <<< "${FOLDS:-0 1 2 3}"
read -r -a PHASES <<< "${PHASES:-1}"
read -r -a PROTOCOLS <<< "${PROTOCOLS:-per-camera fused joint}"
read -r -a FRAME_SCORES <<< "${FRAME_SCORES:-method object-top1}"
ONLY="${ONLY:-}"
SPLITS="${SPLITS:-}"

RUNS=(
  "patchcore one_class_nominal"
  "patchcore one_class_all_conditions"
  "efficientad one_class_nominal"
  "efficientad one_class_all_conditions"
  "supersimplenet one_class_nominal"
  "supersimplenet one_class_all_conditions"
  "dinomaly one_class_nominal"
  "dinomaly one_class_all_conditions"
  "supersimplenet supervised_nominal --set supervised=true"
  "supersimplenet supervised_all --set supervised=true"
)

wanted() {  # wanted <word> <space-separated list or empty>
  [ -z "$2" ] && return 0
  case " $2 " in *" $1 "*) return 0 ;; esac
  return 1
}

variant_for() {
  case "$1" in
    one_class_*) echo "ok" ;;
    supervised_*) echo "ok+nok" ;;
  esac
}

failed=()
run() {
  echo "=== $*  BEGIN $(date '+%F %T') ==="
  "$@"
  rc=$?
  echo "=== $*  END   $(date '+%F %T') rc=$rc ==="
  [ $rc -eq 0 ] || failed+=("$*")
}

# Cell by cell, so each (method, split, protocol) has all its folds -- and a cv_summary
# line -- before the next cell starts.
for phase in "${PHASES[@]}"; do
  for entry in "${RUNS[@]}"; do
    # shellcheck disable=SC2086
    set -- $entry
    method=$1; base=$2; shift 2
    wanted "$method" "$ONLY" || continue
    wanted "$base" "$SPLITS" || continue
    for protocol in "${PROTOCOLS[@]}"; do
      for fold in "${FOLDS[@]}"; do
        split="${base}_fold${fold}"
        seg_args=()
        if [ "$phase" -eq 2 ]; then
          seg="outputs/segmenters/$split/$(variant_for "$base")/segmenter.pt"
          if [ ! -f "$seg" ]; then
            run uv run python scripts/train_segmenter.py --split "$split" --device "$DEVICE"
          fi
          seg_args=(--phase 2 --segmenter "$seg")
        fi
        # default score first: it trains the checkpoint the object-top1 pass reuses
        for score in "${FRAME_SCORES[@]}"; do
          run uv run python scripts/run_benchmark.py --device "$DEVICE" \
            --method "$method" --split "$split" --protocol "$protocol" \
            --frame-score "$score" "$@" "${seg_args[@]}"
        done
      done
    done
  done
done

echo "CV GRID COMPLETE $(date '+%F %T') — ${#failed[@]} failed"
for f in "${failed[@]}"; do echo "  FAILED: $f"; done
