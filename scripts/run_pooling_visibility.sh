#!/usr/bin/env bash
# Mean or max against the share of frames that show the defect, on the CV folds.
#
#   bash scripts/run_pooling_visibility.sh 2>&1 | tee outputs/logs/pooling_visibility_$(date +%Y%m%d_%H%M).log
#
# Step 1 (GPU, inference only): the fold runs keep their checkpoints but no per-frame
# scores, so each one is replayed once through dump_predictions.py. Nothing is refitted and
# result.json is left as it is. A fold that already has its dump is skipped. The maps are
# kept (a few MB per camera) so the map-level studies can be rerun on the folds as well;
# NO_MAPS=1 stores the scores only.
# Step 2 (CPU, about a minute): scripts/pooling_visibility.py --cv.
#
# Knobs (environment):
#   ONLY="patchcore dinomaly"            restrict to these methods (default: all four)
#   SPLITS="one_class_nominal"           restrict to these base splits (default: both one-class)
#   FOLDS="0 1 2 3"
#   LENGTHS="6 8"                        frames per unit
#   OUT=outputs/pooling_visibility_cv    writes $OUT.md and $OUT.json
set -u
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-cuda}"
read -r -a METHODS <<< "${ONLY:-patchcore efficientad supersimplenet dinomaly}"
read -r -a BASES <<< "${SPLITS:-one_class_nominal one_class_all_conditions}"
read -r -a FOLDS <<< "${FOLDS:-0 1 2 3}"
read -r -a LENGTHS <<< "${LENGTHS:-6 8}"
OUT="${OUT:-outputs/pooling_visibility_cv}"
maps_arg=()
[ -n "${NO_MAPS:-}" ] && maps_arg=(--no-maps)

failed=()
for method in "${METHODS[@]}"; do
  for base in "${BASES[@]}"; do
    for fold in "${FOLDS[@]}"; do
      split="${base}_fold${fold}"
      run="outputs/runs/$method/$split/per-camera"
      if [ ! -f "$run/camera_0/model.pt" ]; then
        echo "--- $method / $split: no checkpoint, skipped"
        failed+=("$method $split (no checkpoint)")
        continue
      fi
      have=1
      for cam in camera_0 camera_1 camera_2; do
        [ -f "$run/$cam/predictions/predictions.jsonl" ] || have=0
      done
      if [ "$have" -eq 1 ]; then
        echo "--- $method / $split: dump present"
        continue
      fi
      echo "=== dump $method / $split  BEGIN $(date '+%F %T') ==="
      uv run python scripts/dump_predictions.py --device "$DEVICE" \
        --method "$method" --split "$split" --protocol per-camera "${maps_arg[@]}"
      rc=$?
      echo "=== dump $method / $split  END   $(date '+%F %T') rc=$rc ==="
      [ $rc -eq 0 ] || failed+=("$method $split (rc=$rc)")
    done
  done
done

args=(--cv --out "$OUT")
for m in "${METHODS[@]}"; do args+=(--method "$m"); done
for b in "${BASES[@]}"; do args+=(--split "$b"); done
for l in "${LENGTHS[@]}"; do args+=(--length "$l"); done
uv run python scripts/pooling_visibility.py "${args[@]}"

echo "POOLING VISIBILITY COMPLETE $(date '+%F %T') — ${#failed[@]} dump(s) missing or failed"
for f in "${failed[@]}"; do echo "  $f"; done
