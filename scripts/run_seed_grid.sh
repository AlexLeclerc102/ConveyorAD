#!/usr/bin/env bash
# Retrain the CV folds with other seeds, to separate the training seed from the connector
# effect in the spread between folds. Seed 0 is the main grid (outputs/runs); seed s goes to
# outputs/runs_seed{s}, checkpoints included, so nothing of the main grid is touched.
#
#   bash scripts/run_seed_grid.sh 2>&1 | tee outputs/logs/seed_grid_$(date +%Y%m%d_%H%M).log
#   uv run python scripts/cv_summary.py --root outputs/runs_seed1 --method patchcore
#
# Knobs (environment): SEEDS="1 2", ONLY="patchcore", SPLITS, FOLDS, PROTOCOLS.
# Method's own frame score only, no maps, no cost measurement.
set -u
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-cuda}"
read -r -a SEEDS <<< "${SEEDS:-1 2}"
read -r -a METHODS <<< "${ONLY:-patchcore}"
read -r -a SPLITS <<< "${SPLITS:-one_class_nominal one_class_all_conditions}"
read -r -a FOLDS <<< "${FOLDS:-0 1 2 3}"
read -r -a PROTOCOLS <<< "${PROTOCOLS:-per-camera fused joint}"

failed=()
for seed in "${SEEDS[@]}"; do
  root="outputs/runs_seed${seed}"
  for method in "${METHODS[@]}"; do
    for base in "${SPLITS[@]}"; do
      for protocol in "${PROTOCOLS[@]}"; do
        for fold in "${FOLDS[@]}"; do
          cmd=(uv run python scripts/run_benchmark.py --device "$DEVICE" --method "$method"
               --split "${base}_fold${fold}" --protocol "$protocol" --seed "$seed"
               --checkpoints "$root" --out "$root" --no-maps --no-time-inference)
          echo "=== ${cmd[*]}  BEGIN $(date '+%F %T') ==="
          "${cmd[@]}"; rc=$?
          echo "=== ${cmd[*]}  END   $(date '+%F %T') rc=$rc ==="
          [ $rc -eq 0 ] || failed+=("${cmd[*]}")
        done
      done
    done
  done
done
echo "SEED GRID COMPLETE $(date '+%F %T') — ${#failed[@]} failed"
for f in "${failed[@]}"; do echo "  FAILED: $f"; done
