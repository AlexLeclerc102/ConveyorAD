#!/usr/bin/env bash
# Dump per-frame predictions (test + val) for the six runs added by the
# 2026-09-09 grid campaign. Reloads checkpoints only — nothing is refitted.
set -u
cd "$(dirname "$0")/.."

RUNS=(
  "patchcore one_class_all_conditions"
  "efficientad one_class_all_conditions"
  "supersimplenet one_class_all_conditions"
  "dinomaly one_class_all_conditions"
  "supersimplenet supervised_nominal"
  "supersimplenet supervised_all"
)

for entry in "${RUNS[@]}"; do
  set -- $entry
  method=$1; split=$2
  for partition in test val; do
    echo "=== $method / $split / $partition  BEGIN $(date '+%F %T') ==="
    uv run python scripts/dump_predictions.py \
      --method "$method" --split "$split" \
      --protocol per-camera --partition "$partition"
    echo "=== $method / $split / $partition  END   $(date '+%F %T') rc=$? ==="
  done
done
echo "ALL DUMPS COMPLETE $(date '+%F %T')"
