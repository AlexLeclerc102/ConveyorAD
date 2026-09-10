#!/usr/bin/env bash
# Re-render result.json / result.md for every run on disk under the current
# DEFAULT_POOLING. Reloads checkpoints and replays the test pass — nothing is
# refitted, and the metrics are unchanged; only which pooler is the headline moves.
set -u
cd "$(dirname "$0")/.."

RUNS=(
  "patchcore one_class_nominal"
  "efficientad one_class_nominal"
  "supersimplenet one_class_nominal"
  "dinomaly one_class_nominal"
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
  echo "=== $method / $split  BEGIN $(date '+%F %T') ==="
  # --write-result only ever on the test partition: a val pass would put a
  # two-passage number where the benchmark's is expected.
  uv run python scripts/dump_predictions.py \
    --method "$method" --split "$split" \
    --protocol per-camera --partition test --write-result
  echo "=== $method / $split  END   $(date '+%F %T') rc=$? ==="
done
echo "ALL RESCORES COMPLETE $(date '+%F %T')"
