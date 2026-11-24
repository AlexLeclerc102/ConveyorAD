#!/usr/bin/env bash
# Mask-bias test (Phase 8 step 3): does a +-1 px mask edge bias move the focal peak?
cd "$(dirname "$0")/../.."
run() { uv run python -W ignore scripts/geometry/cad_fit.py outputs/geometry "$1" --focals "$2" \
          --passages 5 --step 3 --mask-bias "$3" --tag "_b$3" > /dev/null & }
for b in -1 0 1; do
  for f in 4650 5500 6300 7270; do run camera_1 $f $b; done
  for f in 6300 7270 8300; do run camera_0 $f $b; run camera_2 $f $b; done
done
wait
echo BIAS SWEEP DONE
