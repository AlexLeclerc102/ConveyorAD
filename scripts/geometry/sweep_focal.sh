#!/usr/bin/env bash
# First focal sweep (Phase 8 step 3): 10 focals x 3 cameras, 5 OK passages, every 3rd frame.
cd "$(dirname "$0")/../.."
for cam in camera_0 camera_1 camera_2; do
  for f in 3000 3500 4000 4700 5500 6300 7200 8300 9600 12000; do
    uv run python -W ignore scripts/geometry/cad_fit.py outputs/geometry $cam --focals $f --passages 5 --step 3 &
  done
done
wait
echo SWEEP DONE
