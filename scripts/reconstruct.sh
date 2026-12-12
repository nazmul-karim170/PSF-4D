#!/bin/bash
# Fit the initial (unedited) 4D Gaussian model of a prepared scene with 4DGaussians.
# usage: scripts/reconstruct.sh <scene_dir> <output_model_dir> [config]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENE="$(realpath "$1")"; OUT="$(realpath -m "$2")"; CFG="$(realpath "${3:-$ROOT/configs/4dgs/dynerf.py}")"
cd "$ROOT/third_party/4DGaussians"
PYTHONPATH="$ROOT/psf4d/compat:$PYTHONPATH" python train.py -s "$SCENE" --port 0 --expname psf4d \
    --model_path "$OUT" --configs "$CFG" --test_iterations 2000 --save_iterations 2000
