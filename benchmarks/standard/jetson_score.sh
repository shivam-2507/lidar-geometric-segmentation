#!/bin/bash
# Run from the Jetson repository root. Sample tegrastats on the host.
set -euo pipefail
dir=$PWD/.cache/standard
image=nvcr.io/nvidia/pytorch:25.06-py3-igpu
mkdir -p "$dir/primary-torch"
bench=(docker run --rm --network none --runtime=nvidia --user "$(id -u):$(id -g)"
       -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
       -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/study:/study/.cache/standard/code
       -v "$dir/primary-torch:/study/.cache/standard/primary-torch" -w /study -v "$PWD/src:/study/src:ro" -v "$dir/code:/study/.cache/standard/code:ro"
       -v "$dir/data:/study/.cache/standard/data:ro" -v "$dir/runs:/study/.cache/standard/runs"
       -v "$dir/runs/road-c16-798-b32:/study/runs/road-c16-798-b32:ro" "$image" python3)
"${bench[@]}" .cache/standard/code/score.py torch primary
