#!/bin/bash
# Run from repository root after all container jobs exit. Keep initial recordings.
set -euo pipefail
root=.cache/standard
export PYTHONPATH=.:.cache/standard/code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root/isolated"
if [[ ! -e $root/isolated/data ]]; then ln -s ../data "$root/isolated/data"; fi
for rep in 0 1 2 3 4 profile; do
    .venv-jetson/bin/python -c 'import sys,run; run.base=run.base/"isolated"; run.main("fp32",sys.argv[1])' "$rep"
done
