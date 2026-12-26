#!/bin/bash
set -euo pipefail
V=.cache/voxel
export PYTHONPATH=.:$V/cuda_study:$V/standard OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $(uname -m) == aarch64 ]]; then
 export PY=.venv-jetson/bin/python
 nvpmodel -q
else
 export PY=.cache/codex-road-standard-env/bin/python
 export LD_LIBRARY_PATH=$PWD/.cache/codex-road-standard-env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib
fi
case "$1" in
build) bash $V/cuda_study/inventory.sh; bash $V/cuda_study/build.sh ;;
dev) "$PY" -u "$V/cuda_study/gpu.py" >"$V/tuned.log"
 "$PY" -u "$V/cuda_study/verify_cuda.py" regression tuned 20 00 10 01 11 >"$V/tv.log" ;;
verify) sha256sum $V/cuda_study/{protocol.md,voxel.cu,gpu.py,verify_cuda.py} $V/libvoxel.so .cache/standard/{fp16.engine,data/frozen.json} >$V/frozen.sha
 "$PY" -u "$V/cuda_study/verify_cuda.py" primary primary 11 >"$V/verify.log" ;;
run) "$PY" -u "$V/cuda_study/schedule.py" >"$V/schedule.log" ;;
check) "$PY" -u "$V/cuda_study/check_masks.py" >"$V/standalone.log" ;;
*) exit 2;;
esac
