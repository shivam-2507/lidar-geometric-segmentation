#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
output="${CUDA_VOXEL_OUTPUT_DIR:-.cache/voxel}"
mkdir -p "$output"
if [[ "$(uname -m)" == aarch64 ]]; then
  nv="${NVCC:-/usr/local/cuda/bin/nvcc}"
  arch="${CUDA_ARCH:-87}"
else
  nv="${NVCC:-.cache/voxel/toolkit/bin/nvcc}"
  arch="${CUDA_ARCH:-120}"
fi
"$nv" -L.cache/voxel/toolkit/lib -std=c++17 -O3 --fmad=false -arch="sm_$arch" -lineinfo --shared -Xcompiler -fPIC -Xptxas=-v geometric/cuda/voxel.cu -o "$output/libvoxel.so" --cudart shared
