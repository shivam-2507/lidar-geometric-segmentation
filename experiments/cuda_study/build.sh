set -eu
cd .cache/voxel
nv=toolkit/bin/nvcc
arch=120
if [[ $(uname -m) == aarch64 ]]; then nv=/usr/local/cuda/bin/nvcc; arch=87; fi
$nv --version >compiler.log
$nv -Ltoolkit/lib -std=c++17 -O3 --fmad=false -arch=sm_$arch -lineinfo --shared -Xcompiler -fPIC -Xptxas=-v cuda_study/voxel.cu -o libvoxel.so --cudart shared >>compiler.log 2>&1 || { head -40 compiler.log;exit 1; }
