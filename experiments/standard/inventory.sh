#!/bin/bash
set -u
cd .cache/standard
{
date -u
uname -a
cat /etc/os-release
lscpu
free -b
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,ROTA,MODEL
df -h .
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_{cur,min,max}_freq
if [ "$(uname -m)" = aarch64 ]; then
    tr '\0' '\n' </proc/device-tree/model
    nvpmodel -q
    dpkg-query -W nvidia-jetpack nvidia-l4t-core cuda-cudart-12-6
    timeout 2 tegrastats --interval 500
    cat /sys/class/devfreq/*/{name,min_freq,max_freq,cur_freq}
else
    nvidia-smi -q
    cat /sys/class/powercap/intel-rapl:0/name
    ls -l /sys/class/powercap/intel-rapl:0/energy_uj
    sha256sum ../../runs/road-c16-798-b32/best.pt
fi
git rev-parse HEAD
sha256sum ../../src/{hybrid/{geometry,fusion,predict},ml/{preprocessing,targets},region_growing,optimized_regions}.py ../codex-road-b32/road.onnx
} > hardware.txt 2>&1
cd ../..
"$PY" -m pip freeze > .cache/standard/packages.txt
"$PY" -c 'import ctypes as c, tensorrt, numpy, sys; print(sys.version,numpy.__version__,tensorrt.__version__); lib=c.CDLL("libcudart.so.12"); v=c.c_int(); lib.cudaRuntimeGetVersion(c.byref(v)); print("CUDA runtime",v.value)' >>.cache/standard/hardware.txt
