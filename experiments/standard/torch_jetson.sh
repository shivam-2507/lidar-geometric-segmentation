#!/bin/bash
# Run from the Jetson repository root. Sample tegrastats on the host.
set -euo pipefail
dir=$PWD/.cache/standard
image=nvcr.io/nvidia/pytorch:25.06-py3-igpu
bench=(docker run --rm --network none --runtime=nvidia --user "$(id -u):$(id -g)"
       -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1
       -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/study:/study/.cache/standard/code
       -w /study -v "$PWD/src:/study/src:ro" -v "$dir/code:/study/.cache/standard/code:ro"
       -v "$dir/data:/study/.cache/standard/data:ro" -v "$dir/runs:/study/.cache/standard/runs"
       -v "$dir/runs/road-c16-798-b32:/study/runs/road-c16-798-b32:ro" "$image" python3)
"${bench[@]}" -c 'import torch,numpy; print(torch.__version__,numpy.__version__,torch.version.cuda,torch.cuda.get_device_name()); from score import runtime; r=runtime("torch"); r.input_buffer.fill(0); print(r.infer().shape)'
if [[ ${1:-} == probe ]]; then exit; fi
for rep in 0 1 2 3 4; do
    if [[ -s $dir/runs/torch-$rep.json ]]; then continue; fi
    .venv-jetson/bin/python "$dir/code/monitor.py" "$dir/runs/torch-$rep.jsonl" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
    "${bench[@]}" .cache/standard/code/torch_external.py torch "$rep"
    kill "$sampler"
    wait "$sampler" || true
    trap - EXIT
done
"${bench[@]}" .cache/standard/code/torch_external.py torch profile
