# Execution record

Commands below are grouped by machine with the working directories and environment resolved. Monitoring commands and SSH redirections are omitted. The Python files in the study directory contain the exact workload logic. Some commands ran concurrently on separate machines. Use restore.py in place of the two discovery commands to reproduce the exact frozen cohorts.

## Workstation setup

```bash
cd ~/shivam/lidar-geometric-segmentation
.venv-ml/bin/python -m venv .cache/codex-road-standard-env
PIP_INDEX_URL=https://pypi.org/simple PIP_CONFIG_FILE=/dev/null .cache/codex-road-standard-env/bin/python -m pip install --no-input tensorrt-cu12==10.13.3.9 nvidia-ml-py numpy==1.26.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.cache/standard/code
export PY=.cache/codex-road-standard-env/bin/python
export LD_LIBRARY_PATH=$PWD/.cache/codex-road-standard-env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib
CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 .venv-waymo/bin/python -u .cache/standard/code/prepare.py
CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 .venv-waymo/bin/python -u .cache/standard/code/conditions.py
```

## Jetson setup

```bash
cd ~/Desktop/lidar-geometric-segmentation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:.cache/standard/code
export PY=.venv-jetson/bin/python
nvpmodel -q
```

## Each host

The Mac sent the files via tar over the authenticated SSH connections. The first build used the same previously verified ONNX export. TensorRT created independent engines. The historical regression passed before primary acceptance. On RTX only, use the ML environment for the two torch commands. Start the sustained run after the primary per-point score files are complete. The supplementary wrapper waits for stage profiling to finish.

```bash
bash .cache/standard/code/inventory.sh
"$PY" -u .cache/standard/code/engine.py fp16 fp32
"$PY" -u .cache/standard/code/score.py fp16 regression
if [[ $(uname -m) == x86_64 ]]; then
    .venv-ml/bin/python -u .cache/standard/code/score.py torch regression
    .venv-ml/bin/python -u .cache/standard/code/score.py torch primary
fi
"$PY" -u .cache/standard/code/score.py fp16 primary
bash .cache/standard/code/schedule.sh primary >.cache/standard/primary.log 2>&1
bash .cache/standard/code/after.sh >.cache/standard/after.log 2>&1
```

## Workstation verification

After transferring the corresponding Jetson predictions to .cache/standard/jetson, run each comparison. The 32-pair check was performed first. Primary predictions were ultimately compared on the Mac after downloading the three complete prediction folders. The equivalent workstation command is shown below. Do not include logits, LiDAR frames or engines in published artifacts.

```bash
"$PY" .cache/standard/code/parity.py regression
# Reproduce the separately evaluated reference with the packaged command
"$PY" .cache/standard/code/parity.py primary --reference
"$PY" .cache/standard/code/parity.py conditions --reference
# Full pointwise comparison after transfer
"$PY" .cache/standard/code/parity.py primary
```

## Local analysis

From a parent directory containing results/ and the code checkout, use Python with NumPy 2, pandas and Matplotlib. In this study, the code checkout was named research-repo. The reproduction package contains a branch patch for the existing repository and a copy of the standalone scripts.

```bash
python3 research-repo/benchmarks/standard/analyse.py
python3 research-repo/benchmarks/standard/supplement.py
python3 research-repo/benchmarks/standard/verify.py
python3 research-repo/benchmarks/standard/plots.py
python3 research-repo/benchmarks/standard/report.py
```

## Jetson follow-up

The native environment could run TensorRT. Its PyTorch import failed, so a separate container provided the PyTorch runtime. The image pull overlapped the first TensorRT FP32 series. Keep those original runs for the audit, then repeat the entire series in isolation. The repeat uses the same data and engine paths. Copy isolated/runs/fp32* to results/jetson/runs/, and the initial fp32* files to results/jetson/excluded-overlap/. Run this sequence from the Jetson repository root with the environment above and a verified copy of best.pt under .cache/standard/runs/road-c16-798-b32/.

```bash
docker pull nvcr.io/nvidia/pytorch:25.06-py3-igpu
bash .cache/standard/code/torch_jetson.sh probe
bash .cache/standard/code/torch_jetson.sh >.cache/standard/torch.log 2>&1
sleep 8
bash .cache/standard/code/jetson_score.sh >.cache/standard/torch-score.log 2>&1
sleep 15
bash .cache/standard/code/jetson_repeat.sh >.cache/standard/isolated.log 2>&1
```

## Mac primary parity

Under work/parity use primary-torch and primary-fp16 from RTX and jetson/primary-fp16 from Jetson. These directories hold predictions and scores.json. The local analysis environment used NumPy 2. Re-run the analysis stages after copying parity results.

```bash
cd work/research-repo && PYTHONPATH=.:benchmarks/standard ../plotenv/bin/python -c 'import sys,engine;from pathlib import Path; engine.base=Path("../parity"); sys.argv=["parity","primary"];import parity' && cp ../parity/primary-parity.json ../results/rtx/
```
