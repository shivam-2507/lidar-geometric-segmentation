> **Historical experiment snapshot:** these commands refer to the original as-run checkout at `b24218c`. Use the [reproduction instructions](../../../README.md) before executing them.

# CUDA geometry and voxel fusion study

This branch extends the earlier standardized benchmark at base 6a422ce. It preserves the original source under src/ and runs the CUDA path in a separate cache. No training or threshold tuning is part of the experiment.

## Results and source

Open [the offline report](results/report.html) for the paired comparison, operating conditions, uncertainty and ten figures. The results directory holds the [summary table](results/tables/summary.csv), [scene intervals](results/tables/scene_intervals.csv), [performance intervals](results/tables/performance_intervals.csv), manifest, checksums and raw evidence. The separate download has the same material unpacked. In that download run analysis from its top directory.

The records archive contains the two machine directories, original Python and CUDA files as executed, initial development comparisons and test output. Only measurement logs, identifiers, counts, hashes and machine inventories are included. No point archives, individual semantic labels, model weights, engine plans, environments or compiled CUDA objects are stored here. GPU identifiers and process command arguments were removed from the hardware inventories. Keep the raw engine and sample files on the authorized benchmark hosts.

The clean sources in this directory were formatted for the repository. Original whitespace is retained under as-run/ for the hashes in frozen.sha. The initial/ directory provides the earlier kernel variant with the corrected diagnostic reader. The first diagnostic reader followed only 32 parent links, which undercounted long connected regions. The final reader doubles parent hops until stable. Use tuned.jsonl for the corrected comparisons. The native path compression and early Jacobi termination were introduced together. The comparison cannot assign separate savings to those changes.

## Regenerate summaries from the checkout

Use Python with NumPy 2, pandas and Matplotlib. No CUDA host is needed for analysis. From the project root run

```bash
code="$PWD/benchmarks/cuda_study"
out="$(mktemp -d)"
cp "$code/results/manifest.json" "$out/"
tar -xzf "$code/results/records.tar.gz" -C "$out"
cd "$out"
python3 "$code/analyse_cuda.py"
MPLBACKEND=Agg python3 "$code/figures.py"
python3 "$code/report_cuda.py"
python3 "$code/validate_results.py"
```

Read summary.csv for per-method means and sample standard deviations. Each p95 is a mean of five individual run p95 values. The GPU columns come from a separate profiled pass. Read repetitions.csv for the actual trace denominators. For RTX CPU geometry, rail_joules records the background GPU sensor integration and the energy and power summary fields are blank. No CPU power is inferred. Energy comparisons across hosts would mix different sensing boundaries.

## Rebuild and replay on Linux

Use a fresh checkout on each host with the same local inputs as the [standard replay](../standard/README.md). Keep previous .cache/standard directories unchanged. Each host needs its own standard/fp16.engine, fp16.meta.json, data/frozen.json and referenced samples, primary-fp16 and regression-fp16 predictions and score records. The regression manifest and samples live under .cache/codex-road-b32/final. Verify the manifest SHA-256 against results/manifest.json. To recreate missing inputs follow the [standard execution record](../standard/commands.md) and restore the pinned scene selections. Do not transfer TensorRT engines between machines. The study reused the independently built, hash-checked TensorRT plans with recorded inspector output on each target. The RTX Python environment is .cache/codex-road-standard-env. Jetson uses .venv-jetson.

Run from each repository root in a checkout where .cache/voxel is absent. The schedule can resume completed records after interruption. Reuse a directory only with unchanged code, engines and inputs. The scripts below reproduce the workloads. See the per-machine logs for exact timings and run order.

```bash
set -eu
V=.cache/voxel
test ! -e "$V"
mkdir -p "$V"
mkdir "$V/cuda_study"
cp -R benchmarks/standard "$V/"
cp benchmarks/cuda_study/*.{py,sh,cu,md} "$V/cuda_study/"
cmp benchmarks/cuda_study/results/manifest.json .cache/standard/data/frozen.json
if [ "$(uname -m)" = x86_64 ]; then
  bash "$V/cuda_study/toolkit.sh"
else
  nvpmodel -q
fi
bash "$V/cuda_study/start.sh" build
bash "$V/cuda_study/start.sh" dev
bash "$V/cuda_study/start.sh" verify
bash "$V/cuda_study/start.sh" run
bash "$V/cuda_study/start.sh" check
```

The toolkit script downloads NVIDIA's 12.9.1 compiler, runtime and CCCL redistribution packages for x86-64, checks vendor file hashes and unpacks into the local experiment cache. Jetson uses /usr/local/cuda/bin/nvcc. No permanent clock or power changes are made. Set the hardware to the documented power policy before running. The benchmark checks stability of that policy and rejects marked interference. The schedule gate for this exact cohort requires zero mask differences. Consult protocol.md before any port to other devices.

After timing completes, collect profiling and validation evidence outside measured intervals

```bash
V=.cache/voxel
export PYTHONPATH=.:$V/cuda_study:$V/standard
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "$(uname -m)" = aarch64 ]; then
  PY=.venv-jetson/bin/python
  NV=/usr/local/cuda/bin/nvcc
  arch=87
else
  PY=.cache/codex-road-standard-env/bin/python
  export LD_LIBRARY_PATH="$PWD/.cache/codex-road-standard-env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib"
  NV=$V/toolkit/bin/nvcc
  arch=120
fi
"$NV" -std=c++17 -O3 --fmad=false -lineinfo -L"$V/toolkit/lib" -arch=sm_$arch "$V/cuda_study/occupancy.cu" -o "$V/occupancy"
"$V/occupancy" > "$V/occupancy.csv"
for method in cuda cnn hybrid fused; do
  "$PY" "$V/cuda_study/memory.py" "$method"
done
"$PY" "$V/cuda_study/smoke.py"
"$PY" "$V/cuda_study/verify_cuda.py" regression release 11
```

Collect runs/, primary.jsonl, standalone.jsonl, schedule.log, frozen.sha, mem-*.json, occupancy.csv, tuned.jsonl and tuned.log under rtx/ and jetson/ with manifest.json in their parent. Retain dev.log from the included initial build for the historical optimization chart. To recreate that build, substitute the three initial/ files in a separate workspace and use the same compiler command and GPU driver script. Method keys geometry, cuda, cnn, hybrid and fused denote CPU geometry, CUDA geometry, C16, CPU geometry plus TensorRT, and CUDA geometry plus TensorRT respectively. Trace columns are performance index, start, archives ready and final masks ready, all timestamps in monotonic nanoseconds.

## Interpretation limits

The GPU ABI is specialized for the hash-checked Waymo input schema and bounds. Do not use arbitrary or unvalidated sensor buffers. The point capacity is 64 × 2650, with signed half-meter voxel indices restricted to ±500 and a fixed neighborhood halo. A fixed raw random stream is indexed by population and draw batch. More than five bounded-draw rejections in one return trigger an error. The rank sort has quadratic work within individual voxels. The graph trial captures only fixed-shape TensorRT execution. Hardware counters for bandwidth, warp divergence and atomic stalls were inaccessible. Occupancy values are compiler and CUDA runtime resource limits.

The two-return performance subset contains three pairs per scene. The 672 distinct pairs determine accuracy. Neighbor membership comparisons use each undirected edge once, geometry masks cover every valid point, and the confusion matrices exclude IDs 0 and 20. Summary rows for ret=0 aggregate the two returns. Numerical rows report componentwise errors for valid fits. A nonzero floating-point component count alone does not indicate changed segmentation.
