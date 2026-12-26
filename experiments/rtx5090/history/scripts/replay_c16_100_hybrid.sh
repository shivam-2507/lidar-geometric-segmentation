#!/usr/bin/env bash
# Run from the repository root with the prepared workstation data and environments present.
# ML_PYTHON and WAYMO_PYTHON can select alternative interpreters for the same environments.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/replay_c16_100_hybrid.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
out=$1
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
ml=${ML_PYTHON:-.venv-ml/bin/python}
waymo=${WAYMO_PYTHON:-.venv-waymo/bin/python}
lock=configs/hybrid/c16-100/selection.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$ml" -m src.hybrid.c16_100_frozen --out "$out/frozen"
for stage in diagnose candidates; do
  "$ml" -m src.hybrid.c16_100_diagnostics --stage "$stage" --cache "$out/frozen" --output "$out/diagnostics"
done
for method in context_calibrated tile_suppression; do
  cmp "$out/diagnostics/$method.json" "configs/hybrid/c16-100/$method.json"
done

"$ml" -m src.hybrid.c16_100_frozen --stage development --out "$out/development"
"$ml" -m src.hybrid.c16_100_replay --lock "$lock" development --output "$out/dev-candidates.json"
for backend in onnx cuda; do
  "$ml" -m src.hybrid.c16_100_parity --backend "$backend" --lock "$lock" \
    --evidence "$out/frozen" --output "$out/parity/$backend.json"
done
MPLCONFIGDIR="$out/matplotlib" "$waymo" -m src.hybrid.c16_100_figures \
  --frozen "$out/frozen" --candidates "$out/diagnostics/candidates.json" --out "$out/figures"

perf="$out/performance"
export MKL_NUM_THREADS=1
for cap in 0 8; do
  for method in ml context_calibrated tile_suppression original independent paired paired_indexed; do
    "$ml" -m src.hybrid.c16_100_profile replay --method "$method" --cap "$cap" --seconds 30 \
      --diagnostics "$out/diagnostics" --output "$perf/$method-$cap.json"
  done
done
"$ml" -m src.hybrid.c16_100_profile stages --output "$perf/stages.json"
for method in ml context_calibrated; do
  "$ml" -m src.hybrid.c16_100_profile replay --method "$method" --cap 0 --seconds 30 \
    --diagnostics "$out/diagnostics" --output "$perf/isolated/$method-0.json"
done
for cap in 0 8; do
  for method in context_calibrated tile_suppression; do
    "$ml" -m src.hybrid.c16_100_context replay --method "$method" --cap "$cap" --seconds 30 \
      --diagnostics "$out/diagnostics" --output "$perf/${method}_reuse-$cap.json"
  done
done
"$ml" -m src.hybrid.c16_100_context tile-profile --spec "$out/diagnostics/tile_suppression.json" \
  --output "$perf/tile-profile.json"
"$ml" -m src.hybrid.c16_100_profile equivalence --output "$perf/equivalence.json"
patchwork_site=${PATCHWORK_SITE:-/tmp/geometry-patchwork-1.4.1/lib/python3.10/site-packages}
PYTHONPATH="$patchwork_site${PYTHONPATH:+:$PYTHONPATH}" \
  "$ml" -m src.hybrid.c16_100_profile patchwork --calibrations docs/project/c16-100-hybrid/top-origins.json \
  --output "$perf/patchwork.json"
"$ml" -m src.hybrid.c16_100_performance_report --raw "$perf" --output "$perf/summary.json"
CUDA_VISIBLE_DEVICES='' "$ml" -m pytest -q tests
