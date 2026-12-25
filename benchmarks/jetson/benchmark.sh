#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

TRT=/usr/src/tensorrt/bin/trtexec
MODEL=models/c16-100/road-c16.onnx
CACHE=.cache/jetson

MODE=$(sudo nvpmodel -q | awk '/NV Power Mode:/ {print $NF}')
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="benchmarks/jetson/results/${MODE}_${STAMP}"

mkdir -p "$OUT" "$CACHE"

test -x "$TRT"
test -s "$MODEL"
command -v tegrastats >/dev/null

echo "bef6f6c4c76d5953604ebcd1439f7a7bd1e267c1939a340f32d4152a7b53e8cc  $MODEL" |
  sha256sum -c -

{
    date -u
    cat /proc/device-tree/model | tr -d '\0'
    echo
    cat /etc/nv_tegra_release
    sudo nvpmodel -q
    sudo jetson_clocks --show
    free -h
    python3 --version
    python3 -c "import tensorrt; print('TensorRT:', tensorrt.__version__)"
    git rev-parse HEAD
    sha256sum "$MODEL"
} > "$OUT/system.txt"

MONITOR_PID=""

stop_monitor() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
        MONITOR_PID=""
    fi
}

trap stop_monitor EXIT

for PRECISION in fp32 fp16; do

    ENGINE="$CACHE/road-${MODE}-${PRECISION}.engine"

    FLAGS=(--noTF32)

    if [[ "$PRECISION" == "fp16" ]]; then
        FLAGS+=(--fp16)
    fi

    echo "Building $PRECISION engine at $MODE"

    "$TRT" \
        --onnx="$MODEL" \
        --saveEngine="$ENGINE" \
        --memPoolSize=workspace:512 \
        --skipInference \
        "${FLAGS[@]}" \
        > "$CACHE/${MODE}-${PRECISION}-build.log" 2>&1

    sha256sum "$ENGINE" >> "$OUT/engines.txt"

    for TEST in compute transfers; do

        NAME="${PRECISION}_${TEST}"
        EXTRA=()

        if [[ "$TEST" == "compute" ]]; then
            EXTRA+=(--noDataTransfers)
        fi

        echo "Running $MODE / $NAME"

        tegrastats --interval 500 \
            > "$OUT/${NAME}_telemetry.log" &
        MONITOR_PID=$!

        "$TRT" \
            --loadEngine="$ENGINE" \
            --warmUp=5000 \
            --duration=120 \
            --iterations=1000 \
            --percentile=95,99 \
            --exportTimes="$CACHE/${MODE}_${STAMP}_${NAME}.json" \
            "${EXTRA[@]}" \
            2>&1 | tee "$CACHE/${MODE}_${STAMP}_${NAME}.log" |
            grep -E 'Throughput:|Latency:|GPU Compute Time:|H2D Latency:|D2H Latency:|Total Host Walltime:|PASSED|FAILED' |
            tee "$OUT/${NAME}.txt"

        stop_monitor

        test -s "$OUT/${NAME}_telemetry.log"

        echo "Cooling down for 30 seconds"
        sleep 30
    done
done

touch "$OUT/COMPLETE"

echo "Results saved to $OUT"
