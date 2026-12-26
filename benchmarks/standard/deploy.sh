#!/bin/bash
# Run from the project root on the Mac with authenticated command-line SSH.
set -euo pipefail
rtx=(ssh -S /tmp/codex-road-5090.sock -o BatchMode=yes cosmona1@100.75.70.58)
jet=(ssh -S /tmp/codex-road-jetson.sock -o BatchMode=yes shivam@192.168.55.1)
case "$1" in
    code)
        export COPYFILE_DISABLE=1
        tar -C benchmarks/standard -cf - . | "${rtx[@]}" 'cd ~/shivam/lidar-geometric-segmentation && mkdir -p .cache/standard/code && tar -C .cache/standard/code -xf -'
        tar -C benchmarks/standard -cf - . | "${jet[@]}" 'cd ~/Desktop/lidar-geometric-segmentation && mkdir -p .cache/standard/code && tar -C .cache/standard/code -xf -'
        ;;
    data)
        "${rtx[@]}" 'cd ~/shivam/lidar-geometric-segmentation/.cache/standard && tar -czf - data/frozen.json selection.json data/samples/*.npz conditions/frozen.json conditions.json conditions/samples/*.npz' |
            "${jet[@]}" 'cd ~/Desktop/lidar-geometric-segmentation/.cache/standard && tar -xzf - && sha256sum data/frozen.json conditions/frozen.json'
        ;;
    parity)
        "${jet[@]}" 'cd ~/Desktop/lidar-geometric-segmentation/.cache/standard && tar -cf - regression-fp16 primary-fp16' |
            "${rtx[@]}" 'cd ~/shivam/lidar-geometric-segmentation/.cache/standard && mkdir -p jetson && tar -xf - -C jetson'
        ;;
    *) echo 'Usage: bash deploy.sh code|data|parity' >&2; exit 2 ;;
esac
