#!/bin/bash
set -euo pipefail
root=.cache/standard
while ! test -s "$root/primary-fp16/scores.json"; do sleep 10; done
run() {
    if [[ $(uname -m) == x86_64 ]]; then
        while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 30; done
    fi
    "$PY" -u "$root/code/run.py" "$1" "$2"
}
if [[ $1 == primary ]]; then
    orders=("cnn hybrid geometry" "geometry cnn hybrid" "hybrid geometry cnn" "cnn geometry hybrid" "hybrid cnn geometry")
    for i in 0 1 2 3 4; do
        for method in ${orders[i]}; do run "$method" "$i"; done
    done
    for method in cnn geometry hybrid; do run "$method" profile; done
else
    for method in fp32 torch; do
        if [[ $method == torch ]]; then
            if [[ $(uname -m) == aarch64 ]]; then
                "$PY" -c 'import torch; assert torch.cuda.is_available()' || continue
            else
                PY=.venv-ml/bin/python
            fi
        fi
        for i in 0 1 2 3 4; do run "$method" "$i"; done
        run "$method" profile
    done
fi
