#!/bin/bash
set -euo pipefail
root=.cache/standard
while ! test -s "$root/runs/hybrid-profile.json"; do sleep 15; done
"$PY" -u "$root/code/score.py" fp16 conditions
"$PY" -u "$root/code/score.py" fp32 primary
if [[ $(uname -m) == x86_64 ]]; then
    .venv-ml/bin/python -u "$root/code/score.py" torch conditions
fi
bash "$root/code/schedule.sh" supplementary
