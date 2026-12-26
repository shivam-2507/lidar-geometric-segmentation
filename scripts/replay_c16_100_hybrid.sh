#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/pinned-original-checkout [original arguments...]" >&2
  echo "See experiments/README.md for the exact checkout." >&2
  exit 2
fi
checkout="$1"
shift
expected=b24218c5e282a489ba633ec04e97e8c06109a30e
actual="$(git -C "$checkout" rev-parse HEAD)"
[[ "$actual" == "$expected" ]] || { echo "Historical replay requires $expected, got $actual" >&2; exit 2; }
cd "$checkout"
exec bash scripts/replay_c16_100_hybrid.sh "$@"
