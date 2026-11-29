#!/usr/bin/env bash
# Fetch a verified C16-100 bundle into a new directory.
set -euo pipefail

usage() {
  echo "Usage: bash scripts/download_c16_100.sh REPO_ID NEW_DIRECTORY [REVISION]"
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
elif [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 2
fi

repo=$1
destination=$2
revision=${3:-main}
manifest_sha256=6720177f362fffc5d1636a50e2b49363983522837c51d256aa4010b855bcbd5e
files=(best.pt road-c16.onnx road-c16.onnx.json config.json preprocessing.json
       evaluation.json README.md LICENSE.txt SHA256SUMS)
if [[ -e "$destination" || -L "$destination" ]]; then
  echo "Choose a new directory. $destination already exists." >&2
  exit 1
fi
parent=$(dirname -- "$destination")
mkdir -p -- "$parent"
work=$(mktemp -d -- "$parent/.c16-100.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

# Request all members together so the CLI resolves one commit for the snapshot.
hf download "$repo" "${files[@]}" --revision "$revision" --local-dir "$work/download"
mkdir -- "$work/bundle"
for file in "${files[@]}"; do
  cp -- "$work/download/$file" "$work/bundle/$file"
done
(
  cd -- "$work/bundle"
  printf '%s  SHA256SUMS\n' "$manifest_sha256" | sha256sum --check --strict
  sha256sum --check --strict SHA256SUMS
)
# A concurrent fetch may have finished while this process was downloading.
mv -nT -- "$work/bundle" "$destination"
if [[ -d "$work/bundle" ]]; then
  echo "Another process created $destination during download." >&2
  exit 1
fi
printf 'Verified C16-100 bundle in %s\n' "$destination"
