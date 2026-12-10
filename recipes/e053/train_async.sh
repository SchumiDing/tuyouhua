#!/usr/bin/env bash
set -euo pipefail

pair="$(realpath -m "${1:?pair directory required}")"
shift
cd "$(dirname "$0")/../.."
mkdir -p "$pair"
if [[ -e "$pair/trainer.json" || -e "$pair/training" ]]; then
    printf 'Pair directory already contains a training run: %s\n' "$pair" >&2
    exit 2
fi
if bash train.sh --recipe e053 --gpus 4 --data-pipeline routed-async \
    --overlap banks --async-metrics --engram-update fused \
    --async-validation "$pair" --run-dir "$pair/training" "$@"; then
    exit 0
else
    code=$?
    printf 'Training shell exited with status %s. See %s/training/training.txt\n' "$code" "$pair" > "$pair/train.failed.part"
    mv "$pair/train.failed.part" "$pair/train.failed"
    exit "$code"
fi
