#!/usr/bin/env bash
set -euo pipefail

pair="$(realpath -m "${1:?pair directory required}")"
master="${2:?training master address required}"
shift 2
cd "$(dirname "$0")/../.."
if bash train.sh --recipe e053 --gpus 1 --validator "$pair" --train-master-addr "$master" \
    --run-dir "$pair/validation" "$@"; then
    exit 0
else
    code=$?
    printf 'Validation shell exited with status %s. See %s/validation/validation.txt\n' "$code" "$pair" > "$pair/validate.failed.part"
    mv "$pair/validate.failed.part" "$pair/validate.failed"
    exit "$code"
fi
