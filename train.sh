#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /opt/qwen-pretrain/activate.sh ]]; then
    source /opt/qwen-pretrain/activate.sh
fi
exec torchrun --standalone --nnodes=1 --nproc-per-node=4 train.py "$@"
