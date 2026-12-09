#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
output="$root/playground/dingruiyi/environment/benchmark-memory"
mkdir -p "$output"
source /opt/qwen-pretrain/activate.sh
python "$root/playground/dingruiyi/environment/test_fused_loss.py"

printf '%s\n' 'benchmark_start b128_no_recompute'
bash "$root/train.sh" --batch-size 128 --no-gradient-checkpointing --max-steps 12 \
    --output-dir "$output/b128_no_recompute/checkpoints" 2>&1 | tee "$output/b128_no_recompute.log"
printf '%s\n' 'benchmark_start b1024_recompute'
bash "$root/train.sh" --batch-size 1024 --gradient-checkpointing --max-steps 12 \
    --output-dir "$output/b1024_recompute/checkpoints" 2>&1 | tee "$output/b1024_recompute.log"
printf '%s\n' 'benchmark_complete'
