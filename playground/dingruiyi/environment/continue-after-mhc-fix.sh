#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUTPUT_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
export BENCHMARK_OUTPUT_DIR="$OUTPUT_DIR"
exec 9>"$OUTPUT_DIR/supervisor.lock"
flock 9
printf '{"stage":"validating_mhc_fix"}\n' > "$OUTPUT_DIR/supervisor-status.json"
source /opt/qwen-pretrain/activate.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
{
    python "$ROOT/playground/dingruiyi/environment/test-mhc-ops.py" &&
    python "$ROOT/playground/dingruiyi/environment/test-mhc-project.py" &&
    CUDA_VISIBLE_DEVICES='' python "$ROOT/playground/dingruiyi/environment/test-mhc-checkpoint.py" &&
    PYTHONPATH="/inspire/hdd/global_user/260108540212/pretrain/runtime/torchao015-cu128:$PYTHONPATH" \
        python "$ROOT/playground/dingruiyi/environment/test-torchao015-gpu.py"
} > "$OUTPUT_DIR/mhc-fix-validation.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$OUTPUT_DIR/mhc-fix-validation.exit"
if [[ "$rc" != 0 ]]; then
    printf '{"stage":"mhc_fix_validation_failed","exit_code":%s}\n' "$rc" > "$OUTPUT_DIR/supervisor-status.json"
    exit "$rc"
fi
exec 9>&-
exec bash "$ROOT/playground/dingruiyi/environment/resume-model-benchmarks.sh"
