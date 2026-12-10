#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ENV_DIR="$ROOT/playground/dingruiyi/environment"
BENCHMARK_DIR="$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")"
OUT="$BENCHMARK_DIR/mhc-project-compile"
mkdir -p "$OUT"
exec 9>"$BENCHMARK_DIR/supervisor.lock"
flock 9
source /opt/qwen-pretrain/activate.sh
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
printf '%s\n' running > "$OUT/status.txt"
python -u "$ENV_DIR/benchmark-mhc-project-compile.py" "$OUT/result.json" > "$OUT/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$OUT/exit_code.txt"
if [[ "$rc" == 0 ]]; then printf '%s\n' completed > "$OUT/status.txt"; else printf '%s\n' failed > "$OUT/status.txt"; fi
exit "$rc"
