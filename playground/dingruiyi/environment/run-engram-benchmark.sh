#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUTPUT_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
exec 9>"$OUTPUT_DIR/supervisor.lock"
flock 9
source /opt/qwen-pretrain/activate.sh
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
set +e
python "$ROOT/playground/dingruiyi/environment/benchmark-engram.py" "$OUTPUT_DIR/engram-b512.json" > "$OUTPUT_DIR/engram-b512.log" 2>&1
rc=$?
set -e
printf '%s\n' "$rc" > "$OUTPUT_DIR/engram-b512.exit"
exit "$rc"
