#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
bench_path="$(<"$root/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")"
out="$bench_path/fp8-block128"
if [[ "${1:-}" == --fast-check ]]; then out="$out/fast-kernel-check"; fi
if [[ "${1:-}" == --head-check ]]; then out="$out/head-kernel-check"; fi
if [[ "${1:-}" == --qwen35-dw ]]; then out="$out/qwen35-dw-tune"; fi
mkdir -p "$out"
exec 9>"$bench_path/supervisor.lock"
flock 9
source /opt/qwen-pretrain/activate.sh
runtime=/inspire/hdd/global_user/260108540212/pretrain/runtime
extras="$runtime/qwen35-fp8-extras-cu128"
export PYTHONPATH="$extras/nvidia_cutlass_dsl/python_packages:$extras:$runtime/qwen35-mhc-fp8-cu128"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 DG_JIT_CACHE_DIR=/tmp/pretrain-deepgemm128
sha256sum "$root/model/kernel/fp8_block128_deepgemm.py" "$root/playground/dingruiyi/environment/test-fp8-deepgemm.py" > "$out/source-sha256.txt"
set +e
timeout --kill-after=10s 180s python -u "$root/playground/dingruiyi/environment/test-fp8-deepgemm.py" "$@" > "$out/kernels.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/kernels.exit"
exit "$rc"
