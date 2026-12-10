#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."
root="${1:?run directory required}"
mkdir -p "$root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$root/devices.csv"
export TORCHINDUCTOR_CACHE_DIR=/tmp/e053-engram-next-inductor
export TRITON_CACHE_DIR=/tmp/e053-engram-next-triton
export PYTHONDONTWRITEBYTECODE=1
export NCCL_DEBUG=WARN
runtime=/inspire/hdd/global_user/260108540212/pretrain/runtime
extra="$runtime/qwen35-fp8-extras-cu128"
if [[ -f /opt/qwen-pretrain/activate.sh ]]; then
    source /opt/qwen-pretrain/activate.sh
fi
export PYTHONPATH="$runtime/e053-torch210-cu128/python:$extra:$extra/nvidia_cutlass_dsl/python_packages:$PWD${PYTHONPATH:+:$PYTHONPATH}"
failed=0
if [[ ! -f "$root/numerics.ok" ]]; then
    if OMP_NUM_THREADS=2 "${PYTHON:-python3}" -m torch.distributed.run --standalone --nproc-per-node=4 \
        playground/dingruiyi/benchmarks/e053/check_engram.py --client --early --int32 \
        > "$root/numerics.txt" 2>&1; then
        touch "$root/numerics.ok"
    else
        failed=1
    fi
fi

run() {
    local out="$root/$1"
    shift
    if [[ -f "$out/benchmark.json" ]]; then
        return
    fi
    if [[ -d "$out" ]]; then
        mv "$out" "$out.failed-$(date -u +%Y%m%dT%H%M%S%NZ)"
    fi
    if ! bash train.sh --recipe e053 --gpus 4 --benchmark --data-pipeline routed-async \
        --engram-update fused --async-metrics --overlap banks --run-dir "$out" "$@"; then
        printf '%s failed, see %s/training.txt
' "$(basename "$out")" "$out" >> "$root/failures.txt"
        failed=1
    fi
}

run owner --engram-timing
run client --engram-timing --engram-client
run early --engram-timing --engram-client --engram-early-exchange
run int32 --engram-timing --engram-client --engram-int32
run both --engram-timing --engram-client --engram-early-exchange --engram-int32
run owner-repeat --engram-timing
run early-trace --engram-client --engram-early-exchange --profile-step 12
run client-trace --engram-client --profile-step 12
python3 playground/dingruiyi/benchmarks/e053/overlap_report.py "$root" > "$root/comparison.txt"

exit "$failed"
