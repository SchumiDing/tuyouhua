#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."
run_root="$1"
mkdir -p "$run_root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_root/devices.csv"
hostname > "$run_root/node.txt"
export TORCHINDUCTOR_CACHE_DIR=/tmp/e053-engram-inductor
export TRITON_CACHE_DIR=/tmp/e053-engram-triton
export NCCL_DEBUG=WARN
runtime=/inspire/hdd/global_user/260108540212/pretrain/runtime
extra="$runtime/qwen35-fp8-extras-cu128"
if [[ -f /opt/qwen-pretrain/activate.sh ]]; then
    source /opt/qwen-pretrain/activate.sh
fi
export PYTHONPATH="$runtime/e053-torch210-cu128/python:$extra:$extra/nvidia_cutlass_dsl/python_packages:$PWD${PYTHONPATH:+:$PYTHONPATH}"
OMP_NUM_THREADS=2 "${PYTHON:-python3}" -m torch.distributed.run --standalone --nproc-per-node=4 \
    playground/dingruiyi/benchmarks/e053/check_engram.py --client > "$run_root/numerics.txt" 2>&1

run() {
    local label=$1
    local update=$2
    shift 2
    local out="$run_root/$label"
    if [[ -f "$out/benchmark.json" ]]; then
        return
    fi
    if [[ -d "$out" ]]; then
        mv "$out" "$out.failed-$(date -u +%Y%m%dT%H%M%S%NZ)"
    fi
    bash train.sh --recipe e053 --gpus 4 --benchmark --profile-step 12 \
        --data-pipeline routed-async --async-metrics --overlap banks \
        --engram-update "$update" --run-dir "$out" "$@"
}

run reference default
run fused fused
run fused-overlap fused-overlap
run fused-overlap-repeat fused-overlap
run fused-repeat fused
run client default --engram-client
run combined fused-overlap --engram-client
run reference-repeat default
run combined-repeat fused-overlap --engram-client
"${PYTHON:-python3}" playground/dingruiyi/benchmarks/e053/overlap_report.py "$run_root" \
    > "$run_root/comparison.txt"
