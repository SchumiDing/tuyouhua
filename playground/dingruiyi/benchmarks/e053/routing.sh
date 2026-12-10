#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."
run_root="$1"
mkdir -p "$run_root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_root/devices.csv"
export TORCHINDUCTOR_CACHE_DIR=/tmp/e053-routing-inductor
export TRITON_CACHE_DIR=/tmp/e053-routing-triton
export NCCL_DEBUG=WARN

run() {
    local mode=$1
    shift
    local out="$run_root/$mode"
    if [[ -f "$out/benchmark.json" ]]; then
        return
    fi
    if [[ -d "$out" ]]; then
        mv "$out" "$out.failed-$(date -u +%Y%m%dT%H%M%S%NZ)"
    fi
    bash train.sh --recipe e053 --gpus 4 --baseline --benchmark \
        --profile-step 12 --run-dir "$out" "$@"
}

run baseline
run prefetch --data-pipeline prefetch
run routed --data-pipeline routed
run routed-gradients --data-pipeline routed-gradients
run routed-async --data-pipeline routed-async
run routed-gradients-banks --data-pipeline routed-gradients --overlap banks
run routed-async-metrics --data-pipeline routed-async --async-metrics
run routed-async-metrics-banks --data-pipeline routed-async --async-metrics --overlap banks
run baseline-repeat
run routed-gradients-repeat --data-pipeline routed-gradients
run routed-async-metrics-repeat --data-pipeline routed-async --async-metrics
run routed-async-metrics-banks-repeat --data-pipeline routed-async --async-metrics --overlap banks
