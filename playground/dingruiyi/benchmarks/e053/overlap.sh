#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."
run_root="$1"
mkdir -p "$run_root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_root/devices.csv"
export TORCHINDUCTOR_CACHE_DIR=/tmp/e053-overlap-inductor
export TRITON_CACHE_DIR=/tmp/e053-overlap-triton
export NCCL_DEBUG=WARN

run() {
    local name=$1
    shift
    local path="$run_root/$name"
    if [[ -f "$path/benchmark.json" ]]; then
        return
    fi
    if [[ -d "$path" ]]; then
        mv "$path" "$path.failed-$(date -u +%Y%m%dT%H%M%S%NZ)"
    fi
    bash train.sh --recipe e053 --benchmark --run-dir "$path" "$@"
}

if [[ "${E053_INTERLEAVE_SWEEP:-0}" == 1 ]]; then
    run baseline --gpus 4 --baseline --profile-step 12
    run interleave --gpus 4 --baseline --overlap interleave --profile-step 12
    run banks --gpus 4 --baseline --overlap banks --profile-step 12
    run banks-interleave --gpus 4 --baseline --overlap banks-interleave --profile-step 12
    exit
fi

if [[ "${E053_STREAM_SWEEP:-0}" == 1 ]]; then
    run baseline --gpus 4 --baseline --profile-step 12
    run banks --gpus 4 --baseline --overlap banks --profile-step 12
    run streams --gpus 4 --baseline --overlap streams --profile-step 12
    run streams-deferred --gpus 4 --baseline --overlap streams-deferred --profile-step 12
    run banks-streams --gpus 4 --baseline --overlap banks-streams --profile-step 12
    exit
fi

if [[ "${E053_GRAPH_SWEEP:-0}" == 1 ]]; then
    run baseline --gpus 4 --baseline --profile-step 12
    run graph-split --gpus 4 --baseline --overlap graph-split
    run graph --gpus 4 --baseline --overlap graph --profile-step 12
    run graph-muon --gpus 4 --baseline --overlap graph-muon --profile-step 12
    exit
fi

CUDA_VISIBLE_DEVICES=0 run single --gpus 1
run baseline --gpus 4 --baseline --profile-step 12
run muon --gpus 4 --baseline --overlap muon --profile-step 12
run split --gpus 4 --baseline --overlap split
run backward --gpus 4 --baseline --overlap backward --profile-step 12
run full --gpus 4 --baseline --overlap full --profile-step 12
