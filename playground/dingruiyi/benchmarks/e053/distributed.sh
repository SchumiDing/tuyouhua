#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../../.."
run_root="$1"
mkdir -p "$run_root"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_root/devices.csv"
export TORCHINDUCTOR_CACHE_DIR=/tmp/e053-four-rank-inductor
export TRITON_CACHE_DIR=/tmp/e053-four-rank-triton

modes=(baseline infra bucket)
trace=()
if [[ "${E053_NCCL_SWEEP:-0}" == 1 ]]; then
    modes=(baseline simple)
    trace=(--profile-step 12)
fi

for mode in "${modes[@]}"; do
    run="$run_root/$mode"
    if [[ -f "$run/benchmark.json" ]]; then
        continue
    fi
    # A recovered task keeps the failed attempt available for diagnosis.
    if [[ -d "$run" ]]; then
        mv "$run" "$run.failed-$(date -u +%Y%m%dT%H%M%S%NZ)"
    fi
    case "$mode" in
        baseline)
            bash train.sh --recipe e053 --gpus 4 --benchmark --baseline --run-dir "$run" "${trace[@]}"
            ;;
        simple)
            NCCL_PROTO='reducescatter:Simple;allgather:Simple' bash train.sh --recipe e053 \
                --gpus 4 --benchmark --baseline --run-dir "$run" "${trace[@]}"
            ;;
        infra)
            E053_BUCKET_REPLICATED=0 bash train.sh --recipe e053 --gpus 4 --benchmark --optimized \
                --profile-step 12 --run-dir "$run"
            ;;
        bucket)
            E053_BUCKET_REPLICATED=1 bash train.sh --recipe e053 --gpus 4 --benchmark --optimized \
                --profile-step 12 --run-dir "$run"
            ;;
    esac
done
