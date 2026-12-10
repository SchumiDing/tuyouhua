#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_CONFIG="$ROOT/model/config.json"
LR_SCHEDULER_CONFIG="$ROOT/lr_scheduler/cosine.json"
DATA='/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
OUTPUT_DIR="$ROOT/checkpoints"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
BATCH_SIZE=1024               # Global batch size across all GPUs.
SEQ_LEN=1024
NUM_WORKERS=8                 # DataLoader workers per GPU process.
SHUFFLE=true                  # Shuffle all sequence samples once per epoch.
EXPECTED_SHARDS=103           # Set to 0 for a different dataset.
MUON_LR=0.02
ADAM_LR=0.0003
SEED=42
STOP_LOSS=3.2
STOP_STREAK=5
KEEP_CHECKPOINTS=10
GRADIENT_CHECKPOINTING=true
FP8=false                    # FP8 linear GEMMs with FP32 master weights.
FP8_BACKEND=deepgemm-block128 # Uses Hopper 128x128 FP8 when FP8=true.
FP8_LOSS_CHUNK_SIZE=8192
FLASH_QLA="${FLASH_QLA:-false}" # Optional Gated DeltaNet backend for Qwen3.5.
EXPERIMENT_RUNTIME='/opt/qwen-pretrain/experimental-overlay'
EXTRA_KERNELS_RUNTIME='/opt/qwen-pretrain/fp8-extras-overlay'
TORCHAO_RUNTIME='/opt/qwen-pretrain/torchao015-overlay'
if [[ ! -d "$EXPERIMENT_RUNTIME" ]]; then
    EXPERIMENT_RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
fi
if [[ ! -d "$EXTRA_KERNELS_RUNTIME" ]]; then
    EXTRA_KERNELS_RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-fp8-extras-cu128'
fi
if [[ ! -d "$TORCHAO_RUNTIME" ]]; then
    TORCHAO_RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/torchao015-cu128'
fi
MAX_STEPS=''                  # Empty means train until the loss condition is met.
LR_CYCLE_STEPS=''             # Empty uses the value in LR_SCHEDULER_CONFIG.

cd "$ROOT"
if [[ -f /opt/qwen-pretrain/activate.sh ]]; then
    source /opt/qwen-pretrain/activate.sh
fi

if [[ "${1:-}" == --recipe && "${2:-}" == e053 ]]; then
    shift 2
    e053_runtime="${E053_RUNTIME-/inspire/hdd/global_user/260108540212/pretrain/runtime/e053-torch210-cu128}"
    if [[ -d "$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages" ]]; then
        export PYTHONPATH="$EXTRA_KERNELS_RUNTIME:$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ -d "$e053_runtime/python/torch" ]]; then
        export PYTHONPATH="$e053_runtime/python${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if [[ -d "$e053_runtime/fa3" ]]; then
        export E051_FA3_PATH="${E051_FA3_PATH:-$e053_runtime/fa3/build/torch210-cxx11-cu128-x86_64-linux}"
    fi
    export NPROC_PER_NODE
    exec "${PYTHON:-python3}" -m recipes.e053.launch "$@"
fi

# bash train.sh --recipe e047 --run-dir /path/to/new-run
if [[ "${1:-}" == --recipe ]]; then
    if [[ "${2:-}" != e047 ]]; then
        printf 'Usage: bash train.sh --recipe {e047,e053} [--help | recipe options]\n' >&2
        exit 2
    fi
    shift 2
    if [[ -d "$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages" ]]; then
        export PYTHONPATH="$EXTRA_KERNELS_RUNTIME:$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages${PYTHONPATH:+:$PYTHONPATH}"
    fi
    # Set E047_RUNTIME='' to use the packages in your active Python environment.
    e047_runtime="${E047_RUNTIME-/inspire/hdd/global_user/260108540212/pretrain/runtime/e047-torch29-cu128}"
    if [[ -d "$e047_runtime" ]]; then
        export PYTHONPATH="$e047_runtime${PYTHONPATH:+:$PYTHONPATH}"
    fi
    exec "${PYTHON:-python3}" -m recipes.e047.launch --gpus "$NPROC_PER_NODE" \
        --data "${FINEWEB_DIR:-${DATA%/*}}" \
        --run-dir "$ROOT/runs/e047-$(date -u +%Y%m%dT%H%M%S%NZ)" "$@"
fi

selected_config="$MODEL_CONFIG"
selected_fp8="$FP8"
for ((i=1; i<=$#; i++)); do
    arg="${!i}"
    case "$arg" in
        --model-config) ((i+=1)); selected_config="${!i}" ;;
        --model-config=*) selected_config="${arg#*=}" ;;
        --fp8) selected_fp8=true ;;
        --no-fp8) selected_fp8=false ;;
    esac
done
model_runtime=$(python -c 'import json,sys; c=json.load(open(sys.argv[1])); print(int(c.get("model_type") in ("qwen3_5", "qwen3_5_text") or bool(c.get("mhc"))))' "$selected_config")
if [[ "$selected_fp8" == true || "$model_runtime" == 1 ]]; then
    if [[ ! -d "$EXPERIMENT_RUNTIME" ]]; then
        printf '%s\n' "Missing experimental runtime: $EXPERIMENT_RUNTIME" >&2
        exit 2
    fi
    if [[ -d "$EXTRA_KERNELS_RUNTIME" ]]; then
        export PYTHONPATH="$EXTRA_KERNELS_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
    fi
    export PYTHONPATH="$EXPERIMENT_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -d "$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages" ]]; then
        export PYTHONPATH="$EXTRA_KERNELS_RUNTIME/nvidia_cutlass_dsl/python_packages:$PYTHONPATH"
    fi
    if [[ "$selected_fp8" == true && -d "$TORCHAO_RUNTIME" ]]; then
        export PYTHONPATH="$TORCHAO_RUNTIME:$PYTHONPATH"
    fi
fi
if [[ "$FLASH_QLA" == true ]]; then
    FLASH_QLA_RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-flashqla-cu128'
    [[ -d "$FLASH_QLA_RUNTIME/flash_qla" ]] || { printf '%s\n' "Missing FlashQLA overlay: $FLASH_QLA_RUNTIME" >&2; exit 2; }
    export FLA_FLASH_QLA=1
    export PYTHONPATH="$FLASH_QLA_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
fi
args=(--model-config "$MODEL_CONFIG" --lr-scheduler-config "$LR_SCHEDULER_CONFIG"
      --data "$DATA" --output-dir "$OUTPUT_DIR" --batch-size "$BATCH_SIZE"
      --seq-len "$SEQ_LEN" --num-workers "$NUM_WORKERS" --expected-shards "$EXPECTED_SHARDS" --muon-lr "$MUON_LR"
      --adam-lr "$ADAM_LR" --seed "$SEED" --stop-loss "$STOP_LOSS"
      --stop-streak "$STOP_STREAK" --keep-checkpoints "$KEEP_CHECKPOINTS")
if [[ "$SHUFFLE" == true ]]; then
    args+=(--shuffle)
elif [[ "$SHUFFLE" == false ]]; then
    args+=(--no-shuffle)
else
    printf '%s\n' 'SHUFFLE must be true or false' >&2
    exit 2
fi
if [[ "$GRADIENT_CHECKPOINTING" == true ]]; then
    args+=(--gradient-checkpointing)
elif [[ "$GRADIENT_CHECKPOINTING" == false ]]; then
    args+=(--no-gradient-checkpointing)
else
    printf '%s\n' 'GRADIENT_CHECKPOINTING must be true or false' >&2
    exit 2
fi
if [[ "$FP8" == true ]]; then
    args+=(--fp8 --fp8-loss-chunk-size "$FP8_LOSS_CHUNK_SIZE")
elif [[ "$FP8" == false ]]; then
    args+=(--no-fp8)
else
    printf '%s\n' 'FP8 must be true or false' >&2
    exit 2
fi
args+=(--fp8-backend "$FP8_BACKEND")
if [[ -n "$MAX_STEPS" ]]; then args+=(--max-steps "$MAX_STEPS"); fi
if [[ -n "$LR_CYCLE_STEPS" ]]; then args+=(--lr-cycle-steps "$LR_CYCLE_STEPS"); fi
exec torchrun --standalone --nnodes=1 --nproc-per-node="$NPROC_PER_NODE" "$ROOT/train.py" "${args[@]}" "$@"
