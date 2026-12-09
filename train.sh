#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL_CONFIG="$ROOT/model/config.json"
LR_SCHEDULER_CONFIG="$ROOT/lr_scheduler/cosine.json"
DATA='/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
OUTPUT_DIR="$ROOT/checkpoints"

NPROC_PER_NODE=4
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
MAX_STEPS=''                  # Empty means train until the loss condition is met.
LR_CYCLE_STEPS=''             # Empty uses the value in LR_SCHEDULER_CONFIG.

cd "$ROOT"
if [[ -f /opt/qwen-pretrain/activate.sh ]]; then
    source /opt/qwen-pretrain/activate.sh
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
if [[ -n "$MAX_STEPS" ]]; then args+=(--max-steps "$MAX_STEPS"); fi
if [[ -n "$LR_CYCLE_STEPS" ]]; then args+=(--lr-cycle-steps "$LR_CYCLE_STEPS"); fi
exec torchrun --standalone --nnodes=1 --nproc-per-node="$NPROC_PER_NODE" "$ROOT/train.py" "${args[@]}" "$@"
