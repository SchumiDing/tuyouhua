#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BENCHMARK_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
PROFILE_DIR="${FP8_PROFILE_OUTPUT_DIR:-$BENCHMARK_DIR/fp8-profile}"
FP8_PROFILE_BACKEND="${FP8_PROFILE_BACKEND:-torchao}"
MODEL_CONFIG="${FP8_PROFILE_MODEL_CONFIG:-$ROOT/model/config.json}"
STEPS="${FP8_PROFILE_STEPS:-5}"
if [[ -z "${FP8_PROFILE_OUTPUT_DIR:-}" ]]; then
    case "$FP8_PROFILE_BACKEND" in
        deepgemm-block128) PROFILE_DIR="$BENCHMARK_DIR/fp8-block128/e2e" ;;
        deepgemm-block128-fused) PROFILE_DIR="$BENCHMARK_DIR/fp8-block128/e2e-fused" ;;
        deepgemm-block128-fast) PROFILE_DIR="$BENCHMARK_DIR/fp8-block128/e2e-fast" ;;
    esac
fi
mkdir -p "$PROFILE_DIR"
write_status() {
    python3 - "$PROFILE_DIR/status.json" "$1" "${2:-}" <<'PY'
import datetime,json,os,sys
path,stage,run=sys.argv[1:]
data={'stage':stage,'run':run or None,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
tmp=path+'.tmp'; open(tmp,'w').write(json.dumps(data,indent=2)+'\n'); os.replace(tmp,path)
PY
}
write_status waiting_for_h200
exec 9>"$BENCHMARK_DIR/supervisor.lock"
flock 9
if ! python3 - "$BENCHMARK_DIR/supervisor-status.json" <<'PY'
import json,sys
status=json.load(open(sys.argv[1]))
assert status.get('stage') in ('completed','incomplete'), status
PY
then
    write_status benchmark_not_finished
    exit 1
fi
source /opt/qwen-pretrain/activate.sh
RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime'
export PYTHONPATH="$RUNTIME/qwen35-mhc-fp8-cu128"
if [[ "$FP8_PROFILE_BACKEND" == deepgemm-block128* ]]; then
    EXTRAS="$RUNTIME/qwen35-fp8-extras-cu128"
    export PYTHONPATH="$EXTRAS/nvidia_cutlass_dsl/python_packages:$EXTRAS:$PYTHONPATH"
    export DG_JIT_CACHE_DIR=/tmp/pretrain-deepgemm128
fi
if [[ "${FP8_PROFILE_FLASH_QLA:-0}" == 1 ]]; then
    export PYTHONPATH="$RUNTIME/qwen35-flashqla-cu128:$PYTHONPATH"
    python -c 'import flash_qla, tilelang' || { write_status flash_qla_runtime_invalid; exit 1; }
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
ulimit -c 0
python "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" --check || { write_status instrumentation_invalid; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$PROFILE_DIR/gpu.txt"
sha256sum "$ROOT/train.py" "$ROOT/fp8.py" "$ROOT/model/kernel/fp8_block128_deepgemm.py" \
    "$ROOT/model/kernel/qwen3_bf16.py" "$ROOT/model/kernel/qwen3_rope.py" "$ROOT/model/kernel/fp8_head.py" \
    "$ROOT/model/mhc.py" "$ROOT/model/kernel/mhc_ops.py" "$ROOT/model/engram_model.py" "$ROOT/model/kernel/engram_ops.py" \
    "$MODEL_CONFIG" "$ROOT/lr_scheduler/cosine.json" \
    "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" > "$PROFILE_DIR/source-sha256.txt"
failed=0
IFS=, read -r -a modes <<< "${FP8_PROFILE_MODES:-fp8_native,bf16_native}"
for mode in "${modes[@]}"; do
    run="$PROFILE_DIR/$mode"
    if [[ -f "$run/exit_code.txt" && $(<"$run/exit_code.txt") == 0 && -f "$run/operators.json" ]] && \
       [[ $(grep -c '^step=' "$run/train.log" || true) -eq "$STEPS" ]]; then
        continue
    fi
    if [[ -d "$run" ]]; then
        mkdir -p "$PROFILE_DIR/history"
        mv "$run" "$PROFILE_DIR/history/$mode-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    mkdir -p "$run"
    write_status running "$mode"
    args=(--model-config "$MODEL_CONFIG" --lr-scheduler-config "$ROOT/lr_scheduler/cosine.json"
          --data '/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
          --output-dir "$run/checkpoints" --batch-size 512 --seq-len 1024 --num-workers 8 --expected-shards 103
          --seed 42 --shuffle --gradient-checkpointing --max-steps "$STEPS" --stop-streak "$((STEPS + 1))" --no-checkpoint
          --step-timing --profile-step 4 --profile-output "$run"
          --fp8-loss-chunk-size "${FP8_PROFILE_LOSS_CHUNK_SIZE:-8192}"
          --uncheckpointed-tail-layers "${FP8_PROFILE_UNCHECKPOINTED_TAIL_LAYERS:-0}")
    case "$mode" in
        fp8_native)
            args+=(--fp8 --fp8-backend "$FP8_PROFILE_BACKEND")
            if [[ "${FP8_PROFILE_FUSED_LOSS:-0}" == 1 ]]; then args+=(--fp8-fused-loss); fi
            if [[ "${FP8_PROFILE_SKIP_CHECKPOINT_TRANSPOSE:-0}" == 1 ]]; then args+=(--fp8-skip-checkpoint-transpose); fi
            ;;
        bf16_native) args+=(--no-fp8) ;;
        bf16_fused_backbone) args+=(--no-fp8 --fused-backbone) ;;
        *) write_status invalid_mode "$mode"; exit 1 ;;
    esac
    if [[ "${FP8_PROFILE_MHC_BF16_PROJECTION:-0}" == 1 ]]; then args+=(--mhc-bf16-projection); fi
    if [[ "${FP8_PROFILE_MHC_CHECKPOINT_BLOCKS_ONLY:-0}" == 1 ]]; then args+=(--mhc-checkpoint-blocks-only); fi
    if [[ "${FP8_PROFILE_SINGLE_GPU_NO_DDP:-0}" == 1 ]]; then args+=(--single-gpu-no-ddp); fi
    if [[ "${FP8_PROFILE_FUSED_ADAMW:-0}" == 1 ]]; then args+=(--fused-adamw); fi
    if [[ -n "${FP8_PROFILE_MUON_LR:-}" ]]; then args+=(--muon-lr "$FP8_PROFILE_MUON_LR"); fi
    if [[ -n "${FP8_PROFILE_ADAM_LR:-}" ]]; then args+=(--adam-lr "$FP8_PROFILE_ADAM_LR"); fi
    if [[ -n "${FP8_PROFILE_LR_CYCLE_STEPS:-}" ]]; then args+=(--lr-cycle-steps "$FP8_PROFILE_LR_CYCLE_STEPS"); fi
    printf '%s\n' "${args[@]}" > "$run/args.txt"
    torchrun --standalone --nnodes=1 --nproc-per-node=1 "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" "${args[@]}" \
        > "$run/train.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$run/exit_code.txt"
    python "$ROOT/playground/dingruiyi/environment/summarize-fp8-profile.py" "$PROFILE_DIR" > "$PROFILE_DIR/comparison.txt" 2>&1
    if [[ "$rc" != 0 ]]; then failed=1; fi
done
if [[ "$failed" == 0 ]]; then write_status completed; else write_status incomplete; fi
exit "$failed"
