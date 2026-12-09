#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BENCHMARK_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
PROFILE_DIR="${FP8_PROFILE_OUTPUT_DIR:-$BENCHMARK_DIR/fp8-profile}"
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
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
ulimit -c 0
python "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" --check || { write_status instrumentation_invalid; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$PROFILE_DIR/gpu.txt"
sha256sum "$ROOT/train.py" "$ROOT/fp8.py" "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" > "$PROFILE_DIR/source-sha256.txt"
failed=0
for mode in fp8_native bf16_native; do
    run="$PROFILE_DIR/$mode"
    if [[ -f "$run/exit_code.txt" && $(<"$run/exit_code.txt") == 0 && -f "$run/operators.json" ]] && \
       [[ $(grep -c '^step=' "$run/train.log" || true) -ge 5 ]]; then
        continue
    fi
    if [[ -d "$run" ]]; then
        mkdir -p "$PROFILE_DIR/history"
        mv "$run" "$PROFILE_DIR/history/$mode-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    mkdir -p "$run"
    write_status running "$mode"
    args=(--model-config "$ROOT/model/config.json" --lr-scheduler-config "$ROOT/lr_scheduler/cosine.json"
          --data '/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
          --output-dir "$run/checkpoints" --batch-size 512 --seq-len 1024 --num-workers 8 --expected-shards 103
          --seed 42 --shuffle --gradient-checkpointing --max-steps 5 --stop-streak 6 --no-checkpoint
          --step-timing --profile-step 4 --profile-output "$run" --fp8-loss-chunk-size 8192)
    case "$mode" in
        fp8_native) args+=(--fp8) ;;
        bf16_native) args+=(--no-fp8) ;;
    esac
    torchrun --standalone --nnodes=1 --nproc-per-node=1 "$ROOT/playground/dingruiyi/environment/profile-fp8-train.py" "${args[@]}" \
        > "$run/train.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$run/exit_code.txt"
    python "$ROOT/playground/dingruiyi/environment/summarize-fp8-profile.py" "$PROFILE_DIR" > "$PROFILE_DIR/comparison.txt" 2>&1
    if [[ "$rc" != 0 ]]; then failed=1; fi
done
if [[ "$failed" == 0 ]]; then write_status completed; else write_status incomplete; fi
exit "$failed"
