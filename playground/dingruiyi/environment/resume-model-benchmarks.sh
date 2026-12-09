#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUTPUT_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
export BENCHMARK_OUTPUT_DIR="$OUTPUT_DIR"
status="$OUTPUT_DIR/supervisor-status.json"
log="$OUTPUT_DIR/supervisor.log"
write_status() {
    python3 - "$status" "$1" "$2" "${3:-}" "${4:-}" <<'PY'
import datetime,json,os,sys
path,stage,attempt,extras,torchao=sys.argv[1:]
data={'stage':stage,'attempt':int(attempt),'extra_kernels_exit':extras or None,
      'torchao015_exit':torchao or None,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
tmp=path+'.tmp'; open(tmp,'w').write(json.dumps(data,indent=2)+'\n'); os.replace(tmp,path)
PY
}
exec 9>"$OUTPUT_DIR/supervisor.lock"
flock -n 9 || { echo 'benchmark supervisor already running' >&2; exit 1; }
complete=false
for attempt in 1 2 3; do
    case "$attempt" in
        1) export MHC_CHECKPOINT_GROUP_SIZE=4 FP8_LOSS_CHUNK_SIZE=8192 ;;
        2) export MHC_CHECKPOINT_GROUP_SIZE=8 FP8_LOSS_CHUNK_SIZE=4096 ;;
        3) export MHC_CHECKPOINT_GROUP_SIZE=2 FP8_LOSS_CHUNK_SIZE=2048 ;;
    esac
    write_status running "$attempt"
    printf 'attempt=%s mhc_checkpoint_group_size=%s fp8_loss_chunk_size=%s\n' \
        "$attempt" "$MHC_CHECKPOINT_GROUP_SIZE" "$FP8_LOSS_CHUNK_SIZE" | tee -a "$log"
    bash "$ROOT/playground/dingruiyi/environment/run-model-benchmarks.sh" >> "$log" 2>&1
    rc=$?
    if [[ "$rc" == 0 ]]; then complete=true; break; fi
    printf 'attempt=%s incomplete exit_code=%s; completed runs will be reused\n' "$attempt" "$rc" | tee -a "$log"
done
write_status kernel_checks "$attempt"
source /opt/qwen-pretrain/activate.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export DG_JIT_CACHE_DIR=/tmp/qwen35-deepgemm-check
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128:/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-fp8-extras-cu128'
python "$ROOT/playground/dingruiyi/environment/check-extra-kernels.py" > "$OUTPUT_DIR/extra-kernels-h200.log" 2>&1
extra_rc=$?
printf '%s\n' "$extra_rc" > "$OUTPUT_DIR/extra-kernels-h200.exit"
export PYTHONPATH='/inspire/hdd/global_user/260108540212/pretrain/runtime/torchao015-cu128:/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'
python "$ROOT/playground/dingruiyi/environment/test-torchao015-gpu.py" > "$OUTPUT_DIR/torchao015-h200.log" 2>&1
torchao_rc=$?
printf '%s\n' "$torchao_rc" > "$OUTPUT_DIR/torchao015-h200.exit"
if [[ "$complete" == true ]]; then stage=completed; else stage=incomplete; fi
write_status "$stage" "$attempt" "$extra_rc" "$torchao_rc"
printf 'supervisor_%s extra_kernels_exit=%s torchao015_exit=%s\n' "$stage" "$extra_rc" "$torchao_rc" | tee -a "$log"
[[ "$complete" == true ]]
