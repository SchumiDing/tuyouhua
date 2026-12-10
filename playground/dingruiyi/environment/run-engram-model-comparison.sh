#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BENCHMARK_DIR="${BENCHMARK_OUTPUT_DIR:-$(<"$ROOT/playground/dingruiyi/benchmarks/latest-model-benchmark.txt")}"
OUT="$BENCHMARK_DIR/engram-8l-2b"
mkdir -p "$OUT"
status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT/supervisor.log"
}
status waiting_for_fp8_comparison
exec 9>"$BENCHMARK_DIR/supervisor.lock"
flock 9
python3 - "$BENCHMARK_DIR/summary.json" <<'PY'
import json, sys
rows = {row['run']: row for row in json.load(open(sys.argv[1]))}
for name in ('qwen3_fp8', 'qwen35_fp8', 'qwen3_mhc_fp8', 'qwen35_mhc_fp8'):
    assert rows[name]['steps'] == 25 and rows[name]['status'] == 'success', rows[name]
PY
source /opt/qwen-pretrain/activate.sh
RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime'
export PYTHONPATH="$ROOT:$RUNTIME/qwen35-mhc-fp8-cu128"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
ulimit -c 0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"
status validating_lookup
python "$ROOT/playground/dingruiyi/environment/test-engram.py" > "$OUT/lookup-check.log" 2>&1
failed=0
for model in qwen3 qwen35; do
    run="$OUT/${model}_8l_engram_bf16"
    if [[ -f "$run/exit_code.txt" && $(<"$run/exit_code.txt") == 0 ]] && \
       [[ $(grep -c '^step=' "$run/train.log") == 25 ]]; then
        continue
    fi
    if [[ -d "$run" ]]; then
        mkdir -p "$OUT/history"
        mv "$run" "$OUT/history/${model}-$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    mkdir "$run"
    cp "$ROOT/model/${model}_8l_engram2b.json" "$run/model.json"
    cp "$BENCHMARK_DIR/configs/cosine.json" "$run/cosine.json"
    printf '%s\n' "$PYTORCH_ALLOC_CONF" > "$run/allocator.txt"
    sha256sum "$run/model.json" "$run/cosine.json" "$ROOT/train.py" "$ROOT/data.py" \
        "$ROOT/model/"*.py "$ROOT/model/kernel/engram_ops.py" > "$run/source-sha256.txt"
    status running "$model"
    rc=0
    torchrun --standalone --nnodes=1 --nproc-per-node=1 "$ROOT/train.py" \
        --model-config "$run/model.json" --lr-scheduler-config "$run/cosine.json" \
        --data '/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin' \
        --output-dir "$run/checkpoints" --batch-size 512 --seq-len 1024 --num-workers 8 --expected-shards 103 \
        --seed 42 --shuffle --gradient-checkpointing --max-steps 25 --stop-streak 26 \
        --no-checkpoint --step-timing --no-fp8 > "$run/train.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$run/exit_code.txt"
    status finished "$model" "exit_code=$rc"
    if [[ "$rc" != 0 ]]; then failed=1; fi
done
PYTHONPATH="$RUNTIME/qwen35-plot:$PYTHONPATH" \
    python "$ROOT/playground/dingruiyi/environment/plot-model-benchmarks.py" "$OUT"
if [[ "$failed" == 0 ]]; then status completed; else status incomplete; fi
exit "$failed"
