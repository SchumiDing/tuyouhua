#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUNTIME='/opt/qwen-pretrain/experimental-overlay'
PLOT_RUNTIME='/opt/qwen-pretrain/plot-overlay'
if [[ ! -d "$RUNTIME" ]]; then RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128'; fi
if [[ ! -d "$PLOT_RUNTIME" ]]; then PLOT_RUNTIME='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-plot'; fi
DATA='/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
OUTPUT_BASE="$ROOT/playground/dingruiyi/benchmarks"
BATCH_SIZE=512
SEQ_LEN=1024
STEPS=25
NUM_WORKERS=8
SEED=42
EXPECTED_SHARDS=103

source /opt/qwen-pretrain/activate.sh
export PYTHONPATH="$RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:True
ulimit -c 0
mkdir -p "$OUTPUT_BASE"
if [[ -n "${BENCHMARK_OUTPUT_DIR:-}" ]]; then
    OUTPUT_DIR="$BENCHMARK_OUTPUT_DIR"
    [[ -d "$OUTPUT_DIR" ]] || { echo "Benchmark directory does not exist: $OUTPUT_DIR" >&2; exit 1; }
else
    OUTPUT_DIR="$OUTPUT_BASE/linear-fp8-mhc-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir "$OUTPUT_DIR"
fi
printf '%s\n' "$OUTPUT_DIR" > "$OUTPUT_BASE/latest-model-benchmark.txt"
printf 'output=%s batch=%s seq_len=%s steps=%s workers=%s seed=%s checkpoints=disabled allocator=expandable_segments\n' \
    "$OUTPUT_DIR" "$BATCH_SIZE" "$SEQ_LEN" "$STEPS" "$NUM_WORKERS" "$SEED" | tee -a "$OUTPUT_DIR/benchmark.log"
models=(config.json qwen35.json qwen3_mhc.json qwen35_mhc.json)
names=(qwen3 qwen35 qwen3_mhc qwen35_mhc)
precisions=(bf16 fp8)
config_dir="$ROOT/model"
lr_config="$ROOT/lr_scheduler/cosine.json"
if [[ "${BENCHMARK_FP8_ONLY:-0}" == 1 ]]; then
    exec 9>"$OUTPUT_DIR/supervisor.lock"
    flock 9
    precisions=(fp8)
    config_dir="$OUTPUT_DIR/configs"
    lr_config="$config_dir/cosine.json"
    extras='/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-fp8-extras-cu128'
    export PYTHONPATH="$extras/nvidia_cutlass_dsl/python_packages:$extras:$PYTHONPATH"
    export DG_JIT_CACHE_DIR=/tmp/pretrain-deepgemm128
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUTPUT_DIR/fp8-rerun-gpu.txt"
    [[ $(grep -c 'NVIDIA H200' "$OUTPUT_DIR/fp8-rerun-gpu.txt") == 1 ]]
    for config in "${models[@]}" cosine.json; do [[ -f "$config_dir/$config" ]]; done
    if [[ "${BENCHMARK_RESET_FP8:-0}" == 1 ]]; then
        [[ $(realpath "$OUTPUT_DIR") == "$OUTPUT_BASE"/linear-fp8-mhc-* ]]
        for model in "${names[@]}"; do
            rm -rf -- "$OUTPUT_DIR/${model}_fp8" "$OUTPUT_DIR/history/${model}_fp8-"*
        done
        PYTHONPATH="$PLOT_RUNTIME:$PYTHONPATH" \
            python "$ROOT/playground/dingruiyi/environment/plot-model-benchmarks.py" "$OUTPUT_DIR"
    fi
else
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUTPUT_DIR/gpu.txt"
fi
for i in "${!models[@]}"; do
    for precision in "${precisions[@]}"; do
        run="${names[$i]}_${precision}"
        if [[ -f "$OUTPUT_DIR/$run/train.log" ]] && \
           [[ $(grep -c '^step=' "$OUTPUT_DIR/$run/train.log" || true) -ge "$STEPS" ]] && \
           { [[ -f "$OUTPUT_DIR/$run/user-stopped-after-target.txt" ]] || \
             [[ -f "$OUTPUT_DIR/$run/exit_code.txt" && $(<"$OUTPUT_DIR/$run/exit_code.txt") == 0 ]]; }; then
            echo "reusing first $STEPS steps of $run" | tee -a "$OUTPUT_DIR/benchmark.log"
            continue
        fi
        if [[ -d "$OUTPUT_DIR/$run" ]]; then
            mkdir -p "$OUTPUT_DIR/history"
            mv "$OUTPUT_DIR/$run" "$OUTPUT_DIR/history/$run-$(date -u +%Y%m%dT%H%M%SZ)"
        fi
        echo "starting $run" | tee -a "$OUTPUT_DIR/benchmark.log"
        args=(--model-config "$config_dir/${models[$i]}" --lr-scheduler-config "$lr_config"
              --data "$DATA" --output-dir "$OUTPUT_DIR/$run/checkpoints" --batch-size "$BATCH_SIZE"
              --seq-len "$SEQ_LEN" --num-workers "$NUM_WORKERS" --expected-shards "$EXPECTED_SHARDS"
              --seed "$SEED" --shuffle --gradient-checkpointing --max-steps "$STEPS" --stop-streak "$((STEPS + 1))"
              --no-checkpoint --step-timing)
        if [[ "${names[$i]}" == *_mhc ]]; then
            args+=(--mhc-checkpoint-group-size "${MHC_CHECKPOINT_GROUP_SIZE:-4}")
        fi
        if [[ "$precision" == fp8 ]]; then
            args+=(--fp8 --fp8-loss-chunk-size "${FP8_LOSS_CHUNK_SIZE:-8192}")
            if [[ "${BENCHMARK_FP8_ONLY:-0}" == 1 ]]; then
                backend=deepgemm-block128
                if [[ "${names[$i]}" == qwen3 ]]; then backend=deepgemm-block128-fast; fi
                args+=(--fp8-backend "$backend")
            fi
        else
            args+=(--no-fp8)
        fi
        mkdir "$OUTPUT_DIR/$run"
        printf '%s\n' "$PYTORCH_ALLOC_CONF" > "$OUTPUT_DIR/$run/allocator.txt"
        printf 'mhc_checkpoint_group_size=%s\nfp8_loss_chunk_size=%s\n' \
            "${MHC_CHECKPOINT_GROUP_SIZE:-4}" "${FP8_LOSS_CHUNK_SIZE:-8192}" > "$OUTPUT_DIR/$run/settings.txt"
        sha256sum "$ROOT/train.py" "$ROOT/data.py" "$ROOT/fp8.py" "$ROOT/model/kernel/"*.py "$ROOT/model/"*.py \
            "$config_dir/${models[$i]}" "$lr_config" > "$OUTPUT_DIR/$run/source-sha256.txt"
        set +e
        torchrun --standalone --nnodes=1 --nproc-per-node=1 "$ROOT/train.py" "${args[@]}" 2>&1 | tee "$OUTPUT_DIR/$run/train.log"
        rc=${PIPESTATUS[0]}
        set -e
        printf '%s\n' "$rc" > "$OUTPUT_DIR/$run/exit_code.txt"
        echo "finished $run exit_code=$rc" | tee -a "$OUTPUT_DIR/benchmark.log"
        PYTHONPATH="$PLOT_RUNTIME${PYTHONPATH:+:$PYTHONPATH}" \
            python "$ROOT/playground/dingruiyi/environment/plot-model-benchmarks.py" "$OUTPUT_DIR"
    done
done
if python - "$OUTPUT_DIR/summary.json" <<'PY'
import json,sys
runs = json.load(open(sys.argv[1]))
expected = {f'{m}_{p}' for m in ('qwen3','qwen35','qwen3_mhc','qwen35_mhc') for p in ('bf16','fp8')}
ok = {r['run'] for r in runs if r['steps'] == 25 and r['status'] in ('success','target_reached_stopped')}
raise SystemExit(0 if ok == expected else 1)
PY
then
    echo 'benchmark_finished' | tee -a "$OUTPUT_DIR/benchmark.log"
else
    echo 'benchmark_incomplete' | tee -a "$OUTPUT_DIR/benchmark.log"
    exit 1
fi
