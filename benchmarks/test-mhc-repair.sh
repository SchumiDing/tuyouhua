#!/usr/bin/env bash
set -euo pipefail
source /opt/qwen-pretrain/activate.sh
export PYTHONPATH=/inspire/hdd/global_user/260108540212/pretrain/runtime/qwen35-mhc-fp8-cu128
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python /inspire/hdd/project/convex-and-nonlinear-optimization/260108540212/pretrain/environment/test-mhc-ops.py
CUDA_VISIBLE_DEVICES='' python /inspire/hdd/project/convex-and-nonlinear-optimization/260108540212/pretrain/environment/test-mhc-checkpoint.py
