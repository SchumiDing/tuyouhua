#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source /opt/qwen-pretrain/activate.sh
python "$root/environment/test_lr_scheduler.py"
python "$root/environment/test_data.py"
python "$root/environment/test_fused_loss.py"
exec bash "$root/train.sh"
wo me