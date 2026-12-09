#!/usr/bin/env bash
set -euo pipefail
root=/inspire/hdd/project/convex-and-nonlinear-optimization/260108540212/pretrain
pid=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -n | head -1)
test -n "$pid"
tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'train.py'
setsid python3 -u "$root/environment/watch_checkpoints.py" "$pid" >> "$root/environment/retention.log" 2>&1 < /dev/null &
echo "retention_watcher=$! training_rank_pid=$pid"
