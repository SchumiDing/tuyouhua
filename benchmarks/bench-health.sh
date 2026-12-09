#!/usr/bin/env bash
ps -eww -o pid,ppid,etime,%cpu,%mem,args | grep -E '[t]orchrun.*pretrain/train.py|[p]retrain/train.py.*max-steps|[p]txas|[c][c]1plus' | head -5
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader || true
