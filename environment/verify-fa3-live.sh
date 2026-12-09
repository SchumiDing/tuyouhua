#!/usr/bin/env bash
set -euo pipefail
count=0
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do
    if grep -q 'flash_attn_3/_C' "/proc/$pid/maps" 2>/dev/null; then
        echo "rank_process=$pid fa3_extension=loaded"
        count=$((count + 1))
    fi
done
test "$count" -eq 4
