"""Measure the standalone fused lookup at the training batch and sequence size."""
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.engram import EngramLookup

assert torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(42)
config = json.loads((ROOT / 'model/engram.json').read_text())
lookup = EngramLookup(**config).cuda()
ids = torch.randint(0, 50257, (512, 1024), device='cuda')
torch.cuda.reset_peak_memory_stats()
forward_ms, backward_ms = [], []
for i in range(5):
    lookup.zero_grad(set_to_none=True)
    start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    start.record()
    outputs = lookup(ids)
    mid.record()
    gradients = tuple(torch.ones_like(x) for x in outputs)
    torch.autograd.backward(outputs, gradients)
    end.record()
    end.synchronize()
    if i >= 2:
        forward_ms.append(start.elapsed_time(mid))
        backward_ms.append(mid.elapsed_time(end))
result = {'gpu': torch.cuda.get_device_name(), 'batch_size': 512, 'sequence_length': 1024,
          'num_heads_per_order': config['num_heads'], 'head_dim': config['embedding_dim'],
          'weight_dtype': str(lookup.embedding.weight.dtype), 'warmup_iterations': 2, 'measured_iterations': 3,
          'forward_ms_median': statistics.median(forward_ms), 'backward_ms_median_including_gradient_fill': statistics.median(backward_ms),
          'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False), flush=True)
