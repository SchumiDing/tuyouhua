"""Compare whole-project torch.compile against the existing tiled mHC implementation."""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model.kernel.mhc_ops import project, project_compiled

assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(4)
small = torch.randn(2, 19, 4, 128, device='cuda', dtype=torch.bfloat16)
weight = torch.randn(24, 512, device='cuda', dtype=torch.float32)
outputs, gradients = [], []
for fn in (project, project_compiled):
    x = small.detach().clone().requires_grad_()
    w = weight.detach().clone().requires_grad_()
    y = fn(x, w, 1e-6)
    y.square().mean().backward()
    outputs.append(y.detach())
    gradients.append((x.grad.detach(), w.grad.detach()))
torch.testing.assert_close(outputs[0], outputs[1], rtol=2e-4, atol=2e-4)
relative_x = ((gradients[0][0].float() - gradients[1][0].float()).norm() /
              gradients[0][0].float().norm()).item()
relative_w = ((gradients[0][1] - gradients[1][1]).norm() / gradients[0][1].norm()).item()
assert relative_x < 0.01 and relative_w < 0.001, (relative_x, relative_w)

x = small.detach().clone().requires_grad_()
w = weight.detach().clone().requires_grad_()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
    project_compiled(x, w, 1e-6).square().mean().backward()
    torch.cuda.synchronize()
names = {event.key for event in prof.key_averages()}
assert any('CompiledFunctionBackward' in name for name in names), sorted(names)
print('small_correctness=pass compiled_backward=pass',
      'relative_x=', relative_x, 'relative_weight=', relative_w, flush=True)
del small, weight, outputs, gradients, x, w, prof
torch.cuda.empty_cache()

shape = (512, 1024, 4, 1024)
x = torch.randn(shape, device='cuda', dtype=torch.bfloat16, requires_grad=True)
w = torch.randn((24, 4096), device='cuda', dtype=torch.float32, requires_grad=True)
result = {'gpu': torch.cuda.get_device_name(), 'shape': shape, 'warmup_iterations': 1,
          'measured_iterations': 5, 'relative_input_gradient_error': relative_x,
          'relative_weight_gradient_error': relative_w, 'compiled_backward_observed': True,
          'cuda_graphs': False}
for name, fn in (('existing', project), ('fullgraph', project_compiled)):
    x.grad = w.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    forward_ms, backward_ms, wall_ms = [], [], []
    for iteration in range(6):
        x.grad = w.grad = None
        torch.cuda.synchronize()
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        wall_start = time.monotonic()
        start.record()
        out = fn(x, w, 1e-6)
        middle.record()
        out.square().mean().backward()
        end.record()
        end.synchronize()
        elapsed = (time.monotonic() - wall_start) * 1000
        if iteration:
            forward_ms.append(start.elapsed_time(middle))
            backward_ms.append(middle.elapsed_time(end))
            wall_ms.append(elapsed)
        print(name, 'iteration=', iteration, 'wall_ms=', round(elapsed, 2), flush=True)
    result[name] = {'forward_ms_median': statistics.median(forward_ms),
                    'backward_ms_median': statistics.median(backward_ms),
                    'wall_ms_median': statistics.median(wall_ms),
                    'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                    'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
    del out
    print(name, result[name], flush=True)
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
