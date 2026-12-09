"""Check fused mHC stream mixing against the original FP32 formulas."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.kernel.mhc_ops import collapse, merge

torch.manual_seed(8)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.bfloat16 if device == 'cuda' else torch.float32
base = [torch.randn((2, 19, 4, 128), device=device, dtype=dtype),
        torch.randn((2, 19, 128), device=device, dtype=dtype),
        torch.randn((2, 19, 4), device=device),
        torch.randn((2, 19, 4, 4), device=device),
        torch.randn((2, 19, 4), device=device)]
inputs = [[v.detach().clone().requires_grad_() for v in base] for _ in range(2)]
outputs = []
for idx, (residual, output, post, mix, pre) in enumerate(inputs):
    if idx == 0:
        a = (pre.unsqueeze(-1) * residual.float()).sum(-2).to(residual.dtype)
        b = (torch.matmul(mix.transpose(-1, -2), residual.float()) +
             post.unsqueeze(-1) * output.float().unsqueeze(-2)).to(residual.dtype)
    else:
        a, b = collapse(pre, residual), merge(residual, output, post, mix)
    (a.float().square().mean() + b.float().square().mean()).backward()
    outputs.append((a.detach(), b.detach()))
for reference, actual in zip(outputs[0], outputs[1]):
    torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)
for reference, actual in zip(*inputs):
    torch.testing.assert_close(actual.grad, reference.grad, rtol=3e-2, atol=3e-4)
print(f'mhc_stream_mixing_output_and_gradients=pass device={device}', flush=True)
