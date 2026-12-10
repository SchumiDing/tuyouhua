import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from model.kernel.mhc_ops import project, project_bf16

torch.manual_seed(4)
for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    original = torch.randn((2, 19, 4, 128), device=device, dtype=dtype)
    weights = torch.randn((24, 512), device=device)
    a, b = original.detach().clone().requires_grad_(), original.detach().clone().requires_grad_()
    wa, wb = weights.detach().clone().requires_grad_(), weights.detach().clone().requires_grad_()
    flat = a.flatten(-2).float()
    ref = F.linear(flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6), wa)
    got = project(b, wb, 1e-6)
    (ref.square().mean()).backward(); (got.square().mean()).backward()
    torch.testing.assert_close(ref, got, rtol=2e-4, atol=2e-4)
    grad_relative_error = ((a.grad.float() - b.grad.float()).norm() / a.grad.float().norm()).item()
    assert grad_relative_error < (0.01 if dtype == torch.bfloat16 else 1e-5), grad_relative_error
    torch.testing.assert_close(wa.grad, wb.grad, rtol=2e-4, atol=2e-4)
    print('mhc_projection_equivalence=pass',device,'gradient_relative_error',grad_relative_error,flush=True)
    fast_inputs = original.detach().clone().requires_grad_()
    fast_weights = weights.detach().clone().requires_grad_()
    fast = project_bf16(fast_inputs, fast_weights, 1e-6)
    fast.square().mean().backward()
    for actual, expected in ((fast, ref), (fast_inputs.grad, a.grad), (fast_weights.grad, wa.grad)):
        relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert relative_error < (0.02 if dtype == torch.bfloat16 else 1e-5), relative_error.item()
    print(f'mhc_bf16_projection_forward_backward=pass {device}', flush=True)
