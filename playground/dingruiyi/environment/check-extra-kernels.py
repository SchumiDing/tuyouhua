"""Run when the H200 is idle; this is not part of the training timing."""
import torch

assert torch.cuda.get_device_capability() == (9, 0), 'This check requires Hopper'
torch.manual_seed(0)

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Format
from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

assert FP8GlobalStateManager.is_fp8_available()[0]
linear = te.Linear(128, 256, bias=False, params_dtype=torch.float32, device='cuda')
x = torch.randn((128, 128), device='cuda', dtype=torch.bfloat16, requires_grad=True)
with torch.autocast('cuda', dtype=torch.bfloat16), te.fp8_autocast(
    enabled=True, fp8_recipe=DelayedScaling(fp8_format=Format.HYBRID)
):
    linear(x).float().square().mean().backward()
assert linear.weight.dtype == torch.float32 and torch.isfinite(linear.weight.grad).all()
print('transformer_engine_fp8_forward_backward=pass', flush=True)

import flashinfer

a = torch.randn((1, 128, 128), device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn)
b = torch.randn((1, 128, 128), device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(-2, -1)
scale = torch.ones((), device='cuda', dtype=torch.float32)
out = flashinfer.bmm_fp8(a, b, scale, scale, torch.bfloat16, backend='cublas')
error = (out.float() - a.float() @ b.float()).abs().max().item()
assert error < 1.0, error
print(f'flashinfer_fp8_bmm=pass max_abs_error={error:.6f}', flush=True)

import deep_gemm
from deep_gemm.utils import per_block_cast_to_fp8, per_token_cast_to_fp8

a = torch.randn((128, 512), device='cuda', dtype=torch.bfloat16)
b = torch.randn((256, 512), device='cuda', dtype=torch.bfloat16)
a8, a_scale = per_token_cast_to_fp8(a, use_ue8m0=False)
b8, b_scale = per_block_cast_to_fp8(b, use_ue8m0=False)
out = torch.empty((128, 256), device='cuda', dtype=torch.bfloat16)
deep_gemm.fp8_gemm_nt((a8, a_scale), (b8, b_scale), out, disable_ue8m0_cast=True)
a_ref = (a8.float().reshape(128, 4, 128) * a_scale[..., None]).reshape(128, 512)
b_ref = (b8.float().reshape(2, 128, 4, 128) * b_scale[:, None, :, None]).reshape(256, 512)
reference = a_ref @ b_ref.T
relative_error = (out.float() - reference).norm() / reference.norm()
assert relative_error.item() < 0.01, relative_error.item()
print(f'deepgemm_fp8_gemm=pass relative_error={relative_error.item():.6f}', flush=True)
