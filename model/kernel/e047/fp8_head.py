"""Tensorwise FP8 GEMMs for the temporary, aligned training head (BF16 output)."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _cast(x, out, scale, n, limit: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(x + i, mask=i < n, other=0).to(tl.float32) / tl.load(scale)
    tl.store(out + i, tl.maximum(-limit, tl.minimum(limit, value)), mask=i < n)


@torch.no_grad()
def quantize(x, dtype):
    x = x.contiguous()
    low, high = torch.aminmax(x)
    limit = torch.finfo(dtype).max
    scale = torch.maximum(-low, high).float().clamp_min(1e-12) / limit
    out = torch.empty_like(x, dtype=dtype)
    _cast[(triton.cdiv(x.numel(), 1024),)](x, out, scale, x.numel(), limit, 1024)
    return out, scale


def scaled_mm(a, b, sa, sb):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16,
                            use_fast_accum=False)


class FP8Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, w8, w8_col, sw):
        # The last CE chunk can have fewer than 16 rows.
        pad = (-hidden.size(0)) % 16
        h = F.pad(hidden, (0, 0, 0, pad)) if pad else hidden
        h8, sh = quantize(h, torch.float8_e4m3fn)
        ctx.save_for_backward(h8, sh, w8_col, sw)
        ctx.rows = hidden.size(0)
        return scaled_mm(h8, w8.T, sh, sw)[:ctx.rows]

    @staticmethod
    def backward(ctx, grad):
        h8, sh, w8_col, sw = ctx.saved_tensors
        pad = h8.size(0) - ctx.rows
        grad = F.pad(grad, (0, 0, 0, pad)) if pad else grad
        g8, sg = quantize(grad, torch.float8_e5m2)
        dh = scaled_mm(g8, w8_col, sg, sw)[:ctx.rows]
        dw = scaled_mm(g8.T.contiguous(), h8.T.contiguous().T, sg, sh)
        return dh, dw, None, None, None
