"""Packed Q/K normalization and rotary embedding for windowed FlashAttention."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotary(qkv, cos, sin, grad, out, n: tl.constexpr, length: tl.constexpr,
            heads: tl.constexpr, dim: tl.constexpr, back: tl.constexpr, rows: tl.constexpr):
    r = tl.program_id(0) * rows + tl.arange(0, rows)
    part = tl.program_id(1)
    j = tl.arange(0, dim // 2)
    offsets = ((r // heads * 3 + part) * heads + r % heads)[:, None] * dim + j[None, :]
    mask = r[:, None] < n
    if part < 2:
        a = tl.load(qkv + offsets, mask=mask, other=0).to(tl.float32)
        b = tl.load(qkv + offsets + dim//2, mask=mask, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a*a+b*b, 1)/dim + 1e-6)[:, None]
        angle = (r // heads % length)[:, None] * (dim//2) + j[None, :]
        c = tl.load(cos+angle).to(tl.float32)
        s = tl.load(sin+angle).to(tl.float32)
        if back:
            u = tl.load(grad+offsets, mask=mask, other=0).to(tl.float32)
            v = tl.load(grad+offsets+dim//2, mask=mask, other=0).to(tl.float32)
            ga, gb = u*c+v*s, v*c-u*s
            dot = (tl.sum(ga*a+gb*b, 1)/dim)[:, None] * inv*inv
            first, second = (ga-a*dot)*inv, (gb-b*dot)*inv
        else:
            first, second = (a*c-b*s)*inv, (a*s+b*c)*inv
    else:
        if back:
            first = tl.load(grad+offsets, mask=mask, other=0).to(tl.float32)
            second = tl.load(grad+offsets+dim//2, mask=mask, other=0).to(tl.float32)
        else:
            first = tl.load(qkv+offsets, mask=mask, other=0).to(tl.float32)
            second = tl.load(qkv+offsets+dim//2, mask=mask, other=0).to(tl.float32)
    tl.store(out+offsets, first, mask=mask)
    tl.store(out+offsets+dim//2, second, mask=mask)


class PackedRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin):
        batch, length, _, heads, dim = qkv.shape
        assert qkv.is_contiguous() and dim == triton.next_power_of_2(dim)
        ctx.save_for_backward(qkv, cos, sin)
        n = batch*length*heads
        result = torch.empty_like(qkv)
        _rotary[(triton.cdiv(n, 16), 3)](qkv, cos, sin, qkv, result, n, length, heads, dim, False, 16)
        return result

    @staticmethod
    def backward(ctx, grad):
        qkv, cos, sin = ctx.saved_tensors
        batch, length, _, heads, dim = qkv.shape
        n = batch*length*heads
        result = torch.empty_like(qkv)
        _rotary[(triton.cdiv(n, 16), 3)](qkv, cos, sin, grad.contiguous(), result, n, length, heads, dim, True, 16)
        return result, None, None


@triton.jit
def _square_relu(x, g, y, n, backward: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)*block + tl.arange(0,block)
    a = tl.maximum(tl.load(x+i,mask=i<n,other=0).to(tl.float32),0.)
    if backward:
        result = 2*a*tl.load(g+i,mask=i<n,other=0).to(tl.float32)
    else:
        result = a*a
    tl.store(y+i,result,mask=i<n)


class SquaredReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        x=x.contiguous()
        y=torch.empty_like(x)
        _square_relu[(triton.cdiv(x.numel(),1024),)](x,x,y,x.numel(),False,1024)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx,g):
        (x,)=ctx.saved_tensors
        y=torch.empty_like(x)
        _square_relu[(triton.cdiv(x.numel(),1024),)](x,g.contiguous(),y,x.numel(),True,1024)
        return y
