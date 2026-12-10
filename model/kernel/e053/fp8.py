"""128x128 block-scale FP8 matmuls for the e053 Hopper benchmark."""

import torch
from torch import Tensor

from model.kernel.fp8_block128_deepgemm import _mm, quantize, weight_gradient


@torch.library.custom_op("e053::block_linear_forward", mutates_args=())
def _linear_forward(x: Tensor, w: Tensor, relu_square: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    q, qt, _, xs, xst, _ = quantize(x, relu_square=relu_square)
    qw, qwt, ws, _, _, wst = quantize(w)
    return _mm(q, qw, xs, ws, torch.bfloat16), qt, xst, qwt, wst


@_linear_forward.register_fake
def _(x, w, relu_square):
    m, k = x.shape
    n = w.shape[0]
    return (
        x.new_empty((m, n)),
        x.new_empty((k, m), dtype=torch.float8_e4m3fn),
        x.new_empty((m // 128, k), dtype=torch.float32).T,
        w.new_empty((k, n), dtype=torch.float8_e4m3fn),
        w.new_empty((k // 128, n // 128), dtype=torch.float32),
    )


@torch.library.custom_op("e053::block_linear_backward", mutates_args=())
def _linear_backward(grad: Tensor, xt: Tensor, xst: Tensor, wt: Tensor, wst: Tensor) -> tuple[Tensor, Tensor]:
    g, gt, _, gs, gst, _ = quantize(grad.contiguous())
    dx = _mm(g, wt, gs, wst, torch.bfloat16)
    dw = weight_gradient(gt, xt, gst, xst)
    return dx, dw.to(torch.bfloat16)


@_linear_backward.register_fake
def _(grad, xt, xst, wt, wst):
    return grad.new_empty((grad.shape[0], xt.shape[0])), grad.new_empty((grad.shape[1], xt.shape[0]))


def _setup(ctx, inputs, output):
    x, _, ctx.relu_square = inputs
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(*output[1:], x if ctx.relu_square else None)


def _backward(ctx, gradient, *unused):
    *scales, pre = ctx.saved_tensors
    dx, dw = _linear_backward(gradient, *scales)
    if pre is not None:
        # Match the BF16 rounding of the gradient through square() then relu().
        dx = torch.where(pre > 0, dx * (2 * pre), 0)
    return dx, dw, None


_linear_forward.register_autograd(_backward, setup_context=_setup)


def linear(x, weight, *, relu_square=False):
    flat = x.reshape(-1, x.shape[-1])
    output, *_ = _linear_forward(flat, weight.contiguous(), relu_square)
    return output.view(*x.shape[:-1], weight.shape[0])
