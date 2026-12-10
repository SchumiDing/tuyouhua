"""Full-vocabulary CE with E5M2 gradient output in both GEMM layouts."""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.nn import functional as F

from .fp8_head import scaled_mm


@triton.jit
def _store_pair(tile, dst, dst_t, row, col, rows, cols):
    valid = (row[:, None] < rows) & (col[None, :] < cols)
    packed = tile.to(dst.dtype.element_ty)
    tl.store(dst + row[:, None] * cols + col[None, :], packed, mask=valid)
    tl.store(dst_t + col[:, None] * rows + row[None, :], tl.trans(packed), mask=tl.trans(valid))


@triton.jit
def _cast_pair(x, dst, dst_t, scale, rows, cols: tl.constexpr,
               br: tl.constexpr, bc: tl.constexpr):
    row = tl.program_id(0) * br + tl.arange(0, br)
    col = tl.program_id(1) * bc + tl.arange(0, bc)
    valid = (row[:, None] < rows) & (col[None, :] < cols)
    x32 = tl.load(x + row[:, None] * cols + col[None, :], mask=valid, other=0.).to(tl.float32)
    tile = tl.minimum(448., tl.maximum(-448., x32 / tl.load(scale)))
    _store_pair(tile, dst, dst_t, row, col, rows, cols)


def quantize_pair(x):
    """Return two contiguous E4M3 tensors, shaped [M,N] and [N,M]."""
    x = x.contiguous()
    low, high = torch.aminmax(x)
    scale = torch.maximum(-low, high).float().clamp_min(1e-12) / 448.
    rows, cols = x.shape
    dst = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    dst_t = dst.new_empty(cols, rows)
    _cast_pair[(triton.cdiv(rows, 32), triton.cdiv(cols, 64))](
        x, dst, dst_t, scale, rows, cols, 32, 64)
    return dst, dst_t, scale


@triton.jit
def _cap_logits(scores, derivative, size, cap: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0)*block + tl.arange(0, block)
    x = tl.load(scores+index, mask=index<size, other=0).to(tl.float32)
    t = 2*tl.sigmoid(2*x/cap)-1
    tl.store(scores+index, cap*t, mask=index<size)
    tl.store(derivative+index, 1-t*t, mask=index<size)


@triton.jit
def _ce_stats(logits, targets, lse, losses, vocab: tl.constexpr, stride: tl.constexpr,
              block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    scores = tl.load(logits + row * stride + col, mask=col < vocab, other=-float('inf')).to(tl.float32)
    peak = tl.max(scores, axis=0)
    log_z = tl.log(tl.sum(tl.exp(scores - peak), axis=0)) + peak
    target = tl.load(targets + row)
    tl.device_assert((target >= 0) & (target < vocab), 'invalid GPT-2 target')
    target_logit = tl.load(logits + row * stride + target, mask=(target >= 0) & (target < vocab), other=float('nan'))
    tl.store(lse + row, log_z)
    tl.store(losses + row, log_z - target_logit.to(tl.float32))


@triton.jit
def _ce_grad(logits, targets, lse, dst, derivative, capped: tl.constexpr, aux_ids, aux_mix, multi: tl.constexpr, n, rows, vocab: tl.constexpr,
                  stride: tl.constexpr, gain: tl.constexpr,
                  br: tl.constexpr, bc: tl.constexpr):
    row = tl.program_id(0) * br + tl.arange(0, br)
    col = tl.program_id(1) * bc + tl.arange(0, bc)
    valid = (row[:, None] < n) & (col[None, :] < vocab)
    scores = tl.load(logits + row[:, None] * stride + col[None, :], mask=valid, other=-float('inf'))
    target = tl.load(targets + row, mask=row < n, other=-1)
    log_z = tl.load(lse + row, mask=row < n, other=0.)
    prob = tl.exp(scores.to(tl.float32) - log_z[:, None])
    grad = tl.where(valid, prob - (col[None, :] == target[:, None]).to(tl.float32), 0.)
    if multi:
        w1 = tl.load(aux_mix+row*2, mask=row<n, other=0.)[:,None]
        w2 = tl.load(aux_mix+row*2+1, mask=row<n, other=0.)[:,None]
        t1 = tl.load(aux_ids+row*2, mask=row<n, other=-1)[:,None]
        t2 = tl.load(aux_ids+row*2+1, mask=row<n, other=-1)[:,None]
        grad += (w1+w2)*(target[:,None] == col[None,:]) - w1*(t1==col[None,:]) - w2*(t2==col[None,:])
    if capped:
        grad *= tl.load(derivative + row[:, None]*stride + col[None, :], mask=valid, other=0).to(tl.float32)
    inside = (row[:, None] < rows) & (col[None, :] < stride)
    tl.store(dst + row[:, None] * stride + col[None, :], grad * gain, mask=inside)


# Unreduced CE has |dL/dlogit| <= 1. Power-of-two scaling fits E5M2
# and preserves small non-target probabilities without an amax reduction.
GRAD_GAIN = 32768.


@lru_cache
def _transpose_gradient():
    try:
        from .transpose import transpose_fp8
    except ImportError:
        return lambda tensor: tensor.T.contiguous()
    return transpose_fp8


def ce_grad_pair(logits, targets, vocab, derivative=None, aux_ids=None, aux_mix=None, *, block_scale=False):
    rows, stride = logits.shape
    n = targets.numel()
    losses = logits.new_empty(n, dtype=torch.float32)
    lse = torch.empty_like(losses)
    grad = logits.new_empty((rows, stride), dtype=torch.bfloat16 if block_scale else torch.float8_e5m2)
    _ce_stats[(n,)](logits, targets, lse, losses, vocab, stride,
                    triton.next_power_of_2(vocab), num_warps=16)
    _ce_grad[(triton.cdiv(rows, 32), triton.cdiv(stride, 64))](
        logits, targets, lse, grad, derivative, derivative is not None, aux_ids, aux_mix,
        aux_ids is not None, n, rows, vocab, stride, 1.0 if block_scale else GRAD_GAIN, 32, 64)
    grad_t = None if block_scale else _transpose_gradient()(grad)
    return losses, grad, grad_t


class FusedHeadLoss(torch.autograd.Function):
    """Compute the sum and its two derivatives chunkwise; chain the outer scalar in backward."""
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk, bias=None, copy_ids=None, bonuses=None, cap=0.,
                aux_ids=None, aux_mix=None, primary_parts=None, block_scale=False):
        vocab, width = weight.shape
        if block_scale:
            from .. import fp8_block128_deepgemm as block
            w8, wt8, sw, _, _, swt = block.quantize(weight)
            dw = torch.zeros_like(weight)
        else:
            padded = F.pad(weight.bfloat16(), (0, 0, 0, (-vocab) % 16))
            w8, wt8, sw = quantize_pair(padded)
            dw = padded.new_zeros(padded.shape, dtype=torch.float32)
            sg = torch.full_like(sw, 1. / GRAD_GAIN)
        dh = torch.empty_like(hidden)
        db = torch.empty_like(bonuses) if bonuses is not None else None
        sums = []
        for start in range(0, hidden.size(0), chunk):
            h = hidden[start:start + chunk].bfloat16()
            n = h.size(0)
            if block_scale:
                h8, ht8, _, sh_rows, sh_cols, _ = block.quantize(h)
                logits = block._mm(h8, w8, sh_rows, sw, torch.bfloat16)
            else:
                if n % 16:
                    h = F.pad(h, (0, 0, 0, (-n) % 16))
                h8, ht8, sh = quantize_pair(h)
                logits = scaled_mm(h8, w8.T, sh, sw)
            derivative = None
            if cap:
                derivative = torch.empty_like(logits)
                _cap_logits[(triton.cdiv(logits.numel(), 1024),)](logits, derivative, logits.numel(), cap, 1024)
            if bias is not None:
                if bias.numel() < logits.size(1):
                    bias = F.pad(bias, (0, logits.size(1) - bias.numel()))
                logits = (logits + bias.to(logits.dtype))
            if bonuses is not None:
                columns = copy_ids[start:start+n]
                logits[:n].scatter_add_(1, columns, bonuses[start:start+n].to(logits.dtype))
            ids2 = None if aux_ids is None else aux_ids[start:start+n]
            weights2 = None if aux_mix is None else aux_mix[start:start+n]
            losses, g8, gt8 = ce_grad_pair(logits, targets[start:start + n], vocab, derivative, ids2, weights2,
                                            block_scale=block_scale)
            if bonuses is not None:
                # Reconstruct log Z from CE and the true class score.
                target = targets[start:start+n, None]
                lse = losses[:, None] + logits[:n].gather(1, target).float()
                prob = (logits[:n].gather(1, columns).float() - lse).exp()
                db[start:start+n] = prob - columns.eq(target).float()
            if primary_parts is not None:
                primary_parts.append(losses.sum().detach())
            if ids2 is not None:
                hard = targets[start:start+n, None]
                score0 = logits[:n].gather(1,hard).float()
                scores2 = logits[:n].gather(1,ids2).float()
                losses = losses + ((score0-scores2)*weights2).sum(1)
                if bonuses is not None:
                    delta = weights2.sum(1,keepdim=True)*columns.eq(hard).float()
                    for j in range(2):
                        delta -= weights2[:,j:j+1] * columns.eq(ids2[:,j:j+1]).float()
                    db[start:start+n] += delta
            sums.append(losses.sum())
            if block_scale:
                g, gt, _, sg_rows, sg_cols, _ = block.quantize(g8)
                dh[start:start + n] = block._mm(g, wt8, sg_rows, swt, torch.bfloat16)[:n, :width]
                dw.add_(block.weight_gradient(gt, ht8, sg_cols, sh_cols)[:vocab, :width])
            else:
                dh[start:start + n] = scaled_mm(g8, wt8.T, sg, sw)[:n]
                dw.add_(torch._scaled_mm(gt8, ht8.T, scale_a=sg, scale_b=sh,
                                         out_dtype=torch.float32, use_fast_accum=False))
        ctx.save_for_backward(dh, dw[:vocab], db)
        return torch.stack(sums).sum()

    @staticmethod
    def backward(ctx, upstream):
        dh, dw, db = ctx.saved_tensors
        return (dh * upstream, dw * upstream, None, None, None, None,
                None if db is None else db * upstream, None, None, None, None, None)[:len(ctx.needs_input_grad)]


@triton.jit
def _eval_cap(scores, size, cap:tl.constexpr, block:tl.constexpr):
    at=tl.program_id(0)*block+tl.arange(0,block)
    x=tl.load(scores+at,mask=at<size,other=0.).to(tl.float32)
    tl.store(scores+at,cap*libdevice.tanh(x/cap),mask=at<size)


def eval_ce(hidden,weight,targets,vocab,cap,copy_ids,bonuses):
    scores=F.linear(hidden.bfloat16(),weight)
    rows,stride=scores.shape
    if cap:
        _eval_cap[(triton.cdiv(scores.numel(),1024),)](scores,scores.numel(),cap,1024)
    if copy_ids is not None:
        scores.scatter_add_(1,copy_ids,bonuses.to(scores.dtype))
    losses=scores.new_empty(rows,dtype=torch.float32)
    lse=torch.empty_like(losses)
    _ce_stats[(rows,)](scores,targets,lse,losses,vocab,stride,triton.next_power_of_2(vocab),num_warps=16)
    return losses.sum()
