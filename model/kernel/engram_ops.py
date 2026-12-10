"""Fused GPU hashing and embedding lookup for causal 2/3-gram Engram."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bucket(ids, mask, token_map, sizes, offsets, multipliers, pad_id, rows,
            B: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
            IS0: tl.constexpr, IS1: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr,
            HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, MAP_SIZE: tl.constexpr):
    active = rows < B * T * 2 * H
    head = rows % H
    order = (rows // H) % 2
    token = rows // (2 * H)
    batch, pos = token // T, token % T
    valid = active
    prev_valid = active & (pos >= 1)
    prev2_valid = active & (pos >= 2)
    if HAS_MASK:
        valid = active & (tl.load(mask + batch * MS0 + pos * MS1, mask=active, other=0) != 0)
        prev_valid = prev_valid & (tl.load(mask + batch * MS0 + (pos - 1) * MS1,
                                          mask=prev_valid, other=0) != 0)
        prev2_valid = prev2_valid & prev_valid & (tl.load(mask + batch * MS0 + (pos - 2) * MS1,
                                                         mask=prev2_valid, other=0) != 0)
    current_raw = tl.load(ids + batch * IS0 + pos * IS1, mask=valid, other=0).to(tl.int64)
    prev_raw = tl.load(ids + batch * IS0 + (pos - 1) * IS1, mask=prev_valid, other=0).to(tl.int64)
    prev2_raw = tl.load(ids + batch * IS0 + (pos - 2) * IS1, mask=prev2_valid, other=0).to(tl.int64)
    padding = tl.load(pad_id).to(tl.int64)
    if HAS_MAP:
        pad_key = tl.load(token_map + padding).to(tl.int64)
        cur_ok = valid & (current_raw >= 0) & (current_raw < MAP_SIZE)
        p1_ok = prev_valid & (prev_raw >= 0) & (prev_raw < MAP_SIZE)
        p2_ok = prev2_valid & (prev2_raw >= 0) & (prev2_raw < MAP_SIZE)
        tl.device_assert(~valid | cur_ok, 'Engram input token out of range')
        tl.device_assert(~prev_valid | p1_ok, 'Engram input token out of range')
        tl.device_assert(~prev2_valid | p2_ok, 'Engram input token out of range')
        current_raw = tl.load(token_map + current_raw, mask=cur_ok, other=0).to(tl.int64)
        prev_raw = tl.load(token_map + prev_raw, mask=p1_ok, other=0).to(tl.int64)
        prev2_raw = tl.load(token_map + prev2_raw, mask=p2_ok, other=0).to(tl.int64)
    else:
        pad_key = padding
    current = tl.where(valid, current_raw, pad_key)
    prev = tl.where(prev_valid, prev_raw, pad_key)
    prev2 = tl.where(prev2_valid, prev2_raw, pad_key)
    m0 = tl.load(multipliers).to(tl.int64)
    m1 = tl.load(multipliers + 1).to(tl.int64)
    m2 = tl.load(multipliers + 2).to(tl.int64)
    bigram = (current * m0) ^ (prev * m1)
    trigram = bigram ^ (prev2 * m2)
    mixed = tl.where(order == 0, bigram, trigram)
    size = tl.load(sizes + order * H + head, mask=active, other=1).to(tl.int64)
    offset = tl.load(offsets + order * H + head, mask=active, other=0).to(tl.int64)
    return mixed % size, offset, active, valid


@triton.jit
def _lookup_forward(ids, mask, token_map, sizes, offsets, multipliers, pad_id, weight, output,
                    B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                    IS0: tl.constexpr, IS1: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr,
                    HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, MAP_SIZE: tl.constexpr,
                    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    bucket, offset, active, valid = _bucket(ids, mask, token_map, sizes, offsets, multipliers, pad_id,
                                            rows, B, T, H, IS0, IS1, MS0, MS1, HAS_MASK, HAS_MAP, MAP_SIZE)
    value = tl.load(weight + (bucket[:, None] + offset[:, None]) * D + dims[None, :],
                    mask=valid[:, None] & (dims[None, :] < D), other=0)
    tl.store(output + rows[:, None] * D + dims[None, :], value,
             mask=active[:, None] & (dims[None, :] < D))


@triton.jit
def _lookup_backward(ids, mask, token_map, sizes, offsets, multipliers, pad_id, grad_bigram, grad_trigram, grad_weight,
                     B: tl.constexpr, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     IS0: tl.constexpr, IS1: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr,
                     G20: tl.constexpr, G21: tl.constexpr, G22: tl.constexpr, G23: tl.constexpr,
                     G30: tl.constexpr, G31: tl.constexpr, G32: tl.constexpr, G33: tl.constexpr,
                     HAS_G2: tl.constexpr, HAS_G3: tl.constexpr,
                     HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, MAP_SIZE: tl.constexpr,
                     BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    bucket, offset, active, valid = _bucket(ids, mask, token_map, sizes, offsets, multipliers, pad_id,
                                            rows, B, T, H, IS0, IS1, MS0, MS1, HAS_MASK, HAS_MAP, MAP_SIZE)
    head, order = rows % H, (rows // H) % 2
    token = rows // (2 * H)
    batch, pos = token // T, token % T
    grad = tl.full((BLOCK_R, BLOCK_D), 0, tl.float32)
    if HAS_G2:
        grad += tl.load(grad_bigram + batch[:, None] * G20 + pos[:, None] * G21 + head[:, None] * G22 +
                        dims[None, :] * G23, mask=valid[:, None] & (order[:, None] == 0) &
                        (dims[None, :] < D), other=0).to(tl.float32)
    if HAS_G3:
        grad += tl.load(grad_trigram + batch[:, None] * G30 + pos[:, None] * G31 + head[:, None] * G32 +
                        dims[None, :] * G33, mask=valid[:, None] & (order[:, None] == 1) &
                        (dims[None, :] < D), other=0).to(tl.float32)
    tl.atomic_add(grad_weight + (bucket[:, None] + offset[:, None]) * D + dims[None, :], grad,
                  mask=valid[:, None] & (dims[None, :] < D), sem='relaxed')


@triton.jit
def _hash_only(ids, mask, token_map, sizes, offsets, multipliers, pad_id, output,
               B: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
               IS0: tl.constexpr, IS1: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr,
               HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, MAP_SIZE: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bucket, _, active, _ = _bucket(ids, mask, token_map, sizes, offsets, multipliers, pad_id,
                                    rows, B, T, H, IS0, IS1, MS0, MS1, HAS_MASK, HAS_MAP, MAP_SIZE)
    tl.store(output + rows, bucket, mask=active)


def _arguments(ids, mask, token_map, sizes):
    return dict(B=ids.shape[0], T=ids.shape[1], H=sizes.shape[1], IS0=ids.stride(0), IS1=ids.stride(1),
                MS0=mask.stride(0) if mask is not None else 0, MS1=mask.stride(1) if mask is not None else 0,
                HAS_MASK=mask is not None, HAS_MAP=token_map is not None,
                MAP_SIZE=token_map.numel() if token_map is not None else 0)


def hash_ids(ids, mask, token_map, sizes, offsets, multipliers, pad_id):
    args = _arguments(ids, mask, token_map, sizes)
    output = torch.empty((*ids.shape, 2, sizes.shape[1]), dtype=torch.long, device=ids.device)
    count = ids.numel() * 2 * sizes.shape[1]
    if count:
        _hash_only[(triton.cdiv(count, 256),)](ids, mask if mask is not None else ids,
            token_map if token_map is not None else ids, sizes, offsets, multipliers, pad_id, output, **args, BLOCK=256)
    return output


class _FusedLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, mask, token_map, sizes, offsets, multipliers, pad_id, weight):
        args = _arguments(ids, mask, token_map, sizes)
        output = torch.empty((*ids.shape, 2, sizes.shape[1], weight.shape[1]), dtype=weight.dtype, device=weight.device)
        ctx.save_for_backward(ids, mask if mask is not None else ids, token_map if token_map is not None else ids,
                              sizes, offsets, multipliers, pad_id)
        ctx.args, ctx.weight_shape, ctx.weight_dtype = args, weight.shape, weight.dtype
        ctx.set_materialize_grads(False)
        count = ids.numel() * 2 * sizes.shape[1]
        if count:
            grid = (triton.cdiv(count, 8), triton.cdiv(weight.shape[1], 128))
            _lookup_forward[grid](ids, mask if mask is not None else ids, token_map if token_map is not None else ids,
                sizes, offsets, multipliers, pad_id, weight, output, D=weight.shape[1], **args, BLOCK_R=8, BLOCK_D=128)
        return output[:, :, 0], output[:, :, 1]

    @staticmethod
    def backward(ctx, grad_bigram, grad_trigram):
        ids, mask, token_map, sizes, offsets, multipliers, pad_id = ctx.saved_tensors
        grad_weight = torch.zeros(ctx.weight_shape, dtype=torch.float32, device=ids.device)
        count = ids.numel() * 2 * sizes.shape[1]
        if count:
            grid = (triton.cdiv(count, 8), triton.cdiv(ctx.weight_shape[1], 128))
            bigram_strides = grad_bigram.stride() if grad_bigram is not None else (0, 0, 0, 0)
            trigram_strides = grad_trigram.stride() if grad_trigram is not None else (0, 0, 0, 0)
            _lookup_backward[grid](ids, mask, token_map, sizes, offsets, multipliers, pad_id,
                grad_bigram if grad_bigram is not None else ids, grad_trigram if grad_trigram is not None else ids,
                grad_weight, D=ctx.weight_shape[1], G20=bigram_strides[0], G21=bigram_strides[1],
                G22=bigram_strides[2], G23=bigram_strides[3], G30=trigram_strides[0], G31=trigram_strides[1],
                G32=trigram_strides[2], G33=trigram_strides[3], HAS_G2=grad_bigram is not None,
                HAS_G3=grad_trigram is not None, **ctx.args, BLOCK_R=8, BLOCK_D=128)
        return None, None, None, None, None, None, None, grad_weight.to(ctx.weight_dtype)


def lookup(ids, mask, token_map, sizes, offsets, multipliers, pad_id, weight):
    return _FusedLookup.apply(ids, mask, token_map, sizes, offsets, multipliers, pad_id, weight)


@triton.jit
def _packed_lookup(ids, mask, sizes, offsets, multipliers, pad_id, weight, features,
                   B: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
                   IS0: tl.constexpr, IS1: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr,
                   HAS_MASK: tl.constexpr, HAS_MAP: tl.constexpr, MAP_SIZE: tl.constexpr,
                   D2: tl.constexpr, D3: tl.constexpr, SPLIT: tl.constexpr, BACKWARD: tl.constexpr,
                   BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    dims = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    bucket, _, active, valid = _bucket(ids, mask, ids, sizes, offsets, multipliers, pad_id,
                                       rows, B, T, H, IS0, IS1, MS0, MS1, HAS_MASK, HAS_MAP, MAP_SIZE)
    trigram = rows % 2 == 1
    width = tl.where(trigram, D3, D2)
    weight_index = bucket * width + tl.where(trigram, SPLIT, 0)
    feature_index = (rows // 2).to(tl.int64) * (D2 + D3) + tl.where(trigram, D2, 0)
    exists = dims[None, :] < width[:, None]
    valid = valid[:, None] & exists
    if BACKWARD:
        gradient = tl.load(features + feature_index[:, None] + dims[None, :], mask=valid, other=0)
        tl.atomic_add(weight + weight_index[:, None] + dims[None, :], gradient, mask=valid, sem='relaxed')
    else:
        value = tl.load(weight + weight_index[:, None] + dims[None, :], mask=valid, other=0)
        tl.store(features + feature_index[:, None] + dims[None, :], value, mask=active[:, None] & exists)


class _PackedLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, mask, sizes, offsets, multipliers, pad_id, weight, dims, split):
        args = _arguments(ids, mask, None, sizes)
        mask = mask if mask is not None else ids
        output = weight.new_empty((*ids.shape, sum(dims)))
        ctx.save_for_backward(ids, mask, sizes, offsets, multipliers, pad_id)
        ctx.args = args | dict(D2=dims[0], D3=dims[1], SPLIT=split, BLOCK_R=8, BLOCK_D=128)
        ctx.grid = (triton.cdiv(ids.numel() * 2, 8), triton.cdiv(max(dims), 128))
        ctx.weight_shape, ctx.weight_dtype = weight.shape, weight.dtype
        if ids.numel():
            _packed_lookup[ctx.grid](ids, mask, sizes, offsets, multipliers, pad_id, weight, output,
                                     **ctx.args, BACKWARD=False)
        return output

    @staticmethod
    def backward(ctx, grad):
        ids, mask, sizes, offsets, multipliers, pad_id = ctx.saved_tensors
        weight_grad = torch.zeros(ctx.weight_shape, device=ids.device, dtype=torch.float32)
        if ids.numel():
            _packed_lookup[ctx.grid](ids, mask, sizes, offsets, multipliers, pad_id,
                                     weight_grad, grad.contiguous(), **ctx.args, BACKWARD=True)
        return None, None, None, None, None, None, weight_grad.to(ctx.weight_dtype), None, None


def packed_lookup(ids, mask, sizes, offsets, multipliers, pad_id, weight, dims, split):
    return _PackedLookup.apply(ids, mask, sizes, offsets, multipliers, pad_id, weight, dims, split)
