"""Fused decoupled weight decay and polar update for a NorMuon bucket."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from .engram import _launch


@cute.kernel
def _apply_bucket(pointers, delta, decay, alpha):
    first = cute.arch.block_idx()[0] * 2048 + cute.arch.thread_idx()[0] * 4
    row = cute.arch.block_idx()[1]
    weights = cute.make_ptr(cutlass.Float32, pointers[row], cute.AddressSpace.gmem, assumed_align=16)
    vector = cute.make_layout((4,))
    for tile in cutlass.range_constexpr(4):
        column = first + tile * 512
        if column < delta.shape[1]:
            src = (delta.iterator + cutlass.Int64(row) * delta.stride[0] + column).align(16)
            dst = (weights + column).align(16)
            update = cute.make_tensor(src, vector).load()
            param = cute.make_tensor(dst, vector)
            param.store(param.load() * decay + update * alpha)


@cute.jit
def _apply(pointers, delta, decay, alpha, stream: cuda.CUstream):
    _apply_bucket(pointers, delta, decay, alpha).launch(
        grid=[cute.ceil_div(delta.shape[1], 2048), delta.shape[0], 1], block=[128, 1, 1], stream=stream)


class BucketUpdate:
    def __init__(self):
        self.pointers = {}

    def __call__(self, params, updates, decay, alpha):
        if any(p.dtype != torch.float32 or not p.is_contiguous() or p.numel() % 4
               or p.data_ptr() % 16 for p in params):
            return False
        addresses = tuple(p.data_ptr() for p in params)
        key = tuple(id(p) for p in params)
        cached = self.pointers.get(key)
        if cached is None or cached[0] != addresses:
            pointer_tensor = torch.tensor(addresses, dtype=torch.int64, device=params[0].device)
            self.pointers[key] = addresses, pointer_tensor
        else:
            pointer_tensor = cached[1]
        delta = updates.reshape(len(params), -1).contiguous()
        if delta.data_ptr() % 16:
            return False
        _launch(_apply, (pointer_tensor, delta), (cutlass.Float32(decay), cutlass.Float32(alpha)), ())
        return True
