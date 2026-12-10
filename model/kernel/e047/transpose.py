"""Bit-preserving tiled transpose for the e047 FP8 loss gradients."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.utils import SmemAllocator

from .engram import _launch


@cute.kernel
def _transpose_tile(source, destination):
    tx = cute.arch.thread_idx()[0]
    bx, by, _ = cute.arch.block_idx()
    tile = SmemAllocator().allocate_tensor(cutlass.Uint8, cute.make_layout((64, 64), stride=(64, 1)), 16)
    vector = cute.make_layout((8,))
    for half in cutlass.range_constexpr(2):
        index = tx + half * 256
        row = index // 8
        col = index % 8 * 8
        m, n = bx * 64 + row, by * 64 + col
        if m < source.shape[0] and n < source.shape[1]:
            src = (source.iterator + cutlass.Int64(m) * source.stride[0] + n).align(8)
            tmp = (tile.iterator + row * 64 + (col ^ (row // 8 * 8))).align(8)
            cute.make_tensor(tmp, vector).store(cute.make_tensor(src, vector).load())
    cute.arch.sync_threads()
    for half in cutlass.range_constexpr(2):
        index = tx + half * 256
        row = index // 8
        col = index % 8 * 8
        m, n = by * 64 + row, bx * 64 + col
        if m < destination.shape[0] and n < destination.shape[1]:
            data = cute.make_rmem_tensor((8,), cutlass.Uint8)
            for byte in cutlass.range_constexpr(8):
                data[byte] = tile[col + byte, row ^ col]
            dst = (destination.iterator + cutlass.Int64(m) * destination.stride[0] + n).align(8)
            cute.make_tensor(dst, vector).store(data.load())


@cute.jit
def _transpose(source, destination, stream: cuda.CUstream):
    _transpose_tile(source, destination).launch(
        grid=[cute.ceil_div(source.shape[0], 64), cute.ceil_div(source.shape[1], 64), 1],
        block=[256, 1, 1], stream=stream)


def transpose_fp8(tensor):
    rows, cols = tensor.shape
    if (not tensor.is_cuda or not tensor.is_contiguous() or tensor.data_ptr() % 16
            or rows % 16 or cols % 16 or torch.cuda.get_device_capability(tensor.device) != (9, 0)):
        return tensor.T.contiguous()
    if not tensor.numel():
        return tensor.T.contiguous()
    output = torch.empty((cols, rows), device=tensor.device, dtype=torch.uint8)
    _launch(_transpose, (tensor.view(torch.uint8), output), (), ())
    return output.view(tensor.dtype)
