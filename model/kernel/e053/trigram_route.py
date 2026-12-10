"""Fused client-side expansion and repeated-row gradient accumulation."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from model.kernel.e047.engram import _launch_gather, _row_vector
from .launch import launch


@cute.kernel
def _expand(fetched, mapping, output):
    thread = cute.arch.thread_idx()[0]
    pos = cute.arch.block_idx()[0] * 4 + thread // 32
    if pos < mapping.shape[0]:
        column = (thread % 32) * 4
        out = _row_vector(output, pos, column, 128, 8)
        row = mapping[pos]
        if row >= 0:
            out.store(_row_vector(fetched, row, column, 128, 8).load())
        else:
            zeros = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.BFloat16)
            zeros.fill(0)
            out.store(zeros.load())


@cute.kernel
def _reduce(gradient, offsets, positions, output):
    thread = cute.arch.thread_idx()[0]
    row = cute.arch.block_idx()[0] * 4 + thread // 32
    if row < output.shape[0]:
        column = (thread % 32) * 4
        first = cutlass.Int32(offsets[row])
        end = cutlass.Int32(offsets[row + 1])
        value = _row_vector(gradient, positions[first], column, 128, 8).load()
        for i in range(first + 1, end):
            other = _row_vector(gradient, positions[i], column, 128, 8).load()
            # Match the BF16 destination rounding of the original index backward.
            value = (value.to(cutlass.Float32) + other.to(cutlass.Float32)).to(cutlass.BFloat16)
        _row_vector(output, row, column, 128, 8).store(value)


@cute.jit
def _launch_expand(fetched, mapping, output, stream: cuda.CUstream):
    _expand(fetched, mapping, output).launch(
        grid=[cute.ceil_div(mapping.shape[0], 4), 1, 1], block=[128, 1, 1], stream=stream,
    )


@cute.jit
def _launch_reduce(gradient, offsets, positions, output, stream: cuda.CUstream):
    _reduce(gradient, offsets, positions, output).launch(
        grid=[cute.ceil_div(output.shape[0], 4), 1, 1], block=[128, 1, 1], stream=stream,
    )


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fetched, mapping, offsets, positions):
        ctx.save_for_backward(offsets, positions)
        ctx.rows = fetched.size(0)
        shape = (mapping.numel(), fetched.size(1))
        if ctx.rows == 0:
            return fetched.new_zeros(shape)
        output = fetched.new_empty(shape)
        launch(_launch_expand, (fetched, mapping, output))
        return output

    @staticmethod
    def backward(ctx, gradient):
        offsets, positions = ctx.saved_tensors
        return reduce_client_rows(gradient, ctx.rows, offsets, positions), None, None, None


def expand_rows(fetched, mapping, offsets, positions):
    return _ExpandRows.apply(fetched, mapping, offsets, positions)


def gather_owner_rows(weight, keys):
    rows = weight.new_empty((keys.numel(), weight.size(1)), dtype=torch.bfloat16)
    if keys.numel():
        launch(_launch_gather, (weight, keys, rows), constants=(128, False))
    return rows


def reduce_client_rows(gradient, rows, offsets, positions):
    reduced = gradient.new_empty((rows, gradient.size(1)))
    if rows:
        launch(_launch_reduce, (gradient.contiguous(), offsets, positions, reduced))
    return reduced
