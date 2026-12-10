"""Fused sparse RowRMS update for 128-wide e053 rows."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from model.kernel.e047.engram import _launch, _row_vector


@cute.kernel
def _update(weight, variance, clock, bias_fix, keys, grad, lr, inv_world, complement):
    thread = cute.arch.thread_idx()[0]
    lane = thread % 32
    pos = cute.arch.block_idx()[0] * 4 + thread // 32
    if pos < keys.shape[0]:
        row = keys[pos]
        column = lane * 4
        g = _row_vector(grad, pos, column, 128, 16).load() * inv_world
        squares = g * g
        mean = cute.arch.warp_reduction_sum(
            squares.reduce(cute.ReductionOp.ADD, cutlass.Float32(0), 0)
        ) * (1.0 / 128)
        denominator = cutlass.Float32(0)
        if lane == 0:
            step = clock[row] + 1
            clock[row] = step
            old = variance[row]
            updated = old + complement * (mean - old)
            variance[row] = updated
            denominator = cute.math.sqrt(updated / bias_fix[step]) + 1e-9
        denominator = cute.arch.shuffle_sync(denominator, 0)
        w = _row_vector(weight, row, column, 128, 16)
        w.store(w.load() - (lr * g) / denominator)


@cute.jit
def _launch_update(weight, variance, clock, bias_fix, keys, grad, lr, inv_world, complement,
                   stream: cuda.CUstream):
    _update(weight, variance, clock, bias_fix, keys, grad, lr, inv_world, complement).launch(
        grid=[cute.ceil_div(keys.shape[0], 4), 1, 1], block=[128, 1, 1], stream=stream,
    )


def update_rows(weight, variance, clock, bias_fix, keys, grad, lr, world, beta):
    if keys.numel():
        scalars = tuple(map(cutlass.Float32, (lr, 1 / world, 1 - beta)))
        _launch(_launch_update, (weight, variance, clock, bias_fix, keys, grad), scalars, ())
