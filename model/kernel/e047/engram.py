"""CuTe kernels for e047's sparse owner rows on Hopper."""

import math
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import from_dlpack


_compiled = {}
_compile_lock = Lock()


@cute.jit
def _row_vector(tensor, row, column, width: cutlass.Constexpr, align: cutlass.Constexpr):
    pointer = (tensor.iterator + cutlass.Int64(row) * width + column).align(align)
    return cute.make_tensor(pointer, cute.make_layout((4,)))


@cute.kernel
def _gather_vector(weight, keys, output, width: cutlass.Constexpr):
    thread = cute.arch.thread_idx()[0]
    pos = cute.arch.block_idx()[0] * 4 + thread // 32
    if pos < keys.shape[0]:
        row = keys[pos]
        for segment in cutlass.range_constexpr(width // 128):
            column = segment * 128 + (thread % 32) * 4
            value = _row_vector(weight, row, column, width, 16).load()
            _row_vector(output, pos, column, width, 8).store(value.to(cutlass.BFloat16))


@dsl_user_op
def _bulk_load(destination, source, barrier, size: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [destination.toint(loc=loc, ip=ip).ir_value(), source.toint(loc=loc, ip=ip).ir_value(),
         size.ir_value(), barrier.toint(loc=loc, ip=ip).ir_value()],
        'cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];',
        'r,l,r,r', has_side_effects=True, asm_dialect=0, loc=loc, ip=ip,
    )


@cute.kernel
def _gather_tma(weight, keys, output, width: cutlass.Constexpr):
    thread = cute.arch.thread_idx()[0]
    first = cute.arch.block_idx()[0] * 8
    count = keys.shape[0] - first
    if count > 8:
        count = 8
    base = cute.arch.get_dyn_smem(cutlass.Float32, alignment=128)
    barrier = cute.recast_ptr(base, dtype=cutlass.Int64)
    rows = base + 32
    if thread == 0:
        cute.arch.mbarrier_init(barrier, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, count * width * 4)
    cute.arch.sync_threads()
    if thread < count:
        source = weight.iterator + keys[first + thread] * width
        _bulk_load(rows + thread * width, source, barrier, cutlass.Int32(width * 4))
    cute.arch.mbarrier_wait(barrier, 0)
    for group in cutlass.range_constexpr(2):
        slot = group * 4 + thread // 32
        if slot < count:
            for segment in cutlass.range_constexpr(width // 128):
                column = segment * 128 + (thread % 32) * 4
                address = (rows + slot * width + column).align(16)
                value = cute.make_tensor(address, cute.make_layout((4,))).load()
                _row_vector(output, first + slot, column, width, 8).store(value.to(cutlass.BFloat16))


@cute.jit
def _launch_gather(weight, keys, output, width: cutlass.Constexpr, tma: cutlass.Constexpr, stream: cuda.CUstream):
    if cutlass.const_expr(tma):
        _gather_tma(weight, keys, output, width).launch(
            grid=[cute.ceil_div(keys.shape[0], 8), 1, 1], block=[128, 1, 1],
            smem=128 + 8 * width * 4, stream=stream)
    else:
        _gather_vector(weight, keys, output, width).launch(
            grid=[cute.ceil_div(keys.shape[0], 4), 1, 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _row_adam(weight, first, second, clocks, keys, grad, lr, world_inv, beta, log_beta, width: cutlass.Constexpr):
    thread = cute.arch.thread_idx()[0]
    lane = thread % 32
    pos = cute.arch.block_idx()[0] * 4 + thread // 32
    if pos < keys.shape[0]:
        row = keys[pos]
        clock = cutlass.Int32(0)
        if lane == 0:
            clock = clocks[row] + 1
            clocks[row] = clock
        clock = cute.arch.shuffle_sync(clock, 0)
        exponent = clock.to(cutlass.Float32)
        correction1 = 1 - cute.math.exp2(exponent * log_beta)
        correction2 = 1 - cute.math.exp2(exponent * cutlass.Float32(math.log2(.95)))
        for segment in cutlass.range_constexpr(width // 128):
            column = segment * 128 + lane * 4
            w = _row_vector(weight, row, column, width, 16)
            m = _row_vector(first, row, column, width, 16)
            v = _row_vector(second, row, column, width, 16)
            g = _row_vector(grad, pos, column, width, 16).load() * world_inv
            previous = m.load()
            momentum = previous + (1 - beta) * (g - previous)
            variance = v.load() * .95 + (g * .05) * g
            delta = (momentum / correction1) / (cute.math.sqrt(variance / correction2) + 1e-8)
            m.store(momentum)
            v.store(variance)
            w.store(w.load() - lr * delta)


@cute.jit
def _launch_adam(weight, first, second, clocks, keys, grad, lr, world_inv, beta, log_beta,
                 width: cutlass.Constexpr, stream: cuda.CUstream):
    _row_adam(weight, first, second, clocks, keys, grad, lr, world_inv, beta, log_beta, width).launch(
        grid=[cute.ceil_div(keys.shape[0], 4), 1, 1], block=[128, 1, 1], stream=stream)


def _launch(operation, tensors, scalars, constants):
    device = tensors[0].device
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    key = operation, device, constants
    views = tuple(
        from_dlpack(tensor.detach(), assumed_align=16 if tensor.ndim == 2 else tensor.element_size())
        .mark_layout_dynamic(leading_dim=tensor.ndim - 1)
        for tensor in tensors
    )
    kernel = _compiled.get(key)
    args = (*views, *scalars, *constants, stream)
    if kernel is None:
        with _compile_lock:
            kernel = _compiled.get(key)
            if kernel is None:
                kernel = _compiled[key] = cute.compile(operation, *args)
    kernel(*views, *scalars, stream)


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, keys, tma):
        ctx.save_for_backward(keys)
        ctx.weight_shape = weight.shape
        output = torch.empty((keys.numel(), weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
        if keys.numel():
            _launch(_launch_gather, (weight, keys, output), (), (weight.shape[1], tma))
        return output

    @staticmethod
    def backward(ctx, gradient):
        (keys,) = ctx.saved_tensors
        sparse = torch.sparse_coo_tensor(keys[None], gradient.float(), ctx.weight_shape)
        return sparse, None, None


def gather_rows(weight, keys, *, tma=False):
    return _Gather.apply(weight, keys, tma)


def update_rows(weight, first, second, clocks, keys, grad, lr, world, beta1):
    if keys.numel():
        scalars = tuple(map(cutlass.Float32, (lr, 1 / world, beta1, math.log2(beta1))))
        _launch(_launch_adam, (weight, first, second, clocks, keys, grad), scalars, (weight.shape[1],))
