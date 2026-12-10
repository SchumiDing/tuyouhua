"""Hopper DeepGEMM with 128x128 FP8 scales and fused CuTe quantize/transpose."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator
import deep_gemm
import torch


BLOCK = 128
_quant_cache = {}
_gemm_launch_lock = Lock()
_checkpoint_recording = ContextVar('fp8_checkpoint_recording', default=False)


@contextmanager
def _checkpoint_forward():
    token = _checkpoint_recording.set(True)
    try:
        yield
    finally:
        _checkpoint_recording.reset(token)


def checkpoint_contexts():
    return _checkpoint_forward(), nullcontext()


@cute.kernel
def _quantize(x, q, qt, s, st, rows, cols):
    thread, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    row2, col = thread // 128, thread % 128
    shared = SmemAllocator()
    warp_max = shared.allocate_tensor(cutlass.Float32, cute.make_layout((8,)))
    tile = shared.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout((128, 128), stride=(132, 1)))
    values = cute.make_rmem_tensor((64,), cutlass.Float32)
    maximum = cutlass.Float32(0)
    for i in cutlass.range_constexpr(64):
        row = bm * 128 + row2 + i * 2
        column = bn * 128 + col
        value = cutlass.Float32(0)
        if row < x.shape[0] and column < x.shape[1]:
            value = x[row, column].to(cutlass.Float32)
        values[i] = value
        maximum = cute.arch.fmax(maximum, cute.arch.fmax(value, -value))
    maximum = cute.arch.warp_reduction_max(maximum)
    if thread % 32 == 0:
        warp_max[thread // 32] = maximum
    cute.arch.sync_threads()
    maximum = cutlass.Float32(1.0e-12)
    for i in cutlass.range_constexpr(8):
        maximum = cute.arch.fmax(maximum, warp_max[i])
    scale = maximum / 448.0
    if thread < 128:
        rows[bm * 128 + thread, bn] = scale
        cols[bn * 128 + thread, bm] = scale
    if thread == 0:
        s[bm, bn] = scale
        st[bn, bm] = scale
    encoded = cute.make_rmem_tensor((64,), cutlass.Float8E4M3FN)
    encoded.store((values.load() * (448.0 / maximum)).to(cutlass.Float8E4M3FN))
    for i in cutlass.range_constexpr(64):
        row = row2 + i * 2
        code = encoded[i]
        q[bm * 128 + row, bn * 128 + col] = code
        tile[row, col] = code
    cute.arch.sync_threads()
    for i in cutlass.range_constexpr(64):
        row = row2 + i * 2
        qt[bn * 128 + row, bm * 128 + col] = tile[col, row]


@cute.kernel
def _quantize_vector(x, q, qt, s, st, rows, cols, swiglu: cutlass.Constexpr, forward_only: cutlass.Constexpr, relu_square: cutlass.Constexpr):
    thread, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    row16, col8 = thread // 16, (thread % 16) * 8
    shared = SmemAllocator()
    warp_max = shared.allocate_tensor(cutlass.Float32, cute.make_layout((8,)))
    if cutlass.const_expr(not forward_only):
        tile = shared.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout((128, 128), stride=(128, 1)))
    values = cute.make_rmem_tensor((8, 8), cutlass.Float32)
    vector = cute.make_layout((8,))
    maximum = cutlass.Float32(0)
    for i in cutlass.range_constexpr(8):
        row, col = bm * 128 + row16 + i * 16, bn * 128 + col8
        chunk = values[None, i]
        if row < x.shape[0]:
            # The packed gate/up projection exceeds 2**31 elements at batch 512.
            ptr = (x.iterator + cutlass.Int64(row) * x.stride[0] + col).align(16)
            value = cute.make_tensor(ptr, vector).load().to(cutlass.Float32)
            if cutlass.const_expr(swiglu):
                up_ptr = (ptr + x.shape[1] // 2).align(16)
                up = cute.make_tensor(up_ptr, vector).load().to(cutlass.Float32)
                value = ((value / (1.0 + cute.math.exp(-value, fastmath=True))) * up).to(x.element_type)
            if cutlass.const_expr(relu_square):
                value = cute.where(value > 0, value, 0.0)
                value = (value * value).to(x.element_type)
            chunk.store(value.to(cutlass.Float32))
        else:
            chunk.fill(0)
        for j in cutlass.range_constexpr(8):
            value = chunk[j]
            maximum = cute.arch.fmax(maximum, cute.arch.fmax(value, -value))
    maximum = cute.arch.warp_reduction_max(maximum)
    if thread % 32 == 0:
        warp_max[thread // 32] = maximum
    cute.arch.sync_threads()
    maximum = cutlass.Float32(1.0e-12)
    for i in cutlass.range_constexpr(8):
        maximum = cute.arch.fmax(maximum, warp_max[i])
    scale = maximum / 448.0
    if thread < 128:
        rows[bm * 128 + thread, bn] = scale
        if cutlass.const_expr(not forward_only):
            cols[bn * 128 + thread, bm] = scale
    if thread == 0:
        s[bm, bn] = scale
        if cutlass.const_expr(not forward_only):
            st[bn, bm] = scale
    for i in cutlass.range_constexpr(8):
        row = row16 + i * 16
        code = (values[None, i].load() * (448.0 / maximum)).to(cutlass.Float8E4M3FN)
        dst = (q.iterator + cutlass.Int64(bm * 128 + row) * q.stride[0] + bn * 128 + col8).align(8)
        cute.make_tensor(dst, vector).store(code)
        if cutlass.const_expr(not forward_only):
            # Swizzle 8-byte groups so consecutive transpose lanes read different banks.
            smem_dst = (tile.iterator + row * 128 + (col8 ^ (row // 8 * 8))).align(8)
            cute.make_tensor(smem_dst, vector).store(code)
    if cutlass.const_expr(not forward_only):
        cute.arch.sync_threads()
        fragment = cute.make_rmem_tensor((8,), cutlass.Float8E4M3FN)
        for i in cutlass.range_constexpr(8):
            row = row16 + i * 16
            for j in cutlass.range_constexpr(8):
                fragment[j] = tile[col8 + j, row ^ col8]
            dst = (qt.iterator + cutlass.Int64(bn * 128 + row) * qt.stride[0] + bm * 128 + col8).align(8)
            cute.make_tensor(dst, vector).store(fragment.load())


@cute.jit
def _launch_quant(x, q, qt, s, st, rows, cols, stream: cuda.CUstream,
                  vectorized: cutlass.Constexpr, swiglu: cutlass.Constexpr, forward_only: cutlass.Constexpr, relu_square: cutlass.Constexpr):
    grid = [s.shape[0], s.shape[1], 1]
    if cutlass.const_expr(vectorized):
        _quantize_vector(x, q, qt, s, st, rows, cols, swiglu, forward_only, relu_square).launch(
            grid=grid, block=[256, 1, 1], stream=stream)
    else:
        _quantize(x, q, qt, s, st, rows, cols).launch(grid=grid, block=[256, 1, 1], stream=stream)


def _fp8_view(tensor):
    view = from_dlpack(tensor.view(torch.uint8), assumed_align=16)
    view.element_type = cutlass.Float8E4M3FN
    return view


def quantize(x, *, vectorize=True, swiglu=False, relu_square=False):
    """Make both K-major layouts and the MN-major scales required by DeepGEMM."""
    m, n = x.shape
    if swiglu:
        n //= 2
        if x.shape[1] != 2 * n or n % BLOCK or not x.is_contiguous() or x.data_ptr() % 16 or not vectorize:
            raise ValueError('Fused SwiGLU quantization requires a contiguous pair of 128-aligned projections')
    if relu_square and (swiglu or n % BLOCK or not x.is_contiguous() or x.data_ptr() % 16 or not vectorize):
        raise ValueError('Fused ReLU² quantization requires a contiguous 128-aligned projection')
    bm, bn = (m + BLOCK - 1) // BLOCK, (n + BLOCK - 1) // BLOCK
    m_pad, n_pad = bm * BLOCK, bn * BLOCK
    q = torch.empty((m_pad, n_pad), device=x.device, dtype=torch.float8_e4m3fn)
    qt = torch.empty((n_pad, m_pad), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((bm, bn), device=x.device, dtype=torch.float32)
    scales_t = torch.empty((bn, bm), device=x.device, dtype=torch.float32)
    rows = torch.empty((bn, m_pad), device=x.device, dtype=torch.float32).T
    cols = torch.empty((bm, n_pad), device=x.device, dtype=torch.float32).T
    if m and n:
        with torch.cuda.device(x.device):
            stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
            vectorized = vectorize and n % BLOCK == 0 and x.is_contiguous() and x.data_ptr() % 16 == 0
            # Non-reentrant checkpointing discards these backward layouts and rebuilds them on replay.
            forward_only = vectorized and _checkpoint_recording.get()
            args = (from_dlpack(x.detach(), assumed_align=16 if vectorized else 1), _fp8_view(q), _fp8_view(qt),
                    from_dlpack(scales), from_dlpack(scales_t), from_dlpack(rows), from_dlpack(cols), stream)
            key = (x.shape, x.stride(), x.dtype, x.device, vectorized, swiglu, forward_only, relu_square)
            compiled = _quant_cache.get(key)
            if compiled is None:
                compiled = _quant_cache[key] = cute.compile(_launch_quant, *args, vectorized, swiglu, forward_only, relu_square)
            compiled(*args)
    return q, qt, scales, rows, cols, scales_t


def _gemm(a, b, sa, sb, out):
    recipe = (1, 1, 128) if sb.shape[0] == b.shape[0] else (1, 128, 128)
    # Hopper 1D1D exposes FP32 output through the accumulation interface.
    accumulator = out.zero_() if out.dtype == torch.float32 else None
    deep_gemm.fp8_gemm_nt((a, sa), (b, sb), out, c=accumulator,
                         recipe=recipe, disable_ue8m0_cast=True)
    return out


def gemm(a, b, sa, sb, out):
    """Compute A @ B.T. A repeats the same scale for all 128 rows of each tile."""
    with _gemm_launch_lock:
        return _gemm(a, b, sa, sb, out)


def weight_gradient(a, b, sa, sb):
    if (a.shape, b.shape) == ((3072, 524288), (1024, 524288)):
        # The narrower M and 112-SM schedule reduce the tail of this specific
        # H200 dW workload. The setting affects dispatch only and is restored.
        swapped = torch.empty((1024, 3072), dtype=torch.float32, device=a.device)
        with _gemm_launch_lock:
            original_sms = deep_gemm.get_num_sms()
            if original_sms == 132:
                deep_gemm.set_num_sms(112)
            try:
                _gemm(b, a, sb, sa, swapped)
            finally:
                if original_sms == 132:
                    deep_gemm.set_num_sms(original_sms)
        return swapped.T.contiguous()
    return _mm(a, b, sa, sb, torch.float32)


def _mm(a, b, left_scales, right_scales, output_dtype):
    out = torch.empty((a.shape[0], b.shape[0]), dtype=output_dtype, device=a.device)
    if a.shape[1] == 0:
        return out.zero_()
    if out.numel():
        gemm(a, b, left_scales, right_scales, out)
    return out


class _BlockLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, packed):
        packed_weight, packed_input, swiglu = packed
        w, wt, ws, w_rows, _, wst = packed_weight
        flat = x.reshape(-1, x.shape[-1])
        q, qt, _, rows, cols, _ = quantize(flat, swiglu=swiglu) if packed_input is None else packed_input
        output_dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
        gemm_dtype = torch.float32 if output_dtype == torch.float32 else torch.bfloat16
        result = _mm(q, w, rows, w_rows if gemm_dtype == torch.float32 else ws, gemm_dtype)
        ctx.save_for_backward(qt, cols, wt, wst, x if swiglu else None)
        ctx.shape, ctx.input_dtype, ctx.weight_shape = x.shape, x.dtype, weight.shape
        return result[:flat.shape[0], :weight.shape[0]].reshape(*x.shape[:-1], weight.shape[0]).to(output_dtype)

    @staticmethod
    def backward(ctx, grad):
        qt, cols, wt, wst, gate_up = ctx.saved_tensors
        n, k = ctx.weight_shape
        grad = grad.reshape(-1, n)
        g, gt, _, g_rows, g_cols, _ = quantize(grad)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _mm(g, wt, g_rows, wst, torch.bfloat16)
            dx = dx[:grad.shape[0], :k].to(ctx.input_dtype)
            if gate_up is not None:
                from transformer_engine.pytorch.cpp_extensions import dswiglu

                dx = dswiglu(dx.contiguous(), gate_up.reshape(-1, 2 * k), None)
            dx = dx.reshape(ctx.shape)
        if ctx.needs_input_grad[1]:
            dw = weight_gradient(gt, qt, g_cols, cols)[:n, :k]
        return dx, dw, None


def linear(x, weight, bias=None, *, quantized_weight=None, quantized_input=None):
    """Use FP8 E4M3 for all GEMM operands and keep the master weight and dW FP32."""
    if x.shape[-1] != weight.shape[1] or weight.dtype != torch.float32:
        raise ValueError('Expected matching input and FP32 master weight')
    if quantized_weight is None:
        quantized_weight = quantize(weight)
    out = _BlockLinear.apply(x, weight, (quantized_weight, quantized_input, False))
    return out if bias is None else out + bias.to(out.dtype)


def swiglu_linear(gate_up, weight):
    if gate_up.shape[-1] != 2 * weight.shape[1] or weight.dtype != torch.float32:
        raise ValueError('Expected a gate/up pair and matching FP32 master weight')
    return _BlockLinear.apply(gate_up, weight, (quantize(weight), None, True))
