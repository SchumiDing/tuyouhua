"""Chunked vocabulary loss with FP32 softmax statistics and FP8 projection gradients."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator
import torch

import model.kernel.fp8_block128_deepgemm as block


@cute.kernel
def _cross_entropy(logits, labels, count, losses, vocab: cutlass.Constexpr):
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    shared = SmemAllocator()
    warps = shared.allocate_tensor(cutlass.Float32, cute.make_layout((8,)))
    label = labels[row]
    valid = label >= 0 and label < vocab
    vector = cute.make_layout((8,))
    values = cute.make_rmem_tensor((8,), cutlass.Float32)
    base = logits.iterator + cutlass.Int64(row) * logits.stride[0]
    maximum = cutlass.Float32(-float('inf'))
    total = cutlass.Float32(0)
    for tile in cutlass.range(cute.ceil_div(vocab, 2048)):
        col = tile * 2048 + lane * 8
        if col < vocab and valid:
            ptr = (base + col).align(16)
            values.store(cute.make_tensor(ptr, vector).load().to(cutlass.Float32))
            if col + 8 > vocab:
                for j in cutlass.range_constexpr(8):
                    if col + j >= vocab:
                        values[j] = -float('inf')
            peak = values.load().reduce(cute.ReductionOp.MAX, -float('inf'), 0)
            peak = cute.arch.fmax(peak, maximum)
            exp = cute.math.exp(values.load() - peak, fastmath=True)
            total = total * cute.math.exp(maximum - peak, fastmath=True) + exp.reduce(cute.ReductionOp.ADD, 0.0, 0)
            maximum = peak
    peak = cute.arch.warp_reduction_max(maximum)
    if lane % 32 == 0:
        warps[lane // 32] = peak
    cute.arch.sync_threads()
    peak = warps[0]
    for i in cutlass.range_constexpr(1, 8):
        peak = cute.arch.fmax(peak, warps[i])
    cute.arch.sync_threads()
    mass = cutlass.Float32(0)
    if total > 0:
        mass = total * cute.math.exp(maximum - peak, fastmath=True)
    mass = cute.arch.warp_reduction_sum(mass)
    if lane % 32 == 0:
        warps[lane // 32] = mass
    cute.arch.sync_threads()
    mass = cutlass.Float32(0)
    for i in cutlass.range_constexpr(8):
        mass += warps[i]
    if lane == 0:
        loss = cutlass.Float32(0)
        if valid:
            loss = (peak - logits[row, label].to(cutlass.Float32)) + cute.math.log(mass, fastmath=True)
        elif label != -100:
            loss = cutlass.Float32(float('nan'))
        losses[row] = loss
    cute.arch.sync_threads()
    scale = 1.0 / count[0].to(cutlass.Float32)
    for tile in cutlass.range(cute.ceil_div(logits.shape[1], 2048)):
        col = tile * 2048 + lane * 8
        if col < logits.shape[1]:
            ptr = (base + col).align(16)
            output = cute.make_tensor(ptr, vector)
            if col < vocab and valid:
                values.store(cute.math.exp(output.load().to(cutlass.Float32) - peak, fastmath=True) * (scale / mass))
                for j in cutlass.range_constexpr(8):
                    if col + j == label:
                        values[j] = values[j] - scale
                    if col + j >= vocab:
                        values[j] = 0.0
                output.store(values.load().to(logits.element_type))
            else:
                output.fill(0)


@cute.jit
def _ce_launch(logits, labels, count, losses, vocab: cutlass.Constexpr, stream: cuda.CUstream):
    _cross_entropy(logits, labels, count, losses, vocab).launch(
        grid=[labels.shape[0], 1, 1], block=[256, 1, 1], stream=stream)


_ce_cache = {}


def cross_entropy_gradient(logits, labels, count, vocab):
    losses = torch.empty(labels.shape, dtype=torch.float32, device=labels.device)
    with torch.cuda.device(logits.device):
        stream = cuda.CUstream(torch.cuda.current_stream(logits.device).cuda_stream)
        tensors = (from_dlpack(logits, assumed_align=16), from_dlpack(labels),
                   from_dlpack(count.reshape(1)), from_dlpack(losses))
        key = (logits.shape, labels.shape, vocab, logits.device)
        compiled = _ce_cache.get(key)
        if compiled is None:
            compiled = _ce_cache[key] = cute.compile(_ce_launch, *tensors, vocab, stream)
        compiled(*tensors, stream)
    return losses.sum()


class _VocabularyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size):
        w, wt, ws, _, _, wst = block.quantize(weight)
        count = (labels != -100).sum().clamp_min(1)
        vocab, width = weight.shape
        dx = torch.empty_like(hidden)
        dw = torch.zeros_like(weight)
        loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
        for x, y, grad_x in zip(hidden.split(chunk_size), labels.split(chunk_size), dx.split(chunk_size)):
            with torch.profiler.record_function('profile.output_head.chunk'):
                q, qt, _, rows, cols, _ = block.quantize(x)
                logits = block._mm(q, w, rows, ws, torch.bfloat16)
                del q
                loss += cross_entropy_gradient(logits, y, count, vocab)
                g, gt, _, g_rows, g_cols, _ = block.quantize(logits[:x.shape[0]])
                del logits
                if ctx.needs_input_grad[0]:
                    grad_x.copy_(block._mm(g, wt, g_rows, wst, torch.bfloat16)[:x.shape[0], :width])
                if ctx.needs_input_grad[1]:
                    dw.add_(block.weight_gradient(gt, qt, g_cols, cols)[:vocab, :width])
                del g, gt, qt
        ctx.save_for_backward(dx if ctx.needs_input_grad[0] else None, dw if ctx.needs_input_grad[1] else None)
        return loss / count

    @staticmethod
    def backward(ctx, grad):
        dx, dw = ctx.saved_tensors
        return (None if dx is None else dx * grad, None if dw is None else dw * grad, None, None)


def vocabulary_loss(hidden, weight, labels, chunk_size):
    return _VocabularyLoss.apply(hidden, weight, labels, chunk_size)
