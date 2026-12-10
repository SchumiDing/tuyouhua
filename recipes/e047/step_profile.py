"""Opt-in Kineto measurement. Attribute backward kernels to the creating forward op."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile, record_function

from model.e047.memory import RowAdam, RowShard
from model.e047.backbone import Block, DenseCore


@contextmanager
def capture(run, step):
    # Patch only the sampled step. Keep the unprofiled trainer path unchanged.
    originals = []

    def mark(obj, method, label):
        original = getattr(obj, method)
        originals.append((obj, method, original))

        @wraps(original)
        def wrapped(*args, **kwargs):
            with record_function('e002/' + label):
                return original(*args, **kwargs)
        setattr(obj, method, wrapped)

    mark(DenseCore, 'prepare_head', 'head_prepare')
    mark(DenseCore, '_ce', 'head')
    mark(Block, 'attention', 'attention')
    mark(Block, 'forward', 'block_other')
    mark(RowShard, 'forward', 'lookup')
    mark(RowAdam, 'step', 'row_update')
    mark(torch.optim.AdamW, 'step', 'dense_opt')
    mark(torch.optim.Muon, 'step', 'dense_opt')
    mark(dist, 'all_to_all_single', 'exchange')
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            yield
    finally:
        for obj, method, original in reversed(originals):
            setattr(obj, method, original)
    result = summarize(prof.events())
    path = run / f'profile-step{step}-rank{dist.get_rank()}.json'
    path.write_text(json.dumps(result, indent=2))


def summarize(events):
    cpu = [e for e in events if e.device_type == torch.autograd.DeviceType.CPU]

    def lineage(event):
        while event is not None:
            yield event
            event = event.cpu_parent

    def labels(chain):
        return [e.name[5:] for e in chain if e.name.startswith('e002/')]

    def is_backward(e):
        return e.scope == 1 or e.name.startswith('autograd::engine::evaluate_function:')

    forward = {}
    for e in cpu:
        if e.sequence_nr >= 0 and not is_backward(e):
            tags = labels(lineage(e))
            if tags:
                forward[e.thread, e.sequence_nr] = tags[0]
    totals = Counter()
    unmatched_backward = Counter()
    top_kernels = Counter()
    head_ops = Counter()
    for e in cpu:
        if not e.kernels:
            continue
        chain = list(lineage(e))
        tags = labels(chain)
        backward = [node for node in chain if is_backward(node)]
        phase = tags[0] if tags else 'other'
        if phase == 'head':
            phase = 'head_recompute' if backward else 'head_forward'
        elif phase in ('exchange', 'lookup', 'attention', 'block_other'):
            phase += '_backward' if backward else '_forward'
        elif backward and not tags:
            for node in backward:
                owner = forward.get((node.fwd_thread, node.sequence_nr))
                if owner:
                    phase = owner + '_backward'
                    break
        for k in e.kernels:
            label = 'ddp' if 'allreduce' in k.name.lower() else phase
            if backward and label == 'other':
                unmatched_backward[backward[0].name] += k.duration / 1000
            if label.startswith('head') or (not tags and any('FP8ProjectionBackward' in n.name for n in backward)):
                names = {n.name for n in chain}
                # Match actual device work. Composite mm operators can also request copies.
                if 'aten::aminmax' in names:
                    op = 'scale reduction'
                elif k.name.startswith('_cast'):
                    op = 'triton FP8 cast'
                elif 'aten::contiguous' in names and any('FP8ProjectionBackward' in n.name for n in backward) and not tags:
                    op = 'backward contiguous copy'
                elif 'aten::mm' in names or 'aten::_scaled_mm' in names:
                    op = 'matrix multiply'
                else:
                    op = 'remaining head work'
                head_ops[label, op] += k.duration / 1000
            totals[label] += k.duration / 1000
            top_kernels[label, k.name] += k.duration / 1000

    if not totals:
        raise RuntimeError('No linked device kernels; check CUPTI availability')
    raw_cuda_ms = sum(e.time_range.elapsed_us()/1000 for e in events
                      if e.device_type == torch.autograd.DeviceType.CUDA)
    if not raw_cuda_ms:
        raise RuntimeError('No CUDA activity timestamps; kernel trace unavailable')
    spans = sorted((e.time_range.start, e.time_range.end) for e in events
                   if e.device_type == torch.autograd.DeviceType.CUDA)
    covered, last = 0, float('-inf')
    for start, end in spans:
        covered += max(0, end - max(start, last))
        last = max(last, end)
    return dict(active_union_ms=covered/1000, unmatched_backward=unmatched_backward.most_common(15),
                head_ops=[dict(phase=tag, operation=op, ms=ms) for (tag,op),ms in head_ops.items()],
                kernel_ms=totals, linked_ms=sum(totals.values()), raw_cuda_ms=raw_cuda_ms,
                top=[dict(phase=phase, kernel=name, ms=ms)
                     for (phase, name), ms in top_kernels.most_common(50)])
