from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from lr_scheduler.e047 import batch_repeats, batches_consumed


def read_shard(path):
    header = np.fromfile(path, dtype='<i4', count=256)
    if (len(header) != 256 or tuple(header[:2]) != (20240520, 1)
            or path.stat().st_size != 1024 + 2 * int(header[2])):
        raise ValueError(f'Invalid FineWeb shard: {path}')
    return np.memmap(path, mode='r', offset=1024, dtype='<u2')


def batch_cursor(paths, local, world, consumed):
    """Locate the next global microbatch, dropping each shard's short tail."""
    if consumed < 0:
        raise ValueError('Negative data cursor')
    stride = local * world
    for index, path in enumerate(paths):
        available = (len(read_shard(Path(path))) - 1) // stride
        if consumed < available:
            return index, consumed * stride
        consumed -= available
    raise ValueError('Data cursor exceeds the available shards')


def sequential_rows(paths, micro, length, rank, world, skip_batches=0):
    local = micro * length
    stride = world * local
    paths = list(paths)
    index, first = batch_cursor(paths, local, world, skip_batches) if skip_batches else (0, 0)
    for path in paths[index:]:
        tokens = read_shard(Path(path))
        for start in range(first, len(tokens) - stride, stride):
            offset = start + rank * local
            yield tokens[offset:offset + local + 1]
        first = 0


def batches(paths, micro, length, rank, world, device, skip_batches=0):
    for tokens in sequential_rows(paths, micro, length, rank, world, skip_batches):
        seq = torch.from_numpy(tokens.astype(np.int64)).to(device)
        yield seq[:-1].view(micro, length), seq[1:].view(micro, length)


def aligned_rows(paths, micro, length, rank, world, eos, skip_batches=0, max_gap=None, align_batches=None):
    """Choose disjoint training windows starting at document boundaries."""
    from bisect import bisect_left

    batch = micro * world
    global_batch = 0
    offsets = np.arange(length + 1)
    for path in paths:
        tokens = read_shard(Path(path))
        cursor = 0
        scanned_end, eos_offsets = 0, []
        while cursor + batch * length < len(tokens):
            if align_batches is None or global_batch < align_batches:
                starts = []
                for _ in range(batch):
                    needed_end = len(tokens) if max_gap is None else min(len(tokens), cursor + max_gap + 1)
                    if needed_end > scanned_end:
                        scanned_end = min(len(tokens), max(needed_end, cursor + (1 << 20)))
                        eos_offsets = (np.flatnonzero(tokens[cursor:scanned_end] == eos) + cursor).tolist()
                    index = bisect_left(eos_offsets, cursor)
                    start = cursor
                    if index < len(eos_offsets) and (max_gap is None or eos_offsets[index] - cursor <= max_gap):
                        start = eos_offsets[index]
                    elif max_gap is None:
                        break
                    if start + length >= len(tokens):
                        break
                    starts.append(start)
                    cursor = start + length
                if len(starts) != batch:
                    break
            else:
                stop = cursor + batch * length
                starts = range(cursor, stop, length)
                cursor = stop

            global_batch += 1
            if skip_batches:
                skip_batches -= 1
                continue
            first = rank * micro
            rows = np.asarray(starts[first:first + micro])
            yield tokens[rows[:, None] + offsets], path, starts[0], rows


def aligned_batches(paths, micro, length, rank, world, device, eos, skip_batches=0, with_offsets=False,
                    max_gap=None, align_batches=None):
    for tokens, path, start, rows in aligned_rows(
        paths, micro, length, rank, world, eos, skip_batches, max_gap, align_batches
    ):
        data = torch.from_numpy(tokens.astype(np.int64)).to(device)
        x, y = data[:, :-1].contiguous(), data[:, 1:].contiguous()
        if with_offsets:
            yield x, y, path, start, rows
        else:
            yield x, y


class TrainingBatches(IterableDataset):
    """Read one packed CPU tensor per forward, preserving the recipe's rank and row order."""

    def __init__(self, paths, cfg, rank, world, initial_step):
        self.paths = paths
        self.cfg = cfg
        self.rank = rank
        self.world = world
        self.initial_step = initial_step

    def __iter__(self):
        cfg = self.cfg
        micro, length = cfg['micro_batch'], cfg['length']
        skipped = batches_consumed(self.initial_step, cfg)
        args = self.paths, micro, length, self.rank, self.world
        if cfg.get('align_training_rows'):
            rows = (tokens for tokens, *_ in aligned_rows(
                *args, cfg['eos'], skipped, cfg.get('align_max_gap'), cfg.get('align_batches')
            ))
        else:
            offsets = np.arange(micro)[:, None] * length + np.arange(length + 1)
            rows = (tokens[offsets] for tokens in sequential_rows(*args, skipped))

        for step in range(self.initial_step + 1, cfg['steps'] + 1):
            repeats = batch_repeats(step, cfg)
            for _ in range(cfg['accumulation']):
                packed = np.concatenate([next(rows) for _ in range(repeats)], axis=0)
                # The loader transports signed 16-bit storage. CUDA reinterprets the token bits.
                yield torch.from_numpy(packed.view(np.int16))


def training_loader(paths, cfg, rank, world, initial_step, device, executor):
    dataset = TrainingBatches(paths, cfg, rank, world, initial_step)
    # Prefetch in one thread per rank without starting another PyTorch process.
    loader = iter(DataLoader(dataset, batch_size=None, pin_memory=True,
                             generator=torch.Generator().manual_seed(cfg['seed'])))

    def read():
        with torch.cuda.device(device):
            return next(loader, None)

    future = executor.submit(read)
    while (packed := future.result()) is not None:
        future = executor.submit(read)
        yield packed
