"""Pack the upstream document windows and prefetch an optimizer step."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from lr_scheduler.e053 import candidate_width
from recipes.e047.data import read_shard

EOS = 50256


def _trigram_keys(tokens, rows):
    ids = tokens.astype(np.int64)
    valid = (ids[2:] != EOS) & (ids[1:-1] != EOS) & (ids[:-2] != EOS)
    positions = np.flatnonzero(valid) + 2
    keys = ((ids[positions - 2] * 130363 + ids[positions - 1]) * 65537 + ids[positions]) % rows
    return np.stack((positions, keys), axis=1)


class _Documents:
    def __init__(self, paths):
        self.paths = iter(paths)
        self._open_next()

    def _open_next(self):
        self.tokens = read_shard(next(self.paths))
        self.bos = np.append(np.flatnonzero(self.tokens == EOS), len(self.tokens))
        self.cursor = 0

    def pair(self, n, max_seq_len):
        # The upstream two-rank loader commits its document cursor two windows at a time.
        while True:
            cursor = self.cursor
            windows = []
            for _ in range(2):
                remaining = n + 1
                pieces = []
                while remaining and cursor + 1 < len(self.bos):
                    first, next_bos = self.bos[cursor:cursor + 2]
                    size = min(next_bos - first, max_seq_len, remaining)
                    pieces.append((first, first + size))
                    remaining -= size
                    cursor += 1
                if remaining:
                    break
                windows.append(pieces)
            if len(windows) == 2:
                self.cursor = cursor
                return windows
            self._open_next()


class _Batches(IterableDataset):
    def __init__(self, data, schedule, rank, world, steps, rows):
        self.paths = sorted(Path(data).glob("fineweb_train_*.bin"))
        self.schedule = schedule
        self.rank = rank
        self.world = world
        self.steps = steps
        self.rows = rows

    def __iter__(self):
        docs = _Documents(self.paths)
        for index in range(self.steps):
            stage, _ = self.schedule.lookup(index)
            n = stage.batch_size // 4
            max_seq_len = 896 if index < self.schedule.boundaries[1][0] else 2048
            cap = ((n // 100 + 64 + 127) // 128) * 128
            width = candidate_width(index, self.schedule)
            packed, overflow = [], []
            for original_micro in range(2):
                pair = docs.pair(n, max_seq_len)
                for original_rank, pieces in enumerate(pair):
                    if (original_micro * 2 + original_rank) % self.world != self.rank:
                        continue
                    row = np.empty(n + 1 + cap, dtype=np.int32)
                    pos = 0
                    cu = row[n + 1:]
                    cu.fill(n)
                    cu[0] = 0
                    for doc, (first, end) in enumerate(pieces, 1):
                        size = end - first
                        row[pos:pos + size] = docs.tokens[first:end]
                        pos += size
                        cu[doc] = min(pos, n)
                    packed.append(row)
                    overflow.append(bool(width and np.count_nonzero(
                        np.bincount(row[1:n+1], minlength=50257)
                    ) > width))
            packed = np.stack(packed)
            trigram = None
            if self.rows:
                keys = [_trigram_keys(row[:n], self.rows) for row in packed]
                trigram = torch.from_numpy(np.concatenate(keys)), [len(k) for k in keys]
            yield torch.from_numpy(packed), overflow, trigram


def training_loader(data, schedule, rank, world, steps, device, *, rows=None):
    dataset = _Batches(data, schedule, rank, world, steps, rows)
    loader = iter(DataLoader(dataset, batch_size=None, pin_memory=True,
                             generator=torch.Generator().manual_seed(42)))

    def read():
        with torch.cuda.device(device):
            return next(loader, None)

    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(read)
        while (batch := work.result()) is not None:
            work = executor.submit(read)
            packed, overflow, trigram = batch
            if trigram is not None:
                keys, splits = trigram
                keys = keys.to(device, non_blocking=True)
                trigram = keys.split(splits)
            yield packed.to(device, non_blocking=True), overflow, trigram
