"""Pack the upstream document windows and prefetch an optimizer step."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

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


class TrigramRoute(NamedTuple):
    packed: torch.Tensor
    sizes: tuple[int, ...]
    send: tuple[int, ...]
    recv: tuple[int, ...]


def plan_trigram_route(tokens, rows, rank, *, coalesce=False, fuse_owner=False, fuse_client=False, index32=False):
    """Reconstruct the same sorted requests and source-major owner layout on each rank."""
    world = len(tokens)
    local_rows = rows // world
    bounds = np.arange(world + 1, dtype=np.int64) * local_rows
    request_keys, offsets = [], []
    for client, ids in enumerate(tokens):
        pairs = _trigram_keys(ids, rows)
        if client == rank:
            positions = pairs[:, 0]
            unique, inverse = np.unique(pairs[:, 1], return_inverse=True)
        else:
            unique = np.unique(pairs[:, 1])
        request_keys.append(unique)
        offsets.append(np.searchsorted(unique, bounds))
    send = tuple(np.diff(offsets[rank]).tolist())
    recv = tuple(int(end[rank + 1] - end[rank]) for end in offsets)
    owner_keys = np.concatenate([
        keys[end[rank]:end[rank + 1]] for keys, end in zip(request_keys, offsets)
    ]) - rank * local_rows
    arrays = [owner_keys, positions, inverse]
    if fuse_client:
        mapping = np.full(tokens[rank].size, -1, dtype=np.int64)
        mapping[positions] = inverse
        counts = np.bincount(inverse, minlength=sum(send))
        groups = np.argsort(inverse, kind="stable")
        arrays = [owner_keys, mapping, np.cumsum(np.r_[0, counts]), positions[groups]]
    if coalesce or fuse_owner:
        owner_unique, owner_inverse = np.unique(owner_keys, return_inverse=True)
        if fuse_owner:
            # Each sender requests distinct rows, so one slot per rank suffices.
            slots = np.full((owner_unique.size, world), -1, dtype=np.int64)
            first = 0
            for source, count in enumerate(recv):
                end = first + count
                slots[owner_inverse[first:end], source] = np.arange(first, end)
                first = end
            arrays.extend((owner_unique, slots.ravel()))
        else:
            arrays.extend((owner_unique, owner_inverse))
    sizes = tuple(int(x.size) for x in arrays)
    dtype = np.int32 if index32 else np.int64
    return TrigramRoute(torch.from_numpy(np.concatenate(arrays, dtype=dtype)), sizes, send, recv)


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
    def __init__(self, data, schedule, rank, world, steps, rows, route=False, coalesce=False, fuse_owner=False, fuse_client=False, index32=False):
        self.paths = sorted(Path(data).glob("fineweb_train_*.bin"))
        self.schedule = schedule
        self.rank = rank
        self.world = world
        self.steps = steps
        self.rows = rows
        self.route = route
        self.coalesce = coalesce
        self.fuse_owner = fuse_owner
        self.fuse_client = fuse_client
        self.index32 = index32

    def __iter__(self):
        docs = _Documents(self.paths)
        for index in range(self.steps):
            stage, _ = self.schedule.lookup(index)
            n = stage.batch_size // 4
            max_seq_len = 896 if index < self.schedule.boundaries[1][0] else 2048
            cap = ((n // 100 + 64 + 127) // 128) * 128
            width = candidate_width(index, self.schedule)
            packed, overflow, all_tokens = [], [], []
            for original_micro in range(2):
                pair = docs.pair(n, max_seq_len)
                for original_rank, pieces in enumerate(pair):
                    assigned = (original_micro * 2 + original_rank) % self.world == self.rank
                    if not assigned and not self.route:
                        continue
                    row = np.empty(n + 1 + (cap if assigned else 0), dtype=np.int32)
                    pos = 0
                    cu = row[n + 1:]
                    if assigned:
                        cu.fill(n)
                        cu[0] = 0
                    for doc, (first, end) in enumerate(pieces, 1):
                        size = end - first
                        row[pos:pos + size] = docs.tokens[first:end]
                        pos += size
                        if assigned:
                            cu[doc] = min(pos, n)
                    if self.route:
                        all_tokens.append(row[:n])
                    if not assigned:
                        continue
                    packed.append(row)
                    overflow.append(bool(width and np.count_nonzero(
                        np.bincount(row[1:n+1], minlength=50257)
                    ) > width))
            packed = np.stack(packed)
            trigram = None
            if self.route:
                trigram = plan_trigram_route(all_tokens, self.rows, self.rank,
                                             coalesce=self.coalesce, fuse_owner=self.fuse_owner,
                                             fuse_client=self.fuse_client, index32=self.index32)
            elif self.rows:
                keys = [_trigram_keys(row[:n], self.rows) for row in packed]
                trigram = torch.from_numpy(np.concatenate(keys)), [len(k) for k in keys]
            yield torch.from_numpy(packed), overflow, trigram


def training_loader(data, schedule, rank, world, steps, device, *,
                    rows=None, route=False, coalesce=False, async_transfer=False, fuse_owner=False, fuse_client=False, index32=False):
    if route and (world != 4 or not rows or rows % world):
        raise ValueError("Precomputed routing requires a four-way trigram table")
    if (async_transfer or fuse_owner or fuse_client) and not route:
        raise ValueError("Async transfer and fusion require precomputed routing")
    dataset = _Batches(data, schedule, rank, world, steps, rows, route, coalesce, fuse_owner, fuse_client, index32)
    loader = iter(DataLoader(dataset, batch_size=None, pin_memory=True,
                             generator=torch.Generator().manual_seed(42)))
    transfer_stream = torch.cuda.Stream(device=device) if async_transfer else None

    def transfer(batch):
        packed, overflow, trigram = batch
        if isinstance(trigram, TrigramRoute):
            trigram = trigram._replace(packed=trigram.packed.to(device, non_blocking=True))
        elif trigram is not None:
            keys, splits = trigram
            keys = keys.to(device, non_blocking=True)
            trigram = keys.split(splits)
        return packed.to(device, non_blocking=True), overflow, trigram

    def read():
        with torch.cuda.device(device):
            batch = next(loader, None)
            if batch is None or transfer_stream is None:
                return batch
            with torch.cuda.stream(transfer_stream):
                gpu_batch = transfer(batch)
                return gpu_batch, transfer_stream.record_event()

    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(read)
        while (batch := work.result()) is not None:
            work = executor.submit(read)
            if transfer_stream is None:
                yield transfer(batch)
            else:
                (packed, overflow, trigram), ready = batch
                stream = torch.cuda.current_stream(device)
                stream.wait_event(ready)
                packed.record_stream(stream)
                trigram.packed.record_stream(stream)
                yield packed, overflow, trigram
