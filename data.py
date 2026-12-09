import fcntl
import glob
import os
import re
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


class FineWeb(IterableDataset):
    def __init__(self, rank, world, batch_size, length, pattern, *, shuffle, seed,
                 shuffle_dir=None, expected_shards=0, start_step=0, pad_token_id=0):
        self.rank, self.world, self.batch_size, self.length = rank, world, batch_size, length
        self.shuffle, self.seed, self.start_step = shuffle, seed, start_step
        self.shuffle_dir = Path(shuffle_dir) if shuffle_dir else None
        self.pad_token_id = pad_token_id
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(pattern)
        if expected_shards:
            names = [Path(path).name for path in self.files]
            expected = [f'fineweb_train_{i:06d}.bin' for i in range(1, expected_shards + 1)]
            if names != expected:
                raise ValueError(f'Expected {expected_shards} consecutive FineWeb train shards, found {len(names)}')
        if shuffle and self.shuffle_dir is None:
            raise ValueError('shuffle_dir is required when shuffling')
        self.ends, self.manifest = [], []
        total = 0
        for path in self.files:
            header = np.fromfile(path, dtype='<i4', count=256)
            if len(header) != 256 or header[0] != 20240520 or header[1] != 1:
                raise ValueError(f'Unexpected FineWeb header: {path}')
            tokens = int(header[2])
            if tokens <= 0 or os.path.getsize(path) != 1024 + 2 * tokens:
                raise ValueError(f'Incomplete FineWeb shard: {path}')
            total += tokens
            self.ends.append(total)
            self.manifest.append((Path(path).name, tokens))
        if total < 2:
            raise ValueError('At least two tokens are required')
        self.total_tokens = total
        self.samples_per_epoch = (total - 1 + length - 1) // length

    def _permutation(self, epoch):
        self.shuffle_dir.mkdir(parents=True, exist_ok=True)
        path = self.shuffle_dir / f'epoch_{epoch:08d}.npy'
        with (self.shuffle_dir / f'epoch_{epoch:08d}.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                dtype = np.uint32 if self.samples_per_epoch <= np.iinfo(np.uint32).max else np.uint64
                order = np.arange(self.samples_per_epoch, dtype=dtype)
                np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).shuffle(order)
                tmp = self.shuffle_dir / f'.epoch_{epoch:08d}_{os.getpid()}.tmp'
                try:
                    with tmp.open('wb') as file:
                        np.save(file, order, allow_pickle=False)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        order = np.load(path, mmap_mode='r', allow_pickle=False)
        if order.shape != (self.samples_per_epoch,):
            raise ValueError(f'Invalid shuffle order: {path}')
        return order

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        maps = {}
        cached_epoch, cached_order = None, None
        step = self.start_step + worker
        while True:
            position = step * self.world * self.batch_size + self.rank * self.batch_size
            ids = np.empty(self.batch_size, dtype=np.int64)
            filled = 0
            while filled < self.batch_size:
                epoch, offset = divmod(position, self.samples_per_epoch)
                take = min(self.batch_size - filled, self.samples_per_epoch - offset)
                if self.shuffle:
                    if epoch != cached_epoch:
                        cached_epoch, cached_order = epoch, self._permutation(epoch)
                    ids[filled:filled + take] = cached_order[offset:offset + take]
                else:
                    ids[filled:filled + take] = np.arange(offset, offset + take)
                position += take
                filled += take

            x = np.full((self.batch_size, self.length), self.pad_token_id, dtype=np.int64)
            y = np.full((self.batch_size, self.length), -100, dtype=np.int64)
            for row, sample in enumerate(ids):
                start = int(sample) * self.length
                valid = min(self.length, self.total_tokens - start - 1)
                part = np.empty(valid + 1, dtype=np.uint16)
                shard = bisect_right(self.ends, start)
                local = start - (self.ends[shard - 1] if shard else 0)
                copied = 0
                while copied < len(part):
                    if shard not in maps:
                        maps[shard] = np.memmap(self.files[shard], dtype='<u2', mode='r', offset=1024)
                    take = min(len(part) - copied, len(maps[shard]) - local)
                    part[copied:copied + take] = maps[shard][local:local + take]
                    copied += take
                    shard += 1
                    local = 0
                x[row, :valid], y[row, :valid] = part[:-1], part[1:]
            yield torch.from_numpy(x), torch.from_numpy(y)
            step += workers
