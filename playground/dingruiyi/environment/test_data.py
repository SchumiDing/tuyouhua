import tempfile
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from data import FineWeb


def run(root, shuffle, start_step=0, steps=6):
    loaders = []
    for rank in range(2):
        dataset = FineWeb(rank, 2, 2, 4, str(root / 'fineweb_train_*.bin'),
                          shuffle=shuffle, seed=42, shuffle_dir=root / 'orders',
                          expected_shards=5, start_step=start_step, pad_token_id=99)
        loaders.append(iter(DataLoader(dataset, batch_size=None, num_workers=2)))
    rows = []
    for _ in range(steps):
        for loader in loaders:
            x, y = next(loader)
            rows.extend((a.tolist(), b.tolist()) for a, b in zip(x, y))
    del loaders
    return rows


with tempfile.TemporaryDirectory(prefix='fineweb-test-') as directory:
    root = Path(directory)
    tokens = np.arange(39, dtype='<u2')
    offset = 0
    for i, size in enumerate([3, 6, 1, 14, 15], 1):
        header = np.zeros(256, dtype='<i4')
        header[:3] = [20240520, 1, size]
        with (root / f'fineweb_train_{i:06d}.bin').open('wb') as file:
            header.tofile(file)
            tokens[offset:offset + size].tofile(file)
        offset += size
    samples = (len(tokens) - 1 + 3) // 4
    for shuffle in (False, True):
        rows = run(root, shuffle)
        sample_ids = []
        for x, y in rows:
            sample = x[0] // 4
            sample_ids.append(sample)
            start = sample * 4
            valid = min(4, len(tokens) - start - 1)
            assert x[:valid] == tokens[start:start + valid].tolist()
            assert y[:valid] == tokens[start + 1:start + valid + 1].tolist()
            assert x[valid:] == [99] * (4 - valid)
            assert y[valid:] == [-100] * (4 - valid)
        for epoch in range(len(sample_ids) // samples):
            order = sample_ids[epoch * samples:(epoch + 1) * samples]
            assert sorted(order) == list(range(samples))
            if not shuffle:
                assert order == list(range(samples))
        if shuffle:
            assert sample_ids[:samples] != list(range(samples))
            assert sample_ids[:samples] != sample_ids[samples:2 * samples]
        assert run(root, shuffle, start_step=2, steps=2) == rows[2 * 4:4 * 4]
    try:
        FineWeb(0, 1, 1, 4, str(root / 'fineweb_train_*.bin'),
                shuffle=False, seed=42, expected_shards=6)
        raise AssertionError('Missing shard was accepted')
    except ValueError:
        pass
print('data_preflight=pass shuffle_and_order_full_coverage workers=2', flush=True)
