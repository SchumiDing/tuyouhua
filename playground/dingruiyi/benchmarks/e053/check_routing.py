"""Check precomputed e053 routes, sparse gradients and updates on four CPU ranks."""

import argparse
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from lr_scheduler.e053 import TRAINING_STAGES, TrainingSchedule
from recipes.e053.data import TrigramRoute, _Batches, plan_trigram_route
from recipes.e053.memory import RoutedRows, RowRMS, RowShard


def compare(tokens, rank):
    rows, dim = 256, 8
    inputs = tokens[rank]
    ids = torch.from_numpy(inputs).long()
    previous, older = ids.roll(1), ids.roll(2)
    valid = (torch.arange(ids.numel()) >= 2) & (ids != 50256) & (previous != 50256) & (older != 50256)
    keys = ((older * 130363 + previous) * 65537 + ids).remainder(rows)
    output_grad = (torch.arange(ids.numel() * dim).view(-1, dim) % 7).bfloat16() / 4
    original = RowShard(rows, dim, dist.group.WORLD, torch.device("cpu"), 42)
    planned = RoutedRows(rows, dim, dist.group.WORLD, torch.device("cpu"), 42)
    row_opt = RowRMS(original)
    plan_opt = RowRMS(planned)
    for coalesce in (False, True):
        for _ in range(3):
            route = plan_trigram_route(tokens, rows, rank, coalesce=coalesce)
            baseline = original(keys, valid)
            owned, positions, inverse, *grad_route = route.packed.split(route.sizes)
            output = planned.prepacked(len(inputs), owned, positions, inverse, route.send, route.recv, *grad_route)
            torch.testing.assert_close(baseline, output, rtol=0, atol=0)
            baseline.backward(output_grad)
            output.backward(output_grad)
            grad0, grad1 = original.weight.grad.coalesce(), planned.weight.grad.coalesce()
            assert torch.equal(grad0.indices(), grad1.indices())
            torch.testing.assert_close(grad0.values(), grad1.values(), rtol=0, atol=0)
            row_opt.step(.09)
            plan_opt.step(.09)
            torch.testing.assert_close(original.weight, planned.weight, rtol=0, atol=0)


def check_dataset(directory):
    schedule = TrainingSchedule(TRAINING_STAGES, 2520, 40)
    old = [iter(_Batches(directory, schedule, rank, 4, 25, None)) for rank in range(4)]
    routed = [iter(DataLoader(
        _Batches(directory, schedule, rank, 4, 25, 10_000_000, True, True),
        batch_size=None,
    )) for rank in range(4)]
    for _ in range(25):
        packed, overflow, _ = zip(*(next(loader) for loader in old))
        tokens = [row[0, :32768].numpy() for row in packed]
        for rank, loader in enumerate(routed):
            row, flags, route = next(loader)
            expected = plan_trigram_route(tokens, 10_000_000, rank, coalesce=True)
            assert torch.equal(row, packed[rank]) and flags == overflow[rank]
            assert isinstance(route, TrigramRoute)
            assert tuple(route.send) == expected.send and tuple(route.recv) == expected.recv
            assert tuple(route.sizes) == expected.sizes and torch.equal(route.packed, expected.packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    try:
        rng = np.random.default_rng(73)
        tokens = rng.integers(0, 128, size=(4, 512), dtype=np.int32)
        tokens[:, ::11] = 50256
        tokens[:, 1:10] = np.arange(9)
        compare(tokens, rank)
        tokens[0] = 50256
        compare(tokens, rank)
        compare(np.full((4, 128), 50256, dtype=np.int32), rank)
        if rank == 0:
            print("Four-rank forward, sparse gradients and RowRMS updates match exactly.")
            check_dataset(opts.data)
            print("All four ranks preserve token packing and routing over 25 real FineWeb steps.")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
