"""Measure the client and owner kernels with real FineWeb routing shapes on one GPU."""

import argparse
import json
from types import SimpleNamespace

import torch

from lr_scheduler.e053 import TRAINING_STAGES, TrainingSchedule
from model.kernel.e053.row_rms import update_owner_rows
from model.kernel.e053.trigram_route import expand_rows
from recipes.e053.data import _Batches, plan_trigram_route
from recipes.e053.memory import RowRMS


def cuda_ms(fn, repeats=150):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(repeats):
        fn()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) / repeats


def measure_clients(n, dim, reference, fused):
    _, pos, inverse, _, _ = reference.packed.cuda().split(reference.sizes)
    _, mapping, offsets, groups, _, _ = fused.packed.cuda().split(fused.sizes)
    values = torch.randn((sum(reference.send), dim), device="cuda", dtype=torch.bfloat16,
                         requires_grad=True)
    adjoint = torch.randn((n, dim), device="cuda", dtype=torch.bfloat16)

    def unpack():
        return values.new_zeros((n, dim)).index_copy_(0, pos, values[inverse])

    def unpack_fused():
        return expand_rows(values, mapping, offsets, groups)

    y0, y1 = unpack(), unpack_fused()
    torch.testing.assert_close(y0, y1, rtol=0, atol=0)
    g0, = torch.autograd.grad(y0, values, adjoint, retain_graph=True)
    g1, = torch.autograd.grad(y1, values, adjoint, retain_graph=True)
    torch.testing.assert_close(g0, g1, rtol=0, atol=0)
    return dict(client_reference_fwd_ms=cuda_ms(unpack),
                client_fused_fwd_ms=cuda_ms(unpack_fused),
                client_reference_bwd_ms=cuda_ms(lambda: torch.autograd.grad(y0, values, adjoint, retain_graph=True)),
                client_fused_bwd_ms=cuda_ms(lambda: torch.autograd.grad(y1, values, adjoint, retain_graph=True)))


@torch.no_grad()
def measure_owners(ref_opt, fused_opt, reference, fused):
    shard = ref_opt.shard
    other = fused_opt.shard
    _, _, _, keys, inverse = reference.packed.cuda().split(reference.sizes)
    _, _, _, _, fused_keys, slots = fused.packed.cuda().split(fused.sizes)
    torch.testing.assert_close(keys, fused_keys, rtol=0, atol=0)
    grad = torch.randn((sum(reference.recv), shard.weight.shape[1]), device="cuda",
                       dtype=torch.bfloat16)

    def reference_step():
        values = grad.float()
        reduced = values.new_zeros((keys.numel(), values.size(1))).index_add_(0, inverse, values)
        shard.weight.grad = torch.sparse_coo_tensor(keys[None], reduced, shard.weight.shape,
                                                   is_coalesced=True)
        ref_opt.step(.03)

    def fused_step():
        update_owner_rows(other.weight, fused_opt.v, fused_opt.t, fused_opt.bias_fix,
                          keys, slots, grad, .03, other.world, fused_opt.beta)

    ref_ms = cuda_ms(reference_step)
    fused_ms = cuda_ms(fused_step)
    torch.testing.assert_close(shard.weight[keys], other.weight[keys], rtol=3e-6, atol=1.5e-5)
    torch.testing.assert_close(ref_opt.v[keys], fused_opt.v[keys], rtol=3e-6, atol=1e-8)
    torch.testing.assert_close(ref_opt.t, fused_opt.t, rtol=0, atol=0)
    return dict(owner_reference_ms=ref_ms, owner_fused_ms=fused_ms,
                owner_weight_max_error=(shard.weight[keys] - other.weight[keys]).abs().max().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data")
    args = p.parse_args()
    torch.manual_seed(42)
    rows, dim, world = 10_000_000, 128, 4
    local_rows = rows // world
    schedule = TrainingSchedule(TRAINING_STAGES, 2520, 40)
    loaders = [iter(_Batches(args.data, schedule, rank, world, 3, None)) for rank in range(world)]
    opts = [RowRMS(SimpleNamespace(weight=torch.zeros((local_rows, dim), device="cuda"),
                                   local_rows=local_rows, world=world), fuse_owner=fused)
            for fused in (False, True)]
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
    for rank, batches in enumerate(zip(*loaders)):
        tokens = [packed[0, :32768].numpy() for packed, _, _ in batches]
        ref = plan_trigram_route(tokens, rows, rank, coalesce=True)
        fused = plan_trigram_route(tokens, rows, rank, fuse_owner=True, fuse_client=True)
        result = dict(rank=rank, client_entries=sum(ref.send), owner_entries=sum(ref.recv),
                      owner_unique=ref.sizes[-2])
        result.update(measure_clients(len(tokens[rank]), dim, ref, fused))
        result.update(measure_owners(*opts, ref, fused))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
