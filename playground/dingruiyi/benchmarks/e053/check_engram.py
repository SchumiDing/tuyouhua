"""Compare fused and reference Engram updates on four CUDA ranks."""

import argparse
import os

import numpy as np
import torch
import torch.distributed as dist

from recipes.e053.data import plan_trigram_route
from recipes.e053.memory import RoutedRows, RowRMS


def backward(table, route, grad, fuse_owner, fuse_client=False, grad_bigram=None):
    packed = route.packed.to(grad.device)
    owned, positions, inverse, *gradient_route = packed.split(route.sizes)
    groups = gradient_route.pop(0) if fuse_client else None
    output = table.prepacked(len(grad), owned, positions, inverse, route.send, route.recv,
                             *gradient_route, fuse_owner=fuse_owner, client_groups=groups,
                             early=grad_bigram is not None)
    if grad_bigram is None:
        output.backward(grad)
    else:
        table.launch_gradient_exchange(grad_bigram)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", action="store_true")
    parser.add_argument("--early", action="store_true")
    parser.add_argument("--int32", action="store_true")
    opts = parser.parse_args()
    if (opts.early or opts.int32) and not opts.client:
        parser.error("early exchange and int32 tests require client fusion")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 4
    try:
        rows = 4096
        rng = np.random.default_rng(96)
        torch.manual_seed(153 + rank)
        ref = RoutedRows(rows, 128, dist.group.WORLD, device, 701)
        fused = RoutedRows(rows, 128, dist.group.WORLD, device, 701)
        fused.weight.data.copy_(ref.weight)
        ref_opt = RowRMS(ref)
        fused_opt = RowRMS(fused, fuse_owner=True)
        stream = torch.cuda.Stream(device=device)
        main_stream = torch.cuda.current_stream(device)
        errors = []
        for step in range(8):
            tokens = rng.integers(0, 256, (4, 16384), dtype=np.int32)
            tokens[:, ::31] = 50256
            tokens[:step % 5] = 50256
            grad_bigram = None
            if opts.early:
                phrase = torch.zeros((len(tokens[rank]), 128), device=device, dtype=torch.bfloat16,
                                     requires_grad=True)
                grad_bigram = torch.randn((1, len(tokens[rank]), 768), device=device).bfloat16()
                phrase.repeat(1, 6)[None].backward(grad_bigram)
                grad = phrase.grad
            else:
                grad = torch.randn((len(tokens[rank]), 128), device=device).bfloat16()
            r0 = plan_trigram_route(tokens, rows, rank, coalesce=True)
            r1 = plan_trigram_route(tokens, rows, rank, fuse_owner=True, fuse_client=opts.client, index32=opts.int32)
            out0 = backward(ref, r0, grad, False)
            out1 = backward(fused, r1, grad, True, opts.client, grad_bigram)
            torch.testing.assert_close(out0.float(), out1.float(), rtol=0.008, atol=2e-6)
            keys, slots, values = fused.pending_rows
            assert values.dtype == torch.bfloat16 and fused.weight.grad is None
            flat = slots[slots >= 0].sort().values
            if flat.numel():
                torch.testing.assert_close(flat.long(), torch.arange(values.size(0), device=device))
            torch.testing.assert_close(keys.long(), ref.weight.grad.coalesce().indices()[0], rtol=0, atol=0)
            ref_opt.step(.03)
            stream.wait_stream(main_stream)
            with torch.cuda.stream(stream):
                fused_opt.step(.03)
            main_stream.wait_stream(stream)
            assert fused.pending_rows is None
            torch.testing.assert_close(ref_opt.t, fused_opt.t, rtol=0, atol=0)
            torch.testing.assert_close(ref_opt.v, fused_opt.v, rtol=2e-6, atol=1e-8)
            torch.testing.assert_close(ref.weight, fused.weight, rtol=2e-6, atol=5e-7)
            errors.append((ref.weight - fused.weight).abs().max().item())
        print(f"rank {rank}: 8 steps including a globally empty route, max weight error={max(errors):.3g}",
              flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
