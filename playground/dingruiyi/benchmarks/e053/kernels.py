"""Compare the e053 Hopper kernels against their reference implementations."""

import argparse
from types import SimpleNamespace

import torch

from model.e047.memory import RowRMS


def elapsed(fn, repeats=10):
    for _ in range(3):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def rows():
    from model.kernel.e053.row_rms import update_rows

    base = torch.randn((8192, 128), device="cuda") / 5
    shard = SimpleNamespace(weight=torch.nn.Parameter(base.clone()), world=4, local_rows=len(base))
    ref = RowRMS(shard)
    weight = base.clone()
    variance = torch.zeros_like(ref.v)
    clock = torch.zeros_like(ref.t)
    bias = 1 - ref.beta ** torch.arange(5, device="cuda", dtype=torch.int32)
    for step in range(4):
        keys = (torch.arange(2048, device="cuda") * 4 + step % 2).long()
        gradients = torch.randn((len(keys), 128), device="cuda")
        shard.weight.grad = torch.sparse_coo_tensor(keys[None], gradients, weight.shape)
        ref.step(.09)
        update_rows(weight, variance, clock, bias, keys, gradients, .09, 4, .97)
    torch.testing.assert_close(weight, shard.weight, rtol=1e-5, atol=2e-7)
    torch.testing.assert_close(variance, ref.v, rtol=1e-5, atol=1e-8)
    assert torch.equal(clock, ref.t)
    print("RowRMS max weight error", (weight - shard.weight).detach().abs().max().item(), flush=True)


def mlp():
    from model.kernel.e053.fp8 import linear
    from model.kernel.e053.triton_kernels import FusedLinearReLUSquareFunction

    for tokens in (32768, 65536, 98304):
        x = torch.randn((1, tokens, 768), device="cuda", dtype=torch.bfloat16).requires_grad_()
        w1 = (torch.randn((3072, 768), device="cuda", dtype=x.dtype) / 768 ** .5).requires_grad_()
        w2 = (torch.randn_like(w1) / 3072 ** .5).requires_grad_()
        seed = torch.randn_like(x)

        def get_grad(fn):
            y = fn(x, w1, w2)
            return y, torch.autograd.grad(y, (x, w1, w2), seed)

        def reference(x, w1, w2):
            return FusedLinearReLUSquareFunction.apply(x, w1, w2)

        def candidate(x, w1, w2):
            return linear(linear(x, w1).relu().square(), w2.T)

        def fused(x, w1, w2):
            return linear(linear(x, w1), w2.T, relu_square=True)

        ref, ref_grads = get_grad(reference)
        out, grads = get_grad(fused)
        errors = [(a.float() - b.float()).norm().div(a.float().norm()).item()
                  for a, b in zip((ref, *ref_grads), (out, *grads))]
        assert max(errors) < .15, errors
        print(tokens, "relative L2", errors, "BF16 ms", elapsed(lambda: get_grad(reference)),
              "block128 FP8 ms", elapsed(lambda: get_grad(candidate)),
              "fused ReLU² + block128 FP8 ms", elapsed(lambda: get_grad(fused)), flush=True)


if __name__ == "__main__":
    choices = {"rows": rows, "mlp": mlp}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=choices)
    args = parser.parse_args()
    torch.manual_seed(123)
    choices[args.test]()
