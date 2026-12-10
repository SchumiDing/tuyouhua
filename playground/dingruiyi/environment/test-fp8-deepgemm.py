"""Numerical tests and kernel-only measurements for the fixed training shapes."""
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from model.kernel.fp8_block128_deepgemm import gemm, linear, quantize, swiglu_linear, weight_gradient

assert torch.version.cuda == '12.8' and torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False


def measure(fn):
    fn()
    fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
    ends[-1].synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


for m, n, k in ((145, 273, 257), (256, 512, 640)):
    a16 = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    b16 = torch.randn(n, k, device='cuda', dtype=torch.float32)
    a, at, sa, ar, ac, ast = quantize(a16)
    b, bt, sb, br, bc, bst = quantize(b16)
    assert torch.equal(ast, sa.T) and torch.equal(bst, sb.T)
    for x, packed in ((a16, (a, at, sa, ar, ac, ast)), (b16, (b, bt, sb, br, bc, bst))):
        if x.shape[1] % 128 == 0:
            for actual, expected in zip(packed, quantize(x, vectorize=False)):
                if actual.dtype == torch.float8_e4m3fn:
                    actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for q, qt, s, rows, cols, mm in ((a, at, sa, ar, ac, m), (b, bt, sb, br, bc, n)):
        assert torch.equal(q.view(torch.uint8).T, qt.view(torch.uint8))
        assert torch.equal(rows, s.repeat_interleave(128, 0))
        assert torch.equal(cols, s.T.repeat_interleave(128, 0))
        assert torch.count_nonzero(q[mm:].float()) == 0
        assert torch.count_nonzero(q[:, k:].float()) == 0
    ar_ref = a.float() * sa.repeat_interleave(128, 0).repeat_interleave(128, 1)
    br_ref = b.float() * sb.repeat_interleave(128, 0).repeat_interleave(128, 1)
    for dtype in (torch.bfloat16, torch.float32):
        out = torch.empty((a.shape[0], b.shape[0]), device='cuda', dtype=dtype)
        ref = (ar_ref @ br_ref.T).to(dtype)
        gemm(a, b, ar, br if dtype == torch.float32 else sb, out)
        error = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        assert error < 0.004, (dtype, error)
        print(f'deepgemm_block128=pass {m=} {n=} {k=} {dtype=} rel_l2={error:.5f}', flush=True)

def dequant(x):
    q, _, scale, *_ = quantize(x)
    return (q.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1))[:x.shape[0], :x.shape[1]]


x = torch.randn(145, 257, device='cuda', dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(273, 257, device='cuda', requires_grad=True)
grad = torch.randn(145, 273, device='cuda', dtype=torch.bfloat16)
fx, fw, fg = dequant(x), dequant(w), dequant(grad)
out = linear(x, w)
out.backward(grad)
assert w.grad.dtype == torch.float32
for name, actual, ref in (('forward', out, fx @ fw.T), ('dx', x.grad, fg @ fw), ('dw', w.grad, fg.T @ fx)):
    ref = ref.to(actual.dtype)
    error = ((actual.float() - ref.float()).norm() / ref.float().norm()).item()
    assert error < 0.004, (name, error)
    print(f'deepgemm_linear_{name}=pass rel_l2={error:.5f}', flush=True)


def test_swiglu():
    x = torch.randn(193, 768, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 384, device='cuda', requires_grad=True)
    ref_x, ref_w = (p.detach().clone().requires_grad_() for p in (x, w))
    gate, up = ref_x.float().chunk(2, dim=-1)
    out = swiglu_linear(x, w)
    ref = linear((torch.nn.functional.silu(gate) * up).bfloat16(), ref_w)
    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    for name, actual, expected in (('forward', out, ref), ('dx', x.grad, ref_x.grad), ('dw', w.grad, ref_w.grad)):
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.006, (name, error.item())
        print(f'deepgemm_swiglu_{name}=pass rel_l2={error.item():.5f}', flush=True)


def test_rope(rotary_dim):
    from model.kernel.qwen3_rope import _RoPE, _position_cache

    q = torch.randn(2, 19, 4, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 19, 2, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    freqs = torch.rand(1, 19, rotary_dim // 2, device='cuda').repeat(1, 1, 2)
    cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
    cache = _position_cache(lambda *_: (cos, sin), q, None)
    qr, kr = _RoPE.apply(q, k, *cache)
    grads = (torch.randn_like(qr), torch.randn_like(kr))
    torch.autograd.backward((qr, kr), grads)
    for x, rotated, grad in zip((q, k), (qr, kr), grads):
        ref_x = x.detach().float().requires_grad_()
        prefix, suffix = ref_x.split((rotary_dim, ref_x.shape[-1] - rotary_dim), dim=-1)
        first, second = prefix.chunk(2, dim=-1)
        ref = prefix * cos.unsqueeze(2) + torch.cat((-second, first), -1) * sin.unsqueeze(2)
        ref = torch.cat((ref, suffix), -1)
        ref.backward(grad.float())
        for actual, expected in ((rotated, ref), (x.grad, ref_x.grad)):
            error = (actual.float() - expected).norm() / expected.norm()
            assert error < 0.003, error.item()
    print(f'flashinfer_rope_forward_backward=pass {rotary_dim=}', flush=True)


def test_qwen35_norms():
    from types import SimpleNamespace

    from model.kernel.qwen3_bf16 import _gated_rmsnorm, _zero_centered_rmsnorm

    for gated in (False, True):
        x = torch.randn(131, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        gate = torch.randn_like(x, requires_grad=True)
        scale = torch.randn(128, device='cuda') * 0.01 + int(gated)
        scale.requires_grad_()
        eps = 1.0e-6
        module = SimpleNamespace(weight=scale, eps=eps, variance_epsilon=eps)
        out = _gated_rmsnorm(module, x, gate) if gated else _zero_centered_rmsnorm(module, x)
        grad = torch.randn_like(out)
        parameters = (x, scale, gate) if gated else (x, scale)
        actual = (out, *torch.autograd.grad(out, parameters, grad))
        normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        ref = normalized * scale * torch.nn.functional.silu(gate.float()) if gated else normalized * (1 + scale)
        expected = (ref, *torch.autograd.grad(ref, parameters, grad))
        for a, b in zip(actual, expected):
            error = (a.float() - b.float()).norm() / b.float().norm()
            assert error < 0.008, (gated, error.item())
        print(f'qwen35_rmsnorm_forward_backward=pass {gated=}', flush=True)


if '--head-check' in sys.argv:
    from model.kernel.fp8_head import cross_entropy_gradient, vocabulary_loss

    for vocab in (273, 50257):
        logits = torch.randn(73, (vocab + 127) // 128 * 128, device='cuda', dtype=torch.bfloat16)
        labels = torch.randint(vocab, (73,), device='cuda')
        labels[0], labels[1] = -100, vocab - 1
        count = (labels != -100).sum()
        ref = logits[:, :vocab].float().requires_grad_()
        loss = torch.nn.functional.cross_entropy(ref, labels)
        expected, = torch.autograd.grad(loss, ref)
        actual = cross_entropy_gradient(logits, labels, count, vocab) / count
        torch.testing.assert_close(loss, actual, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(expected.bfloat16(), logits[:, :vocab], rtol=0.01, atol=1e-6)
        assert logits[:, vocab:].count_nonzero() == 0
        print(f'cute_cross_entropy=pass {vocab=}', flush=True)
    x = torch.randn(193, 256, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(273, 256, device='cuda', requires_grad=True)
    labels = torch.randint(273, (193,), device='cuda')
    labels[0] = -100
    ref_loss = sum(torch.nn.functional.cross_entropy(linear(a, weight).float(), b, reduction='sum')
                   for a, b in zip(x.split(128), labels.split(128))) / (labels != -100).sum()
    loss = vocabulary_loss(x, weight, labels, 128)
    torch.testing.assert_close(loss, ref_loss)
    for a, b in zip(torch.autograd.grad(loss, (x, weight)), torch.autograd.grad(ref_loss, (x, weight))):
        assert (a.float() - b.float()).norm() / b.float().norm() < 0.01
    print('fp8_vocabulary_loss_backward=pass', flush=True)
    sys.exit()


if '--fast-check' in sys.argv:
    from torch.utils.checkpoint import checkpoint

    from model.kernel.fp8_block128_deepgemm import checkpoint_contexts

    test_swiglu()
    test_rope(128)
    test_rope(32)
    test_qwen35_norms()
    x = torch.randn(193, 384, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    w = torch.randn(256, 384, device='cuda', requires_grad=True)
    ref = linear(x, w)
    result = checkpoint(linear, x, w, use_reentrant=False, context_fn=checkpoint_contexts)
    torch.testing.assert_close(result, ref, atol=0, rtol=0)
    for a, b in zip(torch.autograd.grad(result.sum(), (x, w)), torch.autograd.grad(ref.sum(), (x, w))):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    print('fp8_checkpoint_forward_only=pass', flush=True)
    sys.exit()


if '--qwen35-dw' in sys.argv:
    import deep_gemm

    original = deep_gemm.get_num_sms()
    tokens = 512 * 1024
    try:
        for width_out, width_in in ((6144, 1024), (5632, 1024), (1024, 2816), (1024, 2048)):
            a = torch.empty((width_out, tokens), dtype=torch.float8_e4m3fn, device='cuda')
            b = torch.empty((width_in, tokens), dtype=torch.float8_e4m3fn, device='cuda')
            a.view(torch.uint8).fill_(0x30)
            b.view(torch.uint8).fill_(0x38)
            sa = torch.ones((tokens // 128, width_out), device='cuda').T
            sb = torch.ones((tokens // 128, width_in), device='cuda').T
            out = torch.empty((width_out, width_in), device='cuda')
            swapped = torch.empty((width_in, width_out), device='cuda')
            times = []
            for sms in (original, 128, 120, 112, 104):
                deep_gemm.set_num_sms(sms)
                normal = measure(lambda: gemm(a, b, sa, sb, out))

                def transpose():
                    return gemm(b, a, sb, sa, swapped).T.contiguous()

                transposed = measure(transpose)
                torch.testing.assert_close(out, swapped.T)
                times.extend(((normal, sms, 'normal'), (transposed, sms, 'swapped')))
            print(f'qwen35_dw {width_out=} {width_in=} baseline={times[0]} best={sorted(times)[:3]}', flush=True)
    finally:
        deep_gemm.set_num_sms(original)
    sys.exit()


token_count = 512 * 1024
for label, m, n, k, dtype in (
    ('mlp_forward', token_count, 3072, 1024, torch.bfloat16),
    ('mlp_dx', token_count, 1024, 3072, torch.bfloat16),
    ('mlp_dw', 3072, 1024, token_count, torch.float32),
    ('head_forward', 8192, 50304, 1024, torch.bfloat16),
):
    a16 = torch.empty((m, k), dtype=torch.bfloat16, device='cuda').uniform_(-1, 1)
    b16 = torch.empty((n, k), dtype=torch.bfloat16, device='cuda').uniform_(-1, 1)
    # Random finite inputs with known scales isolate the GEMM from quantization.
    a8 = a16.to(torch.float8_e4m3fn)
    b8 = b16.to(torch.float8_e4m3fn)
    sa = torch.ones((k // 128, m), device='cuda').T
    sb = torch.ones((n // 128, k // 128), device='cuda')
    if dtype == torch.float32:
        sb = torch.ones((k // 128, n), device="cuda").T
    out = torch.empty((m, n), device='cuda', dtype=dtype)
    if dtype == torch.float32:
        def bf16_gemm():
            torch.mm(a16, b16.T, out_dtype=torch.float32, out=out)
    else:
        def bf16_gemm():
            torch.mm(a16, b16.T, out=out)

    def fp8_gemm():
        if label == 'mlp_dw':
            return weight_gradient(a8, b8, sa, sb)
        return gemm(a8, b8, sa, sb, out)

    bf16_gemm()
    fp8_gemm()
    torch.cuda.synchronize()
    samples = [[[], []] for _ in range(2)]
    for i in range(10):
        for index in (i % 2, 1 - (i % 2)):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            (bf16_gemm, fp8_gemm)[index]()
            end.record()
            samples[index][0].append(start)
            samples[index][1].append(end)
    torch.cuda.synchronize()
    bf, fp = (statistics.median(start.elapsed_time(end) for start, end in zip(*events))
              for events in samples)
    if label == 'mlp_dw':
        gemm(a8, b8, sa, sb, out)
        actual = fp8_gemm()
        relative = ((actual - out).norm() / out.norm()).item()
        assert relative < 0.001, relative
        print(f'deepgemm_dw_fixed_shape=pass rel_l2={relative:.6f}', flush=True)
        del actual
    qa = measure(lambda: quantize(a16))
    qb = measure(lambda: quantize(b16))
    qa_scalar = measure(lambda: quantize(a16, vectorize=False))
    print(f'{label} shape={(m,n,k)} bf16_ms={bf:.4f} deepgemm_ms={fp:.4f} '
          f'speedup={bf / fp:.3f} quantize_A_ms={qa:.4f} quantize_B_ms={qb:.4f} quantize_A_scalar_ms={qa_scalar:.4f}', flush=True)
    del a16, b16, a8, b8, sa, sb, out
