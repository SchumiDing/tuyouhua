import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'vendor'))
import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

torch.manual_seed(123)
for tokens, vocab in [(513, 1009), (17, 50257)]:
    h = torch.randn(tokens, 64, device='cuda', dtype=torch.float32)
    w = torch.randn(vocab, 64, device='cuda', dtype=torch.float32) * 0.1
    target = torch.randint(0, vocab, (tokens,), device='cuda')
    a, b = h.clone().requires_grad_(), w.clone().requires_grad_()
    c, d = h.clone().requires_grad_(), w.clone().requires_grad_()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        expected = F.cross_entropy(F.linear(a, b).float(), target)
        actual = LigerFusedLinearCrossEntropyLoss(accum_dtype=torch.float32)(d, c, target)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)
    for x, y in [(a.grad, c.grad), (b.grad, d.grad)]:
        relative = (x - y).norm() / x.norm().clamp_min(1e-12)
        assert torch.isfinite(relative) and relative.item() < 0.03, relative.item()
    print(f'fused_loss_preflight=pass vocab={vocab} reference={expected.item():.6f} fused={actual.item():.6f}', flush=True)
