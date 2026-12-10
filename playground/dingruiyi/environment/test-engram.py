"""Exercise causal Engram 2/3-gram hashing, lookup, padding and gradients."""
import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model.engram import EngramLookup, EngramPackedLookup


if '--presets-only' in sys.argv:
    import json

    from model import build_model

    for name in ('qwen3', 'qwen35'):
        config = json.loads((ROOT / f'model/{name}_8l_engram2b.json').read_text())
        with torch.device('meta'):
            model = build_model(config)
        summary = model.engram_summary
        assert len(model.model.layers) == 8
        assert 1_999_900_000 < summary['total_parameters'] <= 2_000_000_000, summary
        assert model.model.engram['lookup'].dims == (128, 384)
        assert model.lm_head.weight is model.model.embed_tokens.weight
        print(name, json.dumps(summary, sort_keys=True), flush=True)
        tiny = dict(config, num_hidden_layers=4, hidden_size=128, intermediate_size=256,
                    vocab_size=128, bos_token_id=127, eos_token_id=127, num_attention_heads=4,
                    num_key_value_heads=2, attn_implementation='eager')
        if name == 'qwen35':  # The installed linear-attention convolution requires CUDA.
            tiny['layer_types'] = ['full_attention'] * tiny['num_hidden_layers']
        tiny['engram'] = dict(config['engram'], target_parameters=10_000_000)
        model = build_model(tiny)
        ids = torch.tensor([[1, 9, 3, 9]])
        model(input_ids=ids, labels=ids).loss.backward()
        gradient = model.model.engram['lookup'].weight.grad
        assert torch.isfinite(gradient).all() and gradient.count_nonzero()
        print(f'{name}_engram_model_backward=pass', flush=True)
    sys.exit()


def check(device):
    lookup = EngramLookup(table_size=10007, num_heads=2, embedding_dim=4, pad_token_id=0, seed=3).to(device)
    ids = torch.tensor([[1, 2, 3, 4], [9, 1, 2, 3]], device=device)
    hashes = lookup.hash_ids(ids)
    assert hashes.shape == (2, 4, 2, 2)
    multipliers = lookup.multipliers.cpu().tolist()
    sizes = lookup.table_sizes.cpu().tolist()
    for row in range(2):
        tokens = ids[row].tolist()
        for t, current in enumerate(tokens):
            prev = tokens[t - 1] if t >= 1 else 0
            prev2 = tokens[t - 2] if t >= 2 else 0
            bigram = (current * multipliers[0]) ^ (prev * multipliers[1])
            trigram = bigram ^ (prev2 * multipliers[2])
            assert hashes[row, t].tolist() == [[bigram % n for n in sizes[0]],
                                               [trigram % n for n in sizes[1]]]
    bigram, trigram = lookup(ids)
    for length in range(1, 5):
        prefix = lookup(ids[:, :length])
        torch.testing.assert_close(prefix[0], bigram[:, :length])
        torch.testing.assert_close(prefix[1], trigram[:, :length])
    empty = lookup(ids[:, :0])
    assert all(x.shape == (2, 0, 2, 4) for x in empty)
    mask = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 0]], device=device)
    masked = lookup(ids, mask)
    assert all(torch.count_nonzero(x[~mask.bool()]) == 0 for x in masked)
    # After an invalid position, the next token sees padding for both prior positions.
    clean_start = lookup.hash_ids(torch.tensor([[3]], device=device))
    assert torch.equal(lookup.hash_ids(ids, mask)[0, 2], clean_start[0, 0])
    sum(x.square().sum() for x in masked).backward()
    grad = lookup.embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    clone = copy.deepcopy(lookup)
    clone.load_state_dict(lookup.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(lookup(ids), clone(ids)))
    token_map = torch.tensor([0, 99, 1, 99, 1, 99, 2, 99, 3, 99])[::2]
    compressed = EngramLookup(table_size=101, num_heads=1, embedding_dim=3,
                              pad_token_id=0, token_id_map=token_map).to(device)
    assert torch.equal(compressed.hash_ids(torch.tensor([[1, 3]], device=device)),
                       compressed.hash_ids(torch.tensor([[2, 3]], device=device)))
    return lookup.cpu(), ids.cpu(), (bigram.detach().cpu(), trigram.detach().cpu())


cpu, ids, expected = check('cpu')
packed = EngramPackedLookup(65536, (128, 384), 0, 42, 0.02)
packed_mask = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 0]])
packed_expected = packed(ids, packed_mask)
assert packed_expected.shape == (2, 4, 512)
assert packed.weight.numel() <= 65536 and packed.weight.numel() > 60000
assert torch.count_nonzero(packed_expected[~packed_mask.bool()]) == 0
packed_expected.square().sum().backward()
if torch.cuda.is_available():
    packed_cuda = copy.deepcopy(packed).cuda()
    packed_cuda.zero_grad(set_to_none=True)
    actual = packed_cuda(ids.cuda(), packed_mask.cuda())
    torch.testing.assert_close(packed_expected, actual.cpu())
    actual.square().sum().backward()
    torch.testing.assert_close(packed.weight.grad, packed_cuda.weight.grad.cpu())
    _, _, _ = check('cuda')
    gpu = copy.deepcopy(cpu).cuda()
    gpu.zero_grad(set_to_none=True)
    actual = gpu(ids.cuda())
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b.cpu())
    assert torch.equal(cpu.hash_ids(ids), gpu.hash_ids(ids.cuda()).cpu())
    mask = torch.tensor([[1, 0, 1, 1], [1, 1, 1, 0]], device='cuda')
    sum(x.square().sum() for x in gpu(ids.cuda(), mask)).backward()
    torch.testing.assert_close(cpu.embedding.weight.grad, gpu.embedding.weight.grad.cpu(), rtol=1e-5, atol=1e-5)
    wide = EngramLookup(table_size=101, num_heads=3, embedding_dim=130, pad_token_id=0)
    noncontiguous = torch.arange(24, dtype=torch.long).reshape(4, 6).T
    expected_wide = wide(noncontiguous)
    actual_wide = copy.deepcopy(wide).cuda()(noncontiguous.cuda().T.contiguous().T)
    for a, b in zip(expected_wide, actual_wide):
        torch.testing.assert_close(a, b.cpu())
    for branch in (0, 1):
        cpu.zero_grad(set_to_none=True)
        gpu.zero_grad(set_to_none=True)
        cpu(ids)[branch].sum().backward()
        gpu(ids.cuda())[branch].sum().backward()
        torch.testing.assert_close(cpu.embedding.weight.grad, gpu.embedding.weight.grad.cpu(), rtol=1e-5, atol=1e-5)
    mapped_cpu = EngramLookup(table_size=101, num_heads=2, embedding_dim=3, pad_token_id=0,
                              token_id_map=torch.tensor([0, 1, 1, 2, 3]))
    mapped_gpu = copy.deepcopy(mapped_cpu).cuda()
    mapped_ids = torch.tensor([[1, 2, 3, 4], [4, 2, 1, 0]])
    mapped_mask = torch.tensor([[1, 1, 0, 1], [1, 1, 1, 0]])
    for a, b in zip(mapped_cpu(mapped_ids, mapped_mask), mapped_gpu(mapped_ids.cuda(), mapped_mask.cuda())):
        torch.testing.assert_close(a, b.cpu())
    sum(x.sum() for x in mapped_cpu(mapped_ids, mapped_mask)).backward()
    sum(x.sum() for x in mapped_gpu(mapped_ids.cuda(), mapped_mask.cuda())).backward()
    torch.testing.assert_close(mapped_cpu.embedding.weight.grad, mapped_gpu.embedding.weight.grad.cpu())
    ids_cuda = ids.cuda()
    gpu(ids_cuda, mask)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        gpu(ids_cuda, mask)
        torch.cuda.synchronize()
    names = [event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert len(names) == 1 and '_lookup_forward' in names[0], names
    print('engram_fused_forward_kernels=1', flush=True)
    gpu.zero_grad(set_to_none=True)
    values = gpu(ids_cuda, mask)
    grads = tuple(torch.ones_like(x) for x in values)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        torch.autograd.backward(values, grads)
        torch.cuda.synchronize()
    names = [event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert sum('_lookup_backward' in name for name in names) == 1, names
    print('engram_fused_backward_lookup_kernels=1', 'total_backward_kernels=', len(names), flush=True)
print('engram_2gram_3gram_lookup=pass', 'cpu_and_cuda' if torch.cuda.is_available() else 'cpu', flush=True)
