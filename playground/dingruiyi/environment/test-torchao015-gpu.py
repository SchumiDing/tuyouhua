"""Smoke-test the optional TorchAO 0.15 overlay on an otherwise idle H200."""
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchao
from torchao.float8.float8_linear import Float8Linear

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model import build_model
from fp8 import enable_fp8

torch.set_num_threads(1)
assert torch.cuda.get_device_capability() == (9, 0)
assert torchao.__version__.startswith('0.15.0')
assert any('torchao/_C' in name for name in torch.ops.loaded_libraries)
for name in ('config.json', 'qwen35.json', 'qwen3_mhc.json', 'qwen35_mhc.json'):
    config = json.loads((ROOT / 'model' / name).read_text())
    config.update(vocab_size=257, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                  num_attention_heads=1, num_key_value_heads=1, head_dim=128,
                  bos_token_id=256, eos_token_id=256, attn_implementation='flash_attention_3')
    if 'mhc' in config:
        config['mhc'] = dict(streams=4, sinkhorn_iterations=4, checkpoint_group_size=2)
    if config['model_type'] == 'qwen3_5':
        config.update(linear_num_key_heads=1, linear_num_value_heads=1,
                      linear_key_head_dim=128, linear_value_head_dim=128)
    torch.manual_seed(9)
    ref = build_model(config).cuda().train()
    test = copy.deepcopy(ref).cuda().train()
    for m in (ref, test):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    enable_fp8(test, loss_chunk_size=31)
    assert isinstance(test.lm_head, Float8Linear)
    assert test.lm_head.weight is test.model.embed_tokens.weight
    ids = torch.randint(0, 257, (2, 33), device='cuda')
    targets = torch.randint(0, 257, (2, 33), device='cuda')
    targets[0, -1] = -100
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = ref.model(input_ids=ids).last_hidden_state
        reference_loss = F.cross_entropy(ref.lm_head(hidden).reshape(-1, 257).float(), targets.reshape(-1))
        fp8_loss = test(input_ids=ids, labels=targets)
    reference_loss.backward()
    fp8_loss.backward()
    assert torch.isfinite(fp8_loss) and abs(fp8_loss.item() - reference_loss.item()) < 0.03
    assert all(p.dtype == torch.float32 and p.grad is not None and torch.isfinite(p.grad).all()
               for p in test.parameters())
    ref_grad = ref.model.embed_tokens.weight.grad
    fp8_grad = test.model.embed_tokens.weight.grad
    relative_error = ((ref_grad - fp8_grad).norm() / ref_grad.norm()).item()
    assert relative_error < 0.3, relative_error
    print(f'{name}: fp8 loss={fp8_loss.item():.5f}, reference={reference_loss.item():.5f}, '
          f'embedding_grad_relative_error={relative_error:.5f}, FP32_master=pass', flush=True)
    del ref, test, hidden, reference_loss, fp8_loss
    torch.cuda.empty_cache()
