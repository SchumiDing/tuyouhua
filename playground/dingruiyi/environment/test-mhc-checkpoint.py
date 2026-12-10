"""CPU check that nested mHC checkpoints preserve losses and parameter gradients."""
import copy
import inspect
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model import build_model
from model.mhc import HyperBlock, HyperConnection, HyperGroup, HyperHead

torch.set_num_threads(1)
for name in ('qwen3_mhc.json', 'qwen35_mhc.json'):
    config = json.loads((ROOT / 'model' / name).read_text())
    config.update(vocab_size=257, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                  bos_token_id=256, eos_token_id=256, attn_implementation='sdpa')
    config['mhc'] = dict(streams=4, sinkhorn_iterations=4, checkpoint_group_size=2)
    if config['model_type'] == 'qwen3_5':
        # This CPU-only equivalence test uses Transformers' reference operators;
        # actual H200 training uses the installed FLA and causal-conv1d kernels.
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35
        qwen35.causal_conv1d_fn = inspect.unwrap(qwen35.causal_conv1d_fn)
        qwen35.torch_chunk_gated_delta_rule = inspect.unwrap(qwen35.torch_chunk_gated_delta_rule)
        config.update(linear_num_key_heads=2, linear_num_value_heads=2,
                      linear_key_head_dim=32, linear_value_head_dim=32,
                      rope_parameters=dict(rope_type='default', rope_theta=10000,
                                           partial_rotary_factor=0.5, mrope_section=[2, 1, 1],
                                           mrope_interleaved=True))
    torch.manual_seed(3)
    model = build_model(config).train()
    checked = copy.deepcopy(model).train()
    checked.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert all(m.gradient_checkpointing for m in checked.modules()
               if isinstance(m, (HyperGroup, HyperBlock, HyperConnection, HyperHead)))
    block_checked = copy.deepcopy(model).train()
    block_checked.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    block_checked.model.checkpoint_blocks_only()
    ids = torch.randint(0, 257, (2, 16))
    targets = torch.randint(0, 257, (2, 16))
    losses = []
    for m in (model, checked, block_checked):
        hidden = m.model(input_ids=ids).last_hidden_state
        loss = F.cross_entropy(m.lm_head(hidden).reshape(-1, 257), targets.reshape(-1))
        loss.backward()
        losses.append(loss.detach())
    for other, loss in zip((checked, block_checked), losses[1:]):
        torch.testing.assert_close(losses[0], loss, rtol=1e-6, atol=1e-6)
        for (n, a), (n2, b) in zip(model.named_parameters(), other.named_parameters()):
            assert n == n2 and a.grad is not None and b.grad is not None, n
            torch.testing.assert_close(a.grad, b.grad, rtol=3e-5, atol=3e-6, msg=lambda m: f'{name} {n}: {m}')
    print(f'{name}: nested and block checkpoints match loss and gradients', flush=True)
