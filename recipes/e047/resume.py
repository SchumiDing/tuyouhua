"""Restore the replicated and owner-sharded state before continuing a run."""
import json
import math

import numpy as np
import torch

from lr_scheduler.e047 import batches_consumed

from .data import batch_cursor, batches


def check_tensor(tensor, *, nonnegative=False):
    low, high = torch.aminmax(tensor)
    low, high = low.item(), high.item()
    if not (math.isfinite(low) and math.isfinite(high)) or (nonnegative and low < 0):
        raise ValueError('Invalid optimizer tensor range')
    return low, high


@torch.no_grad()
def restore(parent, cfg, core, muon, adam, tables, paths, rank, world, device):
    directory = parent/'checkpoints'
    def load(name):
        return torch.load(directory/name, weights_only=True, mmap=True, map_location='cpu')

    receipt = json.loads((parent/'summary.json').read_text())
    dense = load('dense.pt')
    step = dense['step']
    assert receipt['status'] == 'completed' and step == cfg['resume_step'] == receipt['steps']
    for key in ('seed', 'width', 'layers', 'heads', 'ff', 'rows', 'dims', 'vocab', 'eos',
                'data', 'world_size', 'micro_batch', 'length', 'accumulation', 'head_mode',
                'ce_chunk', 'warmup', 'muon_lr', 'adam_lr', 'head_lr', 'table_lr',
                'validation_length', 'validation_micro_batch', 'validation_tokens', 'local_copy',
                'attention_windows', 'matched_window', 'value_layers', 'normuon', 'document_attention',
                'memory_readout', 'rotary_fraction', 'rotary_base', 'sample_size', 'fast_residual',
                'align_training_rows', 'embed_lr', 'logit_cap', 'row_rms', 'specialized_lrs', 'table_beta1', 'head_beta1', 'bigram_readout',
                'adaptive_cutoffs', 'continuation_rows', 'value_group_ids', 'trunk_fp8', 'align_max_gap', 'align_batches', 'average_rows', 'batch_stages', 'final_batch_repeats', 'full_windows_after', 'batch_lr_power', 'output_width', 'routed_layers', 'hash_experts', 'global_table_adam', 'table_beta2', 'table_eps', 'table_wd', 'zero_tables', 'continuation_orders', 'continuation_protect', 'auxiliary_token_points', 'auxiliary_step_points'):
        if cfg.get(key) != dense['config'].get(key):
            raise ValueError(f'Incompatible checkpoint setting {key}')
    core.load_state_dict(dense['model'], strict=True)
    muon.load_state_dict(dense['muon'])
    adam.load_state_dict(dense['adam'])
    for optim, fields in ((muon, ['momentum_buffer']), (adam, ['exp_avg', 'exp_avg_sq'])):
        for group in optim.param_groups:
            for p in group['params']:
                state = optim.state[p]
                for field in fields:
                    t = state[field]
                    assert t.shape == p.shape and t.device == device
                    check_tensor(t, nonnegative=(field == 'exp_avg_sq'))
                if optim is adam:
                    assert state['step'].item() == step
    del dense
    owner = load(f'rows-rank{rank}.pt')
    if 'token_counts' in owner:
        core.token_counts.copy_(owner['token_counts'])
    consumed = owner['consumed_microbatches']
    assert (owner['step'], owner['rank'], owner['world']) == (step, rank, world)
    assert consumed == batches_consumed(step,cfg)
    row_checks = []
    for table, saved in zip(tables, owner['tables'], strict=True):
        fields = dict(weight=table.shard.weight, v=table.v, t=table.t)
        if hasattr(table,'m'):
            fields['m'] = table.m
        for key,dest in fields.items():
            assert dest.dtype == saved[key].dtype and dest.shape == saved[key].shape
            dest.copy_(saved[key])
            check_tensor(dest, nonnegative=key in ('v', 't'))
        lo, hi = torch.aminmax(table.t)
        assert 0 <= lo.item() <= hi.item() <= step and hi.item() > 0
        row_checks.append(dict(rows=table.t.numel(), touched=table.t.count_nonzero().item(),
                               min_updates=lo.item(), max_updates=hi.item()))
    torch.set_rng_state(owner['cpu_rng'])
    torch.cuda.set_rng_state(owner['cuda_rng'], device)
    del owner
    local = cfg['length'] * cfg['micro_batch']
    if cfg.get('align_training_rows'):
        from .data import aligned_batches, read_shard
        x,y,path,start,offsets = next(aligned_batches(paths,cfg['micro_batch'],cfg['length'],rank,world,
                                            device,cfg['eos'],consumed,with_offsets=True,
                                            max_gap=cfg.get('align_max_gap'),align_batches=cfg.get('align_batches')))
        expected = read_shard(path)[offsets[:,None]+np.arange(cfg['length']+1)]
        assert np.array_equal(x.cpu().numpy(),expected[:,:-1]) and np.array_equal(y.cpu().numpy(),expected[:,1:])
        offset = int(offsets[0])
    else:
        index, start = batch_cursor(paths, local, world, consumed)
        path = paths[index]
        offset = start + rank * local
        expected = np.fromfile(path, dtype='<u2', count=local+1, offset=1024+2*offset)
        x, y = next(batches(paths, cfg['micro_batch'], cfg['length'], rank, world, device, consumed))
        assert np.array_equal(x.flatten().cpu().numpy(), expected[:-1])
        assert np.array_equal(y.flatten().cpu().numpy(), expected[1:])
    audit = dict(rank=rank, muon_parameters=len(muon.state), adam_parameters=len(adam.state),
                 adam_step=step, row_tables=row_checks, consumed_microbatches=consumed,
                 next_shard=path.name, next_global_offset=start,
                 next_rank_offset=offset, checked_next_targets=local)
    return receipt, audit
