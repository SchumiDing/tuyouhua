"""Single-node e047 training. Execute with launch.py."""
import json
import math
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel

from lr_scheduler.e047 import auxiliary_weights, batch_repeats, batches_consumed, ema_due, lr_factor, validation_due
from model import build_model
from model.e047.memory import ngrams, RowAdam, RowShard, RowRMS

from .data import batches, training_loader


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def batch_loss(core, shards, x, y, cfg):
    keys = ngrams(x, cfg['eos'], cfg['rows'])
    features = [s(ids, valid) for s, (ids, valid) in zip(shards, keys)]
    fp8 = nullcontext()
    if cfg.get('trunk_fp8') and core.training:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling
        fp8 = te.autocast(recipe=DelayedScaling(amax_history_len=16, amax_compute_algo='max'))
    with torch.autocast('cuda', dtype=torch.bfloat16), fp8:
        return core(x, features, y)


def memory_stats(device):
    return dict(rank=device.index, allocated_bytes=torch.cuda.max_memory_allocated(device),
                reserved_bytes=torch.cuda.max_memory_reserved(device))


def gather(obj, world):
    results = [None] * world
    dist.all_gather_object(results, obj)
    return results


def gather_step_metrics(avg, primary, seconds, memory, touched, world):
    primary = avg if primary is None else primary
    scalars = avg.new_tensor([seconds, memory['allocated_bytes'], memory['reserved_bytes'], *touched],
                             dtype=torch.float64)
    local = torch.cat((torch.stack((avg, primary)).double(), scalars))
    gathered = local.new_empty(world * local.numel())
    dist.all_gather_into_tensor(gathered, local)
    values = gathered.view(world, -1).tolist()
    ranks = [
        dict(rank=rank, allocated_bytes=int(allocated), reserved_bytes=int(reserved),
             touched_rows=[int(rows) for rows in counts])
        for rank, (_, _, _, allocated, reserved, *counts) in enumerate(values)
    ]
    return (sum(row[0] for row in values) / world, sum(row[1] for row in values) / world,
            max(row[2] for row in values), ranks)


@torch.inference_mode()
def validate(core, shards, folder, cfg, rank, world, device):
    core.eval()
    total = cfg['validation_tokens']
    micro, length = cfg['validation_micro_batch'], cfg['validation_length']
    stride = micro * world * length
    assert total % stride == 0
    data = batches([folder/'fineweb_val_000000.bin'], micro, length, rank, world, device)
    nll = torch.zeros((), dtype=torch.float64, device=device)
    for _ in range(total // stride):
        x, y = next(data)
        nll += batch_loss(core, shards, x, y, cfg).double() * y.numel()
    dist.all_reduce(nll)
    return nll.item()/total


def train(run):
    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        _train(run, prefetcher)


def _train(run, prefetcher):
    setup_start = perf_counter()
    cfg = yaml.safe_load((run/'config.resolved.yaml').read_text())
    obsolete = {'race_train_until_seconds', 'anneal_time_fraction', 'ema_time_fraction'}.intersection(cfg)
    if obsolete:
        raise ValueError(f'Replace wall-clock schedule fields {sorted(obsolete)} with steps, anneal_after and ema_start')
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    world = dist.get_world_size()
    assert world == cfg['world_size'] and world in (2, 4)
    group = dist.new_group(backend='nccl')
    torch.manual_seed(cfg['seed'])
    core = build_model({'model_type': 'e047', **cfg}).to(device)
    ddp = DistributedDataParallel(core, device_ids=[rank], broadcast_buffers=False,
                                  gradient_as_bucket_view=True)
    if cfg.get('bf16_reduce'):
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
        ddp.register_comm_hook(None, bf16_compress_hook)
    shards = [RowShard(rows, dim, group, device, cfg['seed'] + 100 * (i+1))
              for i, (rows, dim) in enumerate(zip(cfg['rows'], cfg['dims']))]
    if cfg.get('zero_tables'):
        for shard in shards:
            shard.weight.data.zero_()
    if cfg.get('global_table_adam'):
        from model.kernel.e047.table_adam import GlobalRowAdam
        tables = [GlobalRowAdam(s, cfg) for s in shards]
    else:
        tables = ([RowRMS(s) for s in shards] if cfg.get('row_rms') else
                  [RowAdam(s, cfg.get('table_beta1', .9), fused=cfg.get('fused_row_adam', False))
                   for s in shards])
    dense_params = sum(p.numel() for p in core.parameters())
    local_table_params = sum(s.weight.numel() for s in shards)
    stored_counts = 0 if core.continuations is None else sum(b.numel() for b in core.continuations.buffers())
    nparams = dense_params + sum(gather(local_table_params, world))
    assert nparams+stored_counts < 2_000_000_000
    assert nparams == cfg['expected_parameters'] and 500_000_000 < nparams < 2_000_000_000
    matrices = [p for b in core.blocks for p in b.parameters() if p.ndim == 2]
    output_params = [core.head.weight]
    if core.adaptive_head is not None:
        output_params.append(core.adaptive_head.routes)
    special = {id(p) for p in matrices + output_params}
    if cfg.get('normuon'):
        from .normuon import NorMuon
        qkv = [b.qkv.weight for b in core.blocks if b.qkv is not None]
        polar_group = dist.group.WORLD if cfg.get('normuon_sharded', False) else None
        muon = NorMuon(matrices, qkv, lr=cfg['muon_lr'], polar_group=polar_group,
                       fused_apply=cfg.get('normuon_fused_apply', False))
    else:
        muon = torch.optim.Muon(matrices, lr=cfg['muon_lr'], momentum=0.95, weight_decay=cfg.get('muon_wd', .1))
    adam_groups = [
        dict(params=[p for p in core.parameters() if id(p) not in special], peak=cfg['adam_lr']),
        dict(params=output_params, peak=cfg['head_lr'], weight_decay=cfg.get('head_wd', .1))]
    if 'embed_lr' in cfg:
        embeddings = [core.embed.weight]
        if core.value_layers:
            embeddings.append(core.values.weight)
            if core.second_values is not None:
                embeddings.append(core.second_values.weight)
        embedding_ids = {id(p) for p in embeddings}
        adam_groups[0]['params'] = [p for p in adam_groups[0]['params'] if id(p) not in embedding_ids]
        adam_groups.append(dict(params=embeddings, peak=cfg['embed_lr'], betas=(0.7, 0.95), weight_decay=cfg.get('embed_wd', .1)))
    if 'specialized_lrs' in cfg:
        rates = cfg['specialized_lrs']
        shared = adam_groups[0]
        groups = {k: [] for k in rates}
        eligible = {id(p) for p in shared['params']}
        for name,p in core.named_parameters():
            if id(p) not in eligible:
                continue
            if name.startswith(('projections.', 'read_values.', 'bigram_readout.', 'output_projection.')):
                groups['projection'].append(p)
            elif name in ('input_mix','skip_mix','bigram_mix','value_mix','gates'):
                groups['mix'].append(p)
            elif 'gate' in name:
                groups['gate'].append(p)
        selected = {id(p) for params in groups.values() for p in params}
        shared['params'] = [p for p in shared['params'] if id(p) not in selected]
        for key,params in groups.items():
            if params:
                adam_groups.append(dict(params=params, peak=rates[key], weight_decay=0., betas=(.85,.97)))
    if 'head_beta1' in cfg:
        adam_groups[1]['betas'] = (cfg['head_beta1'], .95)
    adam = torch.optim.AdamW(adam_groups,
        lr=cfg['adam_lr'], betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    folder = Path(cfg['data'])
    paths = sorted(folder.glob('fineweb_train_*.bin'))
    accum = cfg['accumulation']
    stride = world * accum * cfg['micro_batch'] * cfg['length']
    average = {}
    row_average = []
    named = dict(core.named_parameters())
    initial_step, previous_wall = 0, 0.
    best = math.inf
    if 'resume_run' in cfg:
        from .resume import restore
        parent = Path(cfg['resume_run'])
        receipt, audit = restore(parent, cfg, core, muon, adam, tables, paths, rank, world, device)
        initial_step = receipt['steps']
        if cfg.get('global_table_adam'):
            for t in tables:
                t.global_step = initial_step
        assert 0 < initial_step < cfg['steps'] and stride*batch_repeats(initial_step,cfg) == receipt['tokens_per_step']
        previous_wall = receipt['wall_clock_seconds']
        reference = receipt['val_loss']
        dist.barrier()
        vstart = perf_counter()
        core.set_window_phase(initial_step,cfg)
        restored_loss = validate(core, shards, folder, cfg, rank, world, device)
        check_seconds = perf_counter() - vstart
        if not math.isclose(restored_loss, reference, rel_tol=0, abs_tol=1e-5):
            raise ValueError(f'Restored loss {restored_loss} differs from checkpoint validation {reference}')
        best = min(r['val_loss'] for r in receipt['validations'])
        if receipt.get('validation_weights') in ('dense_ema', 'dense_and_table_ema'):
            average = {n: p.detach().clone() for n, p in named.items()}
            raw = torch.load(parent/'checkpoints/dense.pt', map_location='cpu', mmap=True, weights_only=True)
            core.load_state_dict(raw['training_model'])
            del raw
            if receipt['validation_weights'] == 'dense_and_table_ema':
                row_average = [s.weight.detach().clone() for s in shards]
                owner = torch.load(parent/'checkpoints'/f'rows-rank{rank}.pt', map_location='cpu', mmap=True, weights_only=True)
                for s, saved in zip(shards, owner['tables'], strict=True):
                    s.weight.data.copy_(saved['training_weight'])
                del saved,owner
        ddp.train()
        audits = gather(audit, world)
        if rank == 0:
            dump(run/'resume-check.json', dict(parent=str(parent), step=initial_step,
                 previous_wall_seconds=previous_wall, reference_val_loss=reference,
                 restored_val_loss=restored_loss, validation_seconds=check_seconds, ranks=audits))
            print(f'Restored step {initial_step}, validation {restored_loss:.10f}', flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    if rank == 0:
        meta = json.loads((run/'manifest.json').read_text())
        meta.update(torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=[torch.cuda.get_device_name(i) for i in range(world)],
                    nccl=torch.cuda.nccl.version(), dense_parameters=dense_params,
                    global_table_parameters=nparams-dense_params, continuation_state_scalars=stored_counts,
                    fused_row_adam=any(getattr(table, 'fused_update', None) is not None for table in tables),
                    normuon_polar_ranks=getattr(muon, 'polar_world', 1),
                    normuon_fused_apply=getattr(muon, 'apply_bucket', None) is not None)
        dump(run/'manifest.json', meta)
        print(f'Parameters: {nparams:,}, tokens/update: {stride:,}', flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    start = perf_counter()
    setup_seconds = start - setup_start
    data = training_loader(paths, cfg, rank, world, initial_step, device, prefetcher)
    validations = []
    train_peaks = []
    segment_start = start
    durations = []
    update_sizes = []
    trained_tokens = batches_consumed(initial_step,cfg)*stride//accum
    losses = []
    for step in range(initial_step+1, cfg['steps']+1):
        tick = perf_counter()
        if step == cfg.get('full_windows_after', cfg['steps']) + 1:
            core.set_window_phase(step,cfg)
        if 'auxiliary_until' in cfg:
            core.auxiliary_weight = cfg['auxiliary_start_weight'] * max(0., 1-(step-1)/cfg['auxiliary_until'])
        if 'auxiliary_step_points' in cfg:
            core.auxiliary_weight,core.auxiliary_second = auxiliary_weights(step-1,cfg['auxiliary_step_points'])
        elif 'auxiliary_token_points' in cfg:
            core.auxiliary_weight,core.auxiliary_second = auxiliary_weights(trained_tokens,cfg['auxiliary_token_points'])
        if step > cfg.get('sample_until', cfg['steps']):
            core.sample_size = 0
        repeats = batch_repeats(step,cfg)
        trained_tokens += stride*repeats
        update_sizes.append(stride*repeats)
        length = cfg['long_length'] if step > cfg.get('switch_after', cfg['steps']) else cfg['length']
        if step in cfg.get('profile_steps', []):
            from .step_profile import capture
            scope = capture(run, step)
        else:
            scope = nullcontext()
        with scope:
            avg = torch.zeros((), device=device)
            primary_total = torch.zeros_like(avg) if any(key in cfg for key in ('auxiliary_until', 'auxiliary_step_points', 'auxiliary_token_points')) else None
            observed = []
            for part in range(accum):
                packed = next(data).to(device, non_blocking=True).view(torch.uint16).long()
                x, y = packed[:, :-1].contiguous(), packed[:, 1:].contiguous()
                if length != cfg['length']:
                    x, y = x.view(-1, length), y.view(-1, length)
                if core.continuations is not None:
                    observed.append((x,y))
                with (nullcontext() if part+1 == accum else ddp.no_sync()):
                    loss = batch_loss(ddp, shards, x, y, cfg)
                    (loss/accum).backward()
                avg += loss.detach()/accum
                if primary_total is not None:
                    nll = core.primary_loss if core.primary_loss is not None else loss.detach()
                    primary_total += nll/accum
            factor = lr_factor(step, cfg)
            muon.param_groups[0]['lr'] = cfg['muon_lr'] * factor
            for pg in adam.param_groups:
                pg['lr'] = pg['peak'] * factor
            muon.step()
            adam.step()
            if observed:
                core.continuations.observe(torch.cat([v[0] for v in observed]), torch.cat([v[1] for v in observed]))
            update_average = ema_due(step, cfg)
            if update_average:
                if average:
                    torch._foreach_lerp_(list(average.values()), [p.detach() for p in named.values()], 1-cfg['ema_decay'])
                else:
                    average = {n: p.detach().clone() for n,p in named.items()}
            ddp.zero_grad(set_to_none=True)
            touched = [table.step(cfg['table_lr'] * factor) for table in tables]
            if cfg.get('average_rows') and update_average:
                weights = [s.weight.detach() for s in shards]
                if row_average:
                    torch._foreach_lerp_(row_average, weights, 1-cfg['ema_decay'])
                else:
                    row_average = [w.clone() for w in weights]
            torch.cuda.current_stream(device).synchronize()
        mean_loss, primary_loss, seconds, ranks = gather_step_metrics(
            avg, primary_total, perf_counter() - tick, memory_stats(device), touched, world
        )
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f'Nonfinite training loss at step {step}')
        losses.append(mean_loss)
        durations.append(seconds)
        if rank == 0:
            rec = dict(step=step, train_loss=mean_loss, step_seconds=seconds,
                       wall_seconds=previous_wall+(perf_counter()-start), train_tokens=trained_tokens,
                       length=length, micro_batch=x.size(0), lr_factor=factor, ranks=ranks)
            if primary_total is not None:
                rec.update(primary_train_loss=primary_loss, auxiliary_weight=core.auxiliary_weight,
                           auxiliary_second=core.auxiliary_second)
            with (run/'metrics.jsonl').open('a') as f:
                print(json.dumps(rec), file=f)
            print(f'step:{step}/{cfg["steps"]} train_loss:{mean_loss:.8f} seconds:{seconds:.4f}', flush=True)
        if not validation_due(step, best, cfg):
            continue
        peaks = gather(memory_stats(device), world)
        if not train_peaks:
            train_peaks = peaks
        else:
            for prev, current in zip(train_peaks, peaks):
                for field in ('allocated_bytes', 'reserved_bytes'):
                    prev[field] = max(prev[field], current[field])
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        torch.cuda.synchronize()
        eval_start = perf_counter()
        if average:
            raw_parameters = {n: p.data for n,p in named.items()}
            for n,p in named.items():
                p.data = average[n]
        if row_average:
            raw_rows = [s.weight.data for s in shards]
            for s, v in zip(shards, row_average, strict=True):
                s.weight.data = v
        val = validate(core, shards, folder, cfg, rank, world, device)
        if row_average:
            for s, v in zip(shards, raw_rows, strict=True):
                s.weight.data = v
            del raw_rows
        if average:
            for n,p in named.items():
                p.data = raw_parameters[n]
            del raw_parameters
        torch.cuda.synchronize()
        end = perf_counter()
        if not math.isfinite(val):
            raise FloatingPointError('Nonfinite validation loss')
        elapsed = previous_wall + (end - start)
        best = min(best, val)
        record = dict(step=step, train_tokens=trained_tokens, val_loss=val,
                      validation_tokens=cfg['validation_tokens'], wall_clock_seconds=elapsed,
                      validation_seconds=end-eval_start, segment_train_seconds=eval_start-segment_start)
        validations.append(record)
        segment_start = end
        val_peaks = gather(memory_stats(device), world)
        if rank == 0:
            with (run/'validations.jsonl').open('a') as f:
                print(json.dumps(record), file=f)
            print(f'validation_step:{step}/{cfg["steps"]} val_loss:{val:.10f} wall_clock_seconds:{elapsed:.4f}', flush=True)
        ddp.train()
        torch.cuda.reset_peak_memory_stats(device)
        if val <= cfg.get('stop_at_val_loss', -math.inf):
            break
    checkpoints = []
    save_start = perf_counter()
    if cfg.get('save_final_checkpoint'):
        # Formal wall time ends at the validation above. Each owner writes its shard once.
        directory = run/'checkpoints'
        files = {f'rows-rank{rank}.pt': dict(step=step, rank=rank, world=world,
                 consumed_microbatches=batches_consumed(step,cfg), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device),
                 tables=[dict(weight=t.shard.weight.detach(), v=t.v, t=t.t) |
                         ({'m': t.m} if isinstance(t, RowAdam) else {}) |
                         ({'weight':row_average[i], 'training_weight':t.shard.weight.detach()} if row_average else {})
                         for i,t in enumerate(tables)])}
        if hasattr(core, 'token_counts'):
            files[f'rows-rank{rank}.pt']['token_counts'] = core.token_counts
        if rank == 0:
            files['dense.pt'] = dict(step=step, config=cfg, model=(core.state_dict() | average),
                                     muon=muon.state_dict(), adam=adam.state_dict())
            if average:
                files['dense.pt']['training_model'] = core.state_dict()
        for name, state in files.items():
            tmp = directory/(name+'.tmp')
            torch.save(state, tmp)
            tmp.replace(directory/name)
        dist.barrier()
        checkpoints = ['checkpoints/dense.pt'] + [f'checkpoints/rows-rank{i}.pt' for i in range(world)]
    if rank == 0:
        steady = durations[cfg['timing_skip']:] or durations
        dump(run/'summary.json', dict(status='completed', parameters=nparams, steps=step,
             validation_weights=('dense_and_table_ema' if row_average else 'dense_ema') if average else 'online',
             initial_step=initial_step, previous_wall_seconds=previous_wall,
             segment_wall_seconds=elapsed-previous_wall, setup_seconds=setup_seconds,
             checkpoint_seconds=perf_counter()-save_start,
             stop_reason='target' if val <= cfg.get('stop_at_val_loss', -math.inf) else 'step_limit',
             train_tokens=trained_tokens, tokens_per_step=update_sizes[-1], train_loss_first=losses[0],
             train_loss_last=losses[-1], first_step_seconds=durations[0],
             steady_mean_seconds=statistics.mean(steady), steady_median_seconds=statistics.median(steady),
             steady_tokens_per_second=sum(update_sizes[-len(steady):])/sum(steady),
             train_elapsed_seconds=sum(r['segment_train_seconds'] for r in validations),
             validation_seconds=sum(r['validation_seconds'] for r in validations), validations=validations,
             validation_tokens=cfg['validation_tokens'], val_loss=val, wall_clock_seconds=elapsed,
             first_qualifying_seconds=next((r['wall_clock_seconds'] for r in validations if r['val_loss'] <= 3.28), None),
             checkpoints=checkpoints,
             train_peaks=train_peaks, validation_peaks=val_peaks))
    dist.destroy_process_group(group)
    dist.destroy_process_group()


if __name__ == '__main__':
    train(Path(sys.argv[1]))
