import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from data import FineWeb
from lr_scheduler.cosine import cosine_lr_factor
from model import build_model

DATA = '/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
OUT = ROOT / 'checkpoints'
BATCH = 1024


def fused_forward(model, input_ids, labels):
    hidden = model.model(input_ids=input_ids).last_hidden_state
    return model.fused_loss(model.lm_head.weight, hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1))


def save(state, path, keep, ready):
    ready.synchronize()
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)
    checkpoints = sorted((p for p in path.parent.glob('step_*.pt') if re.fullmatch(r'step_\d+\.pt', p.name)),
                         key=lambda p: int(p.stem[5:]))
    for old in checkpoints[:-keep]:
        old.unlink()


class ModelCheckpointWriter:
    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.buffers = {}

    def submit(self, model, metadata, path, keep):
        if self.pending is not None:
            self.pending.result()
        snapshots, weights, aliases = {}, {}, {}
        for name, value in model.state_dict().items():
            key = (value.device, value.data_ptr(), value.dtype, value.shape, value.stride())
            if key in aliases:
                weights[name] = weights[aliases[key]]
                continue
            aliases[key] = name
            dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
            # Snapshot on the training stream before the next update can mutate the live weights.
            snapshots[name] = value.detach().to(dtype=dtype, copy=True)
            if name not in self.buffers:
                self.buffers[name] = torch.empty_like(snapshots[name], device='cpu', pin_memory=True)
            weights[name] = self.buffers[name]
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for name, snapshot in snapshots.items():
                weights[name].copy_(snapshot, non_blocking=True)
                snapshot.record_stream(self.stream)
            ready = self.stream.record_event()
        self.pending = self.executor.submit(save, {**metadata, 'model': weights}, path, keep, ready)

    def close(self):
        self.executor.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seq-len', type=int, default=1024)
    p.add_argument('--muon-lr', type=float, default=2e-2)
    p.add_argument('--adam-lr', type=float, default=3e-4)
    p.add_argument('--data', default=DATA, help='Training shard glob')
    p.add_argument('--output-dir', default=str(OUT))
    p.add_argument('--model-config', default=str(ROOT / 'model' / 'config.json'))
    p.add_argument('--lr-scheduler-config', default=str(ROOT / 'lr_scheduler' / 'cosine.json'))
    p.add_argument('--batch-size', type=int, default=BATCH, help='Global batch size')
    p.add_argument('--max-steps', type=int, default=None, help='Optional limit, e.g. for a smoke test')
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--shuffle', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--expected-shards', type=int, default=103, help='Set to 0 for other datasets')
    p.add_argument('--lr-cycle-steps', type=int, default=None, help='Override the scheduler configuration')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--uncheckpointed-tail-layers', type=int, default=0)
    p.add_argument('--mhc-checkpoint-group-size', type=int, default=None)
    p.add_argument('--mhc-bf16-projection', action='store_true')
    p.add_argument('--mhc-checkpoint-blocks-only', action='store_true')
    p.add_argument('--single-gpu-no-ddp', action='store_true')
    p.add_argument('--fused-adamw', action='store_true')
    p.add_argument('--fp8', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--fused-backbone', action='store_true')
    p.add_argument('--fp8-fused-loss', action='store_true')
    p.add_argument('--fp8-skip-checkpoint-transpose', action='store_true')
    p.add_argument('--fp8-loss-chunk-size', type=int, default=8192)
    p.add_argument('--fp8-backend', choices=('torchao', 'deepgemm-block128', 'deepgemm-block128-fused',
                                           'deepgemm-block128-fast'),
                   default='torchao')
    p.add_argument('--checkpoint', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--step-timing', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--stop-loss', type=float, default=3.2)
    p.add_argument('--stop-streak', type=int, default=5)
    p.add_argument('--keep-checkpoints', type=int, default=10)
    args = p.parse_args()
    with open(args.lr_scheduler_config, encoding='utf-8') as file:
        lr_config = json.load(file)
    if lr_config.get('type') != 'cosine':
        raise ValueError('Only the cosine learning-rate scheduler is currently supported')
    if args.lr_cycle_steps is None:
        args.lr_cycle_steps = lr_config['cycle_steps']
    min_lr_ratio = lr_config['min_lr_ratio']
    full_cosine_cycle = lr_config.get('full_cycle', False)
    if (not isinstance(args.lr_cycle_steps, int) or isinstance(args.lr_cycle_steps, bool)
            or args.lr_cycle_steps < 2 or not isinstance(min_lr_ratio, (int, float))
            or not 0 <= min_lr_ratio <= 1 or not isinstance(full_cosine_cycle, bool)):
        raise ValueError('Invalid cosine scheduler configuration')
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError('This training script requires FlashAttention-3 on a Hopper GPU (H100/H200)')
    import flash_attn_3._C  # Fail immediately if the FA3 extension is unavailable.
    import flash_attn_interface
    if (args.seq_len <= 0 or args.batch_size <= 0
            or args.batch_size % world
            or args.num_workers < 0 or args.expected_shards < 0 or args.seed < 0
            or (args.max_steps is not None and args.max_steps <= 0)
            or not math.isfinite(args.stop_loss) or args.stop_loss <= 0
            or args.stop_streak <= 0 or args.keep_checkpoints <= 0):
        raise ValueError('batch size must be positive and divisible by world size; other sizes must be positive')
    local_batch = args.batch_size // world
    torch.manual_seed(args.seed)
    with open(args.model_config, encoding='utf-8') as file:
        model_config = json.load(file)
    if args.mhc_checkpoint_group_size is not None:
        if args.mhc_checkpoint_group_size < 1 or not model_config.get('mhc'):
            raise ValueError('mHC checkpoint group size requires an mHC model and must be positive')
        model_config['mhc']['checkpoint_group_size'] = args.mhc_checkpoint_group_size
    if args.mhc_bf16_projection:
        if not model_config.get('mhc'):
            p.error('--mhc-bf16-projection requires an mHC model')
        model_config['mhc']['bf16_projection'] = True
    if args.mhc_checkpoint_blocks_only and not (model_config.get('mhc') and args.gradient_checkpointing):
        p.error('--mhc-checkpoint-blocks-only requires an mHC model with gradient checkpointing')
    if args.single_gpu_no_ddp and world != 1:
        p.error('--single-gpu-no-ddp requires one training process')
    model_config['attn_implementation'] = 'flash_attention_3'
    model = build_model(model_config)
    config = model.config
    if args.seq_len > config.max_position_embeddings:
        raise ValueError('seq-len exceeds model context length')
    model.fused_loss = LigerFusedLinearCrossEntropyLoss(accum_dtype=torch.float32)
    model.forward = MethodType(fused_forward, model)
    if args.fp8_fused_loss and not args.fp8:
        p.error('--fp8-fused-loss requires --fp8')
    if args.fp8:
        from fp8 import enable_fp8
        model = enable_fp8(model, args.fp8_loss_chunk_size, backend=args.fp8_backend, fused_loss=args.fp8_fused_loss)
    if args.fused_backbone and not (args.fp8 and args.fp8_backend in ('deepgemm-block128-fused', 'deepgemm-block128-fast')):
        from model.kernel.qwen3_bf16 import enable_fused_backbone

        enable_fused_backbone(model.model)

    model = model.to(device)
    if model.config._attn_implementation != 'flash_attention_3':
        raise RuntimeError('FlashAttention-3 was not enabled')
    checkpoint_options = {'use_reentrant': False}
    if args.fp8_skip_checkpoint_transpose:
        if ((model_config.get('mhc') and not args.mhc_checkpoint_blocks_only) or
                not (args.gradient_checkpointing and args.fp8 and args.fp8_backend.startswith('deepgemm-block128'))):
            p.error('--fp8-skip-checkpoint-transpose requires standard DeepGEMM FP8 with gradient checkpointing')
        from model.kernel.fp8_block128_deepgemm import checkpoint_contexts

        checkpoint_options['context_fn'] = checkpoint_contexts
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_options)
    if args.mhc_checkpoint_blocks_only:
        model.model.checkpoint_blocks_only()
    if args.uncheckpointed_tail_layers:
        if (not args.gradient_checkpointing or model_config.get('mhc')
                or not 0 < args.uncheckpointed_tail_layers < len(model.model.layers)):
            p.error('--uncheckpointed-tail-layers requires a checkpointed standard backbone with a shorter tail')
        for layer in model.model.layers[-args.uncheckpointed_tail_layers:]:
            layer.gradient_checkpointing = False
    if model.is_gradient_checkpointing != args.gradient_checkpointing:
        raise RuntimeError('Unexpected gradient checkpointing state')
    train_model = model if args.single_gpu_no_ddp else DDP(model, device_ids=[local_rank])
    if not hasattr(torch.optim, 'Muon'):
        raise RuntimeError('This script requires torch.optim.Muon; install a PyTorch version that provides it.')
    muon, adam = [], []
    for name, param in model.named_parameters():
        (muon if param.ndim == 2 and not name.startswith(('model.embed_tokens.', 'lm_head.')) else adam).append(param)
    optimizers = [torch.optim.Muon(muon, lr=args.muon_lr),
                  torch.optim.AdamW(adam, lr=args.adam_lr, fused=True if args.fused_adamw else None)]
    shuffle_dir = None
    if args.shuffle:
        paths = [tempfile.mkdtemp(prefix='fineweb-shuffle-', dir='/dev/shm') if rank == 0 else None]
        dist.broadcast_object_list(paths, src=0, device=device)
        shuffle_dir = paths[0]
    pad_token_id = config.pad_token_id if config.pad_token_id is not None else config.eos_token_id
    if isinstance(pad_token_id, list):
        pad_token_id = pad_token_id[0]
    if pad_token_id is None:
        pad_token_id = 0
    dataset = FineWeb(rank, world, local_batch, args.seq_len, args.data, shuffle=args.shuffle,
                      seed=args.seed, shuffle_dir=shuffle_dir, expected_shards=args.expected_shards,
                      pad_token_id=pad_token_id)
    def lr_factor(step):
        return cosine_lr_factor(step, args.lr_cycle_steps, min_lr_ratio, full_cycle=full_cosine_cycle)

    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, lr_factor) for opt in optimizers]
    data = iter(DataLoader(dataset, batch_size=None, num_workers=args.num_workers, pin_memory=True))
    writer = ModelCheckpointWriter(device) if rank == 0 and args.checkpoint else None
    out = Path(args.output_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if model_config.get('engram'):
            print(f'engram={json.dumps(model.engram_summary, sort_keys=True)}', flush=True)
        print(f'global_batch={args.batch_size} lr_cycle_steps={args.lr_cycle_steps} lr_min_ratio={min_lr_ratio} '
              f'lr_full_cycle={str(full_cosine_cycle).lower()} '
              f'shuffle={str(args.shuffle).lower()} workers_per_rank={args.num_workers} '
              f'train_tokens={dataset.total_tokens} samples_per_epoch={dataset.samples_per_epoch} '
              f'gradient_checkpointing={str(args.gradient_checkpointing).lower()} fp8={str(args.fp8).lower()}', flush=True)
        if args.fp8:
            print(f'fp8_backend={args.fp8_backend} fp8_linears={model.fp8_linears} '
                  f'fp8_skipped_linears={model.fp8_skipped_linears}', flush=True)
        if args.uncheckpointed_tail_layers:
            print(f'uncheckpointed_tail_layers={args.uncheckpointed_tail_layers}', flush=True)
    step, streak = 0, 0
    train_start = time.monotonic()
    try:
        while True:
            step_start = time.monotonic()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            x, y = next(data)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            local_valid = (y != -100).sum()
            global_valid = local_valid.clone()
            dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = train_model(input_ids=x, labels=y)
                loss = loss * (local_valid * world / global_valid)
            loss.backward()
            loss_mean = loss.detach().clone()
            dist.all_reduce(loss_mean, op=dist.ReduceOp.AVG)
            value = loss_mean.item()
            if not math.isfinite(value):
                raise FloatingPointError(f'Non-finite training loss at step {step + 1}: {value}')
            lrs = [opt.param_groups[0]['lr'] for opt in optimizers]
            for opt in optimizers:
                opt.step()
            for scheduler in schedulers:
                scheduler.step()
            if args.step_timing:
                torch.cuda.synchronize(device)
            step += 1
            streak = streak + 1 if value < args.stop_loss else 0
            if rank == 0:
                timing = f' step_time={time.monotonic() - step_start:.4f}s' if args.step_timing else ''
                print(f'step={step} loss={value:.6f} elapsed={time.monotonic() - train_start:.2f}s '
                      f'{timing} '
                      f'muon_lr={lrs[0]:.12g} adam_lr={lrs[1]:.12g} '
                      f'gpu_peak_gib={torch.cuda.max_memory_reserved(device) / 2**30:.2f} '
                      f'below_{args.stop_loss}={streak}/{args.stop_streak}', flush=True)
                if writer is not None:
                    metadata = {'step': step, 'loss': value, 'config': config.to_dict()}
                    writer.submit(model, metadata, out / f'step_{step:08d}.pt', args.keep_checkpoints)
            if streak >= args.stop_streak or (args.max_steps is not None and step >= args.max_steps):
                break
    finally:
        if rank == 0:
            try:
                if writer is not None:
                    writer.close()
            finally:
                if shuffle_dir:
                    shutil.rmtree(shuffle_dir, ignore_errors=True)
                dist.destroy_process_group()
        else:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
