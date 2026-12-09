import argparse
import glob
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor'))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from lr_scheduler.cosine import cosine_lr_factor

DATA = '/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B/fineweb_train_*.bin'
OUT = ROOT / 'checkpoints'
BATCH = 1024


class FusedQwen3(Qwen3ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.fused_loss = LigerFusedLinearCrossEntropyLoss(accum_dtype=torch.float32)

    def forward(self, input_ids, labels):
        hidden = self.model(input_ids=input_ids).last_hidden_state
        return self.fused_loss(self.lm_head.weight, hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1))


class FineWeb(IterableDataset):
    def __init__(self, rank, world, batch_size, length, pattern):
        self.rank, self.world, self.batch_size, self.length = rank, world, batch_size, length
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(pattern)

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        size = self.batch_size * self.length
        stride = self.world * workers * size
        while True:
            yielded = False
            for path in self.files:
                header = np.fromfile(path, dtype='<i4', count=256)
                if len(header) != 256 or header[0] != 20240520 or header[1] != 1:
                    raise ValueError(f'Unexpected FineWeb header: {path}')
                tokens = np.memmap(path, dtype='<u2', mode='r', offset=1024)
                if len(tokens) != header[2]:
                    raise ValueError(f'Unexpected token count: {path}')
                for start in range(0, len(tokens) - stride, stride):
                    yielded = True
                    pos = start + (self.rank * workers + worker) * size
                    x = np.array(tokens[pos:pos + size + 1], dtype=np.int64)
                    yield torch.from_numpy(x[:-1].reshape(self.batch_size, self.length)), torch.from_numpy(x[1:].reshape(self.batch_size, self.length))
            if not yielded:
                raise ValueError('No shard is long enough for all ranks and DataLoader workers')
def cpu_copy(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to('cpu', copy=True)
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_copy(v) for v in obj)
    return obj

def save(state, path, keep):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)
    checkpoints = sorted((p for p in path.parent.glob('step_*.pt') if re.fullmatch(r'step_\d+\.pt', p.name)),
                         key=lambda p: int(p.stem[5:]))
    for old in checkpoints[:-keep]:
        old.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seq-len', type=int, default=1024)
    p.add_argument('--muon-lr', type=float, default=2e-2)
    p.add_argument('--adam-lr', type=float, default=3e-4)
    p.add_argument('--data', default=DATA, help='Training shard glob')
    p.add_argument('--output-dir', default=str(OUT))
    p.add_argument('--model-config', default=str(ROOT / 'model'), help='Qwen3 model configuration directory')
    p.add_argument('--lr-scheduler-config', default=str(ROOT / 'lr_scheduler' / 'cosine.json'))
    p.add_argument('--batch-size', type=int, default=BATCH, help='Global batch size')
    p.add_argument('--max-steps', type=int, default=None, help='Optional limit, e.g. for a smoke test')
    p.add_argument('--num-workers', type=int, default=16)
    p.add_argument('--lr-cycle-steps', type=int, default=None, help='Override the scheduler configuration')
    p.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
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
    if (not isinstance(args.lr_cycle_steps, int) or isinstance(args.lr_cycle_steps, bool)
            or args.lr_cycle_steps < 2 or not isinstance(min_lr_ratio, (int, float))
            or not 0 <= min_lr_ratio <= 1):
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
            or args.num_workers < 0 or (args.max_steps is not None and args.max_steps <= 0)
            or not math.isfinite(args.stop_loss) or args.stop_loss <= 0
            or args.stop_streak <= 0 or args.keep_checkpoints <= 0):
        raise ValueError('batch size must be positive and divisible by world size; other sizes must be positive')
    local_batch = args.batch_size // world
    torch.manual_seed(args.seed)
    # Qwen3-0.6B architecture, with GPT-2's 50,257-token vocabulary.
    config = AutoConfig.from_pretrained(args.model_config, local_files_only=True,
                                        attn_implementation='flash_attention_3')
    if not isinstance(config, Qwen3Config):
        raise ValueError('Only Qwen3 model configurations are currently supported')
    if args.seq_len > config.max_position_embeddings:
        raise ValueError('seq-len exceeds model context length')
    model = FusedQwen3(config).to(device)
    if model.config._attn_implementation != 'flash_attention_3':
        raise RuntimeError('FlashAttention-3 was not enabled')
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if model.is_gradient_checkpointing != args.gradient_checkpointing:
        raise RuntimeError('Unexpected gradient checkpointing state')
    model = DDP(model, device_ids=[local_rank])
    if not hasattr(torch.optim, 'Muon'):
        raise RuntimeError('This script requires torch.optim.Muon; install a PyTorch version that provides it.')
    muon, adam = [], []
    for name, param in model.module.named_parameters():
        (muon if param.ndim == 2 and not name.startswith(('model.embed_tokens.', 'lm_head.')) else adam).append(param)
    optimizers = [torch.optim.Muon(muon, lr=args.muon_lr), torch.optim.AdamW(adam, lr=args.adam_lr)]
    dataset = FineWeb(rank, world, local_batch, args.seq_len, args.data)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: cosine_lr_factor(step, args.lr_cycle_steps, min_lr_ratio))
                  for opt in optimizers]
    data = iter(DataLoader(dataset, batch_size=None, num_workers=args.num_workers, pin_memory=True))
    writer = ThreadPoolExecutor(max_workers=1) if rank == 0 else None
    pending = None
    out = Path(args.output_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        print(f'global_batch={args.batch_size} lr_cycle_steps={args.lr_cycle_steps} lr_min_ratio={min_lr_ratio} '
              f'gradient_checkpointing={str(args.gradient_checkpointing).lower()}', flush=True)
    step, streak = 0, 0
    train_start = time.monotonic()
    try:
        while True:
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            x, y = next(data)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=y)
            loss.backward()
            loss_mean = loss.detach().clone()
            dist.all_reduce(loss_mean, op=dist.ReduceOp.AVG)
            value = loss_mean.item()
            lrs = [opt.param_groups[0]['lr'] for opt in optimizers]
            for opt in optimizers:
                opt.step()
            for scheduler in schedulers:
                scheduler.step()
            step += 1
            streak = streak + 1 if value < args.stop_loss else 0
            if rank == 0:
                print(f'step={step} loss={value:.4f} elapsed={time.monotonic() - train_start:.2f}s '
                      f'muon_lr={lrs[0]:.12g} adam_lr={lrs[1]:.12g} '
                      f'gpu_peak_gib={torch.cuda.max_memory_reserved(device) / 2**30:.2f} '
                      f'below_{args.stop_loss}={streak}/{args.stop_streak}', flush=True)
                if pending is not None:
                    pending.result()  # bound memory and surface write errors
                state = cpu_copy({'step': step, 'loss': value, 'streak': streak,
                                  'config': config.to_dict(), 'model': model.module.state_dict(),
                                  'optimizers': [o.state_dict() for o in optimizers],
                                  'schedulers': [s.state_dict() for s in schedulers],
                                  'lr_scheduler_config': lr_config, 'lr_cycle_steps': args.lr_cycle_steps,
                                  'args': vars(args)})
                pending = writer.submit(save, state, out / f'step_{step:08d}.pt', args.keep_checkpoints)
            if streak >= args.stop_streak or (args.max_steps is not None and step >= args.max_steps):
                break
    finally:
        if writer is not None:
            try:
                writer.shutdown(wait=True)
                if pending is not None:
                    pending.result()
            finally:
                dist.destroy_process_group()
        else:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
