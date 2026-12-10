"""Contiguous owner shards; exchange each distinct requested ID once per client."""
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F


def ngrams(ids, eos, rows):
    prev = F.pad(ids, (1, 0), value=eos)[:, :-1]
    older = F.pad(prev, (1, 0), value=eos)[:, :-1]
    pair = (prev + 1) * 104729 + ids + 1
    triple = (older + 1) * 130363 + pair * 65537
    valid = (prev != eos) & (ids != eos)
    return ((pair % rows[0], valid), (triple % rows[1], valid & (older != eos)))


class RowShard(nn.Module):
    def __init__(self, rows, dim, group, device, seed):
        super().__init__()
        self.group = group
        self.world = dist.get_world_size(group)
        assert rows % self.world == 0
        self.local_rows = rows // self.world
        self.register_buffer('owner_bounds', torch.arange(self.world + 1, device=device) * self.local_rows,
                             persistent=False)
        self.weight = nn.Parameter(torch.empty(self.local_rows, dim, device=device))
        rng = torch.Generator(device=device).manual_seed(seed + dist.get_rank(group))
        nn.init.normal_(self.weight, std=0.02, generator=rng)

    def forward(self, ids, valid):
        keys, inverse = torch.unique(ids[valid], sorted=True, return_inverse=True)
        counts = torch.searchsorted(keys, self.owner_bounds).diff()
        recv_counts = torch.empty_like(counts)
        dist.all_to_all_single(recv_counts, counts, group=self.group)
        send, recv = torch.stack((counts, recv_counts)).tolist()
        owner_keys = keys.new_empty(sum(recv))
        dist.all_to_all_single(owner_keys, keys % self.local_rows, recv, send, group=self.group)
        local = F.embedding(owner_keys, self.weight, sparse=True).to(torch.bfloat16)
        fetched = all_to_all_single(local.new_empty(len(keys), local.size(1)), local,
                                    send, recv, group=self.group)
        result = fetched.new_zeros(*ids.shape, local.size(1))
        result[valid] = fetched[inverse]
        return result


class RowAdam:
    """FP32 master and moments. Adam clock advances only on a touched row."""
    def __init__(self, shard, beta1=.9, *, fused=False):
        self.shard = shard
        self.beta1 = beta1
        self.m = torch.zeros_like(shard.weight)
        self.v = torch.zeros_like(shard.weight)
        self.t = torch.zeros(shard.local_rows, dtype=torch.int32, device=shard.weight.device)
        self.fused_update = None
        weight = shard.weight
        if (fused and weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (9, 0)
                and weight.dtype == torch.float32 and weight.size(1) in (128, 384) and 0 < beta1 < 1):
            try:
                from ..kernel.e047.engram import update_rows
            except ImportError:
                pass
            else:
                self.fused_update = update_rows

    @torch.no_grad()
    def step(self, lr):
        w = self.shard.weight
        g = w.grad.coalesce()
        idx = g.indices()[0]
        values = g.values()
        if self.fused_update is not None and values.data_ptr() % 16 == 0:
            self.fused_update(w, self.m, self.v, self.t, idx, values.contiguous(),
                              lr, self.shard.world, self.beta1)
            w.grad = None
            return idx.numel()
        grad = values / self.shard.world
        self.t[idx] += 1
        t = self.t[idx, None]
        m = self.m[idx].lerp_(grad, 1-self.beta1)
        v = self.v[idx].mul_(0.95).addcmul_(grad, grad, value=0.05)
        self.m[idx], self.v[idx] = m, v
        update = (m / (1 - self.beta1 ** t)) / ((v / (1 - 0.95 ** t)).sqrt() + 1e-8)
        w[idx] -= lr * update
        w.grad = None
        return idx.numel()


class RowRMS:
    """Per-row RMS of gradients, with an owner-local clock for bias correction."""
    def __init__(self, shard, beta=.97):
        self.shard = shard
        self.beta = beta
        self.v = shard.weight.new_zeros(shard.local_rows)
        self.t = torch.zeros(shard.local_rows, dtype=torch.int32, device=shard.weight.device)

    @torch.no_grad()
    def step(self, lr):
        weight = self.shard.weight
        grad = weight.grad.coalesce()
        idx = grad.indices()[0]
        g = grad.values() / self.shard.world
        self.t[idx] += 1
        v = self.v[idx].lerp_(g.square().mean(dim=1), 1-self.beta)
        self.v[idx] = v
        denom = (v/(1-self.beta**self.t[idx])).sqrt().add_(1e-9)
        weight[idx] -= lr * g / denom[:,None]
        weight.grad = None
        return idx.numel()
