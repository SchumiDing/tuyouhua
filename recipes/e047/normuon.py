"""Batched Muon with axis-wise second moment and separate Q/K/V polar factors."""
from collections import defaultdict
import math
import torch
import torch.distributed as dist


def _polar(x):
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.transpose(1, 2)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        gram = x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.transpose(1, 2) if transpose else x


class NorMuon(torch.optim.Optimizer):
    def __init__(self, matrices, qkv, lr, momentum=.95, beta2=.95, *, polar_group=None, fused_apply=False):
        super().__init__(matrices, dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=.025))
        qkv_ids = {id(p) for p in qkv}
        self.buckets = defaultdict(list)
        self.polar_group = polar_group
        self.polar_world = dist.get_world_size(polar_group) if polar_group is not None else 1
        self.polar_rank = dist.get_rank(polar_group) if polar_group is not None else 0
        self.apply_bucket = None
        device = self.param_groups[0]['params'][0].device
        if fused_apply and device.type == 'cuda' and torch.cuda.get_device_capability(device) == (9, 0):
            try:
                from model.kernel.e047.normuon import BucketUpdate
            except ImportError:
                pass
            else:
                self.apply_bucket = BucketUpdate()
        for p in self.param_groups[0]['params']:
            splits = 3 if id(p) in qkv_ids else 1
            self.buckets[(p.shape[0]//splits, p.shape[1], splits)].append(p)

    def _polar_update(self, matrices):
        count, rows, cols = matrices.shape
        world = self.polar_world
        if world == 1 or count < world:
            return _polar(matrices)
        slots = (count + world - 1) // world
        local_inputs = matrices[self.polar_rank::world]
        local = _polar(local_inputs).contiguous()
        if local.size(0) < slots:
            padded = local.new_zeros(slots, rows, cols)
            padded[:local.size(0)].copy_(local)
            local = padded
        output = matrices.new_empty(world * slots, rows, cols)
        dist.all_gather_into_tensor(output, local, group=self.polar_group)
        return output.view(world, slots, rows, cols).transpose(0, 1).reshape(-1, rows, cols)[:count]

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        lr, beta, beta2 = group['lr'], group['momentum'], group['beta2']
        for (rows, cols, splits), params in self.buckets.items():
            axis = -1 if rows >= cols else -2
            shape = (splits, rows, 1) if rows >= cols else (splits, 1, cols)
            for p in params:
                if not self.state[p]:
                    self.state[p]['momentum_buffer'] = torch.zeros_like(p)
                    self.state[p]['second_moment'] = p.new_zeros(shape)
            buffers = [self.state[p]['momentum_buffer'] for p in params]
            grads = [p.grad for p in params]
            torch._foreach_lerp_(buffers, grads, 1-beta)
            lookahead = torch._foreach_lerp(grads, buffers, beta)
            matrices = torch.stack(lookahead).reshape(-1, rows, cols).bfloat16()
            u = self._polar_update(matrices).float()
            moments = [self.state[p]['second_moment'] for p in params]
            obs = u.square().mean(axis, keepdim=True).split(splits)
            torch._foreach_lerp_(moments, list(obs), 1-beta2)
            scaled = u * torch.cat(moments).clamp_min(1e-12).rsqrt()
            scaled *= u.norm(dim=(-2,-1), keepdim=True) / scaled.norm(dim=(-2,-1), keepdim=True).clamp_min(1e-8)
            decay = 1 - lr * group['weight_decay']
            alpha = -lr * math.sqrt(max(1., rows / cols))
            if self.apply_bucket is None or not self.apply_bucket(params, scaled, decay, alpha):
                updates = scaled.reshape(len(params), *params[0].shape).unbind()
                torch._foreach_mul_(params, decay)
                torch._foreach_add_(params, list(updates), alpha=alpha)
