"""e053 owner-sharded memory and its RowRMS update."""

import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F

from model.e047.memory import RowRMS as ReferenceRowRMS
from model.e047.memory import RowShard


class LocalRows(nn.Module):
    """Skip routing when every table row is already on the local GPU."""

    world = 1

    def __init__(self, rows, dim, device, *, fused):
        super().__init__()
        self.local_rows = rows
        self.weight = nn.Parameter(torch.zeros(rows, dim, device=device))
        self.fused = fused

    def _lookup(self, keys):
        if self.fused:
            from model.kernel.e047.engram import gather_rows

            return gather_rows(self.weight, keys.contiguous())
        return F.embedding(keys, self.weight, sparse=True).to(torch.bfloat16)

    def forward(self, ids, valid):
        values = self._lookup(ids[valid])
        out = values.new_zeros(*ids.shape, self.weight.shape[1])
        out[valid] = values
        return out

    def prepacked(self, n, pairs):
        positions, keys = pairs.unbind(dim=1)
        values = self._lookup(keys)
        return values.new_zeros(n, self.weight.shape[1]).index_copy_(0, positions, values)


class _PlannedEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, owner_keys, unique, inverse):
        ctx.shape = weight.shape
        ctx.save_for_backward(unique, inverse)
        return F.embedding(owner_keys, weight).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        unique, inverse = ctx.saved_tensors
        values = grad.float()
        reduced = values.new_zeros(unique.numel(), values.size(1)).index_add_(0, inverse, values)
        weight_grad = torch.sparse_coo_tensor(unique[None], reduced, ctx.shape, is_coalesced=True)
        return weight_grad, None, None, None


class _OwnerRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, owner_keys, unique, slots, shard):
        from model.kernel.e053.trigram_route import gather_owner_rows

        ctx.save_for_backward(unique, slots)
        ctx.shard = shard
        return gather_owner_rows(weight, owner_keys)

    @staticmethod
    def backward(ctx, grad):
        shard = ctx.shard
        if shard.pending_rows is not None:
            raise RuntimeError("Fused owner gradients require one backward per optimizer step")
        keys, slots = ctx.saved_tensors
        shard.pending_rows = keys, slots, grad
        shard.mark("bwd_alltoall_return")
        return None, None, None, None, None


class RoutedRows(RowShard):
    """Use CPU-planned row IDs and NCCL only for the values and their gradients."""

    pending_rows = None
    pending_exchange = None
    client_route = None
    timing = None

    def mark(self, label):
        if self.timing is not None:
            self.timing.mark(label)

    def launch_gradient_exchange(self, grad_bigram):
        from model.kernel.e053.trigram_route import reduce_client_rows

        offsets, groups, send, recv, keys, slots = self.client_route
        self.client_route = None
        grad = grad_bigram.reshape(-1, 6, 128).sum(dim=1)
        packed = reduce_client_rows(grad, sum(send), offsets, groups)
        owner_grad = packed.new_empty((sum(recv), 128))
        self.mark("bwd_alltoall_launch")
        work = dist.all_to_all_single(owner_grad, packed, recv, send, self.group, async_op=True)
        self.pending_rows = keys, slots, owner_grad
        self.pending_exchange = work, packed

    def prepacked(self, n, owner_keys, positions, inverse, send, recv, *gradient_route, fuse_owner=False, client_groups=None, early=False):
        if early:
            from model.kernel.e053.trigram_route import gather_owner_rows

            local = gather_owner_rows(self.weight, owner_keys)
            self.client_route = (inverse, client_groups, send, recv, *gradient_route)
        elif fuse_owner:
            local = _OwnerRows.apply(self.weight, owner_keys, *gradient_route, self)
        elif gradient_route:
            local = _PlannedEmbedding.apply(self.weight, owner_keys, *gradient_route)
        else:
            local = F.embedding(owner_keys, self.weight, sparse=True).to(torch.bfloat16)
        self.mark("fwd_alltoall_enter")
        fetched = all_to_all_single(
            local.new_empty(sum(send), local.size(1)), local, send, recv, self.group,
        )
        self.mark("fwd_alltoall_exit")
        if client_groups is not None:
            from model.kernel.e053.trigram_route import expand_rows

            return expand_rows(fetched, positions, inverse, client_groups)
        return fetched.new_zeros(n, local.size(1)).index_copy_(0, positions, fetched[inverse])


class RowRMS(ReferenceRowRMS):
    def __init__(self, shard, *, fused=False, steps=2560, fuse_owner=False):
        super().__init__(shard)
        self.fused = fused
        self.fuse_owner = fuse_owner
        if fused or fuse_owner:
            steps = torch.arange(steps + 1, device=shard.weight.device, dtype=torch.int32)
            self.bias_fix = 1 - self.beta ** steps

    @torch.no_grad()
    def step(self, lr):
        if self.fuse_owner:
            from model.kernel.e053.row_rms import update_owner_rows

            shard = self.shard
            if shard.pending_exchange is not None:
                work, _source = shard.pending_exchange
                shard.mark("bwd_alltoall_wait")
                work.wait()
                shard.pending_exchange = None
                shard.mark("bwd_alltoall_waited")
            keys, slots, grad = shard.pending_rows
            stream = torch.cuda.current_stream(shard.weight.device)
            for tensor in (keys, slots, grad):
                tensor.record_stream(stream)
            update_owner_rows(shard.weight, self.v, self.t, self.bias_fix,
                              keys, slots, grad.contiguous(), lr, shard.world, self.beta)
            shard.pending_rows = None
            return keys.numel()
        if not self.fused:
            return super().step(lr)

        from model.kernel.e053.row_rms import update_rows

        weight = self.shard.weight
        sparse = weight.grad.coalesce()
        keys = sparse.indices()[0]
        update_rows(weight, self.v, self.t, self.bias_fix, keys, sparse.values().contiguous(),
                    lr, self.shard.world, self.beta)
        weight.grad = None
        return keys.numel()
