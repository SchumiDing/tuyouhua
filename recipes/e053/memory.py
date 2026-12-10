"""e053 owner-sharded memory and its RowRMS update."""

import torch
from torch import nn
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


class RowRMS(ReferenceRowRMS):
    def __init__(self, shard, *, fused=False, steps=2560):
        super().__init__(shard)
        self.fused = fused
        if fused:
            steps = torch.arange(steps + 1, device=shard.weight.device, dtype=torch.int32)
            self.bias_fix = 1 - self.beta ** steps

    @torch.no_grad()
    def step(self, lr):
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
