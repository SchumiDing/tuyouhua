"""A fixed-size next-token predictor updated only after training batches."""
import torch
import torch.distributed as dist
from torch import nn


class ContinuationTable(nn.Module):
    def __init__(self, rows, vocab, eos, orders=(2,3), protect=False):
        super().__init__()
        assert rows > 0 and rows & (rows-1) == 0
        self.rows, self.vocab, self.eos = rows, vocab, eos
        assert len(orders) and sorted(set(orders))==list(orders) and min(orders)>=2
        self.orders, self.protect=orders, protect
        self.register_buffer('key', torch.full((len(orders), rows), -1, dtype=torch.int64))
        self.register_buffer('token', torch.zeros((len(orders), rows), dtype=torch.int32))
        self.register_buffer('votes', torch.zeros((len(orders), rows), dtype=torch.int32))

    def contexts(self, x):
        prev = torch.roll(x, 1, 1)
        prev[:, 0] = self.eos
        older = torch.roll(prev, 1, 1)
        older[:, 0] = self.eos
        pair = prev*self.vocab+x
        valid = prev.ne(self.eos) & x.ne(self.eos)
        result = []
        key = pair
        for n in range(2, max(self.orders)+1):
            if n==3:
                key = older*(self.vocab**2)+pair
                valid = valid & older.ne(self.eos)
            if n>3:
                older = torch.roll(older,1,1)
                older[:,0] = self.eos
                key = (key^(key >> 23))*1000003 + older+1
                valid = valid & older.ne(self.eos)
            if n in self.orders:
                result.append((key,valid))
        return result

    def slots(self, k):
        mixed = (k ^ (k >> 17)) * 0x45d9f3b
        return (mixed ^ (mixed >> 19)) & (self.rows-1)

    @torch.no_grad()
    def forward(self, x):
        ids, confidence = [], []
        for order, (k, valid) in enumerate(self.contexts(x)):
            at = self.slots(k)
            hit = self.key[order,at].eq(k) & valid
            ids.append(self.token[order,at].long())
            confidence.append((self.votes[order,at].float().log1p() * hit).clamp(max=4.))
        return torch.stack(ids,-1), torch.stack(confidence,-1)

    @torch.no_grad()
    def observe(self, x, y):
        xy = torch.stack((x,y)).int().contiguous()
        if dist.is_initialized():
            parts = [torch.empty_like(xy) for _ in range(dist.get_world_size())]
            dist.all_gather(parts,xy)
            xy = torch.cat(parts, dim=1)
        xs, ys = xy.long().unbind(0)
        for order, (keys,valid) in enumerate(self.contexts(xs)):
            keys = keys[valid]
            labels = ys[valid]
            slots = self.slots(keys)
            sort = torch.argsort(slots,stable=True)
            sorted_slots = slots[sort]
            last = torch.ones_like(sorted_slots,dtype=torch.bool)
            last[:-1] = sorted_slots[:-1].ne(sorted_slots[1:])
            selected = sort[last]
            k, label, at = keys[selected], labels[selected].int(), slots[selected]
            same = self.key[order,at].eq(k)
            old_label, votes = self.token[order,at], self.votes[order,at]
            agree = label.eq(old_label)
            replace = ~same | (~agree & (votes<=1))
            preserve = ~same & (votes>2) if self.protect else torch.zeros_like(same)
            replace &= ~preserve
            self.key[order,at] = torch.where(preserve,self.key[order,at],k)
            self.token[order,at] = torch.where(replace,label,old_label)
            self.votes[order,at] = torch.where(replace,1,torch.where(agree & same,votes+1,votes-1)).clamp(max=32)
