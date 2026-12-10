"""Exactly normalized GPT-2 vocabulary via a shortlist and conditional tail groups."""
import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveHead(nn.Module):
    def __init__(self, width, vocab, cutoffs, cap=0.):
        super().__init__()
        assert cutoffs and list(cutoffs) == sorted(set(cutoffs)) and 0 < cutoffs[0] <= cutoffs[-1] < vocab
        self.edges = tuple(cutoffs) + (vocab,)
        self.cap = cap
        self.routes = nn.Parameter(torch.empty(len(cutoffs), width))
        nn.init.normal_(self.routes, std=.02)

    def root_ids(self, labels):
        shortlist = self.edges[0]
        mapped = labels.clamp_max(shortlist)
        for j, boundary in enumerate(self.edges[1:-1], 1):
            mapped = torch.where(labels >= boundary, shortlist+j, mapped)
        return mapped

    def root_weights(self, weights):
        return torch.cat((weights[:self.edges[0]], self.routes), 0)

    def local_bonuses(self, labels, bonuses, left, right):
        if labels is None:
            return None, None
        valid = (labels >= left) & (labels < right)
        return (labels-left).clamp(0, right-left-1), bonuses * valid

    def scores(self, hidden, weights, ids=None, bonuses=None):
        logits = F.linear(hidden, weights.to(hidden.dtype))
        if self.cap:
            logits = ((logits.float()/self.cap).tanh()*self.cap).to(logits.dtype)
        if ids is not None:
            logits = logits.scatter_add(-1, ids, bonuses.to(logits.dtype))
        return logits.float()

    def log_probs(self, hidden, weights, copy_ids=None, bonuses=None):
        route_ids = None if copy_ids is None else self.root_ids(copy_ids)
        root = self.scores(hidden, self.root_weights(weights), route_ids, bonuses).log_softmax(-1)
        result = [root[..., :self.edges[0]]]
        for j,(left,right) in enumerate(zip(self.edges,self.edges[1:])):
            ids, bonus = self.local_bonuses(copy_ids, bonuses, left, right)
            conditional = self.scores(hidden, weights[left:right], ids, bonus).log_softmax(-1)
            result.append(conditional + root[..., self.edges[0]+j,None])
        return torch.cat(result, -1)

    def loss(self, hidden, weights, targets, chunk, copy_ids, bonuses, fp8):
        def summed(h, w, y, ids, bonus):
            if fp8:
                from ..kernel.e047.fused_head import FusedHeadLoss
                return FusedHeadLoss.apply(h, w, y, chunk, None, ids, bonus, self.cap)
            parts = []
            for start in range(0, y.numel(), chunk):
                sl = slice(start,start+chunk)
                columns = None if ids is None else ids[sl]
                bump = None if bonus is None else bonus[sl]
                logits = self.scores(h[sl], w, columns, bump)
                parts.append(F.cross_entropy(logits,y[sl],reduction='sum'))
            return torch.stack(parts).sum()

        root_ids = None if copy_ids is None else self.root_ids(copy_ids)
        total = summed(hidden, self.root_weights(weights), self.root_ids(targets), root_ids, bonuses)
        for left,right in zip(self.edges,self.edges[1:]):
            take = ((targets>=left) & (targets<right)).nonzero().flatten()
            if take.numel() == 0:
                continue
            columns = None if copy_ids is None else copy_ids[take]
            bump = None if bonuses is None else bonuses[take]
            ids, bonus = self.local_bonuses(columns, bump, left, right)
            total = total + summed(hidden[take], weights[left:right], targets[take]-left, ids, bonus)
        return total/targets.numel()
