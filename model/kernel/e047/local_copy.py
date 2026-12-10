"""Predict repeat continuations using only previous positions in the same document."""
import torch


def copy_candidates(ids, eos, vocab):
    length = ids.size(1)
    positions = torch.arange(length, device=ids.device).expand_as(ids)
    document = ids.eq(eos).long().cumsum(1)
    previous = torch.roll(ids, 1, dims=1)
    keys = document * vocab + ids
    pairs = keys * (vocab+1) + torch.where(positions.eq(0) | ids.eq(eos), vocab, previous)
    candidates = []
    valid = []
    for key in (keys, pairs):
        order = torch.argsort(key, dim=1, stable=True)
        last = torch.roll(order, 1, dims=1)
        same = key.gather(1, last).eq(key.gather(1, order)) & last.lt(order)
        source = (last + 1).clamp_max(length-1)
        candidate = ids.gather(1, source)
        candidates.append(torch.empty_like(ids).scatter_(1, order, candidate))
        valid.append(torch.empty_like(same).scatter_(1, order, same) & ids.ne(eos))
    return torch.stack(candidates, -1), torch.stack(valid, -1)
