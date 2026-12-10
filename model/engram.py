"""Trainable, causal 2-gram and 3-gram hash-table lookups."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def _next_prime(value):
    value = max(2, value)
    while any(value % divisor == 0 for divisor in range(2, math.isqrt(value) + 1)):
        value += 1
    return value


def _prime_sizes(table_size, count):
    sizes = []
    for _ in range(count):
        size = _next_prime(table_size)
        sizes.append(size)
        table_size = size + 1
    return sizes


class _EngramHash(nn.Module):
    def __init__(self, table_size, num_heads, pad_token_id, seed, layer_id, token_id_map=None):
        super().__init__()
        if table_size < 2 or num_heads < 1 or pad_token_id < 0:
            raise ValueError('Invalid Engram lookup configuration')
        sizes = torch.tensor(_prime_sizes(table_size, 2 * num_heads), dtype=torch.long).reshape(2, num_heads)
        self.register_buffer('table_sizes', sizes)
        self.register_buffer('offsets', F.pad(sizes.flatten().cumsum(0)[:-1], (1, 0)).reshape_as(sizes))
        generator = torch.Generator().manual_seed(seed + 10007 * layer_id)
        self.register_buffer('multipliers', 2 * torch.randint(1, 1 << 30, (3,), generator=generator) + 1)
        token_id_map = None if token_id_map is None else torch.as_tensor(token_id_map, dtype=torch.long).contiguous()
        if token_id_map is not None and (token_id_map.ndim != 1 or pad_token_id >= token_id_map.numel()
                                         or (token_id_map < 0).any()):
            raise ValueError('token_id_map must be nonnegative and contain pad_token_id')
        self.register_buffer('token_id_map', token_id_map)
        self.register_buffer('pad_token_id', torch.tensor(pad_token_id, dtype=torch.long))

    def _validate(self, input_ids, attention_mask):
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('input_ids must be an integer tensor shaped [batch, length]')
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError('attention_mask must have the same shape as input_ids')
        if input_ids.device != self.table_sizes.device or (attention_mask is not None and
                                                                  attention_mask.device != input_ids.device):
            raise ValueError('input_ids, attention_mask and lookup parameters must share a device')

    def hash_ids(self, input_ids, attention_mask=None):
        self._validate(input_ids, attention_mask)
        if input_ids.is_cuda:
            from .kernel.engram_ops import hash_ids
            return hash_ids(input_ids, attention_mask, self.token_id_map, self.table_sizes, self.offsets,
                            self.multipliers, self.pad_token_id)
        valid = attention_mask.bool() if attention_mask is not None else None
        ids = input_ids.long()
        if valid is not None:
            ids = torch.where(valid, ids, self.pad_token_id)
        if self.token_id_map is not None:
            ids = self.token_id_map[ids]
        length = ids.shape[1]
        pad_key = self.token_id_map[self.pad_token_id] if self.token_id_map is not None else self.pad_token_id
        padding = pad_key.expand(ids.shape[0], 1)
        previous = torch.cat((padding, ids), dim=1)[:, :length]
        previous2 = torch.cat((padding, padding, ids), dim=1)[:, :length]
        if valid is not None:
            previous_valid = F.pad(valid, (1, 0), value=False)[:, :length]
            previous2 = torch.where(previous_valid, previous2, pad_key)
        current_hash = ids * self.multipliers[0]
        bigram = torch.bitwise_xor(current_hash, previous * self.multipliers[1])
        trigram = torch.bitwise_xor(bigram, previous2 * self.multipliers[2])
        return torch.stack((bigram[..., None] % self.table_sizes[0],
                            trigram[..., None] % self.table_sizes[1]), dim=-2)


class EngramLookup(_EngramHash):
    """Return bigram and trigram embeddings, each shaped [batch, length, heads, dim]."""

    def __init__(self, table_size=65521, num_heads=2, embedding_dim=64,
                 pad_token_id=50256, seed=42, layer_id=0, token_id_map=None):
        if embedding_dim < 1:
            raise ValueError('Invalid Engram embedding dimension')
        super().__init__(table_size, num_heads, pad_token_id, seed, layer_id, token_id_map)
        self.embedding = nn.Embedding(int(self.table_sizes.sum()), embedding_dim)

    def forward(self, input_ids, attention_mask=None):
        self._validate(input_ids, attention_mask)
        if not self.embedding.weight.is_contiguous():
            raise ValueError('Engram embedding weights must be contiguous')
        if input_ids.is_cuda and not torch.are_deterministic_algorithms_enabled():
            from .kernel.engram_ops import lookup
            return lookup(input_ids, attention_mask, self.token_id_map, self.table_sizes, self.offsets,
                          self.multipliers, self.pad_token_id, self.embedding.weight)
        else:
            embeddings = self.embedding(self.hash_ids(input_ids, attention_mask) + self.offsets)
            if attention_mask is not None:
                embeddings = embeddings * attention_mask.bool()[..., None, None, None]
        return embeddings[:, :, 0], embeddings[:, :, 1]


class EngramPackedLookup(_EngramHash):
    """One table per order, with a single packed output and separate feature widths."""

    def __init__(self, parameter_budget, dims, pad_token_id, seed, initializer_range):
        if len(dims) != 2 or any(not isinstance(dim, int) or dim < 1 for dim in dims):
            raise ValueError('Engram requires two positive embedding dimensions')
        table_size = parameter_budget // sum(dims)
        while table_size >= 2:
            rows = _prime_sizes(table_size, 2)
            elements = tuple(row * dim for row, dim in zip(rows, dims))
            if sum(elements) <= parameter_budget:
                break
            table_size -= 1
        else:
            raise ValueError('Parameter budget is too small for two Engram tables')
        super().__init__(table_size, 1, pad_token_id, seed, layer_id=0)
        self.dims = tuple(dims)
        self.rows = tuple(rows)
        self.elements = elements
        self.weight = nn.Parameter(torch.empty(sum(elements)).normal_(std=initializer_range))

    def forward(self, input_ids, attention_mask=None):
        self._validate(input_ids, attention_mask)
        if input_ids.is_cuda and not torch.are_deterministic_algorithms_enabled():
            from .kernel.engram_ops import packed_lookup
            return packed_lookup(input_ids, attention_mask, self.table_sizes, self.offsets, self.multipliers,
                                 self.pad_token_id, self.weight, self.dims, self.elements[0])
        slots = self.hash_ids(input_ids, attention_mask).squeeze(-1).unbind(-1)
        features = torch.cat([F.embedding(ids, weight.view(-1, dim))
                              for ids, weight, dim in zip(slots, self.weight.split(self.elements), self.dims)], dim=-1)
        if attention_mask is not None:
            features = features.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
        return features
