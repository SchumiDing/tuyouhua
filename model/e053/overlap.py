"""Schedule suffix gradient collectives inside the compiled backward."""
from itertools import count
from weakref import WeakValueDictionary

import torch


_ids = count()
_optimizers = WeakValueDictionary()
_engram_shards = WeakValueDictionary()


def new_id():
    return next(_ids)


def bind(model_id, optimizer):
    _optimizers[model_id] = optimizer


def bind_engram(model_id, shard):
    _engram_shards[model_id] = shard


@torch.library.custom_op("e053::reduce_suffix", mutates_args=())
def _reduce_suffix(
    grad_x: torch.Tensor, grad_attn: torch.Tensor, grad_mlp: torch.Tensor, model_id: int,
) -> torch.Tensor:
    optimizer = _optimizers[model_id]
    optimizer.launch_suffix_reductions(grad_attn, grad_mlp)
    return grad_x.clone(memory_format=torch.contiguous_format)


@_reduce_suffix.register_fake
def _(grad_x, grad_attn, grad_mlp, model_id):
    return torch.empty_like(grad_x, memory_format=torch.contiguous_format)


class ReduceSuffixGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, attn, mlp, model_id):
        ctx.model_id = model_id
        return x.view_as(x), attn.view_as(attn), mlp.view_as(mlp)

    @staticmethod
    def backward(ctx, grad_x, grad_attn, grad_mlp):
        # The prefix consumes this identity gradient after the collective is enqueued.
        grad_x = _reduce_suffix(grad_x, grad_attn, grad_mlp, ctx.model_id)
        return grad_x, grad_attn, grad_mlp, None


@torch.library.custom_op("e053::reduce_banks", mutates_args=())
def _reduce_banks(
    grad_x: torch.Tensor, grad_bigram: torch.Tensor, grad_attn: torch.Tensor,
    grad_mlp: torch.Tensor, model_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _optimizers[model_id].launch_bank_reductions(grad_attn, grad_mlp)
    shard = _engram_shards.get(model_id)
    if shard is not None:
        shard.launch_gradient_exchange(grad_bigram)
    return (
        grad_x.clone(memory_format=torch.contiguous_format),
        grad_bigram.clone(memory_format=torch.contiguous_format),
    )


@_reduce_banks.register_fake
def _(grad_x, grad_bigram, grad_attn, grad_mlp, model_id):
    return (
        torch.empty_like(grad_x, memory_format=torch.contiguous_format),
        torch.empty_like(grad_bigram, memory_format=torch.contiguous_format),
    )


class ReduceProjectionGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bigram, attn, mlp, model_id):
        ctx.model_id = model_id
        return x.view_as(x), bigram.view_as(bigram), attn.view_as(attn), mlp.view_as(mlp)

    @staticmethod
    def backward(ctx, grad_x, grad_bigram, grad_attn, grad_mlp):
        # Keep embedding backward behind the collective launch in the compiled graph.
        grad_x, grad_bigram = _reduce_banks(grad_x, grad_bigram, grad_attn, grad_mlp, ctx.model_id)
        return grad_x, grad_bigram, grad_attn, grad_mlp, None
