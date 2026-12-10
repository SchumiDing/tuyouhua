from types import MethodType

import torch
from transformer_engine.pytorch.constants import TE_DType
from transformer_engine_torch import rmsnorm_bwd, rmsnorm_fwd


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, zero_centered):
        flat = x.reshape(-1, weight.numel()).contiguous()
        y, _, rsigma = rmsnorm_fwd(flat, weight, eps, None, None, TE_DType[x.dtype], 0, zero_centered)
        ctx.save_for_backward(flat, weight, rsigma)
        ctx.zero_centered = zero_centered
        return y.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        x, weight, rsigma = ctx.saved_tensors
        dx, dw = rmsnorm_bwd(grad.reshape_as(x), x, rsigma, weight, 0, ctx.zero_centered)
        return dx.view_as(grad), dw, None, None


def _rmsnorm(module, x):
    return _RMSNorm.apply(x, module.weight.to(x.dtype), module.variance_epsilon, False)


def _zero_centered_rmsnorm(module, x):
    return _RMSNorm.apply(x, module.weight.to(x.dtype), module.eps, True)


def _gated_rmsnorm(module, x, gate):
    from fla.modules.norm.fused_norm_gate import rms_norm_gated

    return rms_norm_gated(x, gate, module.weight, None, activation='swish', eps=module.variance_epsilon)


def _embed(module, ids):
    x = torch.nn.Embedding.forward(module, ids)
    return x.to(torch.get_autocast_dtype('cuda')) if torch.is_autocast_enabled('cuda') else x


def enable_fused_backbone(backbone):
    from model import decoder_layers
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

    if type(backbone) is Qwen3Model or (hasattr(backbone, 'decoder_layers') and not backbone.qwen35):
        norm_forward = _rmsnorm
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        if type(backbone) is not Qwen3_5TextModel and not getattr(backbone, 'qwen35', False):
            raise ValueError('The fused BF16 backbone requires Qwen3 or Qwen3.5 text')
        norm_forward = _zero_centered_rmsnorm
    backbone.embed_tokens.forward = MethodType(_embed, backbone.embed_tokens)
    backbone.norm.forward = MethodType(norm_forward, backbone.norm)
    for layer in decoder_layers(backbone):
        norms = [layer.input_layernorm, layer.post_attention_layernorm]
        if hasattr(layer, 'self_attn'):
            norms.extend((layer.self_attn.q_norm, layer.self_attn.k_norm))
        else:
            norm = layer.linear_attn.norm
            norm.forward = MethodType(_gated_rmsnorm, norm)
        for norm in norms:
            norm.forward = MethodType(norm_forward, norm)
