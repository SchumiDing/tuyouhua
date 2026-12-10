from functools import partial
from types import MethodType

import torch
from flashinfer.rope import apply_rope_with_cos_sin_cache
from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward


def _rotate(q, k, positions, cache):
    tokens = positions.numel()
    qr, kr = apply_rope_with_cos_sin_cache(
        positions, q.reshape(tokens, -1), k.reshape(tokens, -1), q.shape[-1], cache)
    return qr.view_as(q), kr.view_as(k)


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, positions, cache, inverse):
        ctx.save_for_backward(positions, inverse)
        return _rotate(q, k, positions, cache)

    @staticmethod
    def backward(ctx, dq, dk):
        positions, inverse = ctx.saved_tensors
        dq, dk = _rotate(dq, dk, positions, inverse)
        return dq, dk, None, None, None


def _position_cache(original, hidden, position_ids):
    cos, sin = original(hidden, position_ids)
    half = cos.shape[-1] // 2
    c, s = cos[..., :half].reshape(-1, half).float(), sin[..., :half].reshape(-1, half).float()
    positions = torch.arange(c.shape[0], device=c.device, dtype=torch.int32).reshape(cos.shape[:-1])
    positions = positions.expand(hidden.shape[:2]).reshape(-1)
    return positions, torch.cat((c, s), dim=1), torch.cat((c, -s), dim=1)


def _attention(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]
    shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(shape))
    k = self.k_norm(self.k_proj(hidden_states).view(shape))
    v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = _RoPE.apply(q, k, *position_embeddings)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)

    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    out, weights = attention(self, q, k, v, attention_mask,
                             dropout=self.attention_dropout if self.training else 0.0,
                             scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
    return self.o_proj(out.reshape(*input_shape, -1).contiguous()), weights


def _attention35(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]
    shape = (*input_shape, -1, self.head_dim)
    query_gate = self.q_proj(hidden_states).view(*input_shape, -1, 2 * self.head_dim)
    q, gate = query_gate.chunk(2, dim=-1)
    q = self.q_norm(q)
    k = self.k_norm(self.k_proj(hidden_states).view(shape))
    v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = _RoPE.apply(q, k, *position_embeddings)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)

    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    out, weights = attention(self, q, k, v, attention_mask,
                             dropout=self.attention_dropout if self.training else 0.0,
                             scaling=self.scaling, **kwargs)
    out = out.reshape(*input_shape, -1).contiguous()
    return self.o_proj(out * gate.reshape_as(out).sigmoid()), weights


def enable_fused_rope(backbone):
    from model import decoder_layers

    backbone.rotary_emb.forward = partial(_position_cache, backbone.rotary_emb.forward)
    attention_forward = _attention35 if backbone.config.model_type == 'qwen3_5_text' else _attention
    for layer in decoder_layers(backbone):
        if hasattr(layer, 'self_attn'):
            layer.self_attn.forward = MethodType(attention_forward, layer.self_attn)
