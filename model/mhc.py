import torch
from torch import nn
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast

from .kernel.mhc_ops import collapse, merge, project, project_bf16


class HyperConnection(GradientCheckpointingLayer):
    def __init__(self, hidden_size, streams, iterations, eps=1e-6, bf16_projection=False):
        super().__init__()
        self.streams, self.iterations, self.eps = streams, iterations, eps
        self.project = project_bf16 if bf16_projection else project
        self.weight = nn.Parameter(torch.empty(2 * streams + streams * streams, streams * hidden_size))
        self.bias = nn.Parameter(torch.zeros(2 * streams + streams * streams))
        self.scale = nn.Parameter(torch.ones(3))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, residual):
        n, eps = self.streams, self.eps
        with torch.autocast(device_type=residual.device.type, enabled=False):
            pre, post, mix = self.project(residual, self.weight, eps).split([n, n, n * n], -1)
            pre_bias, post_bias, mix_bias = self.bias.float().split([n, n, n * n])
            pre = (pre * self.scale[0] + pre_bias).sigmoid() + eps
            post = 2 * (post * self.scale[1] + post_bias).sigmoid()
            mix = (mix * self.scale[2] + mix_bias).reshape(*mix.shape[:-1], n, n).softmax(-1) + eps
            mix = mix / (mix.sum(-2, keepdim=True) + eps)
            for _ in range(self.iterations - 1):
                mix = mix / (mix.sum(-1, keepdim=True) + eps)
                mix = mix / (mix.sum(-2, keepdim=True) + eps)
            collapsed = collapse(pre, residual)
        return collapsed, post, mix

    @staticmethod
    def merge(residual, output, post, mix):
        with torch.autocast(device_type=residual.device.type, enabled=False):
            return merge(residual, output, post, mix)


class HyperHead(GradientCheckpointingLayer):
    def __init__(self, hidden_size, streams, eps=1e-6, bf16_projection=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(streams, streams * hidden_size))
        self.bias = nn.Parameter(torch.zeros(streams))
        self.scale = nn.Parameter(torch.ones(()))
        self.eps = eps
        self.project = project_bf16 if bf16_projection else project
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, residual):
        with torch.autocast(device_type=residual.device.type, enabled=False):
            pre = (self.project(residual, self.weight, self.eps) * self.scale + self.bias).sigmoid() + self.eps
            return collapse(pre, residual)


class HyperBlock(GradientCheckpointingLayer):
    def __init__(self, layer, hidden_size, streams, iterations, qwen35, bf16_projection=False):
        super().__init__()
        self.layer = layer
        self.qwen35 = qwen35
        self.linear_attention = qwen35 and layer.block_type == 'linear_attention'
        self.attention_hc = HyperConnection(hidden_size, streams, iterations, bf16_projection=bf16_projection)
        self.mlp_hc = HyperConnection(hidden_size, streams, iterations, bf16_projection=bf16_projection)

    def forward(self, residual, position_embeddings, position_ids, full_mask, linear_mask):
        x, post, mix = self.attention_hc(residual)
        x = self.layer.input_layernorm(x)
        if self.linear_attention:
            x = self.layer.linear_attn(hidden_states=x, cache_params=None, attention_mask=linear_mask)
        else:
            x, _ = self.layer.self_attn(hidden_states=x, attention_mask=full_mask,
                                        position_embeddings=position_embeddings, position_ids=position_ids,
                                        past_key_values=None, use_cache=False)
        residual = self.attention_hc.merge(residual, x, post, mix)
        x, post, mix = self.mlp_hc(residual)
        x = self.layer.mlp(self.layer.post_attention_layernorm(x))
        return self.mlp_hc.merge(residual, x, post, mix)


class HyperGroup(GradientCheckpointingLayer):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, residual, position_embeddings, position_ids, full_mask, linear_mask):
        for layer in self.layers:
            residual = layer(residual, position_embeddings, position_ids, full_mask, linear_mask)
        return residual


class HyperBackbone(nn.Module):
    def __init__(self, backbone, streams, iterations, group_size, bf16_projection=False):
        super().__init__()
        self.config = backbone.config
        self.embed_tokens, self.rotary_emb, self.norm = backbone.embed_tokens, backbone.rotary_emb, backbone.norm
        self.streams = streams
        self.qwen35 = self.config.model_type == 'qwen3_5_text'
        blocks = [HyperBlock(layer, self.config.hidden_size, streams, iterations, self.qwen35, bf16_projection)
                  for layer in backbone.layers]
        self.layers = nn.ModuleList(HyperGroup(blocks[i:i + group_size]) for i in range(0, len(blocks), group_size))
        self.head = HyperHead(self.config.hidden_size, streams, bf16_projection=bf16_projection)
        self.gradient_checkpointing = False

    def decoder_layers(self):
        return tuple(block.layer for group in self.layers for block in group.layers)

    def checkpoint_blocks_only(self):
        for group in self.layers:
            group.gradient_checkpointing = False
            for block in group.layers:
                block.attention_hc.gradient_checkpointing = False
                block.mlp_hc.gradient_checkpointing = False

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=False, **kwargs):
        if past_key_values is not None or use_cache:
            raise ValueError('mHC training does not support KV cache')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Provide exactly one of input_ids or inputs_embeds')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0).expand(hidden.shape[0], -1)
        if position_ids.ndim != 2:
            raise ValueError('mHC training expects text position_ids with shape [batch, sequence]')
        mask_args = dict(config=self.config, inputs_embeds=hidden, attention_mask=attention_mask,
                         past_key_values=None, position_ids=position_ids)
        full_mask = create_causal_mask(**mask_args)
        if self.qwen35:
            from transformers.masking_utils import create_recurrent_attention_mask
            linear_mask = create_recurrent_attention_mask(**mask_args)
            rope_positions = position_ids.unsqueeze(0).expand(3, -1, -1)
        else:
            linear_mask, rope_positions = None, position_ids
        position_embeddings = self.rotary_emb(hidden, rope_positions)
        if hidden.device.type == 'cuda' and torch.is_autocast_enabled():
            hidden = hidden.to(torch.get_autocast_gpu_dtype())
        residual = hidden.unsqueeze(2).expand(-1, -1, self.streams, -1).contiguous()
        for layer in self.layers:
            residual = layer(residual, position_embeddings=position_embeddings, position_ids=position_ids,
                             full_mask=full_mask, linear_mask=linear_mask)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(self.head(residual)))


def add_mhc(model, streams=4, sinkhorn_iterations=20, checkpoint_group_size=4, bf16_projection=False):
    if streams < 2 or sinkhorn_iterations < 1 or checkpoint_group_size < 1:
        raise ValueError('Invalid mHC configuration')
    model.model = HyperBackbone(model.model, streams, sinkhorn_iterations, checkpoint_group_size, bf16_projection)
