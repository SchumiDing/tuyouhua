from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


_shared_activation = ContextVar('fp8_shared_activation', default=None)


def fp8_forward(model, input_ids, labels):
    from torchao.float8.float8_linear import matmul_with_hp_or_float8_args

    hidden = model.model(input_ids=input_ids).last_hidden_state
    hidden, labels = hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1)
    loss = hidden.new_zeros((), dtype=torch.float32)
    head = model.lm_head
    vocab_size = head.weight.shape[0]
    padding = (-vocab_size) % 16
    hidden_padding = (-head.weight.shape[1]) % 16
    weight = F.pad(head.weight, (0, hidden_padding, 0, padding)) if padding or hidden_padding else head.weight

    def chunk_loss(x, y, padded_weight):
        if torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_gpu_dtype())
        rows = x.shape[0]
        rows_padding = (-rows) % 16
        if rows_padding or hidden_padding:
            x = F.pad(x, (0, hidden_padding, 0, rows_padding))
        logits = matmul_with_hp_or_float8_args.apply(
            x, padded_weight.t(), head.linear_mm_config, head.config)[:rows, :vocab_size]
        return F.cross_entropy(logits.float(), y, ignore_index=-100, reduction='sum')

    for start in range(0, hidden.shape[0], model.fp8_loss_chunk_size):
        end = start + model.fp8_loss_chunk_size
        loss = loss + checkpoint(chunk_loss, hidden[start:end], labels[start:end], weight, use_reentrant=False)
    return loss / (labels != -100).sum().clamp_min(1)


def _block128_forward(model, input_ids, labels):
    from model.kernel.fp8_block128_deepgemm import linear, quantize

    hidden = model.model(input_ids=input_ids).last_hidden_state
    hidden, labels = hidden.reshape(-1, hidden.size(-1)), labels.reshape(-1)
    weight = model.lm_head.weight
    packed = quantize(weight)
    loss = hidden.new_zeros((), dtype=torch.float32)

    def chunk_loss(x, y, w):
        logits = linear(x, w, quantized_weight=packed)
        return F.cross_entropy(logits.float(), y, ignore_index=-100, reduction='sum')

    size = model.fp8_loss_chunk_size
    for x, y in zip(hidden.split(size), labels.split(size)):
        loss = loss + checkpoint(chunk_loss, x, y, weight, use_reentrant=False)
    return loss / (labels != -100).sum().clamp_min(1)


def _block128_linear_forward(module, x):
    from model.kernel.fp8_block128_deepgemm import linear

    return linear(x, module.weight, module.bias)


def _shared_block128_linear_forward(module, x):
    from model.kernel.fp8_block128_deepgemm import linear, quantize

    scope = _shared_activation.get()
    packed = None
    if scope is not None:
        source, packed = scope
        if source is not x:
            packed = quantize(x.reshape(-1, x.shape[-1]))
            scope[:] = x, packed
    return linear(x, module.weight, module.bias, quantized_input=packed)


def _share_projections(group, projections):
    original = group.forward

    @wraps(original)
    def forward(*args, **kwargs):
        token = _shared_activation.set([None, None])
        try:
            return original(*args, **kwargs)
        finally:
            _shared_activation.reset(token)

    group.forward = forward
    for projection in projections:
        projection.forward = MethodType(_shared_block128_linear_forward, projection)


def _block128_mlp(module, x):
    from model.kernel.fp8_block128_deepgemm import linear, swiglu_linear

    gate_up = linear(x, torch.cat((module.gate_proj.weight, module.up_proj.weight)))
    return swiglu_linear(gate_up, module.down_proj.weight)


def enable_fp8(model, loss_chunk_size=8192, backend='torchao'):
    if loss_chunk_size <= 0:
        raise ValueError('FP8 loss chunk size must be positive')
    if any(param.dtype != torch.float32 for param in model.parameters()):
        raise ValueError('FP8 training requires FP32 master weights')
    model.fp8_loss_chunk_size = loss_chunk_size
    if backend in ('deepgemm-block128', 'deepgemm-block128-fused', 'deepgemm-block128-fast'):
        count = 0
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.forward = MethodType(_block128_linear_forward, layer)
                count += 1
        if backend != 'deepgemm-block128':
            from model.kernel.qwen3_bf16 import enable_fused_backbone

            enable_fused_backbone(model.model)
            if backend == 'deepgemm-block128-fast':
                from model.kernel.qwen3_rope import enable_fused_rope

                enable_fused_rope(model.model)
            for layer in model.model.layers:
                mlp = layer.mlp
                if hasattr(layer, 'self_attn'):
                    attn = layer.self_attn
                    _share_projections(attn, (attn.q_proj, attn.k_proj, attn.v_proj))
                else:
                    attn = layer.linear_attn
                    _share_projections(attn, (attn.in_proj_qkv, attn.in_proj_z, attn.in_proj_b, attn.in_proj_a))
                if backend == 'deepgemm-block128-fast' and mlp.config.hidden_act == 'silu':
                    mlp.forward = MethodType(_block128_mlp, mlp)
                else:
                    _share_projections(mlp, (mlp.gate_proj, mlp.up_proj))
        model.fp8_linears = count
        model.fp8_skipped_linears = []
        model.forward = MethodType(_block128_forward, model)
        return model
    if backend != 'torchao':
        raise ValueError(f'Unknown FP8 backend: {backend}')
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    from torchao.float8.float8_linear import Float8Linear

    config = Float8LinearConfig(pad_inner_dim=True)
    def eligible(layer, name):
        return name == 'lm_head' or (layer.in_features % 16 == 0 and layer.out_features % 16 == 0)

    model.fp8_skipped_linears = [name for name, layer in model.named_modules()
                                if isinstance(layer, torch.nn.Linear) and not eligible(layer, name)]
    convert_to_float8_training(model, config=config, module_filter_fn=eligible)
    if model.config.tie_word_embeddings and model.model.embed_tokens.weight is not model.lm_head.weight:
        raise RuntimeError('FP8 conversion broke the shared embedding and output weight')
    model.fp8_linears = sum(isinstance(layer, Float8Linear) for layer in model.modules())
    model.forward = MethodType(fp8_forward, model)
    return model
