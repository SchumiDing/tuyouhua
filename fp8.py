from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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


def enable_fp8(model, loss_chunk_size=8192):
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    if loss_chunk_size <= 0:
        raise ValueError('FP8 loss chunk size must be positive')
    if any(param.dtype != torch.float32 for param in model.parameters()):
        raise ValueError('FP8 training requires FP32 master weights')
    config = Float8LinearConfig(pad_inner_dim=True)
    def eligible(layer, name):
        return name == 'lm_head' or (layer.in_features % 16 == 0 and layer.out_features % 16 == 0)

    model.fp8_skipped_linears = [name for name, layer in model.named_modules()
                                if isinstance(layer, torch.nn.Linear) and not eligible(layer, name)]
    convert_to_float8_training(model, config=config, module_filter_fn=eligible)
    if model.config.tie_word_embeddings and model.model.embed_tokens.weight is not model.lm_head.weight:
        raise RuntimeError('FP8 conversion broke the shared embedding and output weight')
    model.fp8_loss_chunk_size = loss_chunk_size
    model.forward = MethodType(fp8_forward, model)
    return model
