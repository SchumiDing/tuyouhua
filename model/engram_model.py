from functools import wraps

from torch import nn

from .engram import EngramPackedLookup


def add_engram(model, target_parameters, embedding_dims, seed=42):
    config = model.config
    backbone = model.model
    if config.use_cache:
        raise ValueError('Engram requires use_cache=false to retain the full n-gram context')
    base_parameters = sum(param.numel() for param in model.parameters())
    projection = nn.Linear(sum(embedding_dims), config.hidden_size, bias=False)
    nn.init.normal_(projection.weight, std=config.initializer_range)
    lookup = EngramPackedLookup(target_parameters - base_parameters - projection.weight.numel(),
                                embedding_dims, config.eos_token_id, seed, config.initializer_range)
    backbone.engram = nn.ModuleDict({'lookup': lookup, 'project': projection})
    config.engram = {'target_parameters': target_parameters, 'embedding_dims': list(embedding_dims), 'seed': seed}
    model.engram_summary = {**config.engram, 'table_rows': list(lookup.rows),
                            'table_parameters': lookup.weight.numel(),
                            'total_parameters': sum(param.numel() for param in model.parameters())}
    original = backbone.forward

    @wraps(original)
    def forward(input_ids=None, attention_mask=None, *args, **kwargs):
        if input_ids is None:
            return original(None, attention_mask, *args, **kwargs)
        if kwargs.get('inputs_embeds') is not None:
            raise ValueError('Provide input_ids or inputs_embeds, not both')
        if kwargs.get('past_key_values') is not None or kwargs.get('use_cache'):
            raise ValueError('Engram requires complete token histories')
        features = lookup(input_ids, attention_mask)
        kwargs['inputs_embeds'] = backbone.embed_tokens(input_ids) + projection(features)
        return original(None, attention_mask, *args, **kwargs)

    backbone.forward = forward
