def decoder_layers(backbone):
    if hasattr(backbone, 'decoder_layers'):
        return backbone.decoder_layers()
    return backbone.layers


def build_model(config):
    config = dict(config)
    model_type = config.get('model_type')
    mhc = config.pop('mhc', None)
    engram = config.pop('engram', None)
    if model_type == 'qwen3':
        from .qwen3 import build_qwen3
        model = build_qwen3(config)
    elif model_type in ('qwen3_5', 'qwen3_5_text'):
        from .qwen35 import build_qwen35
        model = build_qwen35(config)
    elif model_type == 'e047':
        from .e047.backbone import DenseCore
        return DenseCore(config)
    else:
        raise ValueError(f'Unsupported model type: {model_type}')
    if mhc:
        from .mhc import add_mhc
        add_mhc(model, **mhc)
        model.config.mhc = mhc
    if engram:
        from .engram_model import add_engram

        add_engram(model, **engram)
    return model
