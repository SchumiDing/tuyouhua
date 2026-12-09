from .qwen3 import build_qwen3


def build_model(config):
    builders = {'qwen3': build_qwen3}
    model_type = config.get('model_type')
    if model_type not in builders:
        raise ValueError(f'Unsupported model type: {model_type}')
    return builders[model_type](config)
