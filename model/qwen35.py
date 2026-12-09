def build_qwen35(config):
    try:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    except ImportError as exc:
        raise ImportError('Qwen3.5 requires a transformers version with Qwen3_5TextConfig') from exc
    config = dict(config)
    config.pop('model_type', None)
    return Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config))
