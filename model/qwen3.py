from transformers import Qwen3Config, Qwen3ForCausalLM


def build_qwen3(config):
    config = dict(config)
    config.pop('model_type', None)
    return Qwen3ForCausalLM(Qwen3Config(**config))
