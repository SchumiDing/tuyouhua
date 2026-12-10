"""Architecture used by the e053 course recipe."""

CONFIG = {
    "vocab_size": 50257,
    "num_layers": 11,
    "num_heads": 6,
    "head_dim": 128,
    "model_dim": 768,
    "bigram_vocab_size": 50304 * 5,
    "trigram_rows": 10_000_000,
    "trigram_dim": 128,
}


def build_model(config, max_local_tokens):
    from .network import GPT

    return GPT(
        config["vocab_size"], config["num_layers"], config["num_heads"],
        config["head_dim"], config["model_dim"], max_local_tokens,
    )
