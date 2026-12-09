# Engram 2/3-gram lookup

`EngramLookup` implements causal 2-gram and 3-gram lookup only. The model integration, gating and convolution used by a full Engram block are not included.

```python
import json
from model.engram import EngramLookup

config = json.load(open('model/engram.json'))
lookup = EngramLookup(**config).cuda()
bigrams, trigrams = lookup(input_ids, attention_mask)  # each: [batch, sequence, heads, embedding_dim]
```

Each order uses multiple independent prime-sized hash tables within one trainable embedding. Hashes use the current GPT-2 token and one or two preceding tokens; missing history uses the configured GPT-2 padding/end token. An optional `token_id_map` can map input IDs to compressed IDs; by default token IDs are used directly. Padding positions return zeros, and histories do not cross a masked gap. Input IDs must be valid nonnegative token IDs on the same device as the module.

On CUDA, hashing, optional token mapping, masking and both embedding lookups run in one Triton forward kernel. The backward lookup and scatter-add are fused into one kernel; initializing the dense weight gradient is a separate operation. Scatter-add uses floating-point atomics, so enabling PyTorch deterministic algorithms selects the ordinary PyTorch lookup path. CPU uses the same PyTorch reference path.

The implementation follows the 2/3-gram multi-head hashing idea in the [DeepSeek Engram demonstration](https://github.com/deepseek-ai/Engram/blob/main/engram_demo_v1.py), while leaving tokenizer compression optional. Run `python playground/dingruiyi/environment/test-engram.py` to check hashing, causal boundaries, padding, state, gradients and CPU/CUDA agreement; on H200 it also counts the fused kernels.
