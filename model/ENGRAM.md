# Engram 2/3-gram lookup

`EngramLookup` implements standalone causal 2-gram and 3-gram lookup.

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

## Eight-layer training presets

`qwen3_8l_engram2b.json` and `qwen35_8l_engram2b.json` preserve the respective backbone widths and use eight decoder layers. They allocate one independent prime-sized table per order, with 128 bigram features and 384 trigram features. The builder counts the backbone and the 512-to-hidden projection, then sizes the two tables to fit the 2 billion parameter budget. A fused packed lookup gathers both orders and the projection adds them to the input token embeddings. The table weights train with AdamW.

Run `bash train.sh --model-config model/qwen3_8l_engram2b.json` or pass the corresponding Qwen3.5 preset. The training log records the table sizes and total parameter count.

`qwen35_8l_mhc_engram2b.json` adds four-stream mHC with 20 Sinkhorn iterations. The parameter budget includes mHC and the Engram input projection. For single-H200 training at batch 512, the optimized FP8 recipe is:

```bash
NPROC_PER_NODE=1 FLASH_QLA=true bash train.sh \
  --model-config model/qwen35_8l_mhc_engram2b.json --batch-size 512 \
  --fp8 --fp8-backend deepgemm-block128-fast --fp8-fused-loss --fp8-skip-checkpoint-transpose \
  --mhc-bf16-projection --mhc-checkpoint-blocks-only --single-gpu-no-ddp --fused-adamw
```

The routing projection takes one BF16 GEMM with FP32 normalization statistics. Block-level checkpointing replays each block once, and FP8 transposed layouts are built on checkpoint replay. The lookup tables retain FP32 weights and use fused AdamW.
