The experimental model environment uses PyTorch 2.9.1+cu128 and the existing H200 FlashAttention-3 image, with an isolated Python overlay:

Saved private image: `docker.sii.shaipower.online/inspire-studio/qwen-pretrain-qwen35-mhc-fp8-cu128:torch291-fa3-fla061-fp8-v2-20261209` (image ID `image-33717e50-943f-4cec-b44c-bb58c1596cfa`). This version includes the TorchAO 0.15.0+cu128 overlay in `/opt/qwen-pretrain/torchao015-overlay`.

- Transformers 5.22.1, flash-linear-attention / fla-core 0.6.1, causal-conv1d 1.7.0.
- TorchAO 0.14.1 and Transformer Engine 2.10.0 (CUDA 12). TorchAO's optional C++ extensions do not load with this PyTorch build; its FP8 training path was verified to invoke native `aten::_scaled_mm` on H200.
- The image and the separate `pretrain/runtime/torchao015-cu128` overlay contain TorchAO 0.15.0+cu128, the release built against PyTorch 2.9.1. Its C++/CUDA extensions load successfully and all four model variants passed small H200 FP8 forward/backward tests. `train.sh` prefers this overlay for FP8; the existing benchmark keeps using 0.14.1 for consistency.
- FlashInfer 0.6.4 and matching prebuilt cubins are supplied in a separate optional overlay; an FP8 cuBLAS batched GEMM passed on RTX 4090 and H200. Transformer Engine FP8 forward/backward also passed on both. These are available extras, not the FP8 backend used by the training benchmark.
- DeepGEMM 2.1.1 was built with the CUTLASS headers bundled with FlashInfer and system fmt headers. It imports after PyTorch and an H200 FP8 GEMM passed; it is not used by the current benchmark.
- The Transformer Engine FA3 imports were adapted to the base image's top-level `flash_attn_interface`; the reproducible patch is `te-fa3-compat.patch`.

`model/config.json` retains Qwen3. The additional configs are `model/qwen35.json`, `model/qwen3_mhc.json`, and `model/qwen35_mhc.json`. Qwen3.5 has 18 Gated DeltaNet layers and six full-attention layers; the full-attention head dimension is 128 to match the installed FA3 build. All use the GPT-2 vocabulary. Qwen3 has 491,930,624 parameters and Qwen3.5 has 492,951,872 (+0.21%); their mHC variants have 497,453,549 and 497,688,149 respectively.

When gradient checkpointing is enabled, mHC checkpoints groups, blocks and routing. Its routing projection operates one residual stream at a time; stream mixing uses compiled pointwise kernels with CUDA Graphs disabled. Small H200 BF16 checks found a 0.29% relative gradient difference versus the original FP32 formula from rounding.

In `train.sh`, select `MODEL_CONFIG` and set `FP8=true` or `false`. The script exposes the overlays automatically when needed. For an interactive shell in the saved image, use `source /opt/qwen-pretrain/activate-experimental.sh`. FP8 uses E4M3 weights and activations and E5M2 backward GEMM inputs, with FP32 master weights and optimizer gradients. Normalization, routing, convolution, attention state and softmax retain their supported higher precision. The FP8 output head pads the vocabulary internally to a multiple of 16 and computes chunked loss with recomputation; the BF16 path uses Liger fused cross entropy. Their measured step times therefore compare complete training paths, not only GEMM precision.

On the original image, `train.sh` falls back to the personal-space overlays under `pretrain/runtime/qwen35-mhc-fp8-cu128` and `pretrain/runtime/qwen35-fp8-extras-cu128`.

`environment/run-model-benchmarks.sh` runs the four model configs with and without FP8, one H200, batch 512 and 25 steps each. It uses FineWeb, the existing scheduler and optimizers, eight data workers, no gradient accumulation, and no checkpoint writes during the benchmark. It uses the PyTorch expandable-segment allocator to reduce fragmentation. It saves per-step metrics, run logs, a JSON summary and loss/step-time plots under `benchmarks/`. Normal training retains checkpoint saving. Resume an existing benchmark by setting `BENCHMARK_OUTPUT_DIR` to its path; completed runs are reused and incomplete logs are preserved under `history/`. `environment/resume-model-benchmarks.sh` retries unfinished combinations with three memory settings and then checks the extra FP8 kernels; `supervisor-status.json` records completion or incompleteness.

`environment/check-extra-kernels.py` checks Transformer Engine, FlashInfer and DeepGEMM on an idle H200 without affecting benchmark timings.
