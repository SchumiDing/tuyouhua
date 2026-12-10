The experimental model environment uses PyTorch 2.9.1+cu128 and the existing H200 FlashAttention-3 image, with an isolated Python overlay:

Saved private image: `docker.sii.shaipower.online/inspire-studio/qwen-pretrain-qwen35-mhc-fp8-cu128:torch291-fa3-fla061-fp8-v2-20261209` (image ID `image-33717e50-943f-4cec-b44c-bb58c1596cfa`). This version includes the TorchAO 0.15.0+cu128 overlay in `/opt/qwen-pretrain/torchao015-overlay`.

- Transformers 5.22.1, flash-linear-attention / fla-core 0.6.1, causal-conv1d 1.7.0.
- TorchAO 0.14.1 and Transformer Engine 2.10.0 (CUDA 12). TorchAO's optional C++ extensions do not load with this PyTorch build; its FP8 training path was verified to invoke native `aten::_scaled_mm` on H200.
- The image and the separate `pretrain/runtime/torchao015-cu128` overlay contain TorchAO 0.15.0+cu128, the release built against PyTorch 2.9.1. Its C++/CUDA extensions load successfully and all four model variants passed small H200 FP8 forward/backward tests. `train.sh` prefers this overlay for FP8; the existing benchmark keeps using 0.14.1 for consistency.
- FlashInfer 0.6.4 and matching prebuilt cubins are supplied in a separate optional overlay; an FP8 cuBLAS batched GEMM passed on RTX 4090 and H200. Transformer Engine FP8 forward/backward also passed on both. These are available extras, not the FP8 backend used by the training benchmark.
- DeepGEMM 2.1.1 was built with the CUTLASS headers bundled with FlashInfer and system fmt headers. The optional block FP8 backend uses its Hopper GEMMs and the CUDA 12.8 compatible CuTe DSL overlay.
- The Transformer Engine FA3 imports were adapted to the base image's top-level `flash_attn_interface`; the reproducible patch is `te-fa3-compat.patch`.

`model/config.json` retains Qwen3. The additional configs are `model/qwen35.json`, `model/qwen3_mhc.json`, and `model/qwen35_mhc.json`. Qwen3.5 has 18 Gated DeltaNet layers and six full-attention layers; the full-attention head dimension is 128 to match the installed FA3 build. All use the GPT-2 vocabulary. Qwen3 has 491,930,624 parameters and Qwen3.5 has 492,951,872 (+0.21%); their mHC variants have 497,453,549 and 497,688,149 respectively.

When gradient checkpointing is enabled, mHC checkpoints groups, blocks and routing. Its routing projection operates one residual stream at a time; stream mixing uses compiled pointwise kernels with CUDA Graphs disabled. Small H200 BF16 checks found a 0.29% relative gradient difference versus the original FP32 formula from rounding.

In `train.sh`, `FP8=true` selects `FP8_BACKEND=deepgemm-block128`. It uses one FP32 scale per 128×128 tile and E4M3 for both operands in each forward and backward GEMM. Master weights and weight gradients use FP32. The output head shares one quantized copy of its weight across chunks. `FP8_BACKEND=torchao` selects the original tensorwise E4M3/E5M2 recipe used by the earlier training comparisons. The BF16 training path uses Liger fused cross entropy.

For standard Qwen3, select `FP8_BACKEND=deepgemm-block128-fused` or pass `--fp8 --fp8-backend deepgemm-block128-fused` to `train.sh`. Q/K/V and gate/up reuse their input quantization. The residual stream and RMSNorm scale operands use BF16 under training autocast, with FP32 RMSNorm reductions in Transformer Engine and FP32 master parameters. Checkpoint recomputation creates a fresh quantization scope for each projection group.

`FP8_BACKEND=deepgemm-block128-fast` adds FlashInfer RoPE in forward and backward, a joint gate/up FP8 projection, and CuTe SwiGLU fused with down-projection input quantization. FlashAttention-3 still computes attention. The FP32 gate and up parameters remain separate in checkpoints. To reproduce the 5-step comparison, set `FP8_PROFILE_BACKEND=deepgemm-block128-fast` and `FP8_PROFILE_MODES=fp8_native,bf16_fused_backbone` when running `run-fp8-profiling.sh`.

`playground/dingruiyi/environment/run-fp8-deepgemm.sh` checks the block path numerically and compares it with BF16 using Qwen3 projection shapes at batch 512 and sequence length 1024. The log reports GEMM and quantization separately. The weight-gradient measurement includes FP32 output initialization and the transpose to the original output layout for the tuned Qwen3 MLP shape.

On the original image, `train.sh` falls back to the personal-space overlays under `pretrain/runtime/qwen35-mhc-fp8-cu128` and `pretrain/runtime/qwen35-fp8-extras-cu128`.

`playground/dingruiyi/environment/run-model-benchmarks.sh` runs the four model configs with and without FP8, one H200, batch 512 and 25 steps each. It uses FineWeb, the existing scheduler and optimizers, eight data workers, no gradient accumulation, and no checkpoint writes during the benchmark. It uses the PyTorch expandable-segment allocator to reduce fragmentation. It saves per-step metrics, run logs, a JSON summary and loss/step-time plots under `playground/dingruiyi/benchmarks/`. Normal training retains checkpoint saving. Resume an existing benchmark by setting `BENCHMARK_OUTPUT_DIR` to its path; completed runs are reused and incomplete logs are preserved under `history/`. `playground/dingruiyi/environment/resume-model-benchmarks.sh` retries unfinished combinations with three memory settings and then checks the extra FP8 kernels; `supervisor-status.json` records completion or incompleteness.

`playground/dingruiyi/environment/check-extra-kernels.py` checks Transformer Engine, FlashInfer and DeepGEMM on an idle H200 without affecting benchmark timings.
