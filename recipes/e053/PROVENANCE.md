本地双卡实验使用 modded-nanogpt 的 MIT 授权 short-window 记录中的 dense 网络、NorMuon/Adam 和部分 Triton 算子。公开版本见 https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2026-02-10_ShortWindow/Short-Window_1_1.txt 。本地改动包括 e047 的按行分片训练、额外的 10M × 128 trigram 和重复通道注入、FlashAttention 3（varunneal/flash-attention-3，提交 de87b9b5af06dd9984df595bef90b2eba44b181a）、分阶段候选词表、文档与验证行边界、独立课程训练循环、活跃词表验证、逐步计时和权重复测。保留原始许可证。

正式计时前用随机生成的 token 和一次性模型预热；之后重新设置随机种子，从头构建模型、分片、优化器和训练数据游标。正式时钟覆盖自第一批数据读取直至该次完整验证结束的连续时间。
