# 冷启动 SFT

监督微调（Supervised Fine-Tuning，SFT）负责教会模型正确使用工具、读取数据库反馈和修复 SQL，为后续在线强化学习建立初始策略。

## 训练样本

训练样本是完整的多轮消息序列：

`Question → Assistant Action → Tool Observation → ... → Final SQL`

样本来自基础模型自身的正确轨迹，以及经过探索计划辅助采样、独立 Think 重构和统一 Quality 本地 Qwen Judge 审核的困难题轨迹，详见 [数据构建](03-data.md)。保留真实、经过验证的纠错过程，不人为制造错误。

只对 Assistant 生成内容计算损失，屏蔽用户输入、系统提示和工具返回。对已确认的错误动作，按配置屏蔽生成 Token 的损失，但保留历史上下文及修复动作。

### 错误动作 Loss Mask

参考 [ms-swift 自定义数据集](https://github.com/modelscope/ms-swift/blob/main/docs/source/Customization/Custom-dataset.md) 的消息级 `loss` / `loss_scale`，不另写监督损失。

| 消息或动作 | Loss 权重 |
| --- | ---: |
| 正常 Assistant Thinking / Content / Tool Calls（含最终提交） | 1 |
| 确认错误的 Assistant 步骤 | 0 |
| System / User / Tool Observation / Padding | 0 |
| 空 Thinking 块 | 0 |

默认开启错误步骤屏蔽。对可重放的失败动作，规则可标记未知工具、参数缺失、类型不符、SQL 语法或字段错误。全量本地 Qwen Judge 将可恢复错误动作（wrong_action）和严重重复（severe_repeat）标为 Mask；泄漏、无证据断言、推理动作矛盾、未解决的重大语义错误和缺少执行验证的最终提交直接拒绝整条轨迹。最终步骤不允许 Mask。按 [SFT 样本格式](03-data.md#样本结构)，给包含 Thinking、Content 和 Tool Calls 的整条 `assistant` 消息设置 `loss=false`。正常步骤沿用 `default+ignore_empty_think`。保留错误步骤作为修复的上下文。正常步骤保留监督，基础设施错误轨迹按数据过滤处理。

验收用一条真实的纠错轨迹，包含模型查错字段、读取 SQLite 报错、修正查询和提交答案。保存实际 `input_ids`、`labels` 和 Loss 权重，逐 Token 核对以下内容。

1. 初次查询的 Thinking 和工具调用仍在上下文中，整步 Loss 为零。
2. 工具反馈的 Loss 为零，修复动作和最终提交有监督信号。
3. 同一前缀在 SFT、RL 和评测编码中保留相同的历史 Thinking、工具调用与反馈。若模板丢失同轮的 Thinking 或改变工具边界，先修正导出适配，再构建全量数据。参考 [ms-swift 模板问题](https://github.com/modelscope/ms-swift/issues/10255)。

## 训练配置确定流程

冻结 Qwen3.5-4B 基础参数，只训练 LoRA Adapter。首轮以 [ms-swift v4.6.2](https://github.com/modelscope/ms-swift/tree/v4.6.2) 为安装基线，未列参数沿用 [Qwen3.5 配方](https://swift.readthedocs.io/zh-cn/v4.6/BestPractices/Qwen3_8-Best-Practice.html) 及框架默认值。模板、Loss Mask 和显存验收通过后，保存实际依赖版本。

### 固定训练参数

| 参数 | 训练配置 |
| --- | --- |
| `tuner_type` / `torch_dtype` | lora / bfloat16 |
| `learning_rate` | 1e-4 |
| `lora_rank` / `lora_alpha` | 8 / 32 |
| `target_modules` | all-linear |
| `num_train_epochs` / `warmup_ratio` | 1 / 0.05 |
| `group_by_length` / `deepspeed` | false / zero2 |
| 梯度检查点（Gradient Checkpointing） | 开启 |
| `eval_steps` / `save_steps` / `save_total_limit` | 50 / 50 / 2 |
| `logging_steps` | 5 |
| `dataset_num_proc` / `dataloader_num_workers` | 4 / 4 |
| `split_dataset_ratio` | 0（使用显式独立 DB 验证轨迹，不随机切分训练轨迹） |
| `preserve_thinking` / `loss_scale` | true / default+ignore_empty_think |

### 训练入口

使用 [default.toml](../configs/sft/default.toml) 和 [train.py](../scripts/02_sft/train.py)。先按[数据构建说明](03-data.md)准备训练数据，完成人工抽检并确认验证集来自独立 DB。入口校验训练文件摘要，不能自动证明 DB 无交集。`--reviewed` 仅在人工复核完成后传入。以下命令演示如何启动训练。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/02_sft/train.py \
  --model-dir "$QWEN_LOCAL_SNAPSHOT" --val-dataset "$SFT_VAL_JSONL" \
  --output runs/sft-v2-default --reviewed
```

- 单条和整包上限均为 16,384。关闭延迟分词，严格编码，禁止左右截断。验证集独立装包，不从训练集随机切分。
- ms-swift 4.6.2 的 `packing=true` 自动启用 Padding Free。沿用 Qwen3.5 模板逐条编码和原生 Collator 的位置重置及累积序列长度。全注意力使用 FlashAttention 2，线性注意力的卷积和 Gated Delta Rule 需要 FLA 变长内核。现有 SFT 清单未显式锁定这些内核，启动时检查导入，不自动安装或回退。
- 使用原生 `sft_main`，设置 `packing=true`、`packing_length=16384`、`group_by_length=false`、`attn_impl=flash_attn`，沿用默认洗牌。单卡每微批 1 包，累积 3 包，完整更新最多 49,152 个输入 Token。每次完整更新平均包含的轨迹数可按 `参与装包的轨迹总数 ÷ 实际包数 × 梯度累积步数` 估算。
- SFT 基线为 Python 3.12、Torch 2.10.0+cu128、Triton 3.6.0。以 [flash-attn 2.8.3 构建脚本](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/setup.py) 为例，编译前需检查目标架构所需的 CUDA Toolkit 版本。安装时需确认扩展包含对应架构并匹配 Python、Torch 和 C++ ABI。[FLA CUDA 要求](https://github.com/fla-org/flash-linear-attention/blob/main/pyproject.toml) 为 Torch ≥ 2.7、Triton ≥ 3.3，基线满足最低版本。需另核实实际 FLA 版本提供变长卷积和 Gated Delta Rule，单独的 causal-conv1d 无法替代。
- 验证装包时，需比对单独编码与装包后的 Token、位置、labels 和监督权重。替换前一条轨迹，核对后一条的 logits 在数值误差内一致，覆盖全注意力与线性注意力。确认历史 Thinking、错误步骤、工具反馈和最终提交符合上表，复核总监督 Token、每步轨迹数、尾批、峰值显存和吞吐。这项检查需独立于冒烟测试执行。

## 模型导出

训练结束后合并 SFT LoRA Adapter，导出完整 Hugging Face BF16 safetensors 权重、模型配置、Tokenizer 及 Chat Template，供独立评测和下一阶段 RL 使用。ms-swift 与 veRL 使用独立依赖环境；不传递 SFT 优化器状态。验收合并前后推理及两框架模板编码、工具协议和 Thinking 保留一致性。

## 验收

比较原始模型与 SFT 模型的执行准确率、工具调用成功率和纠错率。使用相同评测环境。不单独训练等量随机采样 SFT 对照，不声称难度感知选题的独立增益。完成后用 SFT Model 重新评估全部有效 RL 任务难度，进入 DAPO 训练。

---

[目录](README.md) · [下一章：Agentic RL](05-rl.md)
