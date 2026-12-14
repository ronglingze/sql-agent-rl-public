# 整体架构

项目目标是让模型自主探索数据库、执行 SQL，并根据反馈修正答案。训练依次经过冷启动 SFT、Agentic RL 和独立评测，三个核心技术模块分别解决轨迹从哪里来、RL 练习什么、每步如何获得学习信号的问题。

![SQL-Agent-RL 整体架构](assets/architecture-overview.svg)

左侧是纵向训练主线，右侧是共用的 SQL Environment 与答案验证器。数据构建、RL 采样和评测使用同一套工具；SFT 参数更新时只读取已保存的轨迹。

## 核心技术总览

| 模块 | 解决的问题 | 产物或学习信号 |
| --- | --- | --- |
| 难度感知的冷启动数据构建 | 模型如何获得高质量的多轮示范？ | 经过验证的 SFT 轨迹、SFT Model |
| 失败驱动的数据飞轮 | 当前模型应该练习什么，缺少练习时如何补充？ | 动态任务权重、合格新题、定向练习队列 |
| 细粒度信用分配 | 一条轨迹中哪些动作应该获得正负学习信号？ | FineStep 步骤级优势及对应 Token 的学习信号 |

训练基础设施负责真实工具反馈、执行奖励与 LoRA 参数更新；实验评测负责验证各机制贡献。以下按训练执行顺序展开架构。

## 1. 种子任务（Seed Task）

使用 [BIRD23 Train Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered) 的 6,601 条任务作为种子任务来源。

| 内容 | 含义 |
| --- | --- |
| Question | 自然语言问题，例如「查询消费总金额最高的客户」 |
| Evidence | 解题所需的补充知识（若有） |
| DB ID / SQLite | 指定任务对应的数据库 |
| Gold SQL | 用于构建训练数据和验证答案的参考 SQL，不提供给待训练模型 |

### 共用数据库环境（SQL Environment）

模型通过四个工具查看表名、获取 Schema、执行查询和提交最终 SQL。后台验证器比较完整执行结果，正确为 1、错误为 0。SQL Sandbox 限制查询权限和资源；训练数据构建、RL 采样与评测共用环境，SFT 参数更新只读取已保存的轨迹。

详细工具协议和执行参数见 [SQL Environment](02-environment.md)。

## 2. 冷启动 SFT

基础模型先解题评估难度。困难题由 Gold SQL 提取探索计划，辅助同一 Qwen3.5-4B 追加四次采样；保留执行正确的轨迹，独立 Reconstruction 阶段按步重建 Think，去除私有提示影响，再在统一 Quality 阶段由默认本地 Qwen Judge 逐步分类审核（全部复用同一模型，不需外部 API）。中等题和简单题复用自身正确轨迹。程序屏蔽可修复错误步骤的 Loss、淘汰严重错误轨迹，并按每题困难 2、中等 2、简单 1 条上限筛选。合格轨迹用于 LoRA SFT，让模型学会工具调用和纠错。训练结束后合并 Adapter，得到 SFT Model。

详见 [数据构建](03-data.md) 和 [SFT](04-sft.md)。

## 3. Agentic RL（DAPO）

SFT Model 既用于重新评估训练题难度，也用于初始化 RL 策略。冻结 SFT Model，新增 LoRA Adapter，在线采样并更新模型。

| 机制 | 时机 | 作用 |
| --- | --- | --- |
| 内循环 | 每次 RL 迭代 | 根据历史成功率选题，采样后更新难度 |
| DAPO + FineStep | 每次 RL 迭代 | 过滤无任务优势的组；完整方案进一步计算步骤级优势 |
| 外循环 | 每个 Round 开始前 | 首次复用初始化 Rollout，后续复用上一 Round 失败轨迹与 EMA，检索或合成相关练习；新题在正常采样时评估难度 |

Round 是若干次训练迭代组成的阶段，不要求遍历题库。阶段间保留模型、优化器和采样器状态，仅更新 RL 任务池，不重复 SFT。

详见 [Agentic RL](05-rl.md) 和 [数据飞轮](05-data-flywheel.md)。

## 4. 独立评测（Evaluation）

RL 训练完成后合并 RL Adapter，得到 RL Model。使用独立评测集比较基础模型、SFT 模型和 RL 模型，检验执行准确率、纠错能力及各训练机制的贡献。正式评测集不参与训练数据构建。

## 5. 工程模块划分

| 模块 | 职责 | 初步选型 |
| --- | --- | --- |
| [Environment](02-environment.md) | 数据库工具、SQL Sandbox 与执行反馈 | BIRD-RL + SQLite + M-Schema + multiprocessing |
| [SFT Data](03-data.md) | 冷启动轨迹生成与质量过滤 | Qwen3.5-4B + vLLM（辅助采样、重建与 V5 审核） |
| [RL Data Flywheel](05-data-flywheel.md) | RL 任务池、难度采样、失败分析与数据扩增 | SQLGlot + SCALECUA + COAL-SQL |
| [SFT](04-sft.md) | 学习工具使用与基本纠错 | ms-swift |
| [RL](05-rl.md) | 多轮强化学习与步骤级信用分配 | veRL + vLLM + DAPO |
| [Evaluation](06-evaluation.md) | 模型评测与消融实验 | BIRD / Spider |

## 6. 模型与训练配置

主训练模型选用 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，开启 Thinking，SFT 和 DAPO 均采用 BF16 LoRA 微调。两阶段串行训练。

### 训练框架

| 项目 | SFT | Agentic RL |
| --- | --- | --- |
| 初始模型 | Qwen3.5-4B | 合并后的 SFT Model |
| 训练框架 | ms-swift | veRL |
| 分布式策略 | DeepSpeed ZeRO-2 | FSDP2 |
| 在线推理引擎 | — | vLLM |
| 训练参数 | [SFT 配置](04-sft.md#训练配置确定流程) | [RL 配置](05-rl.md#1-多轮-rollout-与-dapo) |

两个阶段使用独立依赖环境。SFT 合并 Adapter 后导出完整 Hugging Face 权重，RL 在合并后的模型上新建 Adapter。RL 的版本、入口和验收要求见 [启动入口与版本](05-rl.md#启动入口与版本)。

### 选型依据

- [ms-swift Qwen3.5 最佳实践](https://swift.readthedocs.io/zh-cn/v4.6/BestPractices/Qwen3_8-Best-Practice.html)：SFT 以官方 LoRA 配方为基准，数据构建完成后适配序列长度与 Batch Size，详见 [冷启动 SFT](04-sft.md)。
- [veRL LoRA 训练文档](https://verl.readthedocs.io/en/latest/advance/ppo_lora.html)：RL 复用 LoRA、FSDP 与 vLLM 的训练和推理机制。
- [veRL DAPO](https://verl.readthedocs.io/en/latest/algo/dapo.html) 提供组过滤和策略更新。项目通过 Recipe 的训练入口接入 SQL 多轮交互。
- [SQaLe](https://huggingface.co/trl-lab/qwen3.5-2b-grpo-bird)：参考原生 Thinking 与多轮 SQL 交互的 16K 上下文预算。

训练前需验证显存占用、吞吐和多轮 LoRA DAPO 兼容性。

---

[目录](README.md) · [下一章：SQL Environment](02-environment.md)
