# SQL-Agent-RL

面向 Text-to-SQL 多轮工具交互的后训练项目。训练模型自主探索数据库、执行 SQL、根据反馈纠错并提交答案，重点解决冷启动数据构建、RL 数据飞轮和细粒度信用分配。

[SFT v2 脱敏数据集](datasets/sft-v2/README.md)包含 **6,777 条**多轮工具调用轨迹。部分字段值已替换，使用前请阅读数据说明。

## 训练主线

![SQL-Agent-RL 训练流程](docs/assets/project-overview.svg)

先构建多轮 SQL 解题轨迹，完成一次 LoRA SFT；再从 SFT Model 开始在线 RL，最后使用独立测试集评测。数据飞轮只更新 RL 任务池，不重复 SFT。

## 核心技术

| 模块 | 做法 | 文档 |
| --- | --- | --- |
| 难度感知的冷启动数据构建 | 基础模型先解题，困难题由 Gold SQL 派生探索计划辅助 Qwen 采样，再重建 Think、审核并屏蔽错误步骤；其余题复用自身正确轨迹，统一筛选后进行 SFT | [数据](docs/03-data.md) · [SFT](docs/04-sft.md) |
| 失败驱动的数据飞轮 | 训练中按成功率选题；初始化后及每个后续 Round 开始前分析失败题，检索或合成相关练习 | [数据飞轮](docs/05-data-flywheel.md) |
| 步骤级信用分配 | FineStep 将最终结果与 SQL 过程反馈分别组内标准化，向中间探索步骤传播过程价值并融合优势 | [信用分配](docs/05-rl.md#3-奖励与信用分配) |

## 训练基础设施

共用 [SQL Environment](docs/02-environment.md)，以 BIRD-RL、SQLite 和 M-Schema 为基础。目标模型为 Qwen3.5-4B（Thinking），SFT 和 RL 均采用 BF16 LoRA。

[SFT](docs/04-sft.md) 使用 ms-swift 原生 16K Packing + DeepSpeed ZeRO-2；RL 使用 veRL + FSDP2 + vLLM + DAPO。具体超参数见各阶段文档。三个 Conda 环境的安装命令与依赖版本见 [环境安装说明](requirements/README.md)。RL 支持冒烟验证与 CPU 预检。

## 实验评测

比较 Base、SFT、SFT + DAPO、DAPO + 数据飞轮、再加入 FineStep 的完整方案。三组 RL 从同一 SFT Model 独立开始，按统一生成预算比较；主要指标为 BIRD Dev 执行准确率。详见 [评测设计](docs/06-evaluation.md) 和 [BIRD / Spider 运行说明](scripts/04_eval/README.md)。

## 数据

本公开版本不附带 SFT 数据、数据库或模型产物。可依照[数据构建说明](docs/03-data.md)从获准使用的数据源自行构建训练样本。

## 目录结构

实验入口按执行顺序排列，编号只用于脚本目录；Python 源码按功能组织。

```text
scripts/
  00_env/       # 安装、GPU 与依赖检查
  01_data/      # Base、Teacher、质量过滤；Rollout 验收与重放
  02_sft/       # SFT 编码检查与全量训练
  03_rl/        # RL 训练、任务池构建、Checkpoint 验收
  04_eval/      # 独立评测入口
src/sql_agent_rl/
  sft/data/     # 基础采样、探索计划辅助采样、Think 重建、审核、独立筛选与导出
  sft/          # 监督训练相关工具
  utils/        # 数据划分、预检、进度、共享客户端与文件读写
  rl/           # SQL Agent Loop、Rollout、任务池、飞轮和续训
  environment/  # 各阶段共用 SQL Environment
  evaluation/   # 共用评测器、vLLM 请求适配、独立评测与报告
  config.py     # 公共配置加载
  revisions.*   # 固定版本
configs/
  environment.toml
  eval/         # 独立评测数据路径和并发设置
  sft/          # default.toml
  rl/           # 正式训练和 冒烟配置
third_party/
  verl-recipe/  # Git 跟踪的 DAPO 入口、Trainer、Hydra 配置和许可证
.vendor/
  verl/         # 本地固定 veRL 核心 checkout
tests/          # 回归测试
data/           # 本地原始资源，不入 Git
runs/           # 本地运行产物，不入 Git
```

DAPO 训练流程直接在 `third_party/verl-recipe/dapo/dapo_ray_trainer.py` 修改。训练入口保存 Recipe、SQL Worker 和实际 Hydra 配置。各组 RL 共用 Trainer，通过 `configs/rl/` 及飞轮、FineStep 开关选择训练路径。预检、启动和复现命令见 [RL 脚本说明](scripts/03_rl/README.md)。

## 项目文档

| 章节 | 内容 |
| --- | --- |
| [00 · 阅读指南](docs/README.md) | 技术模块与阅读顺序 |
| [01 · 整体架构](docs/01-architecture.md) | 训练主线、模块关系与资源配置 |
| [02 · SQL Environment](docs/02-environment.md) | 工具、执行沙箱与奖励验证 |
| [03 · 冷启动数据构建](docs/03-data.md) | 难度感知轨迹生成、质量过滤 |
| [04 · 冷启动 SFT](docs/04-sft.md) | 监督目标、训练配置 |
| [05 · Agentic RL](docs/05-rl.md) | DAPO、多轮训练与信用分配 |
| [05 · RL 数据飞轮](docs/05-data-flywheel.md) | 在线选题、失败挖掘、检索与合成、定向练习 |
| [06 · 评测](docs/06-evaluation.md) | 对照实验、预算与指标 |
