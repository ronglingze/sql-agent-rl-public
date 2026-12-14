# 实验脚本

从仓库根目录执行。安装与依赖检查见 [requirements/README.md](../requirements/README.md)。

| 顺序 | 目录 | 用途 |
| --- | --- | --- |
| 00 | [00_env](00_env/) | 安装环境、检查 GPU 与依赖 |
| 01 | [01_data](01_data/) | 构建 SFT 数据，真实 Rollout 与重放验收 |
| 02 | [02_sft](02_sft/) | 检查训练编码，全量 LoRA SFT |
| 03 | [03_rl](03_rl/) | DAPO 工程冒烟、数据飞轮与续训回放 |
| 04 | [04_eval](04_eval/) | 独立评测 |

## 环境与数据验收

```bash
conda activate sql-rl
bash scripts/00_env/install_rl.sh   # 首次安装
bash scripts/00_env/prepare_data.sh # 复用已有资源，只补缺失
bash scripts/00_env/test.sh         # 自动设置资源路径并回归
```

已有环境使用 `python -m pip install --no-deps --only-binary=:all: -r requirements/rl-overrides.txt` 增量补齐；全量训练库使用 `prepare_data.sh --full-train`。

## 数据构建

先在一个终端启动官方 vLLM（默认双卡 DP=2、TP=1、单卡 16 序列）：

```bash
conda activate sql-rl
bash scripts/01_data/start_vllm.sh
```

再开一个终端执行数据构建：

```bash
conda activate sql-rl
NUM_TASKS=10 MAX_CONCURRENT_TASKS=8 MAX_CONCURRENT_ROLLOUTS=32 \
  bash scripts/01_data/build_sft.sh base runs/sft-v1
MAX_CONCURRENT_TASKS=8 MAX_CONCURRENT_ROLLOUTS=32 \
  bash scripts/01_data/build_sft.sh teacher runs/sft-v1
MAX_CONCURRENT_TASKS=8 \
  bash scripts/01_data/build_sft.sh reconstruction runs/sft-v1
MAX_CONCURRENT_TASKS=8 \
  bash scripts/01_data/build_sft.sh quality runs/sft-v1
```

启动参数可通过脚本顶部默认值或同名环境变量调整；例如单卡使用 `CUDA_VISIBLE_DEVICES=0 VLLM_DP_SIZE=1 bash scripts/01_data/start_vllm.sh`。Base 每题固定 4 条轨迹，`MAX_CONCURRENT_TASKS` 和 `MAX_CONCURRENT_ROLLOUTS` 是客户端并发上限，GPU 调度由 vLLM 负责。`ENDPOINT` 默认 `http://127.0.0.1:8000/v1/completions`，仅接受单一地址。

以上四阶段均复用同一 vLLM、Tokenizer 和 SQLite，无需 DeepSeek Key。Rollout 开启 Thinking，重建和 V5 Judge 关闭 Thinking。默认使用本地 Qwen Judge；仅显式设置 `JUDGE_BACKEND=deepseek` 才使用 DeepSeek 对照后端并需要 API Key。Shell 按同一运行目录恢复。各阶段的执行顺序见[分阶段构建示例](../docs/03-data.md#分阶段构建示例)。

## 训练与评测

```bash
conda activate sql-sft
python scripts/02_sft/check_encoding.py --help
python scripts/02_sft/train.py --help
conda activate sql-dev
bash scripts/04_eval/evaluate.sh --help
```

[SFT 训练](../docs/04-sft.md)、[RL 训练](03_rl/README.md) 和[独立评测](04_eval/README.md) 分阶段运行。每组实验的配置和产物分别保存于 configs 与 runs，公共源码放在 src 中。
