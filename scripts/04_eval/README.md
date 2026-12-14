# 独立评测

在仓库根目录执行。数据构建、RL 和旧 BIRD 脚本继续使用原 `sql_agent_rl.evaluation` 导入路径。新流程只连接明确指定的 vLLM 服务，不启动模型、训练、合并权重或自动接管 GPU。Base 和每个已合并模型可以分次运行，随后用 CPU 统一评分。

## 准备本地数据

使用 Python 3.12 的 `sql-dev` 环境。BIRD 使用 `scripts/00_env/prepare_data.sh` 已准备的 Dev。Spider 的可选评分依赖为 `sqlparse==0.5.5`（也可用项目的 `spider` extra）。仅做 BIRD 评测不需要此依赖。

```bash
conda activate sql-dev
export PYTHONPATH="$PWD/src"
python -m pip install --no-deps sqlparse==0.5.5
bash scripts/04_eval/evaluate_all.sh --stage prepare --benchmark bird
```

下载 [Spider 1.0 数据](https://yale-lily.github.io/spider) 和 [官方 Test Suite](https://github.com/taoyds/test-suite-sql-eval#setting-up)，放在 Git 忽略的目录。下例使用相对路径。脚本核对本次发布包的 SHA256，只解压 Dev 题目、表描述和对应的 SQLite 文件。只做 EX 时可省略 `--suite`，以后单独传入 `--suite`。已有目录不会被覆盖。

```bash
python scripts/04_eval/prepare_data.py \
  --archive data/spider/downloads/spider.zip \
  --suite data/spider/downloads/suite.zip
bash scripts/04_eval/evaluate_all.sh --stage prepare
```

`prepare` 读取任务、绑定原库并核对配置中的题数和库数。Test Suite 只在 Spider 评分时加载。默认题间并发沿用环境的 SQL Worker 数（8），可用 `--workers` 覆盖。默认路径见 [configs/eval/default.toml](../../configs/eval/default.toml)。协议、Greedy 采样和预算沿用 [environment.toml](../../configs/environment.toml)。

## 推理与离线评分

将模型配置存为 `runs/models.toml`。下例假设本机 vLLM 正以对应的服务名提供 Base。服务名必须与实际服务一致。模型 revision 应使用权重提交或文件摘要；Tokenizer 用同一基础版本。不要把 API Key 或授权信息写入模型清单。

```toml
[models.base]
model = "Qwen/Qwen3.5-4B"
revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
tokenizer = "Qwen/Qwen3.5-4B"
tokenizer_revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
endpoint = "http://127.0.0.1:8000/v1/completions"
```

```bash
# 小样本单独放置，避免和全量混用。并发数由调用者显式设置。
bash scripts/04_eval/evaluate_all.sh --models runs/models.toml \
  --stage predict --limit 2 --workers 2 --output runs/eval-smoke
bash scripts/04_eval/evaluate_all.sh --models runs/models.toml \
  --stage score --limit 2 --workers 2 --output runs/eval-smoke --tsa
```

- 全量去掉 `--limit` 并改用新目录。只跑一个数据集时加 `--benchmark bird` 或 `--benchmark spider`。不指定时依次遍历两者。
- 预测中断后沿用相同命令加 `--resume`。已完成问题按 ID 和摘要复用，输出按题目原始顺序发布。模型、数据、模板、题目子集、环境配置或预测并发数变化时会拒绝续跑。
- `--stage score` 不加载模型或 Tokenizer，只读取冻结预测、任务与 SQLite。可独立设置评分并发数。重新评分会替换该目录的分数和统计。Spider 加 `--tsa` 同时计算单库 EX 和多实例 TSA。未提供测试库时只报告 EX。
- `--stage all` 先预测所有指定模型，再评分。每个模型必须已有可用端点。单卡建议分次用不同模型清单执行 `predict`，复用同一输出根目录和不同模型名。统一评分时清单只需包含对应的小节名，如 `[models.base]`、`[models.sft]`，无需启动服务。
- 多模型调度按模型名和 Benchmark 分目录，如 `runs/eval/base/bird/`。每个目录的 `run.json` 记录输入快照和版本，`predictions.jsonl` 包含轨迹与重试记录，`predictions.meta.json` 绑定完整性摘要，`scores.jsonl` 和 `metrics.json` 保存离线结果。原始轨迹只保存在本机。
- 单独比较同一 Benchmark 的已有结果可运行 `python scripts/04_eval/compare.py runs/eval/base/bird runs/eval/sft/bird --output runs/eval/comparison/bird`。自动调度也会生成 JSON 和 CSV 表。不同任务、数据库、生成配置、评分器或测试库的结果禁止直接比较。

## 单模型接口

`bash scripts/04_eval/evaluate.sh` 不传 `--stage` 时默认 `all`，和分阶段命令使用同一套线程池。旧版命令行的 `summary.json` 已替换为 `metrics.json`，执行结果从预测文件拆到 `scores.jsonl`。不要用旧版目录恢复。每个 Agent 内部的工具交互仍按步骤进行。

```bash
rev=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
args=(--benchmark bird --tasks data/bird/dev_20240627/dev.json \
      --databases data/bird/dev_20240627/dev_databases --data-revision BIRD-Dev-20240627 \
      --output runs/eval/base/bird)
bash scripts/04_eval/evaluate.sh "${args[@]}" --stage predict \
  --model Qwen/Qwen3.5-4B --model-revision "$rev" \
  --tokenizer Qwen/Qwen3.5-4B --tokenizer-revision "$rev"
bash scripts/04_eval/evaluate.sh "${args[@]}" --stage score
```

完整覆盖才写全量准确率，否则该字段为空，另报可评分子集和共同可评分子集。提交率分母为所有题，执行成功比例分母为已提交题，平均生成 Token 与工具调用数包含重试。纠错率仍需按设计文档单独做候选识别，不能用工具报错次数替代。
