# SQL Environment 工程与验收

环境从 `configs/environment.toml` 读取交互、执行、Schema 和评测参数。在 `sql-dev`（Python 3.12）中运行。SQLite Worker 依赖 Linux x86_64 或 aarch64 上可用的 Landlock，Schema 查询使用 SQLite 3.37+ 的 `pragma_table_list`。

## 数据和版本

- BIRD23 Train Filtered 使用固定 revision `4068469807b255fcfc0816bdd520946fe460d256`，共 6,601 行。训练数据库来自 BIRD 官网链接的 `train.zip`。官方 Train 有 9,428 道题，内层归档有 69 个 SQLite 库，覆盖筛选集的所有 DB ID。已检查 `movie_platform` 样本库，其他 Train SQLite 保留在已校验的归档中。
- BIRD Dev 使用官网归档的 `dev_20240627`，包含 1,534 道题和 11 个数据库。已逐行核对 `dev.json` 与 `dev.sql` 的 Gold SQL 和数据库 ID。
- Qwen3.5-4B 的 Tokenizer 与模板使用 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。验收只下载 Tokenizer 文件。
- 官方比较脚本使用 DAMO-ConvAI commit `faf754671f5b850e1b4d1ff870db37a6a2480df6` 的 `bird/llm/src/evaluation.py`。

官网 Train 和 Dev 对象的字节数分别为 8,919,543,554 和 346,207,293，ETag 分别为 `1FBA2891BD215A42CE1004736AB7F47F-400` 和 `04B4AF221C9186361F09B16ABFD917EC`。Train 对象最后修改时间为 2023-07-11，Dev 对象最后修改时间为 2024-06-29。

归档、题目、数据库和 Tokenizer 的 SHA-256 见 [校验清单](bird-artifacts.sha256)。从仓库根目录执行 `sha256sum -c docs/bird-artifacts.sha256`。官方数据库保存在本地忽略目录。Train Filtered 的 CC-BY-SA-4.0 来自其数据卡，官方归档内第三方数据库的再分发条款仍待逐库确认。 [BIRD 官网](https://bird-bench.github.io/) · [Train Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered/tree/4068469807b255fcfc0816bdd520946fe460d256) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

从仓库根目录执行 `bash scripts/00_env/prepare_data.sh` 自动准备验收资源；已有文件按固定 SHA-256 校验并复用，缺失才下载，不覆盖不匹配文件。默认仅解压 Train 的 movie_platform，正式全量训练执行 `bash scripts/00_env/prepare_data.sh --full-train`。下面保留原始手动下载命令作为来源记录。

```bash
conda run -n sql-dev python -m pip install -e '.[dev,qwen]'
mkdir -p data/bird data/qwen3.5-4b .vendor
curl -fL -o data/bird/train-filtered.jsonl \
  https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve/4068469807b255fcfc0816bdd520946fe460d256/data/train-00000-of-00001.jsonl
curl -fL -o data/bird/dev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
unzip -oq data/bird/dev.zip -d data/bird
unzip -oq data/bird/dev_20240627/dev_databases.zip -d data/bird/dev_20240627
curl -fL -C - -o data/bird/train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
unzip -oq data/bird/train.zip -d data/bird
unzip -oq data/bird/train/train_databases.zip 'train_databases/movie_platform/*' -d data/bird/train
for file in tokenizer.json tokenizer_config.json chat_template.jinja; do
  curl -fL -o "data/qwen3.5-4b/$file" "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/$file"
done
curl -fL -o .vendor/bird_evaluation.py \
  https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/faf754671f5b850e1b4d1ff870db37a6a2480df6/bird/llm/src/evaluation.py
sha256sum -c docs/bird-artifacts.sha256
```

## 执行和轨迹

1. `load_tasks` 读取官方 JSON 或 JSONL，按数据 split 和题号生成稳定 ID。生成器接收 `Question` 形成的 Prompt Token IDs，Gold SQL 随 `Task` 交给后台 Verifier。
2. `Databases` 从指定数据根目录绑定可信 DB ID，拒绝遍历路径、SQLite 文件的符号链接和带未合并日志的快照。M-Schema 以 SQLite 元数据和 BIRD CSV 构建。缓存按数据库加锁，不同数据库可并行构建。可在批次前调用 `environment.schema.warm(db_id)` 建立缓存，正常交互按表填充和复用缓存。
3. `Sandbox` 按配置限制并发。每项任务使用独立 spawn Worker，SQLite 同时使用只读 URI、query_only、授权器和 SQLGlot 单语句检查。Landlock 限制 Worker 打开文件，SQLite 临时数据保存在内存。SQL Progress Handler、进程外超时和资源上限共同约束查询，完整结果超限时标记失败。探索查询只保留配置中的头部行，仍扫描并检查完整结果的行数和字节限制，Verifier 保留完整结果。Worker 排队或派发前耗尽时间标记为环境故障，不记为 SQL 查询失败。部署输入为不可变的可信 SQLite 快照。自定义 Python 脚本的入口需使用 `if __name__ == "__main__"`，以便 spawn Worker 安全导入。
4. 四个工具允许单轮单调用。查询预览保留字段名和头部行，并按真实 Tokenizer 的剩余额度返回合法 JSON。截断单元格使用显式标记，单元格超长的补充上限为 512 字符或字节。BLOB 用 `blob_hex` 表示。轨迹的 `visible_cells` 只记录完整可见单元格，含行、列及带类型的值。
5. Agent Loop 使用固定模板精确编码候选上下文，复用已经通过预算检查的下一轮 Prompt Token IDs，避免再次渲染。工具预览复用已通过检查的行前缀，保留逐行检查和截断语义。记录原始生成 Token、`raw_output`、`reasoning_content`、`content`（可选普通回复）、`tool_calls`（结构化调用）、反馈与提交。轨迹格式升级至 v2，不兼容 v1；重新生成时使用新运行目录。Assistant 消息中的 `tool_call_text` 保留原始工具标记及分隔空白；Qwen 和 veRL 边界无损还原原有文本布局，ms-swift 导出保持既有单条 Assistant 监督格式。`steps[].start/end` 是连续 `assistant_token_ids` 上的左闭右开区间。`prompt_sha256` 验证每轮完整编码，`next_prompt_prefix_matches` 记录下一轮完整编码是否保留本轮真实生成 Token 前缀（诊断项，不代表 veRL 训练掩码已验收），`template_delta_tokens` 记录完整模板与分项计数的差值。两框架的可训练混合 Token 布局与掩码在 GPU 阶段另行验收。调用 `Trajectory.from_dict(record)` 读取已保存轨迹，使用 `replay` 在相同数据、配置和模板上重放并比对。
6. Verifier 在训练模式预检 Gold 的稳定性和非空结果，有效参考采用 LRU 缓存，默认最多 256 项，估算的 Python 对象容量不超过 `max_result_bytes`。并发请求复用正在计算的同一参考，等待超时归为环境故障。Dev 保留空结果，预检参考可用性后在一个 Worker、一个超时预算内依次执行预测和 Gold。复用 BIRD 的完整行集合比较。模型 SQL 错误、官方成对超时和未有效提交计 0。无法评分的基础设施故障、无效参考及项目额外限制记录为缺失。

## 运行验收

在 sql-rl 环境运行 `bash scripts/00_env/test.sh` 自动配置资源路径并执行完整回归；直接运行 pytest 时，未设置资源变量仍会跳过官方资源用例。以下命令同时运行基础测试、真实 SQLite、官方 EX 对照和真实 Qwen Tokenizer 验收。脚本化生成用例使用 `mock`，涉及真实数据库、真实 Tokenizer 或官方评分器的用例使用 `integration`。

```bash
export SQL_AGENT_BIRD_DEV="$PWD/data/bird/dev_20240627"
export SQL_AGENT_BIRD_TRAIN="$PWD/data/bird"
export SQL_AGENT_BIRD_SCORER="$PWD/.vendor/bird_evaluation.py"
export SQL_AGENT_QWEN_TOKENIZER="$PWD/data/qwen3.5-4b"
conda run -n sql-dev python -m pytest
```

三个官方 Dev 题目使用等价预测与错误预测，对照官方脚本的 30 秒成对执行结果。只有真实模型服务启动后才运行以下推理入口。

```bash
conda run -n sql-dev python -m sql_agent_rl.evaluation \
  --tasks data/bird/dev_20240627/dev.json \
  --databases data/bird/dev_20240627/dev_databases \
  --data-revision dev_20240627 --model Qwen/Qwen3.5-4B \
  --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --tokenizer data/qwen3.5-4b --tokenizer-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --endpoint http://127.0.0.1:8000/v1/completions --limit 3 \
  --output runs/bird-dev-smoke
```

`run.json` 保存版本、实际配置和样本范围，`predictions.jsonl` 逐题保存预测、完整执行结果、轨迹、Token 与失败原因，`summary.json` 报告已评分样本 EX、覆盖率和缺失原因。多组结果可用 `common_scored_ex` 计算共同可评分题上的 EX。测试中的小样本分数只用于核对评分实现。

### CPU 性能基准

在已有 BIRD 数据和 `sql-dev` 环境下运行，不加载模型、不调用 API：

```bash
conda run -n sql-dev python benchmarks/bench_environment.py \
  --tasks data/bird/dev_20240627/dev.json \
  --databases data/bird/dev_20240627/dev_databases \
  --split dev --limit 10
```

输出固定题目 ID、配置、Schema 冷/热缓存、SQL 预览和 Gold 预检的平均延迟、P50、P95、串行吞吐量与状态分布。训练模式可用已完整解包的 Train 数据，观察完整参考缓存复用。优化前后需使用同一数据库快照、题目范围和配置。这里的吞吐量是串行 CPU 基准，不代表 vLLM 或 RL 的实际吞吐量。
