# RL 训练

`train.py` 共用纳管的 DAPO Trainer。它检查本地权重、veRL 提交和训练池，保存实际 Hydra 配置、源码副本和版本信息，再启动本地 Ray。各实验从同一份合并 SFT 权重和相同训练池独立开始。

## 本地准备

```bash
conda activate sql-rl
export MERGED_SFT=/absolute/path/to/merged-sft
export POOL=/absolute/path/to/train-pool
export RUN=/absolute/path/to/new-run
```

工程验收可复用已有五题训练池。要生成全量原始 RL 任务池，使用已下载的固定 BIRD Train JSONL 和数据库。

```bash
python scripts/03_rl/build_pool.py --all-train \
  --train-source "$BIRD_TRAIN_JSONL" --databases "$BIRD_TRAIN_SQLITE_ROOT" \
  --tokenizer "$MERGED_SFT" --environment-config configs/environment.toml \
  --output "$POOL"
```

`--task-id` 可重复指定 4 至 10 道工程题，并使用 `--sft-candidates` 排除工程 SFT 候选。构建时复用原有按数据库划分的 Train 分区，逐题检查 Prompt 长度和 SQLite Gold 执行。Parquet 存模型可见字段和稳定任务 ID，评分参考由 worker 在后台载入。

## 独立 RL 难度评估（训练前）

SFT 权重合并并构建原始池后，使用已启动的独立 vLLM completions 服务评估每题四次。只初始化客户端、tokenizer 和 SQLite 环境，不启动 Actor、Ray 或训练 worker。使用与 RL 相同的连续 Token 上下文、交互限制、评分、预算日志和 EMA 状态。服务必须加载与本地 `--model` 相同的权重；服务名为别名时须人工确认并显式追加 `--confirm-server-weights`。服务器应以 BF16 和对应 profile 的上下文上限运行。

```bash
python scripts/03_rl/assess.py \
  --profile formal --pool "$POOL" --model "$MERGED_SFT" \
  --output runs/rl-assessment --concurrency 192 --batch-tasks 192 \
  --token-budget "$ASSESSMENT_TOKEN_BUDGET"
```

每批 192 题共 768 条轨迹，最多同时处理 192 条。增大批次可减少等待整批结束的次数，但中断后未结算的预留仍计入预算。当前 16K 配置每个完整批次预留 12,582,912 token。原目录续跑需追加 `--resume`。示例生成预算为 60,000,000 token，vLLM 启动参数包括 `--gpu-memory-utilization 0.6 --max-model-len 16384 --max-num-batched-tokens 16384 --enable-prefix-caching`。

本地 可先使用 `--profile smoke --concurrency 20 --batch-tasks 5` 配合原有五题池和 Base Model 工程验证，也可使用 `--profile formal` 验证完整交互预算。独立评估的两种 profile 均允许 Hugging Face 缓存软链接，仍检查模型结构、权重分片及指纹。正式训练需重新评估合并 SFT 权重，且训练入口仍要求独立权重文件。服务端动态批处理控制实际 GPU 并发，独立评估客户端默认并发 16，最多 256。评估模式独立于 veRL 训练入口。

产物位于 `runs/rl-assessment/flywheel/`：
- `initial-draws.jsonl`：每题四次执行结果、失败诊断及生成预算记录。
- `initialized.json`：全量评估完成后保存的 step-zero EMA 状态。
- `assessment-summary.json`：0/4 至 4/4 分布、难中易、实际四次混合组比例、按训练 rollout.n 的粗略估计及消耗。
- `assessment-identity.json`：模型、题库、环境与采样设置绑定。

如中断、预算不足或有不完整组，保留原状态，使用相同 `--output` 并追加 `--resume` 继续，必要时提高 `--token-budget`；完整有效组不重跑。`draws/` 保存逐次采样及失败诊断，`external-assessment.json` 记录服务身份。正式飞轮训练追加相同的 `--wheel-state runs/rl-assessment/flywheel`，直接复用评估状态，然后发布 Round 0；训练总 token 预算必须覆盖已消耗的评估 token、后续训练和最终复测。评估的混合率是全池均匀统计，正式难度加权采样的有效组比例仍须用实际 RL 日志测量。

## 训练前预计算 Embedding（可选，建议执行）

```bash
# 选择空闲物理 GPU；不要在已满载的 vLLM/训练卡上额外启动。
CUDA_VISIBLE_DEVICES=0 python -u scripts/03_rl/precompute_retrieval.py --device cuda:0
# 再次运行可核对 encoded_skeletons=0（缓存完整时），也可以指定 --device cpu。
```

使用固定 BIRD Train 分区，按完全相同的 SQL 骨架去重后批量计算。默认缓存 `.cache/sql-embedding/vectors.sqlite3`，与正式在线飞轮共享；不启动 vLLM/Ray、不访问 Teacher API。若自定义模型、上下文长度或缓存路径，训练配置需匹配 `embedding_model`、`embedding_length`、`embedding_cache`。模型文件/编码版本/依赖版本变化会创建新缓存命名空间，CPU/GPU 共享同一命名空间（BF16 数值可能有微小差异）。新增题只编码未缓存的骨架，已缓存时无需暂停 rollout 引擎；FAISS 索引仍从当前池向量重建，题库不变时复用内存索引。输出记录骨架、缓存、编码和建索引耗时。正式向量检索默认 `embedding_min_similarity: 0.90`，先按技能和 EMA 筛选，再过滤余弦相似度；不足两道才造题，边界记录相似度和缺口。独立联合验收脚本保持无阈值的受控候选场景，阈值另由检索回归测试覆盖。

在线飞轮每个边界的 JSON 日志新增 `flywheel.timing_seconds`（秒）：`diagnosis`、`retrieval`（包含候选过滤及索引构建）、`synthesis`（包含生成器内部的执行/语义审核）、`validation`（入池去重与独立 SQLite 核验）、`final_retest`、`review` 和整个边界 `total`（包含状态复制、准备与持久化等未单列开销）。未触发的阶段计为 0（review 为调用检查耗时）；各子项不包含彼此，最终复测不再造题。

小规模真实向量回归使用隔离临时缓存、真实 CPU Qwen3 Embedding / FAISS / SQLite、受控 EMA 和固定合成候选，不启动 RL、Ray 或 vLLM：

```bash
export SQL_AGENT_QWEN_TOKENIZER="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_rl_online_flywheel.py -k real_online_retrieval_and_incremental_cache
```

验收要求真实在线边界命中相似题（0.90 阈值），只为缺口生成候选，合格新题入池；首次编码 1 个骨架、扩大池后只新增编码 1 个、清空内存索引重建后新增编码 0 个。该测试不代表自然 EMA 分布或真实模型自主造题效果；本地模型缺失时跳过，跳过不算通过。

## 独立飞轮联合验收（检索 → 按缺口造题 → RL 池）

先保持已有 vLLM 服务运行（默认 8001），准备固定 BIRD Train 数据和 Qwen3-Embedding-0.6B 本地快照。无需启动 Ray 或训练 Worker：

```bash
CUDA_VISIBLE_DEVICES="" python -u scripts/03_rl/test_flywheel_joint.py
```

默认父题 bird-train-5980、技能 JOIN，从同库真实训练题构建 8 题小池，使用真实 SQLite 预检、CPU Embedding + FAISS 及现有 vLLM 自主造题。分别控制合格检索候选为 2/1/0 道，验证造题调用为 0/1/1 次（分别缺 0/1/2 道，仍遵守每父题最多三次尝试）；检查已合格新题新增到隔离 RL 池、两种题统一进入练习队列、状态持久化/恢复、真实采样器和 RL 行导出，以及模拟混合组下的 EMA 更新。EMA 初值和最后的奖励组是明确的测试夹具，不代表真实模型难度或真实 RL 参数更新。模型拒绝导致缺口未补满时报告 `flow_passed` 与 `gap_filled`，退出码 1 表示合格题目不足。测试使用隔离的任务池。可用 `--scenario 2|1|0` 单独执行，或 `--embedding`、`--endpoint`、`--task-id`、`--skill`、`--model`、`--tokenizer` 覆盖资源参数。

## 联合冒烟（16K）

先完成独立 formal 难度评估，准备独立 Base/SFT 权重与固定 Embedding 快照，关闭外部 vLLM 并确认两张卡空闲。在 `sql-rl` 环境执行：

```bash
bash scripts/03_rl/run_smoke.sh
```

默认使用 `models/rl-smoke-base`、`runs/rl-pool-smoke`、`runs/rl-assess-formal-test/flywheel` 和固定 revision 的 Hugging Face Embedding 缓存。保留 smoke 的每题四抽、每轮一次更新、两轮、LoRA rank 64，使用 16K 交互限制、CPU Embedding，启用飞轮和权重探针；默认复用当前模型自主造题（无外部 API），不启用 FineStep。纯训练性能回归可追加 `trainer.sql_flywheel.synthesis_backend=none` 保持旧冒烟行为。默认 vLLM 显存比例 0.50。

启动脚本使用 `--profile smoke16k`：veRL 原生 DAPO 配置 → `formal.yaml` → `smoke.yaml` → `smoke16k.yaml` → CLI 路径及资源覆盖。原 `smoke` 的 2.5K 预算不变。模型引擎参考固定 veRL commit [`1876b06d` 的 Qwen3.5-4B FSDP 示例](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/on_policy_distillation_trainer/run_qwen3_5_4b_fsdp.sh) 与 [Qwen3-8B LoRA 示例](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/tuning/lora/run_qwen3_8b_fsdp.sh)。前者是在线蒸馏而非 DAPO；只继承兼容的模型/引擎设置（FSDP2、gradient checkpointing、关闭 Actor torch.compile、reshard、固定 micro batch=1、参数/优化器 offload），不继承蒸馏 Teacher 或训练目标。正式配置保留 LoRA 示例的动态 batch；16K 冒烟保留 smoke 的静态 batch、eager、TP=1 双推理副本、64 MiB adapter 同步桶。TP=1 和 16K/显存等为本项目资源及 SQL 环境适配，非官方 4B DAPO 推荐值。

每次启动打印新的训练目录、日志路径以及同名 `-flywheel` 状态目录；将未发布 Round 0 的独立评估状态复制到新目录，不覆盖原始 EMA 或之前运行。`train.py` 仍负责完整模型、评估身份、依赖及资源校验。

```bash
GPU_MEMORY_UTILIZATION=0.55 bash scripts/03_rl/run_smoke.sh
RUN=runs/rl-smoke-check bash scripts/03_rl/run_smoke.sh --dry-run
```

可通过 `SMOKE_MODEL`、`EMBEDDING`、`POOL`、`EMA_SOURCE`、`RUN`、`CUDA_VISIBLE_DEVICES`（两张卡）和 `GPU_MEMORY_UTILIZATION` 覆盖路径或资源配置。`--dry-run` 只检查配置，但仍生成独立状态副本与输出目录。真实训练结束后检查输出目录的 `train.exit`、`groups.jsonl`、`updates.jsonl`、`weight-sync.json`、`checkpoints/` 和飞轮目录的 `round-*.json`。本脚本仅用于工程验证，不替代正式训练配置。

## 启动

| 场景 | 训练参数 |
| --- | --- |
| 基础冒烟 | `--profile smoke` |
| DAPO Baseline | `--profile formal` |
| DAPO + 飞轮 | `--profile formal --flywheel` |
| DAPO + FineStep | `--profile formal --finestep` |
| 完整组合 | `--profile formal --flywheel --finestep` |
| 显式恢复 | 在原场景参数上追加 `--resume "$CHECKPOINT"` |

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/03_rl/train.py \
  --profile smoke --pool "$POOL" --model "$MERGED_SFT" --output "$RUN" --weight-probe
```

追加 `--dry-run` 只运行 CPU 配置和文件检查。实际训练从输出目录的 `resolved.yaml` 读取配置，并使用其中保存的源码副本。默认在本机私有回环网络运行。GPU 选择默认为空闲设备，`--shared-free-gib` 可在确认资源共享后明确指定每卡最低剩余显存。检查 `train.exit`、`groups.jsonl`、`updates.jsonl` 和原生 Checkpoint，按实际 Adam 更新数核对训练步。

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/03_rl/train.py \
  --profile formal --pool "$POOL" --model "$MERGED_SFT" --output "$RUN"
```

正式配置使用 BF16、FSDP2、rank 64 / alpha 32、16K 上下文。每题默认采样 4 条轨迹（`rollout.n=4`），每批生成 16 题组、筛选 8 个有效题组更新（题组数保持不变）。独立 EMA 初始化及飞轮复测仍为每题 4 抽。初步验收保存在独立冒烟配置。正式规模吞吐、显存和效果须在目标环境中实测。

## 飞轮与恢复

正式飞轮需提供已冻结的学生生成预算、最终复测额度及固定 revision 的本地 Qwen3-Embedding-0.6B 快照。 [Embedding 模型](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3)
FAISS CPU 1.13.2 由 `scripts/00_env/install_rl.sh` 安装到 `sql-rl`，不修改 veRL 原锁。已有环境只需执行 `python -m pip install --no-deps --only-binary=:all: -r requirements/rl-overrides.txt`；不再要求独立检索目录。

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/03_rl/train.py \
  --profile formal --flywheel --finestep --pool "$POOL" --model "$MERGED_SFT" \
  --output "$RUN" \
  "trainer.sql_flywheel.embedding_model=$EMBEDDING_SNAPSHOT" \
  "trainer.sql_flywheel.token_budget=$STUDENT_TOKEN_BUDGET" \
  "trainer.sql_flywheel.final_token_reserve=$FINAL_RETEST_RESERVE"
```

飞轮先用合并后的 SFT 策略为原题执行四次难度评估，复用失败记录与 EMA 发布首轮任务池。在线采样把筛组前的完整有效组用于统计，成功更新后提交有效定向练习的消费记录。正式每 100 次成功更新结束一个 Round，连续有效组不足可提前结束。保存训练态后利用本轮已有轨迹与 EMA 更新任务池，再进入下一轮。已验收的新题通过定向队列上线，首次完整有效组同时评估难度并参加 DAPO 筛选。独立复测留在训练最终边界。外部重启时传入 `--resume "$CHECKPOINT" --wheel-state "$PREVIOUS_RUN/flywheel"`，以步数、原始任务池摘要和飞轮协议匹配快照。

普通 DAPO 同池续训读取已保存的 DataLoader 游标。独立的固定池换池续训使用 `--resume "$CHECKPOINT" --pool "$NEW_POOL" --next-pool-from "$PREVIOUS_RUN/resolved.yaml"`。入口核对新旧池摘要，生成绑定原存档的 `sql_next_pool` 交接文件，并从新池起始游标采样。 `replay_pool_resume.py` 可独立复验哈希、版本及游标策略。原生 FSDP2 Checkpoint 恢复要求同一 GPU world size。

默认 `trainer.sql_flywheel.synthesis_backend=self`，使用训练器已同步的内部 vLLM client，四次短文本调用（SQL、问题、独立上下文求解、语义检查），不额外启动服务，不做难度 Rollout。预算不足或质量失败则跳过。自动质量合格的新题直接入队，EMA=None；同模型语义审核不是独立模型裁判，初期应人工抽查 `self-candidate-review.jsonl`，预算及私有诊断记录见 `self-synthesis-round-*-step-*.jsonl`（父题、尝试号、模型步数、阶段输出、拒绝原因、已验收候选）；同一未发布边界恢复时重放已验收候选，累计尝试上限不重置。旧版无尝试身份的未发布账本需使用新运行或已发布边界。关闭合成使用 `synthesis_backend=none`。

Teacher 为显式备选：设置 `trainer.sql_flywheel.synthesis_backend=teacher`，从外部环境提供 `DEEPSEEK_API_KEY`，并显式设置正整数 `trainer.sql_flywheel.api_requests`。每次逻辑请求预留最多三次 HTTP 尝试，独立于模型生成预算。API 验证后的候选与抽检清单保存在私有飞轮目录。审核 `review-round-*.json` 抽取的题后，把通过审核的 ID 写入该目录的 `reviewed.json` JSON 数组。抽样全部通过的批次可以进入下一次相关困难题的定向练习队列，难度由在线组评估。

```bash
python scripts/03_rl/inspect_checkpoint.py "$CHECKPOINT_2" --previous "$CHECKPOINT_1"
```

权重探针对固定输入比较相同前缀上的 vLLM log probability。脚本只输出概率变化和比较数量。

### 可选的 BIRD Train 备用池

在首次使用 `--flywheel` 的训练命令中配置本地 Embedding 模型，并追加以下覆盖项。默认值为 `null`，独立 `assess.py` 不需要改动。

```bash
trainer.sql_flywheel.reserve_train_source="$PWD/data/bird/train/train.json"
```

原始 Train 文件须与 `revisions.toml` 的 SHA-256 一致。允许复用相同基础池的初始化结果。首次飞轮边界后，续训需保持备用池配置和数据版本一致。查看边界日志中的 `reserve_added`、每题的 `reserve_selected` 与 `synthesis_gap`，分别核对新增真实题、选择来源及仍需合成的名额。未匹配的候选题不消耗学生生成预算，索引编码仍有计算成本。
