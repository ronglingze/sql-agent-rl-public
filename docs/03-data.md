# 难度感知的冷启动数据构建

先让基础模型解题评估难度。困难题使用 Gold SQL 派生探索计划辅助同一 Qwen 采样，再重建 Think；其余题复用自身正确轨迹。统一执行检查、本地 Qwen Judge 审核与筛选后得到 SFT 候选数据。当前默认采用 V5 本地审核方案，Base、辅助采样、Think 重建和 Judge 全部复用同一 Qwen3.5-4B vLLM 服务，不需要外部 API。

共用 [SQL Environment](02-environment.md)。LoRA SFT 的训练配置见 [冷启动 SFT](04-sft.md)；RL 阶段的数据构建和在线选题独立见 [失败驱动的数据飞轮](05-data-flywheel.md)。

## 1. SFT 数据构建总览

Self 指基础模型自身生成的轨迹；困难题使用 Gold SQL 派生的探索计划辅助同一模型再次采样。先按成功率划分难度，再统一过滤和筛选。

```mermaid
flowchart TD
    A["BIRD 种子任务<br/>6,601 道原始题目"] --> B["数据预清洗<br/>参考 SQL 执行 · 输入预算"]
    B --> C["Base Model Rollout<br/>默认每题 4 次，验证最终答案"]
    C --> D["困难题<br/>0 / K 成功"]
    C --> E["中等题<br/>部分成功"]
    C --> F["简单题<br/>K / K 成功"]
    D --> G["Qwen3.5-4B<br/>探索计划辅助采样"]
    E --> H["Self Rejection Sampling<br/>保留正确轨迹"]
    F --> I["Self 正确轨迹<br/>全部正确候选"]
    G --> R["执行正确的辅助轨迹<br/>逐步重建 Think"]
    R --> J["统一质量过滤<br/>规则 · 执行 · 本地 Qwen Judge"]
    H --> J
    I --> J
    J -->|有合格轨迹| L["Per-Instance Capping<br/>困难 2 · 中等 2 · 简单 1"]
    J -->|无合格轨迹| M["暂不纳入 SFT<br/>有效原题保留至 RL"]
    L --> K["SFT Dataset<br/>经过验证的多轮交互轨迹"]
    classDef core fill:#edf4fd,stroke:#769bc8,color:#315f98;
    class C,J,L,K core;
```

四个模型调用环节的职责不同，但权重相同：Base 与辅助采样开启 Thinking，重建与 Judge 关闭 Thinking。构建期间不更新模型参数；只有最终 SFT 才进行 LoRA 更新。核心目的是获得模型独立采样难以得到、但在有限探索线索帮助下能够完成的真实工具交互轨迹。

## 2. SFT 数据构建步骤

### 2.1 数据预清洗

使用 [BIRD23 Train Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered) 的 6,601 道题。先按 DB ID 划分训练集和内部验证集（约 10% 的训练数据库作为内部验证，随机种子 42，保存实际 DB 名单），BIRD Dev 独立保留。正式构建覆盖全部有效训练题，不额外合成 SFT 题目。

| 检查项 | 处理方式 |
| --- | --- |
| Gold SQL | 排除无法执行或超时的题目 |
| 执行结果 | Gold SQL 返回零行的题目单独记录，从 SFT 和 RL 原始任务池同时排除。正式 BIRD Dev 保留原有题目 |
| 输入长度 | 排除初始输入已超过 4,096 Token 的题目；执行预算见 [SQL Environment](02-environment.md) |

### 2.2 Base Model Rollout：评估难度

Rollout 是从读取题目、调用工具到提交 SQL 的完整解题过程。Qwen3.5-4B 默认每题独立采样 4 次，由 Verifier 按 BIRD 协议比较最终 SQL 与 Gold SQL 的完整执行结果。

| 难度 | 成功次数 | 候选轨迹 |
| --- | --- | --- |
| 困难题 | 0 / 4 | 探索计划辅助采样 |
| 中等题 | 1～3 / 4 | Self 拒绝采样 |
| 简单题 | 4 / 4 | Self 正确轨迹 |

拒绝采样（Rejection Sampling）只保留最终答案正确的轨迹。难度随模型能力变化，不是题目的固定属性。模型非法调用或耗尽交互预算算失败；环境故障不算模型失败，有限重试后仍不足 4 次有效采样则暂不划分难度，单独记录。当前生产数据协议每题固定 4 次（代码常量 `ROLLOUTS_PER_TASK`），避免改变难度规则和断点身份。

学生模型采样参数（同时用于 RL 和难度复测）：

| 参数 | 默认值 |
| --- | --- |
| ROLLOUTS_PER_TASK | 4（固定；参考 SCALE-CUA，减少成本） |
| Thinking | 开启 |
| Base 并发 | MAX_CONCURRENT_TASKS=2（1–16 道题）；MAX_CONCURRENT_ROLLOUTS=1（1–64 条全局轨迹） |
| Temperature / Top-p / Top-k | 1.0 / 1.0 / -1（vLLM，参考 DAPO） |

### 2.3 困难题辅助采样（Assisted Self）

Base 四次全部答错的题目，直接由同一 Qwen3.5-4B（Thinking）在本地 vLLM 中使用具体探索计划追加四次采样。不再调用外部 Teacher，也不重复无提示采样。

```mermaid
flowchart TD
    A["Base 四次全错"] --> B["Gold SQL → SQLGlot 探索计划"]
    B --> C["Qwen3.5-4B 追加 4 次 Rollout"]
    C --> D["执行验证"]
    D -->|正确| R["输出原始正确辅助轨迹"]
    D -->|全部错误| E["跳过 SFT · 有效原题保留至 RL"]
```

**探索计划：** 从 Gold SQL 提取候选表、字段、关联键、过滤字段、度量字段、分组和排序字段，不提供完整 SQL、具体过滤值或精确表达式。模型通过真实工具查证。解析失败使用通用查证提示。例如参考 SQL 为 `SELECT name FROM students WHERE age > 20`，只提示检查 `students`、`name`、`age` 和过滤字段的真实取值，不给出 `age > 20`。辅助提示不是数据库事实，仍须调用工具确认。

| 参数 | 默认值 |
| --- | --- |
| 模型 | 与 Base 相同的 Qwen3.5-4B / Thinking |
| 困难题追加采样 | 4 次 |
| 采样参数 | 与 Base 一致；使用独立 seed |
| 并发 | MAX_CONCURRENT_TASKS=2（1–16）；MAX_CONCURRENT_ROLLOUTS 默认等于 MAX_CONCURRENT_TASKS（1–64，全局轨迹并发） |
| 交互预算 | 与 Base 共用 [环境预算](02-environment.md#3-工具与多轮交互) |

### 2.4 困难轨迹 Think 重构（Reconstruction）

独立读取已完成的辅助采样，对执行正确的唯一辅助轨迹逐步重构 Think。辅助计划只在采样及原始反馈重放时注入，不进入训练消息。此阶段不调用 Judge、不筛选每题数量、不重新 Rollout；生成的替换 Think 按原始轨迹指纹保存，供 Quality 只读加载。

- 输入：原始 System Prompt、Question/Evidence、此前真实 Action/Observation 和当前固定 Action；不提供 Gold SQL、探索计划、原始 Think、当前动作的结果或未来反馈。
- 输出：`{"reasoning":"..."}`，用 1–3 句简述现有证据、待验证假设和执行该动作的原因；最多 120 词、1200 字符。无法解释动作时返回 null，该轨迹不入库。禁止引用私有提示或重建指令。
- 保留：原始工具动作（含调用文本）、环境反馈与最终 SQL；保存替换 Think。Quality 导出时应用替换、清空原 Assistant 普通正文，并统一核对原生模板和 16K 长度。
- 输出：独立运行清单、每条正确 draw 的重构结果与步骤缓存；完成后才进入 Quality。执行匹配不代表推理合理，重建也不保证消除所有泄漏，仍需审核。

参考 [WebSailor §3.2](https://arxiv.org/html/2507.02592v1) 的短推理重建思想。来源标签沿用 `gold_assisted`，普通轨迹为 `self`。

| 重建参数 | 当前配置 |
| --- | --- |
| 模型 | Qwen3.5-4B，复用采样 vLLM |
| Thinking | 关闭 |
| 采样 | Temperature=0，Top-p=1，Top-k=-1，seed=42 |
| 输出预算 | 1024 / 2048 / 4096 Token，最多三次格式尝试，受总上下文 16K 约束 |
| 缓存 | 按可见前缀、动作、提示及模型身份缓存；服务失败不作为已完成结果 |

### 2.5 统一质量过滤

答案正确不代表解题过程值得模仿。普通和辅助 Self 的正确候选都经过以下三层检查，任一必需检查不通过则淘汰。

![SFT 轨迹过滤](assets/data-teacher-filter.svg)

#### 第一层：规则检查（Rule-based Filter）

| 检查项 | 实现与规则 |
| --- | --- |
| 长度 | 使用固定版本 Qwen Tokenizer 和原生 Chat Template，超过完整训练序列预算则淘汰；SFT 阶段再校验 ms-swift 编码 |
| 精确去重 | 同一任务、同一来源的完整原始轨迹按确定性 JSON 分组，完全相同的轨迹只检查一次；不同推理或工具反馈不提前合并 |
| 文本重复 | 参考固定版本 Data-Juicer [WordRepetitionFilter](https://github.com/datajuicer/data-juicer/blob/253f3fec72664cad8fce102384b4cb01b87592ca/data_juicer/ops/filter/word_repetition_filter.py) 的词级 N-gram 公式，以 Python 标准库实现轻量适配，标记 Assistant 异常重复推理 |
| 工具协议 | 校验消息顺序、参数能否解析、调用和真实反馈能否配对。带真实错误反馈且可重放的失败动作可以保留，按 SFT 规则屏蔽损失 |
| 提交状态 | 恰好一次有效 `submit_sql`，提交后不再调用工具 |
| 重复调用 | 相同工具、参数和结果累计出现 3 次且无新信息则标记，由 Judge 确认处理 |

| 过滤参数 | 默认值 |
| --- | --- |
| 完整序列长度 | [环境上限](02-environment.md#3-工具与多轮交互)，以 ms-swift 实际编码为准 |
| 重复检测 | 英文空白分词、小写、去除词首尾标点/数字/符号；不使用额外 tokenizer，rep_len=10 |
| 重复率范围 | min_ratio=0.0、max_ratio=0.5 |

拼接 Assistant Thinking 与工具调用之前的正文进行检测，不包含工具动作、SQL 参数、用户输入或数据库反馈。重复率为出现超过一次的 N-gram 的全部出现次数（含首次）除以 N-gram 总数；不足 10 个词时为 0。超过 0.5 标记 `repeated_reasoning_text`，交 Judge 审核，不直接淘汰。轻量实现的 Unicode 词边界处理与 Data-Juicer 的特殊字符/emoji 表不完全相同，不修改原始训练文本，不引入整个框架。去重不改变 SQL 字符含义；合理重试及带来新信息的探索不算无效重复。相同工具、参数和反馈累计出现 3 次即标记；连续完全相同的成功动作或已确认模型错误动作及反馈从第 3 次起由规则直接 Mask（非最终步骤）；不因重复超时等基础设施问题自动 Mask。另外用 SQLGlot 规范化 SQL 检测仅格式不同的重复查询，作为 Judge 线索与轨迹排序依据，不把规范化当作通用语义等价证明。

#### 第二层：执行检查（Execution Filter）

复用 [SQL Environment](02-environment.md) 的 Verifier 和执行日志，参考 SWE-Gym 的成功轨迹筛选。

- **答案正确：** 在同一数据库上比较 Model SQL 与 Gold SQL 的完整执行结果，不要求 SQL 字符串相同，也不能仅比较截断预览。
- **反馈真实：** 核对工具参数、返回值和环境日志，必要时重放只读查询。

Rollout 已验证最终 SQL；当前实现仍重新验证每个候选的最终 SQL，并重放唯一轨迹的工具反馈。正式 Quality 要求提交前至少存在一次成功的 execute_sql；完全没有成功执行的轨迹直接淘汰。如果此前成功执行的 SQL 与最终 SQL 在 SQLGlot 规范化后不一致，标记并交 Judge 核对等价逻辑，不以相同预览结果代替语义验证。重复轨迹复用同组审核结果。无法核实则淘汰。

#### 第三层：质量检查（Quality Filter）

采用 V5 本地 Qwen Judge，一次输入整条轨迹（按时序编号的 Assistant 步骤和对应 Tool 反馈），每个步骤输出一个分类标签。不提供 Gold SQL，也不要求模型生成审核报告。正式 Quality 对所有通过前置规则的唯一候选（困难、中等、简单）执行 Judge 审核，不再按 10% 抽检。

| 标签 | 含义 | Python 处理 |
| --- | --- | --- |
| `ok` | 有依据的推理与合理动作，包括有效探索和验证 | 正常监督 |
| `wrong_action` | 可恢复的错误工具动作 | 屏蔽该步 Loss |
| `severe_repeat` | 无新信息的严重重复调用 | 屏蔽该步 Loss |
| `leakage` | 私有提示或重建指令泄漏 | 拒绝轨迹 |
| `ungrounded` | 虚构事实或提前引用当前/未来结果 | 拒绝轨迹 |
| `misaligned` | Think 与动作矛盾 | 拒绝轨迹 |
| `semantic_error` | 未解决的重大 SQL 语义错误 | 拒绝轨迹 |
| `unverified_final` | 最终提交缺少此前执行支持 | 拒绝轨迹 |

例如五步轨迹返回 `{"labels":["ok","ok","wrong_action","ok","ok"]}`，Python 验证标签数量和合法性，将第三条 Assistant 消息设置 `loss=false`，保留工具反馈与后续修正。任一拒绝类标签或最终步骤非 `ok` 时拒绝整条轨迹，最终步骤禁止 Mask。规则已确认的错误步骤也合并到 Mask；合法等价 SQL、合理探索及工具显示截断不应被误判为失败。

| 审核参数 | 当前方案 |
| --- | --- |
| Judge | 默认 Qwen3.5-4B（`JUDGE_BACKEND=qwen`） |
| Thinking | 关闭 |
| 采样 | Temperature=0，Top-p=1，Top-k=-1，seed=42 |
| 输出格式 | vLLM Structured Outputs，JSON 标签数组，长度等于 Assistant 步数 |
| 输出预算 | 1024 Token，仅截断时重试一次至 2048；总上下文不超过 16K |
| 审核范围 | 全部通过前置检查的唯一候选轨迹 |

模型仅分类，程序负责通过、拒绝、Mask 和统计。先移除重复的调用文本与传输 ID，保留完整可见证据；若整体审核超出 16K，按目标步骤审核，保留此前全部工具动作及反馈，不提供未来反馈。若单个目标连完整因果前缀也放不下，则以 judge_context_unreviewable 拒绝，不对固定长度问题无限重试。参考 [ToolACE](https://proceedings.iclr.cc/paper_files/paper/2025/hash/663865ea167425c6c562cb0b6bcf76c7-Abstract-Conference.html) 的规则与模型分工，以及 [WebShaper](https://arxiv.org/abs/2507.15061) 的轨迹质量过滤思想。无效输出或服务失败标为待重试，不作为审核通过。

DeepSeek Judge（V2）仅作为显式选择的对照后端（Shell `JUDGE_BACKEND=deepseek` 或 Python `--judge-backend deepseek`）。默认 Thinking low（可设 off/high/max），初始 8192 Token，仅长度截断时翻倍，最多三次请求尝试。Shell、Python CLI 和 Python build 的默认均为 Qwen；正式构建不调用外部 API。

同一任务内完全相同的原始轨迹只审核一次，所有唯一合格候选必须审核。Base、辅助采样与独立 Reconstruction 全部完成后，Quality 只读重构结果并统一分组审核；同一审核配置的恢复复用缓存。原始 draw 全部保留，重复 draw 在决策中用 `duplicate_of` 指向首条 draw，唯一候选才进入后续限额筛选。

采样兼容协议仍为 6；Quality 过滤版本 7、重建算法版本 3、独立 Reconstruction 阶段版本 1、Judge 审核协议 3、本地 Judge adapter 版本 4 分别绑定运行清单与缓存。Quality 绑定完整 Reconstruction 结果的摘要；调整过滤策略不必重新生成 Think。旧 Base 和兼容辅助采样可复用；不同审核身份的 Quality 输出不可混用。

### 2.6 每题轨迹数量限制（Per-Instance Capping）

参考 SWE-Gym 的每题数量上限和 MTSQL-R1 的难度感知筛选，避免重复训练相似轨迹。

| 难度 | 保留数量 | 筛选方式 |
| --- | --- | --- |
| 困难题 | 0～2 条 | 合格辅助 Self 轨迹 |
| 中等题 | 0～2 条 | 合格 Self 轨迹，优先保留不同解题过程 |
| 简单题 | 0～1 条 | 合格 Self 轨迹中抽样 |

审核通过后按工具名、SQLGlot 规范化后的参数和真实反馈序列去重（忽略剩余轮次计数），优先保留 Mask 步骤少、重复步骤少、质量标记少的轨迹；条件相同时使用固定随机种子。不会单纯以长度筛选，合理纠错过程仍可保留。不同推理在审核之前不按工具过程合并。**2/2/1 是每题上限，不是固定数据比例。** 有一条就保留一条，没有合格轨迹就跳过；中等题和简单题不追加采样、不追加辅助采样。未进入 SFT 的有效题目仍保留至 RL。

### 2.7 最终 SFT Dataset

#### 数据构成与规模

设有效训练题数为 N，简单题数为 E，轨迹数量上限为 `2N - E`。实际数量取决于采样成功率与过滤结果，不预设辅助/普通 Self 比例。

构建后统计各难度、各来源的题目覆盖率、过滤通过率、保留轨迹数（含 0/1/2 条分布）、辅助/普通 Self 占比及有效监督 Token 数。单列 gold_assisted 的题目、轨迹及监督 Token 占比；所有辅助轨迹必须通过证据来源审核，不设置未经验证的固定占比。本地 Judge 记录问题步骤位置及分类标签，供 SFT Loss Mask 使用，不生成自由文本证据报告。

#### 样本结构

一条样本保存完整多轮消息，而不是只有 Question 和 SQL。

| 角色 | 示例 |
| --- | --- |
| User | 查询累计消费最高的客户 |
| Assistant | `list_tables()` |
| Tool | customers, orders |
| Assistant | `get_schema(["orders"])` |
| Tool | orders(customer_id, amount) |
| Assistant | 执行聚合、排序查询 |
| Tool | customer_id = 102 |
| Assistant | `submit_sql(...)` |

训练文件按题保存 `tools` 和 `messages`，工具定义引用与在线环境相同的版本。Rollout 的 Assistant 字段为 `reasoning_content`、`content`（普通回复，可为空）、`tool_calls`（结构化调用）和无损文本元数据。导出 ms-swift 数据时，将 Thinking、普通回复和原始工具调用按 Qwen3.5 模板合在同一条 `assistant.content`，后面接真实 `tool` 消息；普通 Self 不删除普通回复；辅助 Self 使用重建 Think、清空原普通回复；均不根据结构化参数重写工具文本。将已标注的错误动作写成 `loss=false`，覆盖这一整条 Assistant 消息。终止步骤的 Assistant 消息包含完整 `submit_sql`，轨迹在提交处结束。使用真实样本检查逐 Token 标签，具体见 [冷启动 SFT](04-sft.md#错误动作-loss-mask)。

## 3. 最终数据

| 字段 | SFT Dataset |
| --- | --- |
| Question / Evidence | 模型输入 |
| DB ID | 环境绑定 |
| Gold SQL | 后台验证 |
| Assistant / Tool Messages | 已验证轨迹 |
| 后台记录 | 来源、过滤结果 |

内部验证集与 BIRD Dev 不参与训练选题、生成、检索或动态调整。


### 分阶段执行

`src/sql_agent_rl/sft/data/` 仅保留数据构建职责：`base.py` 调度基础采样，`assisted.py` 处理困难题辅助采样，`reconstruction.py` 独立重构 Think，`quality.py` 负责审核与未限额候选收集，`selection.py` 独立执行每题限额及导出；辅助模块统一放在 `sft/data/components/`，其中 `rollout.py` 管理采样及难度判断，`reconstruct.py` 负责逐步重建，`local_judge.py` 负责 V5 分类审核，`export.py` 负责训练格式转换，`common.py` 负责阶段共享逻辑。公共数据划分与任务预检 `split.py`、DeepSeek API 客户端、进度统计、文件读写、日志位于 `src/sql_agent_rl/utils/`。Shell 的 `teacher` 参数和运行目录名保留兼容。

前四阶段需要本地 vLLM、Qwen Tokenizer 与 SQLite；第五阶段仅使用已审核候选文件，不调用模型或数据库。默认使用本地 Qwen Judge（可显式设置 `JUDGE_BACKEND=qwen` 或 Python CLI `--judge-backend qwen`），不需要 DeepSeek API Key。旧 CLI 名称 teacher 保留，实际使用本地 Qwen 辅助采样。仅显式选择 DeepSeek 对照时，Quality 才需要 API Key。

| 阶段 | 入口 | 输出 |
| --- | --- | --- |
| Base Rollout | `python -m sql_agent_rl.sft.data.base` | 四次原始采样、评分、难度、运行清单 |
| 辅助 Self | `python -m sql_agent_rl.sft.data.assisted` | 困难题四次辅助轨迹、执行结果、运行清单 |
| Think 重构 | `python -m sql_agent_rl.sft.data.reconstruction` | 每个正确 draw 的替换 Think、缓存、重构统计 |
| 质量过滤 | `python -m sql_agent_rl.sft.data.quality` | `uncapped_candidates.json`、审核决策及统计 |
| 每题限额与导出 | `python -m sql_agent_rl.sft.data.selection` | 限额后的候选 JSONL、来源清单与统计 |

从仓库根目录使用 `scripts/01_data/build_sft.sh base RUN_ROOT`、`teacher RUN_ROOT`、`reconstruction RUN_ROOT`、`quality RUN_ROOT`、`selection RUN_ROOT` 分别执行，或者在 vLLM 在线时使用 `bash scripts/01_data/build_sft.sh all RUN_ROOT`（仅适合从头构建新数据，不用于已完成的 Base）。用环境变量 `MODEL` 指定本地固定模型目录，`DB_ID` 或 `TASK_ID` 缩小范围；`NUM_TASKS` 默认 10 题，超过 10 题需设置 `ALLOW_LARGE=1`。各阶段自动恢复已存在且身份相同的运行目录；存在待重试任务时停止，不自动进入下一阶段。旧一体化运行不兼容，使用新目录，不手工改来源标记。第五阶段导出的数据仍需人工复核、ms-swift 编码验收，不能直接将候选清单当作已批准训练清单。

#### 分阶段构建示例

启动 vLLM 后，在仓库根目录指定本地输出目录。各阶段复用同一个目录，前一阶段成功后再启动下一阶段。

```bash
: "${RUN_ROOT:?Set RUN_ROOT to a local output directory}"
bash scripts/01_data/build_sft.sh all "$RUN_ROOT"
```

Quality 负责审核，Selection 从通过审核的候选中筛选训练样本。存在待重试任务时先排查失败原因，再从相应阶段恢复。对外发布前排除模型响应、诊断日志、审核明细和导出样本。

## 4. 参考论文与开源实现

| 参考 | 复用内容 |
| --- | --- |
| [ReToolSQL](https://arxiv.org/abs/2608.27796) | 难度筛选、Gold SQL 辅助轨迹、模型自身正确轨迹 |
| [SQL-Trail](https://aclanthology.org/2026.acl-long.1677/) | 强模型独立生成多轮轨迹、执行验证 |
| [DeepSeek API](https://api-docs.deepseek.com/) | 历史及可选对照 Judge，不是默认生产依赖 |
| [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) | 数据清洗、执行验证 |
| [SQLGlot](https://github.com/tobymao/sqlglot) | SQL 解析、规范化和结构特征 |
| [Data-Juicer](https://github.com/datajuicer/data-juicer) | 直接复用 Token 长度、精确去重、异常文本重复检测算子 |
| [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym) / [ICML 2025 论文](https://proceedings.mlr.press/v267/pan25g.html) | 成功轨迹筛选、Per-Instance Capping |
| [MTSQL-R1](https://github.com/taichengguo/MTSQL-R1) / [ACL 论文](https://aclanthology.org/2026.acl-long.1563/) | 难度感知的正确轨迹筛选与多样性控制 |
| [NVIDIA Nemotron](https://github.com/NVIDIA-NeMo/Nemotron) | 参考 Agent 轨迹审核标准 |
| [WebSailor](https://arxiv.org/html/2507.02592v1) | 保留工具动作和反馈，重建短推理 |
| [ToolACE](https://proceedings.iclr.cc/paper_files/paper/2025/hash/663865ea167425c6c562cb0b6bcf76c7-Abstract-Conference.html) / [WebShaper](https://arxiv.org/abs/2507.15061) | 规则与模型分工、虚构观察和严重重复过滤 |
