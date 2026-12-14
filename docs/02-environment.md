# SQL Environment

## 1. 环境总览

SQL Environment 是供模型查询的数据库，以及访问数据库所需的工具和执行模块。模型通过 Agent Loop（多轮交互循环）使用工具，提交答案后由独立验证器评分。

![SQL Environment 总览](assets/environment-overview.svg)

## 2. 数据库与结构

### BIRD

使用官方 [BIRD23 Train Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered) 的 6,601 条筛选后任务作为种子任务，BIRD Dev 用于独立评测。数据库使用 BIRD 官方 SQLite 文件。

[官方数据样本](https://huggingface.co/datasets/birdsql/bird23-train-filtered/viewer)：

```json
{
  "db_id": "movie_platform",
  "question": "Which year had the most released films?",
  "evidence": "year refers to movie_release_year; most release films refers to MAX(COUNT(movie_id))",
  "SQL": "SELECT movie_release_year FROM movies GROUP BY movie_release_year ORDER BY COUNT(movie_id) DESC LIMIT 1"
}
```

这道题要求找出上映电影数量最多的年份。四个字段分别用于模型输入、数据库绑定和后台验证。

![BIRD 任务与环境](assets/environment-bird-task.svg)

任务和数据库分开存储，同一个数据库对应多道题。数据库目录示意：

```text
train_databases/
└── movie_platform/
    ├── movie_platform.sqlite
    └── database_description/
        └── movies.csv
```

### M-Schema

复用 [M-Schema](https://github.com/XGenerationLab/M-Schema)，将表名、字段类型、主外键、字段描述和样例值整理成模型易读的文本。

![M-Schema 构建与缓存](assets/environment-mschema.svg)

以订单表为例：

```text
〖DB_ID〗 shop
〖Schema〗
# Table: orders
[
(order_id:INTEGER, Primary Key),
(customer_id:INTEGER),
(amount:REAL, Examples: [99.5, 120.0])
]
```

默认每字段采集 5 个不同值、展示最多 3 个，沿用 M-Schema 的样例值长度处理规则。

提前构建并按 DB ID、表名缓存。适配 BIRD 的字段描述文件，`get_schema` 按需读取指定表，不必每轮加载整个数据库结构。

## 3. 工具与多轮交互

以 BIRD-RL 为基础适配四个工具，采用 Function Calling（函数调用）协议。

| 工具 | 作用 | 实现 |
| --- | --- | --- |
| `list_tables()` | 查看表名 | SQLite 元数据缓存 |
| `get_schema(tables)` | 查看指定表结构 | M-Schema 缓存 |
| `execute_sql(sql)` | 执行查询，返回结果或报错 | SQL Sandbox |
| `submit_sql(sql)` | 保存最终 SQL，结束轨迹 | 提交接口与结束逻辑 |

以「查询消费总金额最高的客户 ID」为例：

![多轮工具交互](assets/environment-interaction.svg)

从读取题目到结束解题的完整过程称为轨迹（Trajectory）。模型自行决定工具顺序，每轮最多调用一个工具；提交答案或耗尽预算后结束。每条轨迹保存 DB ID、调用记录、最终 SQL 和结束状态。

**System Prompt**：见 `src/sql_agent_rl/environment/tools.py`。引导模型结合题意与 Evidence，自主探索相关表、字段、关联与数据值，依据真实反馈验证和修正 SQL，避免编造信息与重复探索，只返回题目要求的字段。每轮调用一个工具，最终通过 `submit_sql` 提交只读查询。不强制固定解题步骤。

**统一交互预算**：参考 [SQaLe](https://huggingface.co/trl-lab/qwen3.5-2b-grpo-bird)、[SQL-Trail](https://aclanthology.org/2026.acl-long.1677/) 和 MTSQL-R1，按 Qwen3.5 实际 Chat Template 计数。

| 参数 | 默认值 |
| --- | ---: |
| 完整轨迹 / 初始 Prompt 上限 | 16,384 / 4,096 Token |
| Response 空间（含 Tool） | 12,288 Token |
| Assistant 累计生成上限 | 8,192 Token |
| 普通轮 / 最终轮生成上限 | 2,048 / 3,072 Token |
| Assistant 消息轮数上限（含提交） | 10 |
| 单次工具返回上限 | 2,048 Token |
| 单轨迹超时 | 500s |

每轮取剩余上下文、累计生成预算和单轮上限中的最小值，为最终提交预留空间。模型可提前提交，最后一轮使用最终轮上限。工具返回占 Response 空间，但不计入 Assistant 生成预算。辅助 Self 使用同一生成预算，导出时用学生模板复核长度；不截断关键训练动作。上述适配值须用真实轨迹验收。

### 统一消息格式与预算边界

固定 Qwen3.5 Tokenizer、Chat Template 和工具定义的版本。数据构建、SFT、RL、评测共用 System Prompt、Question/Evidence 的顺序、Qwen3.5 原生工具调用格式和结束标记。工具反馈使用 Tool 消息，保留同一道题的历史 Thinking。各框架按自己的接口读写消息，验收时对照同一条轨迹的编码。参考 [SQaLe Agent](https://huggingface.co/trl-lab/qwen3.5-2b-grpo-bird) 保留历史生成内容，使用 [veRL 多轮模板检查](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html) 核对增量编码与完整编码。

每条轨迹保存 `task_id`、`db_id`、按序排列的消息、最终 SQL 和结束状态。每个生成步骤使用统一字段：`reasoning_content`（Thinking）、`content`（可选普通回复）、`tool_calls`（结构化调用，含 ID、函数名和参数对象）、`raw_output`（完整原始生成文本）。Tool 消息通过 `tool_call_id` 关联 `tool_calls[].id`。普通回复允许为空，不主动删除或强制生成；环境只执行解析成功的单个工具调用。学生 rollout 额外保存实际生成的 Token ID 和步骤边界，其中每个区间采用左闭右开的 `[start, end)`。辅助 Self 的额外探索计划只在生成和重放时注入，不进入训练消息；执行正确的辅助轨迹在导出前逐步重建 Think，并清空原 Assistant 普通正文，保留原始工具调用和真实反馈。Gold SQL、参考结果、评分和步骤标签都保存在后台。轨迹格式为 v2；Assistant 消息额外保留 `tool_call_text`，用于无损还原 Qwen 原始工具标记及空白。框架适配在边界完成，不用结构化参数重新生成原始工具文本。旧轨迹不兼容，须重新生成。

| 参数 | 默认值 |
| --- | --- |
| 最终提交预留 | 3,072 Assistant Token（沿用最终轮上限） |
| 每轮并行工具调用 | 1 |
| 历史 Thinking | 保留 |
| 工具返回截断 | 优先保留头部完整行、字段名和截断标记 |

每次普通轮开始前检查完整上下文、Response 和累计 Assistant 预算，计入角色与结束标记。普通轮保留最终提交的额度。剩余额度只够提交时，提前进入最终轮。工具反馈按剩余预算生成合法 JSON，逐行裁减并标记 `truncated`，必要时缩短单元格或只返回摘要。反馈中的 `remaining_tool_turns` 告诉模型还能探索几轮，值为 0 时下一轮提交答案。`execute_sql` 同步记录实际展示的完整单元格，供 FineStep 计算覆盖分。原始生成 Token、工具 Token 和模板开销分别记录。

每轮从 Thinking 结束后的输出解析完整调用。普通轮收到可解析的调用但参数非法或 SQL 执行失败时，返回结构化错误，模型可以在剩余预算内修复。`submit_sql` 收到完整调用和符合接口的 SQL 参数后就记录提交，由后台验证器评分。最终轮只接受 `submit_sql`。Agent Loop 先解析本轮完整的提交调用，再应用终止条件，保证第 10 轮或额度正好用尽时的有效提交也能评分。解析失败、未提交或在最终轮选了其他工具，均按未提交结束。

## 4. 执行沙箱（Sandbox）

BIRD 任务只生成查询 SQL，**不允许修改数据库。** 多条轨迹可以并行读取同一个 SQLite 文件，无需创建数据库副本或为每条轨迹启动 Docker 容器。

![SQL Sandbox 并行执行](assets/environment-sandbox.svg)

Sandbox 是内部执行层，不增加模型可见工具。模型查询和后台验证均经过同一执行层。

| 机制 | 做法 |
| --- | --- |
| 数据库绑定 | 可信 DB ID 对应固定数据库文件 |
| 权限控制 | SQLite `mode=ro`、`query_only`、Authorizer；禁止写入、ATTACH、扩展加载及非必要操作 |
| SQL 检查 | SQLGlot 辅助解析，限制单条只读查询，不代替数据库权限检查 |
| 并行与超时 | multiprocessing + 有界 Worker Pool；Progress Handler 配合外部超时，回收异常进程 |
| 资源限制 | 限制 CPU、内存、并发数；Worker 使用最小权限并限制文件访问 |
| 返回结果 | 工具限制行数、单元格及总输出长度；验证使用完整结果，超限按执行失败处理 |

各轨迹独立连接数据库，共享只读文件和 Schema 缓存。独立进程隔离故障，但不等同于完整操作系统沙箱。执行参数参考 BIRD-RL Stage 4 和 COAL-SQL：

| 参数 | 默认值 |
| --- | ---: |
| SQL 查询 / SQLite 连接超时 | 30s / 10s |
| Worker 终止 / 强制 Kill 等待 | 5s / 2s |
| 执行验证 Worker 数 | 8（初始） |
| SQL 工具展示行数 | 30 |
| 环境故障额外重试 | 2 |

工具输出同时受第 3 节 Token 上限约束；单元格过长时截断展示并明确标记，完整验证结果不截断。Worker 并发与资源限制按压力测试锁定。

完整执行结果额外限制（项目适配，非 BIRD 官方超参数）：最多 100,000 行或 64 MiB 序列化结果，以先达到者为准；单 Worker 地址空间初始上限 2 GiB（Linux，按压力测试调整）。逐批读取结果，超限不得以截断结果进行匹配。Gold 超限、不可复现的随机/当前时间查询单独标为无效训练题；学生查询触发同类限制记模型执行失败，Worker 异常退出或环境故障按环境重试规则处理。正式 BIRD Dev 保留官方评分协议，额外安全限制触发时报告覆盖率和原因，不直接声称等同官方成绩。

## 5. 答案验证（Verifier）

执行模型提交的 SQL 和 Gold SQL，按 BIRD 评测协议比较完整结果，称为 Execution Match（执行结果匹配）。

![Verifier 答案验证](assets/environment-verifier.svg)

基线奖励为 0 或 1：结果匹配得 1 分，不匹配、模型 SQL 执行失败或未有效提交得 0 分。参考 SQL 执行失败或环境故障应单独记录，排除无效样本，不当作模型失败。

训练奖励沿用 [BIRD Dev 官方 EX](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/main/bird/llm/src/evaluation.py) 的比较逻辑。把完整结果的每一行作为元组，再比较两边的行集合。集合忽略行顺序和重复次数，保留元组内的列顺序及列数。训练预清洗只收录 Gold SQL 稳定且能返回至少一行的原题。正式 BIRD Dev 按官方成对执行超时评分，保留空结果题。执行结果匹配只反映当前数据库上的结果一致。

## 6. 开源复用

| 组件 | 来源与实现 |
| --- | --- |
| 数据库与任务 | [BIRD](https://bird-bench.github.io/) |
| 数据库结构 | [M-Schema](https://github.com/XGenerationLab/M-Schema) |
| SQL 执行、提交 | [BIRD-RL](https://github.com/bird-bench/BIRD-RL)（MIT），适配 [执行工具](https://github.com/bird-bench/BIRD-RL/blob/main/bird_rl/tools/bird_sql_executor.py) 和 [提交工具](https://github.com/bird-bench/BIRD-RL/blob/main/bird_rl/tools/bird_submit_solution.py) |
| Sandbox | [SQLite 官方接口](https://sqlite.org/security.html) + multiprocessing，参考 BIRD-RL，补充强制只读、资源控制 |
| Agent Loop | RL 复用 veRL BaseTool 与 ToolAgentLoop，参考 [BIRD-RL 结束逻辑](https://github.com/bird-bench/BIRD-RL/blob/main/verl_patch/tool_agent_loop_with_db_cleanup.py)；数据构建与评测使用轻量 API 交互循环 |
| Verifier | 复用 BIRD 官方评测逻辑，适配二值奖励 |

复用时固定上游版本、保留许可证及版权声明。[text2sql-agent-rl](https://github.com/Chaoqi31/text2sql-agent-rl/blob/main/src/sqlrl/db.py) 未确认许可证，仅参考设计；[MTSQL-R1](https://github.com/taichengguo/MTSQL-R1) 用于参考 veRL 接入方式。

[交互循环](../src/sql_agent_rl/environment/agent.py)负责调度工具调用，[SQLite 沙箱](../src/sql_agent_rl/environment/sandbox.py)限制 SQL 执行。交互预算和执行限制见[环境配置](../configs/environment.toml)。

---

[目录](README.md) · [下一章：数据构建](03-data.md)
