# SQL-Agent-RL · 阅读指南

![训练流程](assets/project-overview.svg)

先看整体架构和数据库环境，再按 SFT 数据构建 → SFT → RL → 评测的顺序阅读。

| 章节 | 需要理解的问题 |
| --- | --- |
| [01 · 整体架构](01-architecture.md) | 项目做什么？各模块如何衔接？ |
| [02 · SQL Environment](02-environment.md) | 模型如何查询数据库？如何验证答案？ |
| [03 · 冷启动数据构建](03-data.md) | 如何生成并筛选高质量解题轨迹？ |
| [04 · 冷启动 SFT](04-sft.md) | 如何让模型学会工具调用和纠错？ |
| [05 · Agentic RL 与信用分配](05-rl.md) | DAPO 如何训练？FineStep 如何计算每步优势？ |
| [05 · RL 数据飞轮](05-data-flywheel.md) | 如何动态选题、挖掘失败案例并补充练习？ |
| [06 · 评测](06-evaluation.md) | 如何验证训练收益及计算成本？ |

各章只维护本模块的超参数。数据飞轮仅在 RL 阶段运行，不返回 SFT；Gold SQL 只用于后台数据构建和奖励计算。


[返回项目首页](../README.md)
