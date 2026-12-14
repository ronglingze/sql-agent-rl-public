# SFT v2 多轮 SQL 轨迹

[下载脱敏数据](sft_candidates.jsonl.gz) · [校验信息](manifest.json) · [数据构建方法](../../docs/03-data.md)

压缩包包含 6,777 条候选轨迹，基于 [BIRD Train Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered) 构建。每行是一个 JSON 对象，包含对话序列 `messages` 和工具定义 `tools`。消息保留原有角色、顺序和可选的 `loss` 字段。

## 使用范围

公开版移除了表结构中的示例值，对联系方式、证件号、部分姓名、标识符和工具返回值等采用规则替换。形如 `REDACTED_VALUE_1` 的占位符仅在单条轨迹内使用。压缩包不含运行日志、审核明细、评测结果或数据库文件。

这些轨迹可用于查看多轮交互格式和监督位置。替换会改变分词长度，部分 SQL 条件也无法再匹配原库。不能据此复现原始执行结果。自动处理可能漏掉自由文本中的实体，也可能替换普通业务值。清单中的 `reviewed: false` 表示尚未完成人工复核。用于训练前请复核样本、重新校验编码并检查训练集和验证集的数据库划分。使用和再分发时请遵守上游数据及各来源数据库的许可。

## 校验与解压

在本目录执行以下命令。脚本先核对压缩包与解压内容的 SHA-256，再检查条数和字段，最后写入训练入口使用的文件。已有同名文件时会停止。

```bash
python - <<'PY'
import gzip, hashlib, json
from pathlib import Path

meta = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
archive = Path("sft_candidates.jsonl.gz").read_bytes()
assert hashlib.sha256(archive).hexdigest() == meta["archive_sha256"]
data = gzip.decompress(archive)
assert hashlib.sha256(data).hexdigest() == meta["dataset_sha256"]
rows = data.splitlines()
assert len(rows) == meta["selected_rows"] == 6777
assert all(set(json.loads(row)) == {"messages", "tools"} for row in rows)
with open("sft_candidates.jsonl", "xb") as output:
    output.write(data)
PY
```
