# 环境安装

在仓库根目录执行。三个 Conda 环境均使用 Python 3.12，训练阶段通过轨迹文件、合并后的 Hugging Face 权重、Tokenizer 和 Chat Template 衔接。

```bash
conda create -n sql-dev python=3.12 pip
conda create -n sql-sft python=3.12 pip
conda create -n sql-rl python=3.12 pip
```

## 当前依赖基线

三个环境独立管理。以下版本供依赖解析参考，安装后分别执行 `pip check`。

| 依赖 | sql-dev | sql-sft | sql-rl |
| --- | --- | --- | --- |
| Python | 3.12 | 3.12 | 3.12 |
| NumPy | 2.5.5 | 2.5.4 | 2.3.5 |
| Transformers | 5.9.0 | 5.9.0 | 5.9.0 |
| PyTorch | 不需要 | 2.10.0+cu128 | 2.11.0+cu130 |
| torchvision | 不需要 | 0.25.0+cu128 | 0.26.0+cu130 |
| Accelerate | 不需要 | 1.16.0 | 1.14.0 |
| PEFT | 不需要 | 0.22.0 | 0.19.1 |
| Triton | 不需要 | 3.6.0 | 3.6.0 |
| ms-swift / DeepSpeed | 不需要 | 4.6.2 / 0.19.0 | 不需要 |
| veRL / vLLM / FlashAttention / Ray | 不需要 | 不需要 | 0.9.1 / 0.24.0 / 2.8.3 / 2.55.1 |
| FAISS CPU | 不需要 | 不需要 | 1.13.2 |
| Flash Linear Attention / FLA Core | — | 未固定 | 0.5.2 / 0.5.2 |
| causal-conv1d（cu130 / Torch 2.11） | — | 未固定 | 1.7.0+cu.13.0.torch.2.11 |

开发环境的直接依赖保留在 `pyproject.toml`，已知间接依赖写入 `dev.constraints.txt`；SFT 使用 `sft.txt` 和 `sft.constraints.txt`；RL 使用固定 veRL Commit 的原始 `uv.lock` 加 `rl-overrides.txt` 和独立 CUDA Wheel 清单 `rl-cu130-kernels.txt`。约束文件只限制被安装的包，不额外安装无关依赖。

开发和 SFT 的约束仅覆盖已取得版本的包，尚不是完整传递依赖锁；`qwen-vl-utils` 等未取得实际版本的包暂保留原声明。复现时应核对环境中的实际依赖版本，并排除本地 editable 安装路径。

已有环境无需重新安装。更新依赖时保留原基线，先验证新版本的实际行为，再修改对应约束。

## 公共开发环境

SQLite 和 TOML 解析由 Python 标准库提供。

```bash
conda run -n sql-dev python -m pip install -c requirements/dev.constraints.txt -e '.[dev,qwen,teacher]'
conda run -n sql-dev python -m pip check
conda run -n sql-dev python -m pytest -m 'not mock and not integration'
conda run -n sql-dev python -m pytest
```

使用 `load_config("configs/environment.toml")` 读取环境配置。应用入口在首次发出日志前调用 `configure_logging()`，默认写 stderr。文件模式传入已存在目录下的文件路径。日志配置尊重进程现有的 root handlers。

上述安装命令已包含真实 Qwen3.5 Tokenizer 与 BIRD 验收所需的 `.[dev,qwen,teacher]`。数据、模板和运行命令见 [SQL Environment 工程与验收](../docs/sql-environment.md)。

## SFT 环境

Linux x86_64 下先安装固定 cu128 Torch，再按 SFT 依赖与约束安装。安装后检查核心库导入及 BF16 运算。

```bash
conda run -n sql-sft python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128'
conda run -n sql-sft python -m pip install -r requirements/sft.txt -e .
conda run -n sql-sft python -m pip check
conda run -n sql-sft python -c 'import torch, deepspeed, transformers, swift; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

## RL 环境

RL 使用 Conda `sql-rl`，并将 veRL 的锁定依赖直接安装到这个 Conda 前缀。uv 不会另建 `.venv`。当前安装入口支持 Linux x86_64 / aarch64、Python 3.12。

首次创建环境后，在仓库根目录执行：

```bash
conda activate sql-rl
bash scripts/00_env/install_rl.sh
```

安装脚本会完成以下工作：

1. 将固定版 veRL 检出到 `.vendor/verl/`。DAPO Recipe 随项目检出，由 `third_party/verl-recipe/UPSTREAM_COMMIT` 记录上游版本。
2. 在 `sql-rl` 中安装并固定 uv 0.13.13。
3. 按 veRL v0.9.1 原始 `uv.lock`，安装 `fsdp` 和 `vllm` 两组依赖。
4. 使用锁内 setuptools 80.10.2，以 editable 模式安装项目，并固定 SQLGlot 30.3.0。
5. 按 `requirements/rl-overrides.txt` 安装 FAISS CPU 1.13.2、固定 FLA / FLA Core 0.5.2，并覆盖已知锁冲突。
6. 核对 PyTorch 2.11.0+cu130、CUDA 构建 13.0 和 CXX11 ABI=True，再从独立清单安装匹配的 causal-conv1d 预编译 Wheel。最后检查依赖、DAPO 入口和 Qwen3.5 高速路径。

### FlashAttention 下载修复

veRL v0.9.1 的 `uv.lock` 指向的 FlashAttention 2.8.3 旧 Wheel 地址已失效。官方 Wheelhouse 将资产放到了新 Release Tag：

`flash-attention-v2.8.3-py3.12-torch2.11.0`

安装脚本使用 uv 的 `--no-install-package flash-attn` 跳过锁文件中的旧地址，再从官方新地址下载对应架构的 Wheel，核对 SHA256 后通过 `uv pip install --no-deps` 安装。**不修改 veRL 的 `uv.lock`，也不自行编译 FlashAttention。**

| 架构 | 文件大小 | SHA256 |
| --- | ---: | --- |
| Linux x86_64 | 242,518,231 bytes | `578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c` |
| Linux aarch64 | 124,644,173 bytes | `abbcd54e98fa23f847deb07e9f5195d33a15454219cb8a029033f6b556377f72` |

Wheel 缓存在 `.cache/wheels/verl-v0.9.1/py312-cu130/`。网络中断后，脚本保留 `.part` 文件并尝试续传；完整文件必须通过 SHA256 校验才会安装。uv 默认将下载缓存放在用户缓存目录，重试时不要清理缓存。

### Qwen3.5 线性注意力高速路径

该预编译 Wheel 来自 [Astral GPU wheel index](https://wheels.astral.sh/simple/cu130/)（[构建来源](https://github.com/astral-sh-build/build-causal-conv1d)，不是 Dao-AILab 官方发布资产）。仅用 `--no-deps --only-binary=:all:` 安装，不自动升级 Torch、Triton 或回退源码编译；缺少匹配 Wheel 时明确失败。该清单固定版本与来源，尚未固定 Wheel SHA256。

### 已知依赖冲突

保留上游 `uv.lock`，冻结同步后显式覆盖 `numpy==2.3.5`（原锁为 2.4.6，与 Python 3.12 下的 `mistral-common==1.11.3` 冲突）。随后执行 `pip check` 和版本检查。覆盖规则集中在 `requirements/rl-overrides.txt`，安装脚本自动读取。不改变其他锁定依赖。

### 已有 RL 环境增量补齐

无需重装 veRL 或 CUDA 依赖。只安装清单中已固定的包，不重新求解依赖，随后核对实际导入和依赖。已有匹配环境可按下列命令增量补齐。

```bash
conda activate sql-rl
python -m pip install --no-deps --only-binary=:all: -r requirements/rl-overrides.txt
python scripts/00_env/check_rl.py --check-torch-build
python -m pip install --no-deps --only-binary=:all: -r requirements/rl-cu130-kernels.txt
python -m pip check
python scripts/00_env/check_rl.py
```

### 数据准备与完整回归

```bash
bash scripts/00_env/prepare_data.sh
bash scripts/00_env/test.sh
# 正式训练前准备所有 Train DB（需要较大磁盘空间）
bash scripts/00_env/prepare_data.sh --full-train
```

准备入口显示阶段、curl 下载速度与剩余时间、SHA-256 校验和 ZIP 解压的字节进度、速度及预计剩余时间（非终端按行记录）。解压进度仅统计待写入的文件，不按数据库数量估计；已有文件不覆盖，大小不匹配时明确失败。新增文件经 ZIP CRC 校验后发布。无需额外 Python 依赖。准备入口校验已有资源、只补缺失文件，默认准备冒烟所需的 movie_platform 与全部 Dev，复用固定 Qwen Tokenizer 快照，并生成缺失的 DB 划分清单。不下载模型权重或启动训练；模型权重与 Embedding 快照另行准备。测试入口自动设置路径，显式环境变量仍可覆盖；不安装依赖或联网。普通 `python -m pytest` 保留原先按环境变量选测的行为。

### 安装检查

安装脚本会自动执行以下检查。之后也可以单独重复运行：

```bash
conda activate sql-rl
python scripts/00_env/check_rl.py
python -m pip check
```

检查脚本核对 veRL / DAPO Commit 和关键依赖版本，并导入 SQL-Agent-RL、veRL、Ray、Transformers、FAISS 与 DAPO 入口。GPU 可见时，额外加载 vLLM、FlashAttention、causal-conv1d 并验证 Qwen3.5 高速路径；没有 GPU 时核对安装版本，跳过 CUDA 扩展加载，不会把 GPU 可见性当作安装前提。

### 弱网参数

安装脚本默认将 uv 下载并发设为 3、HTTP 超时设为 300 秒、重试 10 次。可以在执行前覆盖：

```bash
UV_CONCURRENT_DOWNLOADS=3 \
UV_HTTP_TIMEOUT=300 \
UV_HTTP_RETRIES=10 \
bash scripts/00_env/install_rl.sh
```

训练使用 `fsdp + vllm`，无需安装 Megatron 相关依赖。

上游版本、许可和 Wheel 来源见 [上游复用清单](../docs/upstream.md)。

### Judge API 客户端

SFT Quality 的当前方案使用本地 Qwen Judge，无需 API Key；保留的 DeepSeek Judge 对照及 RL 飞轮 API 使用 OpenAI Python SDK 2.41.1 与 HTTPX 0.28.1，版本沿用固定 veRL 的 vLLM 依赖锁。新建 `sql-dev` 时安装 `.[dev,qwen,teacher]`；已有环境先核对版本，不在训练环境中重新求解依赖。客户端按需导入，Base、辅助 Self、SFT 与未启用 Teacher 的 RL 不要求额外安装。SDK 内部重试关闭，由原有请求预算统一计数。

固定数据划分位于 `configs/data/cold-start-split.json`，随 Git 同步；清理 `runs/` 不影响划分。原始 BIRD 数据仍由准备脚本下载。

### SFT 可选加速依赖

在已有的 Linux x86_64 `sql-sft` 环境中执行。仅适用于以下 ABI。卷积扩展来自 Astral 第三方构建，不能复用 RL 的 cu130 Wheel。

```bash
conda activate sql-sft
python -c 'import sys, torch; assert sys.version_info[:2] == (3, 12) and torch.__version__ == "2.10.0+cu128" and torch.compiled_with_cxx11_abi()'
python -m pip install --no-deps fla-core==0.5.2 flash-linear-attention==0.5.2
python -m pip install --no-deps --only-binary=:all: -r requirements/sft-cu128-kernels.txt
python -m pip check
python -c 'from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available; assert is_fast_path_available'
```
