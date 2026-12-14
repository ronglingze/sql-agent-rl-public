#!/usr/bin/env bash
set -Eeuo pipefail

# Install the pinned veRL + vLLM + FSDP stack into the active sql-rl Conda env.
# The upstream v0.9.1 lock has an obsolete FlashAttention wheelhouse URL.
# We skip that one package during uv sync, then install the official wheel
# after verifying its SHA256. The upstream lock itself remains untouched.

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

VERL_DIR="$ROOT/.vendor/verl"
RECIPE_DIR="$ROOT/third_party/verl-recipe"

log() {
    printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

die() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

[[ -n "${CONDA_PREFIX:-}" ]] || die "请先执行 conda activate sql-rl。"
[[ "${CONDA_DEFAULT_ENV:-}" == "sql-rl" ]] || die "当前 Conda 环境不是 sql-rl（当前：${CONDA_DEFAULT_ENV:-unknown}）。"
[[ -x "$CONDA_PREFIX/bin/python" ]] || die "当前 Conda 环境没有 bin/python。"
[[ "$(uname -s)" == "Linux" ]] || die "当前安装脚本只支持 Linux。"
command -v git >/dev/null 2>&1 || die "缺少 git。"
command -v curl >/dev/null 2>&1 || die "缺少 curl。"
command -v sha256sum >/dev/null 2>&1 || die "缺少 sha256sum。"

PYTHON_BIN="$CONDA_PREFIX/bin/python"
UV_BIN="$CONDA_PREFIX/bin/uv"

"$PYTHON_BIN" - <<'PY'
import os
import sys
if os.path.realpath(sys.prefix) != os.path.realpath(os.environ["CONDA_PREFIX"]):
    raise SystemExit("当前 Python 不属于已激活的 Conda 环境。")
if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        f"sql-rl requires Python 3.12; found {sys.version.split()[0]}"
    )
PY
"$PYTHON_BIN" -m pip --version >/dev/null 2>&1 || die "当前 Conda 环境缺少 pip。"

# One source of truth, also used by check_rl.py before the project is installed.
PIN_VALUES="$("$PYTHON_BIN" "$ROOT/scripts/00_env/check_rl.py" --print-pins)"
mapfile -t PINS <<< "$PIN_VALUES"
[[ "${#PINS[@]}" == 2 ]] || die "固定版本配置不完整。"
VERL_COMMIT="${PINS[0]}"
UV_VERSION="${PINS[1]}"

# Official wheelhouse release assets and digests, checked against GitHub's
# release metadata for flash-attention-v2.8.3-py3.12-torch2.11.0.
case "$(uname -m)" in
    x86_64)
        WHEEL_NAME="flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl"
        WHEEL_SHA256="578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c"
        WHEEL_SIZE="242518231"
        ;;
    aarch64)
        WHEEL_NAME="flash_attn-2.8.3-cp312-cp312-linux_aarch64.whl"
        WHEEL_SHA256="abbcd54e98fa23f847deb07e9f5195d33a15454219cb8a029033f6b556377f72"
        WHEEL_SIZE="124644173"
        ;;
    *)
        die "暂不支持架构 $(uname -m)，当前仅支持 Linux x86_64/aarch64。"
        ;;
esac

WHEEL_URL="https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.11.0/$WHEEL_NAME"
WHEEL_CACHE="$ROOT/.cache/wheels/verl-v0.9.1/py312-cu130"
WHEEL_PATH="$WHEEL_CACHE/$WHEEL_NAME"
PART_PATH="$WHEEL_PATH.part"

ensure_checkout() {
    local repository="$1"
    local directory="$2"
    local commit="$3"
    local clone_url="https://github.com/$repository.git"
    local remote
    local current=""
    local fresh_clone=0

    mkdir -p "$(dirname "$directory")"

    if [[ ! -d "$directory/.git" ]]; then
        [[ ! -e "$directory" ]] || die "$directory 已存在，但不是 Git 仓库；请先检查，不会覆盖。"
        log "克隆 $repository"
        git clone --filter=blob:none --no-checkout "$clone_url" "$directory"
        fresh_clone=1
    fi

    remote="$(git -C "$directory" remote get-url origin)"
    case "$remote" in
        "$clone_url"|"https://github.com/$repository"|"git@github.com:$repository.git"|"ssh://git@github.com/$repository.git")
            ;;
        *)
            die "$directory 的 origin 是 $remote，不是预期仓库 $repository。"
            ;;
    esac

    # A fresh --no-checkout clone has an empty index/worktree; Git reports
    # staged deletions until the first checkout. Protect existing repos only.
    if [[ "$fresh_clone" == 0 && -n "$(git -C "$directory" status --porcelain --untracked-files=no)" ]]; then
        die "$directory 有未提交的跟踪文件修改；请先检查，安装脚本不会覆盖。"
    fi

    if git -C "$directory" rev-parse --verify HEAD >/dev/null 2>&1; then
        current="$(git -C "$directory" rev-parse HEAD)"
    fi

    if [[ "$current" != "$commit" ]]; then
        log "检出固定提交 $commit"
        git -C "$directory" fetch --depth 1 origin "$commit"
    fi

    git -C "$directory" checkout --detach "$commit"
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$commit" ]] \
        || die "$repository 提交校验失败。"
    [[ -z "$(git -C "$directory" status --porcelain --untracked-files=no)" ]] \
        || die "$directory 检出后工作区不干净；请先检查。"
}

ensure_checkout "verl-project/verl" "$VERL_DIR" "$VERL_COMMIT"

[[ -f "$VERL_DIR/pyproject.toml" && -f "$VERL_DIR/uv.lock" ]] \
    || die "veRL checkout 缺少 pyproject.toml 或 uv.lock。"
[[ -f "$RECIPE_DIR/dapo/main_dapo.py" && -f "$RECIPE_DIR/dapo/dapo_ray_trainer.py" ]] \
    || die "主项目跟踪的 DAPO Recipe 缺少预期入口文件。"

if ! "$PYTHON_BIN" "$ROOT/scripts/00_env/check_rl.py" --check-uv; then
    log "在 sql-rl Conda 环境安装 uv $UV_VERSION"
    "$PYTHON_BIN" -m pip install --disable-pip-version-check --no-deps --force-reinstall "uv==$UV_VERSION"
fi
"$PYTHON_BIN" "$ROOT/scripts/00_env/check_rl.py" --check-uv || die "uv 版本校验失败。"

mkdir -p "$WHEEL_CACHE"

wheel_matches_digest() {
    [[ -f "$1" ]] && printf '%s  %s\n' "$WHEEL_SHA256" "$1" | sha256sum --check --status
}

if ! wheel_matches_digest "$WHEEL_PATH"; then
    rm -f "$WHEEL_PATH"

    if ! wheel_matches_digest "$PART_PATH"; then
        # A full-sized partial file with a bad digest cannot be resumed safely.
        if [[ -f "$PART_PATH" ]] && [[ "$(stat -c '%s' "$PART_PATH")" -ge "$WHEEL_SIZE" ]]; then
            rm -f "$PART_PATH"
        fi

        log "下载 FlashAttention $WHEEL_NAME（支持保留 .part 文件续传）"
        curl --fail --location --continue-at - \
            --retry 10 --retry-delay 5 --retry-connrefused \
            --connect-timeout 30 \
            --output "$PART_PATH" "$WHEEL_URL"
    fi

    wheel_matches_digest "$PART_PATH" || {
        rm -f "$PART_PATH"
        die "FlashAttention SHA256 校验失败，已删除不完整文件。"
    }

    mv "$PART_PATH" "$WHEEL_PATH"
else
    log "复用已校验的 FlashAttention 缓存。"
fi

export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-3}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}"

log "按 veRL 原始 uv.lock 安装 fsdp + vllm 依赖。"
"$UV_BIN" sync \
    --project "$VERL_DIR" \
    --python "$PYTHON_BIN" \
    --no-python-downloads \
    --frozen \
    --inexact \
    --extra fsdp \
    --extra vllm \
    --no-install-package flash-attn

log "安装已校验的 FlashAttention Wheel。"
"$UV_BIN" pip install --python "$PYTHON_BIN" --no-deps "$WHEEL_PATH"

log "以 editable 模式安装当前项目及 SQLGlot 30.3.0。"
"$UV_BIN" pip install --python "$PYTHON_BIN" --no-build-isolation --editable "$ROOT"

log "安装项目额外依赖 FAISS、固定 FLA 版本，并覆盖已知 NumPy 锁冲突。"
"$UV_BIN" pip install --python "$PYTHON_BIN" --no-deps --only-binary :all: -r "$ROOT/requirements/rl-overrides.txt"

# Only install the matching binary build; never compile or upgrade Torch here.
log "核对 Torch/CUDA/ABI，安装 Qwen3.5 causal-conv1d 预编译 Wheel。"
"$PYTHON_BIN" "$ROOT/scripts/00_env/check_rl.py" --check-torch-build
"$PYTHON_BIN" -m pip install --disable-pip-version-check --no-deps \
    --only-binary=:all: --retries 10 --timeout 300 \
    -r "$ROOT/requirements/rl-cu130-kernels.txt"

log "检查依赖一致性。"
"$PYTHON_BIN" -m pip check

log "检查 veRL、vLLM、FlashAttention、DAPO Recipe 和项目环境。"
"$PYTHON_BIN" "$ROOT/scripts/00_env/check_rl.py"

log "RL 环境安装与导入检查完成。GPU 训练和双卡兼容性仍需在目标机器验收。"
