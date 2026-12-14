#!/usr/bin/env python3
"""Verify the pinned SQL-Agent-RL training environment without running training."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
VERL_DIR = ROOT / ".vendor" / "verl"
RECIPE_DIR = ROOT / "third_party" / "verl-recipe"
with (ROOT / "src" / "sql_agent_rl" / "revisions.toml").open("rb") as stream:
    RL_PINS = tomllib.load(stream)["rl"]

EXPECTED_DISTRIBUTIONS = {
    "sql-agent-rl": "0.1.0",
    "uv": RL_PINS["uv_version"],
    "setuptools": "80.10.2",
    "sqlglot": "30.3.0",
    "torch": "2.11.0+cu130",
    "verl": "0.9.1",
    "vllm": "0.24.0",
    "flash-attn": "2.8.3",
    "flash-linear-attention": "0.5.2",
    "fla-core": "0.5.2",
    "triton": "3.6.0",
    "causal-conv1d": "1.7.0+cu.13.0.torch.2.11",
    "transformers": "5.9.0",
    "ray": "2.55.1",
    "peft": "0.19.1",
    "numpy": "2.3.5",
    "faiss-cpu": "1.13.2",
}


def fail(message: str) -> None:
    raise SystemExit(f"[FAIL] {message}")


def git_head(repository: Path) -> str:
    if not (repository / ".git").exists():
        fail(f"缺少上游 checkout：{repository}")
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def check_distribution(name: str, expected: str) -> str:
    try:
        actual = version(name)
    except PackageNotFoundError:
        fail(f"缺少 Python 包：{name}=={expected}")

    if actual != expected:
        fail(f"{name} 版本不符：期望 {expected}，实际 {actual}")
    return actual


def check_uv(expected: str) -> str:
    executable = Path(sys.prefix) / "bin" / "uv"
    actual = check_distribution("uv", expected)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        fail(f"Conda 环境缺少可执行的 uv：{executable}")
    if not executable.resolve().is_relative_to(Path(sys.prefix).resolve()):
        fail(f"uv 可执行文件位于 Conda 环境之外：{executable.resolve()}")
    try:
        output = subprocess.run(
            [str(executable), "--version"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        fail(f"无法运行 {executable}：{exc}")
    match = re.fullmatch(r"uv\s+(\S+)(?:\s+\([^\r\n()]+\))?", output)
    if not match or match.group(1) != expected:
        fail(f"uv CLI 版本不符：期望 {expected}，实际 {output!r}")
    return actual


def check_torch_build() -> None:
    import torch

    if torch.__version__ != EXPECTED_DISTRIBUTIONS["torch"]:
        fail(f"PyTorch 构建不符：期望 {EXPECTED_DISTRIBUTIONS['torch']}，实际 {torch.__version__}")
    if torch.version.cuda != "13.0":
        fail(f"PyTorch CUDA 构建不符：期望 13.0，实际 {torch.version.cuda}")
    if not torch._C._GLIBCXX_USE_CXX11_ABI:
        fail("要求 CXX11 ABI=True；不可安装当前 cu130 causal-conv1d Wheel。")
    print(f"[OK] PyTorch: {torch.__version__}")
    print(f"[OK] PyTorch CUDA build: {torch.version.cuda}")
    print("[OK] CXX11 ABI: True")


def main() -> None:
    if os.environ.get("CONDA_PREFIX") and (
        Path(sys.prefix).resolve() != Path(os.environ["CONDA_PREFIX"]).resolve()
    ):
        fail("当前 Python 不属于已激活的 Conda 环境。")
    if sys.argv[1:] == ["--print-pins"]:
        print(RL_PINS["verl_commit"], RL_PINS["uv_version"], sep="\n")
        return
    if sys.argv[1:] == ["--check-uv"]:
        check_uv(EXPECTED_DISTRIBUTIONS["uv"])
        return
    if sys.version_info[:2] != (3, 12):
        fail(f"要求 Python 3.12，当前为 {sys.version.split()[0]}")

    if sys.argv[1:] == ["--check-torch-build"]:
        check_torch_build()
        return

    actual = git_head(VERL_DIR)
    if actual != RL_PINS["verl_commit"]:
        fail(f"veRL 提交不符：期望 {RL_PINS['verl_commit']}，实际 {actual}")
    print(f"[OK] veRL: {actual[:12]}")

    for package, expected in EXPECTED_DISTRIBUTIONS.items():
        actual = check_uv(expected) if package == "uv" else check_distribution(package, expected)
        print(f"[OK] {package}: {actual}")

    sys.path.insert(0, str(ROOT / "src"))
    from sql_agent_rl.rl.dapo_entry import load_dapo

    load_dapo(RECIPE_DIR)
    print(f"[OK] DAPO recipe upstream: {RL_PINS['recipe_commit'][:12]}")

    modules = (
        "sql_agent_rl",
        "sqlglot",
        "verl",
        "ray",
        "transformers",
        "peft",
        "numpy",
        "faiss",
    )
    for module_name in modules:
        importlib.import_module(module_name)
        print(f"[OK] import {module_name}")

    import torch

    check_torch_build()

    try:
        gpu_available = torch.cuda.is_available()
    except Exception as exc:  # CUDA driver visibility is not required for installation.
        gpu_available = False
        print(f"[WARN] 无法查询 GPU：{type(exc).__name__}: {exc}")

    if gpu_available:
        importlib.import_module("vllm")
        importlib.import_module("flash_attn")
        from flash_attn import flash_attn_func  # noqa: F401

        importlib.import_module("causal_conv1d")
        from transformers.models.qwen3_5 import modeling_qwen3_5

        if not modeling_qwen3_5.is_fast_path_available:
            fail("Qwen3.5 高速路径未启用，请检查 FLA / causal-conv1d 的实际导入。")
        print(f"[OK] GPU: CUDA")
        print("[OK] vLLM 与 FlashAttention CUDA 扩展已加载")
        print("[OK] Qwen3.5 fast path: True")
    else:
        print("[WARN] 当前没有可用 GPU；已核对 Wheel 版本，但跳过 CUDA 扩展加载与 Qwen3.5 高速路径检查。")

    print("[PASS] RL 环境检查完成；这不代表真实训练已通过。")


if __name__ == "__main__":
    main()
