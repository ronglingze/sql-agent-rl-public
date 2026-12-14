"""CLI imports remain available after consolidating the data stages."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("stage", ["sft.data.base", "sft.data.assisted", "sft.data.reconstruction", "sft.data.quality", "sft.data.selection", "utils.split"])
def test_data_stage_cli_help(stage):
    result = subprocess.run(
        [sys.executable, "-m", f"sql_agent_rl.{stage}", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    if stage.startswith("sft.data."):
        assert "--workers" not in result.stdout
        if stage == "sft.data.selection":
            # Selection only exports an already audited run and has no inference pool.
            assert "--quality-run" in result.stdout and "--output" in result.stdout
            assert "--allow-retryable" in result.stdout
            assert "--max-concurrent-tasks" not in result.stdout
        else:
            assert "--max-concurrent-tasks" in result.stdout
    if stage in {"sft.data.base", "sft.data.assisted"}:
        assert "--max-concurrent-rollouts" in result.stdout
        assert "--draw-workers" not in result.stdout
    if stage == "sft.data.base":
        assert "--num-tasks" in result.stdout
        assert "--limit" not in result.stdout


@pytest.mark.parametrize("name", ["LIMIT", "WORKERS", "DRAW_WORKERS", "ROLLOUTS_PER_TASK"])
def test_build_sft_rejects_obsolete_or_unsupported_settings(name):
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    for key in ("LIMIT", "WORKERS", "DRAW_WORKERS", "ROLLOUTS_PER_TASK"):
        env.pop(key, None)
    env[name] = "5"
    result = subprocess.run(["bash", "scripts/01_data/build_sft.sh", "base", "unused"],
                            cwd=root, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "MAX_CONCURRENT" in result.stderr or "ROLLOUTS_PER_TASK is fixed" in result.stderr


def test_start_vllm_uses_official_flags(tmp_path):
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "vllm"
    executable.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@"\n')
    executable.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               CUDA_VISIBLE_DEVICES="1", VLLM_DP_SIZE="1", VLLM_TP_SIZE="1",
               VLLM_MAX_NUM_SEQS="12", VLLM_MAX_NUM_BATCHED_TOKENS="4096",
               VLLM_GPU_MEMORY_UTILIZATION="0.85", VLLM_PORT="8001",
               VLLM_HOST="127.0.0.1", VLLM_MAX_MODEL_LEN="16384",
               VLLM_PREFIX_CACHING="1")
    result = subprocess.run(["bash", "scripts/01_data/start_vllm.sh"], cwd=root,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[:3] == ["1", "serve", "Qwen/Qwen3.5-4B"]
    for flag, value in {"--data-parallel-size": "1", "--tensor-parallel-size": "1",
                        "--max-num-seqs": "12", "--max-num-batched-tokens": "4096",
                        "--gpu-memory-utilization": "0.85", "--port": "8001"}.items():
        assert args[args.index(flag) + 1] == value
    from sql_agent_rl.revisions import BASE_REVISION
    assert args[args.index("--revision") + 1] == BASE_REVISION
    assert args[args.index("--tokenizer-revision") + 1] == BASE_REVISION
    assert "--enable-prefix-caching" in args
