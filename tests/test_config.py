from pathlib import Path

import pytest

from sql_agent_rl.config import load_config


def test_loads_explicit_path(tmp_path):
    path = tmp_path / "配置.toml"
    path.write_text('[run]\nname = "试跑"\nseed = 42\n', encoding="utf-8")

    assert load_config(str(path)) == {"run": {"name": "试跑", "seed": 42}}


def test_invalid_toml_reports_source(tmp_path):
    path = tmp_path / "invalid.toml"
    path.write_text("missing = [", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid.toml") as exc_info:
        load_config(path)

    assert exc_info.value.__cause__ is not None


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


def test_environment_defaults_match_design():
    path = Path(__file__).resolve().parents[1] / "configs" / "environment.toml"
    config = load_config(path)

    assert config["interaction"] == {
        "max_trajectory_tokens": 16384,
        "max_prompt_tokens": 4096,
        "max_response_tokens": 12288,
        "max_assistant_tokens": 8192,
        "max_regular_turn_tokens": 2048,
        "max_final_turn_tokens": 3072,
        "max_assistant_turns": 10,
        "max_parallel_tool_calls": 1,
        "max_tool_response_tokens": 2048,
        "trajectory_timeout_seconds": 500,
        "preserve_thinking": True,
    }
    assert config["execution"] == {
        "query_timeout_seconds": 30,
        "connection_timeout_seconds": 10,
        "terminate_wait_seconds": 5,
        "kill_wait_seconds": 2,
        "workers": 8,
        "preview_rows": 30,
        "environment_retries": 2,
        "max_result_rows": 100000,
        "max_result_bytes": 64 * 1024**2,
        "worker_address_space_bytes": 2 * 1024**3,
    }
    assert config["schema"] == {
        "collected_example_values": 5,
        "displayed_example_values": 3,
    }
