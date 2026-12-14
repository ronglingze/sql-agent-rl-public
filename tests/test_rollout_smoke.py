from copy import deepcopy
from pathlib import Path
import json
import runpy
import sys

import pytest

_smoke = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/01_data/smoke_local.py"))


def test_smoke_limits_only_copy_config(settings):
    original = deepcopy(settings)
    cpu = _smoke["smoke_config"](settings, "cpu")
    cuda = _smoke["smoke_config"](settings, "cuda")
    assert settings == original
    assert cpu["interaction"]["max_assistant_turns"] == 1
    assert cpu["interaction"]["max_assistant_tokens"] == 32
    assert cuda["interaction"]["max_assistant_turns"] == 5
    assert cuda["interaction"]["max_assistant_tokens"] == 1408
    for config in (cpu, cuda):
        assert config["evaluation"] == original["evaluation"]
        assert config["interaction"]["preserve_thinking"]
        assert config["execution"]["workers"] == 1
        assert config["execution"]["environment_retries"] == 0


@pytest.mark.integration
def test_pinned_chat_stop_preserves_model_eos_and_first_tool_call(qwen):
    from sql_agent_rl.environment.agent import _split_generation, parse_tool_call

    # The exported model config stops on endoftext, not the end of a chat turn.
    stops = _smoke["generation_stops"](qwen, 248044)
    assert stops == [248046, 248044]
    assert _smoke["generation_stops"](qwen, [248046, 248044]) == stops
    continued = ("I'll inspect the database.</think>\n\n"
                 "<tool_call>\n<function=list_tables>\n</function>\n</tool_call>"
                 "<|im_end|>\n<|im_start|>user\n"
                 "<tool_call>\n<function=list_tables>\n</function>\n</tool_call>")
    assert parse_tool_call(_split_generation(continued)[1]) is None
    ids = qwen.encode(continued)
    boundary = next(i for i, token in enumerate(ids) if token in stops)
    assert parse_tool_call(_split_generation(qwen.decode(ids[:boundary + 1]))[1]) == ("list_tables", {})


def test_missing_database_exits_before_loading_model(tmp_path, monkeypatch, capsys):
    model = tmp_path / _smoke["BASE_REVISION"]
    model.mkdir()
    training = tmp_path / "train.json"
    training.write_text(json.dumps([{"db_id": "missing", "question": "List IDs.",
                                     "SQL": "SELECT 1"}]))
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "smoke_local.py", "--model-dir", str(model), "--train-json", str(training),
        "--train-db-dir", str(tmp_path), "--task-id", "bird-train-0",
        "--output", str(output), "--device", "cpu",
    ])
    with pytest.raises(SystemExit, match="2"):
        _smoke["main"]()
    assert "BIRD Train database preflight" in capsys.readouterr().err
    assert not output.exists()


def test_cli_cannot_mix_dev_and_train_paths(tmp_path, monkeypatch, capsys):
    model = tmp_path / _smoke["BASE_REVISION"]
    model.mkdir()
    monkeypatch.setattr(sys, "argv", [
        "smoke_local.py", "--model-dir", str(model), "--dev-json", str(tmp_path / "dev.json"),
        "--train-db-dir", str(tmp_path), "--task-id", "bird-dev-747",
        "--output", str(tmp_path / "run"), "--device", "cpu",
    ])
    with pytest.raises(SystemExit, match="2"):
        _smoke["main"]()
    assert "matching Train or Dev paths" in capsys.readouterr().err
