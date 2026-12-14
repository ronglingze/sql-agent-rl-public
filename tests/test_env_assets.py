"""Offline checks for resource setup entrypoints; never download real assets."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
REVISION = "fixture-revision"


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "repo"
    scripts = root / "scripts/00_env"
    scripts.mkdir(parents=True)
    for name in ("prepare_data.sh", "test.sh", "asset_progress.py"):
        shutil.copyfile(ROOT / "scripts/00_env" / name, scripts / name)
    pins = root / "src/sql_agent_rl/revisions.toml"
    pins.parent.mkdir(parents=True)
    pins.write_text('[model]\nbase_revision = "fixture-revision"\n[bird]\ntrain_revision = "fixture-train"\nscorer_commit = "fixture-scorer"\n')
    resources = {
        "data/bird/train-filtered.jsonl": json.dumps({"db_id": "movie_platform"}) + "\n",
        ".vendor/bird_evaluation.py": "fixture scorer",
        "data/bird/dev_20240627/dev.json": "[]",
        "data/bird/dev_20240627/dev.sql": "fixture sql",
        "data/bird/train/train_databases/movie_platform/movie_platform.sqlite": "fixture train",
        **{f"data/bird/dev_20240627/dev_databases/db{i}/db{i}.sqlite": f"fixture {i}"
           for i in range(11)},
        **{f"data/qwen3.5-4b/{name}": name
           for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")},
    }
    for name, body in resources.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(body)
    manifest = root / "docs/bird-artifacts.sha256"
    manifest.parent.mkdir()
    manifest.write_text("".join(f"{hashlib.sha256(body.encode()).hexdigest()}  {name}\n"
                                for name, body in resources.items()))
    split = root / "configs/data/cold-start-split.json"
    split.parent.mkdir(parents=True)
    split.write_text("{}")
    # Detect accidental downloads. Use a fake Python only for the test wrapper,
    # to simulate pytest without launching a nested full regression.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text("#!/bin/bash\nexit 99\n")
    curl.chmod(0o755)
    env = dict(os.environ)
    for key in ("SQL_AGENT_QWEN_TOKENIZER", "SQL_AGENT_BIRD_DEV", "SQL_AGENT_BIRD_TRAIN",
                "SQL_AGENT_BIRD_SCORER", "HF_HOME", "HF_HUB_CACHE"):
        env.pop(key, None)
    env["HOME"] = str(tmp_path / "home")
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    return root, bin_dir, env


def invoke(root, env, script, *args):
    return subprocess.run(["bash", str(root / "scripts/00_env" / script), *args],
                          cwd=root.parent, env=env, capture_output=True, text=True)


def test_prepare_reuses_existing_assets_without_network(checkout):
    root, _, env = checkout
    for args in ((), ("--full-train",)):
        result = invoke(root, env, "prepare_data.sh", *args)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "[download]" not in result.stdout
        assert "[ready]" in result.stdout
        assert "100.0%" in result.stderr


def test_prepare_rejects_wrong_existing_bytes(checkout):
    root, _, env = checkout
    file = root / "data/bird/train-filtered.jsonl"
    file.write_text("incorrect")
    result = invoke(root, env, "prepare_data.sh")
    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr
    assert file.read_text() == "incorrect"


def test_test_wrapper_sets_paths_and_forwards_arguments(checkout):
    root, bin_dir, env = checkout
    fake = bin_dir / "python"
    fake.write_text(
        '#!/bin/bash\n'
        'if [[ "$1" == "-c" ]]; then\n'
        '  if [[ "$2" == *BASE_REVISION* ]]; then echo fixture-revision; fi\n'
        '  exit 0\n'
        'fi\n'
        'printf "%s\\n" "$SQL_AGENT_QWEN_TOKENIZER" "$SQL_AGENT_BIRD_DEV" '
        '"$SQL_AGENT_BIRD_TRAIN" "$SQL_AGENT_BIRD_SCORER" "$@"\n'
    )
    fake.chmod(0o755)
    result = invoke(root, env, "test.sh", "-q", "tests/test_agent.py")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(root / "data/qwen3.5-4b"), str(root / "data/bird/dev_20240627"),
        str(root / "data/bird"), str(root / ".vendor/bird_evaluation.py"),
        "-m", "pytest", "-q", "tests/test_agent.py",
    ]
    (root / ".vendor/bird_evaluation.py").unlink()
    result = invoke(root, env, "test.sh")
    assert result.returncode != 0 and "Missing" in result.stderr
