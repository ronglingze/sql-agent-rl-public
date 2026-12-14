"""RL launch configuration, resource gates, model snapshots and round limits."""
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from sql_agent_rl.rl.runtime.configuration import validate_merged_snapshot
from sql_agent_rl.rl.runtime.round_progress import RoundProgress

ROOT = Path(__file__).resolve().parents[1]
_gate = runpy.run_path(str(ROOT / "scripts/03_rl/train.py"))["_require_host_memory"]


def test_formal_and_smoke_configs_keep_distinct_training_scales():
    formal = yaml.safe_load((ROOT / "configs/rl/formal.yaml").read_text())
    smoke = yaml.safe_load((ROOT / "configs/rl/smoke.yaml").read_text())
    assert formal["algorithm"]["adv_estimator"] == "grpo"
    assert formal["algorithm"]["filter_groups"] == {
        "enable": True, "metric": "acc", "max_num_gen_batches": 3,
    }
    assert formal["actor_rollout_ref"]["rollout"]["n"] == 4
    assert smoke["actor_rollout_ref"]["rollout"]["n"] == 4
    assert formal["data"]["train_batch_size"] == 8
    assert formal["data"]["gen_batch_size"] == 16
    assert formal["trainer"]["n_gpus_per_node"] == 2
    assert formal["trainer"]["sql_flywheel_defaults"]["round_steps"] == 100
    assert formal["data"]["max_prompt_length"] + formal["data"]["max_response_length"] == 16384
    assert smoke["trainer"]["n_gpus_per_node"] == 1
    assert smoke["trainer"]["total_training_steps"] == 2
    assert smoke["trainer"]["sql_flywheel_defaults"]["round_steps"] == 1


def test_launch_refuses_a_preloaded_trainer_from_another_recipe(monkeypatch, tmp_path):
    from sql_agent_rl.rl.dapo_entry import load_dapo

    recipe = ROOT / "third_party/verl-recipe"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    for name, origin in (
        ("dapo.main_dapo", recipe / "dapo/main_dapo.py"),
        ("dapo.dapo_ray_trainer", tmp_path / "dapo/dapo_ray_trainer.py"),
    ):
        module = ModuleType(name)
        module.__file__ = str(origin)
        module.__spec__ = importlib.util.spec_from_file_location(name, origin)
        monkeypatch.setitem(sys.modules, name, module)
    with pytest.raises(ImportError, match=r"dapo\.dapo_ray_trainer must load from"):
        load_dapo(recipe)


@pytest.mark.mock
@pytest.mark.parametrize("change", ["singleton", "no_limit", "no_acc"])
def test_active_config_rejects_invalid_group_contract(monkeypatch, change):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from verl.utils import config
    from sql_agent_rl.rl.runtime.configuration import validate_run

    monkeypatch.setattr(config, "validate_config", lambda *_: None)
    effective = OmegaConf.load(ROOT / "configs/rl/formal.yaml")
    effective.critic = {"enable": False}
    effective.actor_rollout_ref.actor.checkpoint.async_save = False
    if change == "singleton":
        effective.actor_rollout_ref.rollout.n = 1
    elif change == "no_limit":
        effective.algorithm.filter_groups.max_num_gen_batches = 0
    else:
        effective.algorithm.filter_groups.metric = "score"
    with pytest.raises(ValueError, match="one actor update"):
        validate_run(effective, "formal")


def test_uses_available_host_ram_not_total_or_gpu(tmp_path):
    path = tmp_path / "meminfo"
    path.write_text("MemTotal: 131072000 kB\nMemFree: 32768000 kB\nMemAvailable: 67108864 kB\n")
    _gate(64, path)
    with pytest.raises(ValueError, match=r"64.0 GiB available, need 72 GiB"):
        _gate(72, path)
    with pytest.raises(ValueError, match="finite positive"):
        _gate(float("nan"), path)
    path.write_text("MemFree: 999999999 kB\n")
    with pytest.raises(ValueError, match="cannot read host MemAvailable"):
        _gate(1, path)


@pytest.fixture
def snapshot(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (tmp_path / "tokenizer.json").write_text("{}")
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"model.weight": np.zeros(1)}, str(shard))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"model.weight": shard.name}}))
    return tmp_path, shard, index


def test_merged_snapshot_requires_complete_standalone_weights(snapshot):
    root, shard, _ = snapshot
    assert validate_merged_snapshot(root) == shard.stat().st_size
    (root / "adapter_config.json").touch()
    with pytest.raises(ValueError, match="standalone merge"):
        validate_merged_snapshot(root)


def test_merged_snapshot_rejects_wrong_header_and_shard_path(snapshot):
    root, shard, index = snapshot
    index.write_text(json.dumps({"weight_map": {"missing.weight": shard.name}}))
    with pytest.raises(ValueError, match="shard headers"):
        validate_merged_snapshot(root)
    index.write_text(json.dumps({"weight_map": {"model.weight": "../" + shard.name}}))
    with pytest.raises(ValueError, match="shard path"):
        validate_merged_snapshot(root)


def test_small_bucket_is_only_defined_with_safetensors_and_adapter_paths():
    configs = Path(__file__).resolve().parents[1] / "configs/rl"
    formal = yaml.safe_load((configs / "formal.yaml").read_text())["actor_rollout_ref"]
    smoke = yaml.safe_load((configs / "smoke.yaml").read_text())["actor_rollout_ref"]
    assert formal["rollout"]["load_format"] == "safetensors"
    assert formal["rollout"]["layered_summon"]
    assert formal["rollout"]["tensor_model_parallel_size"] == 1
    assert smoke["rollout"]["checkpoint_engine"] == {"backend": "naive", "update_weights_bucket_megabytes": 64}
    assert smoke["actor"]["ppo_micro_batch_size_per_gpu"] == 1
    assert formal["actor"]["checkpoint"]["save_lora_only"]


def test_success_resets_streak_and_counts_all_valid_generated_batches():
    progress = RoundProgress(successful_limit=2)
    for _ in range(4):
        assert progress.finish_attempt(updated=False, generation_batches=3) is None
    assert progress.finish_attempt(updated=True, generation_batches=2) is None
    assert progress.consecutive_skips == 0
    assert progress.successful == 1
    assert progress.generation_batches == 14
    assert progress.finish_attempt(updated=True, generation_batches=1) == "successful_iteration_limit"
    with pytest.raises(RuntimeError, match="already closed"):
        progress.finish_attempt(updated=False, generation_batches=3)
    assert RoundProgress().consecutive_skips == 0


def test_smoke16k_inherits_engine_and_matches_formal_assessment():
    from omegaconf import OmegaConf

    configs = ROOT / "configs/rl"
    formal, smoke, long = [OmegaConf.load(configs / name) for name in
                           ("formal.yaml", "smoke.yaml", "smoke16k.yaml")]
    effective = OmegaConf.merge(formal, smoke, long)
    assert effective.algorithm == formal.algorithm
    assert effective.data.max_prompt_length == formal.data.max_prompt_length
    assert effective.data.max_response_length == formal.data.max_response_length
    actor = effective.actor_rollout_ref.actor
    rollout = effective.actor_rollout_ref.rollout
    assert actor.strategy == "fsdp2"
    assert not actor.use_torch_compile
    assert actor.fsdp_config.reshard_after_forward
    assert actor.fsdp_config.param_offload and actor.fsdp_config.optimizer_offload
    assert not actor.use_dynamic_bsz and actor.ppo_micro_batch_size_per_gpu == 1
    assert not rollout.log_prob_use_dynamic_bsz and rollout.log_prob_micro_batch_size_per_gpu == 1
    assert rollout.calculate_log_probs and rollout.n == 4
    assert rollout.multi_turn == formal.actor_rollout_ref.rollout.multi_turn
    assert rollout.max_model_len == 16384
    assert rollout.gpu_memory_utilization == 0.50
    assert effective.actor_rollout_ref.model == formal.actor_rollout_ref.model
    assert effective.trainer.n_gpus_per_node == 2
    assert effective.trainer.total_training_steps == 2
    assert effective.trainer.sql_flywheel_defaults.round_steps == 1
    assert effective.trainer.sql_flywheel_defaults.rounds == 2
    assert effective.trainer.sql_flywheel_defaults.api_requests == 0
    assert smoke.trainer.n_gpus_per_node == 1
    assert smoke.actor_rollout_ref.rollout.max_model_len == 2560


@pytest.mark.mock
@pytest.mark.parametrize("width", [0, 16, True, 1, 4])
def test_final_retest_batch_checked_before_launch(monkeypatch, width):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf
    from verl.utils import config
    from sql_agent_rl.rl.runtime.configuration import validate_run

    monkeypatch.setattr(config, "validate_config", lambda *_: None)
    effective = OmegaConf.load(ROOT / "configs/rl/formal.yaml")
    effective.critic = {"enable": False}
    effective.actor_rollout_ref.actor.checkpoint.async_save = False
    effective.trainer.sql_flywheel = effective.trainer.sql_flywheel_defaults
    wheel = effective.trainer.sql_flywheel
    wheel.final_tasks_per_batch = width
    wheel.token_budget = 1000000
    wheel.embedding_model = "local"
    if type(width) is int and width in (1, 4):
        validate_run(effective, "formal")
    else:
        with pytest.raises(ValueError, match="final_tasks_per_batch"):
            validate_run(effective, "formal")
