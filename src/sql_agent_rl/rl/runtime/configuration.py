"""Validate local model snapshots and effective SQL DAPO configuration."""

import json
from pathlib import Path


def validate_merged_snapshot(root: Path, *, allow_linked_base=False) -> int:
    """Read headers and index only; require all shards of a standalone snapshot."""
    from safetensors import safe_open

    if (root / "adapter_config.json").exists():
        raise ValueError("the DAPO base must be a standalone merge, not a PEFT adapter")
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "qwen3_5" or not (root / "tokenizer.json").is_file():
        raise ValueError("the DAPO base must include Qwen3.5 model and tokenizer assets")
    index = json.loads((root / "model.safetensors.index.json").read_text()).get("weight_map", {})
    if not index or any("lora_" in name for name in index):
        raise ValueError("the base index must contain standalone model weights only")
    total = 0
    expected = {}
    for key, name in index.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("unexpected standalone model shard path")
        expected.setdefault(name, set()).add(key)
    actual_shards = {path.name for path in root.glob("*.safetensors")}
    if actual_shards != expected.keys():
        raise ValueError("standalone model shards do not match the declared index")
    for name, keys in expected.items():
        path = root / name
        if path.is_symlink() and not allow_linked_base:
            raise ValueError("provide a standalone local merge, not linked weight shards")
        with safe_open(path, framework="np") as shard:
            if set(shard.keys()) != keys:
                raise ValueError("model index does not match shard headers")
        total += path.stat().st_size
    return total


def validate_run(config, profile):
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    validate_config(config, need_reference_policy(config), need_critic(config))
    trainer, algorithm, actor = config.trainer, config.algorithm, config.actor_rollout_ref.actor
    if (trainer.nnodes != 1 or trainer.use_v1 or trainer.save_freq <= 0 or actor.checkpoint.async_save
            or config.data.train_batch_size != actor.ppo_mini_batch_size or actor.ppo_epochs != 1
            or config.actor_rollout_ref.rollout.n < 2
            or algorithm.filter_groups.metric != "acc" or not algorithm.filter_groups.enable
            or algorithm.filter_groups.max_num_gen_batches < 1 or trainer.val_before_train or trainer.test_freq > 0):
        raise ValueError("expected single-node SQL DAPO with one actor update per successful step")
    wheel = trainer.sql_flywheel
    assessment_only = trainer.get("sql_assessment_only", False)
    if assessment_only and (wheel is None or trainer.resume_mode != "disable"
                            or wheel.api_requests or wheel.embedding_model):
        raise ValueError("assessment requires fresh SFT weights and no synthesis or embedding retrieval")
    if wheel is not None:
        width = wheel.get("final_tasks_per_batch", 1)
        if type(width) is not int or not 1 <= width <= 4:
            raise ValueError("final_tasks_per_batch must be 1..4")
        if config.actor_rollout_ref.rollout.agent.num_workers != 1:
            raise ValueError("online batches require a single agent dispatch worker")
        if wheel.token_budget <= wheel.final_token_reserve or wheel.final_token_reserve < 0:
            raise ValueError("provide a finite student token budget and final retest reserve")
        if profile == "formal" and not assessment_only and (wheel.round_steps != 100 or not wheel.embedding_model):
            raise ValueError("formal flywheel requires 100-step rounds and a local embedding snapshot")


def rollout_environment_config(config, prompt, response, turns, tool_tokens):
    """Apply identical interaction limits for training and external assessment."""
    limits = config["interaction"]
    for key, limit in zip(
        ("max_prompt_tokens", "max_response_tokens", "max_assistant_turns", "max_tool_response_tokens"),
        (prompt, response, turns, tool_tokens), strict=True,
    ):
        limits[key] = min(limits[key], limit)
    for key in ("max_regular_turn_tokens", "max_final_turn_tokens"):
        limits[key] = min(limits[key], limits["max_response_tokens"] // 4)
    config["execution"]["environment_retries"] = 0
    return config
