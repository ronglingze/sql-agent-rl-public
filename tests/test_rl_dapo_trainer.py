import json
from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = [pytest.mark.integration, pytest.mark.mock]


@pytest.fixture
def loop(dapo_trainer, monkeypatch, tmp_path):
    import torch
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.utils import tracking
    from dapo import dapo_ray_trainer

    trainer = dapo_trainer.__new__(dapo_trainer)
    trainer.config = OmegaConf.create({
        "algorithm": {
            "adv_estimator": "grpo", "use_kl_in_reward": False, "gamma": 1.0, "lam": 1.0,
            "filter_groups": {"enable": True, "metric": "acc", "max_num_gen_batches": 3},
        },
        "actor_rollout_ref": {
            "actor": {"loss_agg_mode": "token-mean", "loss_scale_factor": None},
            "rollout": {"n": 2, "temperature": 1.0},
        },
        "data": {"train_batch_size": 1},
        "global_profiler": {"steps": [], "profile_continuous_steps": False},
        "trainer": {
            "project_name": "test-dapo", "experiment_name": "cpu", "logger": ["console"],
            "resume_mode": "disable", "val_before_train": False, "total_epochs": 1,
            "balance_batch": False, "critic_warmup": 0, "save_freq": 1, "test_freq": -1,
            "esi_redundant_time": 0, "default_local_dir": str(tmp_path),
            "sql_boundary_metrics_file": str(tmp_path / "boundary"),
            "sql_group_metrics_file": str(tmp_path / "groups"),
        },
    })
    trainer.total_training_steps = 20
    trainer.use_critic = trainer.use_rm = trainer.use_reference_policy = False
    trainer.actor_rollout_wg = SimpleNamespace()
    trainer.checkpoint_manager = SimpleNamespace(update_weights=lambda: None, sleep_replicas=lambda: None)
    trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 1)
    trainer._compute_old_log_prob = lambda batch: (
        DataProto.from_dict(tensors={"entropys": torch.ones_like(batch.batch["responses"], dtype=torch.float)}),
        0.0,
    )
    monkeypatch.setattr(tracking, "Tracking", lambda **_: SimpleNamespace(log=lambda **_: None))
    for name in ("compute_data_metrics", "compute_timing_metrics", "compute_throughout_metrics"):
        monkeypatch.setattr(dapo_ray_trainer, name, lambda **_: {})

    def feed(rewards):
        samples = iter(rewards)
        trainer.train_dataloader = [
            {"prompts": torch.ones(1, 1), "extra_info": np.array([{"task_id": f"bird-train-{i}"}], dtype=object)}
            for i in range(len(rewards))
        ]

        def generate(_):
            acc = next(samples)
            if isinstance(acc, Exception):
                raise acc
            return DataProto.from_dict(
                tensors={
                    "responses": torch.ones(2, 3),
                    "attention_mask": torch.ones(2, 4),
                    "response_mask": torch.tensor([[1, 0, 1], [1, 0, 1]]),
                    "rm_scores": torch.tensor([[0., 0., acc[0]], [0., 0., acc[1]]]),
                },
                non_tensors={
                    "acc": np.array(acc),
                    "sql_status": np.array(["submitted"] * 2),
                    "sql_last_generation_at_cap": np.array([False, True], dtype=object),
                    "sql_failure_clause": np.array(["Where"] * 2),
                },
                meta_info={
                    "timing": {},
                    "reward_extra_keys": ["acc", "sql_status", "sql_last_generation_at_cap", "sql_failure_clause"],
                },
            )

        trainer.async_rollout_manager = SimpleNamespace(generate_sequences=generate)

    return trainer, feed


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_response_mask_is_preserved_and_native_fallback_is_used(loop):
    import torch
    from verl import DataProto

    trainer, _ = loop
    tensors = {"responses": torch.ones(1, 4), "attention_mask": torch.tensor([[1, 1, 1, 1, 0]])}
    for mask in (None, torch.tensor([[1, 0, 1, 0]])):
        data = {**tensors, "response_mask": mask} if mask is not None else tensors
        batch = DataProto.from_dict(tensors=data)
        output = trainer.compute_kl_related_metrics(batch, {}, {})
        assert output.batch["response_mask"].tolist() == ([[1, 1, 1, 0]] if mask is None else mask.tolist())


@pytest.mark.parametrize("actor_fails", [False, True])
def test_filter_diagnostics_and_actual_actor_checkpoint_order(loop, tmp_path, actor_fails):
    trainer, feed = loop
    feed([(0, 0), (1, 1), (1, 0)])
    trainer.config.trainer.sql_round_boundary = {
        "successful_limit": 1, "skip_limit": 5, "event_file": str(tmp_path / "round"),
    }

    def actor(batch):
        assert [info["task_id"] for info in batch.non_tensor_batch["extra_info"]] == ["bird-train-2"] * 2
        advantages = batch.batch["advantages"]
        assert advantages[:, 1].tolist() == [0.0, 0.0]
        assert advantages[0, 2] > 0 > advantages[1, 2]
        assert [row["event"] for row in rows(tmp_path / "boundary")] == ["prefilter"] * 3
        if actor_fails:
            raise RuntimeError("actor failed")
        return SimpleNamespace(meta_info={"metrics": {"actor/grad_norm": [1.0]}})

    def save():
        assert rows(tmp_path / "boundary")[-1]["event"] == "actor_returned"
        checkpoint = tmp_path / "global_step_1"
        (checkpoint / "actor").mkdir(parents=True)
        (checkpoint / "data.pt").touch()
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")

    trainer._update_actor = actor
    trainer._save_checkpoint = save
    if actor_fails:
        with pytest.raises(RuntimeError, match="actor failed"):
            trainer.fit()
        assert [row["event"] for row in rows(tmp_path / "boundary")] == ["prefilter"] * 3
        assert not rows(tmp_path / "round")
    else:
        trainer.fit()
        events = rows(tmp_path / "boundary")
        assert [row["event"] for row in events] == ["prefilter"] * 3 + ["actor_returned", "checkpoint_returned"]
        assert events[-2]["groups"][0]["uid"] == events[2]["groups"][0]["uid"]
        assert events[-1]["tracker_matches"] and events[-1]["dataloader_state"]
        assert rows(tmp_path / "round") == [{
            "event": "accepted_iteration", "last_completed_step": 1, "successful_iterations": 1,
            "consecutive_skips": 0, "generation_batches": 3, "end_reason": "successful_iteration_limit",
        }]
    groups = [row["groups"][0] for row in rows(tmp_path / "groups")]
    assert [group["acc"] for group in groups] == [[0, 0], [1, 1], [1, 0]]
    assert [group["kept"] for group in groups] == [False, False, True]
    assert groups[2]["failure_clauses"] == {"Where": 1}
    assert groups[2]["outcomes"] == [
        {"status": "submitted", "last_generation_at_cap": False, "acc": 1, "count": 1},
        {"status": "submitted", "last_generation_at_cap": True, "acc": 0, "count": 1},
    ]


@pytest.mark.parametrize("scenario", ["round", "native", "infrastructure"])
def test_sampling_cap_keeps_pending_step_and_drops_partial_groups(loop, tmp_path, scenario):
    trainer, feed = loop
    event_file = tmp_path / "round"
    trainer.config.data.train_batch_size = 2
    trainer.config.trainer.sql_group_metrics_file = None
    if scenario != "native":
        trainer.config.trainer.sql_round_boundary = {
            "successful_limit": 100, "skip_limit": 5, "event_file": str(event_file),
        }
    if scenario == "infrastructure":
        feed([TimeoutError("worker unavailable"), (0, 0)])
        with pytest.raises(TimeoutError, match="worker unavailable"):
            trainer.fit()
        assert not rows(event_file)
    elif scenario == "native":
        feed([(1, 0), (0, 0), (0, 0)])
        with pytest.raises(ValueError, match="Generated too many"):
            trainer.fit()
        assert not event_file.exists()
    else:
        # Carrying the one mixed group beyond a failed attempt would reach the actor.
        feed([(1, 0), (0, 0), (0, 0)] * 5)
        trainer.fit()
        events = rows(event_file)
        assert len(events) == 5 and {x["last_completed_step"] for x in events} == {0}
        assert [x["generation_batches"] for x in events] == [3, 6, 9, 12, 15]
        assert events[-1]["end_reason"] == "insufficient_groups_limit"
        assert trainer.global_steps == 1 and trainer.gen_steps == 15
    assert not list(tmp_path.glob("global_step_*"))
    assert not (tmp_path / "groups").exists()
