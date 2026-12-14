from pathlib import Path

import pytest

from sql_agent_rl.rl.runtime.resume_handoff import capture_saved_pool, plan_resume, pool_identity, resume_cursor


def fixture(tmp_path):
    checkpoint = tmp_path / "global_step_7"
    (checkpoint / "actor").mkdir(parents=True)
    cursor = checkpoint / "data.pt"
    cursor.write_bytes(b"test cursor")
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("7\n")
    parquet, registry = tmp_path / "pool.parquet", tmp_path / "registry.json"
    for key in (parquet, registry):
        key.write_text("v4")
    conf = {"batch_size": 2, "shuffle": False}
    old = pool_identity(parquet, registry, version=4, loader_config=conf)
    parquet.write_text("v5")
    new = pool_identity(parquet, registry, version=5, loader_config=conf)
    return checkpoint, old, new


def test_checkpoint_old_pool_record_immutable(tmp_path):
    checkpoint, old, _ = fixture(tmp_path)
    path = tmp_path / "from.json"
    capture_saved_pool(path, checkpoint, old)
    first = path.read_bytes()
    with pytest.raises(FileExistsError):
        capture_saved_pool(path, checkpoint, old)
    assert path.read_bytes() == first


def test_same_mode_rejects_changed_identity_and_next_requires_explicit_change(tmp_path):
    checkpoint, old, new = fixture(tmp_path)
    path, plan = tmp_path / "from.json", tmp_path / "plan.json"
    capture_saved_pool(path, checkpoint, old)
    with pytest.raises(ValueError, match="same-pool"):
        plan_resume(plan, checkpoint, saved_pool=path, target_pool=new, mode="same")
    with pytest.raises(ValueError, match="next pool version"):
        plan_resume(plan, checkpoint, saved_pool=path, target_pool=old, mode="next")
    with pytest.raises(ValueError, match="same pool bytes"):
        plan_resume(plan, checkpoint, saved_pool=path, target_pool={**old, "version": 5}, mode="next")
    with pytest.raises(ValueError, match="loader settings"):
        plan_resume(plan, checkpoint, saved_pool=path, target_pool={**new, "loader": "c" * 64},
                    mode="next")
    assert not plan.exists()


def test_next_mode_does_not_load_old_cursor_and_decline_tampering(tmp_path):
    checkpoint, old, new = fixture(tmp_path)
    path, plan = tmp_path / "from.json", tmp_path / "plan.json"
    capture_saved_pool(path, checkpoint, old)
    plan_resume(plan, checkpoint, saved_pool=path, target_pool=new, mode="next")

    class Loader:
        def load_state_dict(self, _):
            raise AssertionError("must not deserialize the old cursor")

    loader = Loader()
    assert resume_cursor(plan, checkpoint, saved_pool=path, target_pool=new,
                         loader=loader) == "fresh_next_pool_cursor"
    with pytest.raises(ValueError, match="pool fingerprint mismatch"):
        resume_cursor(plan, checkpoint, saved_pool=path, target_pool=old, loader=loader)
    (checkpoint / "data.pt").write_bytes(b"different cursor")
    with pytest.raises(ValueError, match="does not bind"):
        resume_cursor(plan, checkpoint, saved_pool=path, target_pool=new, loader=loader)


def test_checkpoint_path_and_sync_marker_both_required(tmp_path):
    checkpoint, old, _ = fixture(tmp_path)
    record = tmp_path / "from.json"
    key = tmp_path / "latest_checkpointed_iteration.txt"
    key.write_text("6\n")
    with pytest.raises(ValueError, match="commit marker"):
        capture_saved_pool(record, checkpoint, old)
    key.write_text("7\n")
    (checkpoint / "actor").rmdir()
    with pytest.raises(ValueError, match="incomplete"):
        capture_saved_pool(record, checkpoint, old)
    assert not record.exists()


@pytest.mark.integration
@pytest.mark.mock
def test_native_resume_and_next_pool_cursor(tmp_path, dapo_trainer):
    import json
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    import torch
    from sql_agent_rl.rl.flywheel.pool import AGENT_NAME, file_sha256
    from sql_agent_rl.rl.runtime.resume_handoff import trainer_pool_identity

    checkpoint, _, _ = fixture(tmp_path)

    def config_for(name):
        folder = tmp_path / name
        folder.mkdir()
        parquet = folder / "tasks.parquet"
        manifest, agent = folder / "manifest.json", folder / "agent.yaml"
        parquet.write_text(name)
        manifest.write_text(json.dumps({"parquet_sha256": file_sha256(parquet)}))
        agent.write_text(json.dumps([{
            "name": AGENT_NAME, "_target_": "sql_agent_rl.rl.verl_agent.SQLAgentLoop",
            "manifest": str(manifest), "environment_config": str(Path("configs/environment.toml").resolve()),
        }]))
        return OmegaConf.create({
            "data": {"train_files": [str(parquet)], "gen_batch_size": 1, "shuffle": False},
            "actor_rollout_ref": {"rollout": {"agent": {
                "default_agent_loop": AGENT_NAME, "agent_loop_config_path": str(agent),
            }}},
            "trainer": {"resume_mode": "resume_path", "resume_from_path": str(checkpoint),
                        "default_hdfs_dir": None, "default_local_dir": str(tmp_path),
                        "del_local_ckpt_after_load": False},
        }), manifest

    previous, _ = config_for("old")
    target, manifest = config_for("new")
    cursor = {"position": 3}
    torch.save(cursor, checkpoint / "data.pt")
    record, plan = tmp_path / "saved.json", tmp_path / "handoff.json"
    capture_saved_pool(record, checkpoint, trainer_pool_identity(previous, version=4))
    plan_resume(plan, checkpoint, saved_pool=record, target_pool=trainer_pool_identity(target, version=5), mode="next")

    class Loader(list):
        def load_state_dict(self, state):
            cursors.append(state)

    restored, cursors = [], []
    trainer = dapo_trainer.__new__(dapo_trainer)
    trainer.config, trainer.use_critic, trainer.total_training_steps = previous, False, 8
    trainer.train_dataloader = Loader(range(4))
    trainer.actor_rollout_wg = SimpleNamespace(load_checkpoint=lambda *a, **kw: restored.append((a, kw)))
    trainer._load_checkpoint()
    assert trainer.global_steps == 7
    assert cursors == [cursor]
    actor_call = ((str(checkpoint / "actor"),), {"del_local_after_load": False})
    assert restored == [actor_call]

    trainer.config = target
    target.trainer.sql_next_pool = {"plan": str(plan), "saved_pool": str(record), "target_version": 5}
    trainer.global_steps = 0
    trainer._load_checkpoint()
    assert trainer.global_steps == 7
    assert restored == [actor_call, actor_call]
    assert cursors == [cursor]
    # Changing the worker's manifest, even without changing the parquet, invalidates the plan.
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="pool fingerprint mismatch"):
        trainer._load_checkpoint()
    assert len(restored) == 2
