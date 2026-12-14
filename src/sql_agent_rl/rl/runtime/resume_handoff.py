"""Fail-closed engineering guard for local, checkpoint-bound task-pool handoffs.

Same-pool cursor checks are available independently. The optional trainer hook
restores native actor state without deserializing the old pool cursor.
"""
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
import re

from ...utils.artifact_io import atomic_text, file_sha256


def pool_identity(parquet, registry, *, version, loader_config: Mapping, manifest=None):
    """Hash the exact data, its backend registry and the fixed loader settings."""
    if type(version) is not int or version < 0:
        raise ValueError("invalid pool version")
    config = json.dumps(dict(loader_config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    registry_digest = file_sha256(registry)
    if manifest is not None:
        registry_digest = sha256((registry_digest + file_sha256(manifest)).encode()).hexdigest()
    return {"version": version, "parquet": file_sha256(parquet), "registry": registry_digest,
            "loader": sha256(config.encode()).hexdigest()}


def _identity(value):
    if (not isinstance(value, dict) or set(value) != {"version", "parquet", "registry", "loader"}
            or type(value["version"]) is not int or value["version"] < 0
            or any(not isinstance(value[key], str) or not re.fullmatch("[0-9a-f]{64}", value[key])
                   for key in ("parquet", "registry", "loader"))):
        raise ValueError("invalid pool identity")
    return value


def _capture(path: Path):
    match = re.fullmatch(r"global_step_([1-9][0-9]*)", path.name)
    if not match:
        raise ValueError("expected an explicit local global_step checkpoint")
    step = int(match[1])
    tracker = path.parent / "latest_checkpointed_iteration.txt"
    if not tracker.is_file() or tracker.read_text().strip() != str(step):
        raise ValueError("missing synchronous checkpoint commit marker")
    if not (path / "actor").is_dir() or not (path / "data.pt").is_file():
        raise ValueError("incomplete checkpoint")
    return {"step": step, "checkpoint_path": str(path.resolve(strict=True)),
            "cursor_sha256": file_sha256(path / "data.pt")}


def _write_once(path, data):
    # Atomic create without replacing an earlier plan, or mutating data.pt.
    with atomic_text(path, overwrite=False) as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def capture_saved_pool(path: Path, checkpoint: Path, pool):
    """Record the trusted pool identity when a completed local checkpoint is saved."""
    record = {"schema": 1, "checkpoint": _capture(checkpoint), "pool": _identity(pool)}
    _write_once(path, record)


def _saved_pool(path, checkpoint):
    content = path.read_bytes()
    record = json.loads(content)
    saved = _capture(checkpoint)
    if record["schema"] != 1 or record["checkpoint"] != saved:
        raise ValueError("saved pool declaration does not bind to this checkpoint")
    return saved, _identity(record["pool"]), sha256(content).hexdigest()


def _policy(old, target, mode):
    if mode == "same":
        if old != target:
            raise ValueError("same-pool resume cannot accept a changed pool or loader")
    elif mode == "next":
        if target["version"] != old["version"] + 1:
            raise ValueError("next-pool resume requires exactly the next pool version")
        if (old["parquet"], old["registry"]) == (target["parquet"], target["registry"]):
            raise ValueError("cannot reset the cursor for the same pool bytes")
        if old["loader"] != target["loader"]:
            raise ValueError("changing loader settings requires a separate validated policy")
    else:
        raise ValueError("declare resume mode as same or next")
    return mode


def plan_resume(handoff: Path, checkpoint: Path, *, saved_pool: Path, target_pool, mode):
    """Create an immutable sidecar referencing the committed old pool declaration."""
    saved, old, source_digest = _saved_pool(saved_pool, checkpoint)
    target = _identity(target_pool)
    _write_once(handoff, {"schema": 1, "checkpoint": saved,
                          "mode": _policy(old, target, mode), "record_sha256": source_digest,
                          "target_pool": target})


def validate_handoff(handoff: Path, checkpoint: Path, *, saved_pool: Path, target_pool):
    """Return the validated policy and committed step without deserializing the cursor."""
    plan = json.loads(handoff.read_text())
    saved, old, source_digest = _saved_pool(saved_pool, checkpoint)
    target = _identity(target_pool)
    if (plan["schema"] != 1 or plan["checkpoint"] != saved
            or plan["record_sha256"] != source_digest or plan["target_pool"] != target):
        raise ValueError("resume checkpoint or pool fingerprint mismatch")
    return _policy(old, target, plan["mode"]), saved["step"]


def resume_cursor(handoff: Path, checkpoint: Path, *, saved_pool: Path, target_pool, loader):
    """Apply only cursor policy to a fresh loader; caller retains native model resume."""
    mode, _ = validate_handoff(handoff, checkpoint, saved_pool=saved_pool, target_pool=target_pool)
    if mode == "same":
        # Keep the loader restricted even for the local, digest-checked checkpoint.
        from torch import load
        state = load(checkpoint / "data.pt", map_location="cpu", weights_only=True)
        loader.load_state_dict(state)
        return "restored_same_pool_cursor"
    return "fresh_next_pool_cursor"


def trainer_pool_identity(config, *, version):
    """Bind the local files and effective data config used by the pinned trainer."""
    from omegaconf import OmegaConf

    data = OmegaConf.to_container(config.data, resolve=True)
    train = data.pop("train_files")
    if isinstance(train, str):
        train = [train]
    if not isinstance(train, list) or len(train) != 1:
        raise ValueError("next-pool resume requires one local training parquet")
    data.pop("val_files", None)
    data.pop("cache_dir", None)
    from ..flywheel.pool import agent_binding

    manifest, _ = agent_binding(config)
    registry = Path(config.actor_rollout_ref.rollout.agent.agent_loop_config_path).resolve(strict=True)
    parquet = Path(train[0]).resolve(strict=True)
    identity = pool_identity(parquet, registry, version=version, loader_config=data, manifest=manifest)
    if json.loads(manifest.read_text())["parquet_sha256"] != identity["parquet"]:
        raise ValueError("RL pool parquet digest mismatch")
    return identity


def load_next_pool_checkpoint(trainer, handoff):
    """Restore the native actor state while leaving the new loader untouched."""
    config = trainer.config.trainer
    if (config.resume_mode != "resume_path" or not config.resume_from_path
            or config.default_hdfs_dir is not None or config.del_local_ckpt_after_load
            or trainer.use_critic):
        raise ValueError("next-pool resume requires an explicit, preserved local actor-only checkpoint")
    checkpoint = Path(config.resume_from_path).resolve(strict=True)
    mode, step = validate_handoff(
        Path(handoff.plan), checkpoint, saved_pool=Path(handoff.saved_pool),
        target_pool=trainer_pool_identity(trainer.config, version=handoff.target_version),
    )
    if mode != "next" or step >= trainer.total_training_steps:
        raise ValueError("next-pool resume requires the next pool and a remaining training step")
    trainer.actor_rollout_wg.load_checkpoint(str(checkpoint / "actor"), del_local_after_load=False)
    trainer.global_steps = step
