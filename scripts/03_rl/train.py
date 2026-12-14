#!/usr/bin/env python3
"""Compose and run the pinned SQL DAPO recipe."""
import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from sql_agent_rl.config import load_config
from sql_agent_rl.rl.flywheel.pool import agent_binding, file_sha256, load_pool
from sql_agent_rl.rl.runtime.configuration import validate_merged_snapshot, validate_run
from sql_agent_rl.rl.runtime.resume_handoff import capture_saved_pool, plan_resume, trainer_pool_identity

ROOT = Path(__file__).resolve().parents[2]
EMBEDDING_SHA256 = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"


def _require_host_memory(minimum_gib, meminfo=Path("/proc/meminfo")):
    """Optional Linux host preflight, independent of the CUDA memory check."""
    if not math.isfinite(minimum_gib) or minimum_gib <= 0:
        raise ValueError("--host-free-gib must be a finite positive number")
    for line in meminfo.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "MemAvailable:" and fields[2] == "kB":
            available = int(fields[1]) / (1024 * 1024)
            if available < minimum_gib:
                raise ValueError(f"host RAM: {available:.1f} GiB available, need {minimum_gib:g} GiB; "
                                 "no RL process started")
            return
    raise ValueError("cannot read host MemAvailable from /proc/meminfo")


def _gpu_uuids(selection, count, shared_free_gib=None):
    if not selection or len(selection.split(",")) != count:
        raise ValueError("select exactly trainer.n_gpus_per_node GPUs via CUDA_VISIBLE_DEVICES")
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    available = {}
    for line in inventory.splitlines():
        ordinal, uuid, free, total = [field.strip() for field in line.split(",")]
        required = shared_free_gib * 1024 if shared_free_gib is not None else 0.95 * int(total)
        if int(free) >= required:
            available[ordinal] = available[uuid] = uuid
    active = set(subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True,
    ).splitlines())
    devices = [available.get(device) for device in selection.split(",")]
    if None in devices or len(set(devices)) != count:
        raise ValueError("selected GPUs must be distinct and have the requested free memory")
    if shared_free_gib is None and active.intersection(devices):
        raise ValueError("selected GPUs already have active compute processes")
    return ",".join(devices)


def _configure_resume(config, checkpoint, previous_config, output, weights):
    from omegaconf import OmegaConf

    world_size = config.trainer.n_gpus_per_node
    for rank in range(world_size):
        for part in ("model", "optim", "extra_state"):
            name = f"{part}_world_size_{world_size}_rank_{rank}.pt"
            if not (checkpoint / "actor" / name).is_file():
                raise ValueError("resume requires all native FSDP2 shards from the same world size")
    if not (checkpoint / "data.pt").is_file():
        raise ValueError("checkpoint is missing its committed dataloader state")
    old_path = previous_config or checkpoint.parent.parent / "resolved.yaml"
    if not old_path.is_file() and previous_config is None:
        return
    old = OmegaConf.load(old_path)
    versions = old_path.with_name("revisions.json")
    saved_weights = json.loads(versions.read_text()).get("model_shards_sha256") if versions.is_file() else None
    if saved_weights is not None:
        if saved_weights != weights:
            raise ValueError("checkpoint adapters require the original merged SFT weights")
    elif Path(old.actor_rollout_ref.model.path).resolve() != Path(config.actor_rollout_ref.model.path).resolve():
        raise ValueError("legacy checkpoint requires its original merged SFT model path")
    handoff = old.trainer.get("sql_next_pool")
    version = handoff.target_version if handoff is not None else 0
    old_pool = trainer_pool_identity(old, version=version)
    current = trainer_pool_identity(config, version=version)
    if old_pool == current:
        if previous_config is not None:
            raise ValueError("the target pool is identical to the checkpoint pool")
        return
    if previous_config is None or config.trainer.sql_flywheel is not None:
        raise ValueError("changed baseline task pool requires --next-pool-from and the previous resolved config")
    record, plan = output / "checkpoint-pool.json", output / "next-pool.json"
    capture_saved_pool(record, checkpoint, old_pool)
    plan_resume(plan, checkpoint, saved_pool=record, target_pool=current | {"version": version + 1}, mode="next")
    config.trainer.sql_next_pool = {"plan": str(plan), "saved_pool": str(record), "target_version": version + 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("formal", "smoke", "smoke16k"), required=True)
    for name in ("pool", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--next-pool-from", type=Path, help="Previous resolved YAML for an explicit pool switch")
    parser.add_argument("--finestep", action="store_true")
    parser.add_argument("--flywheel", action="store_true")
    parser.add_argument("--wheel-state", type=Path)
    parser.add_argument("--retrieval-deps", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--weight-probe", action="store_true")
    parser.add_argument("--host-free-gib", type=float,
                        help="Abort before launch if Linux available host RAM is below this threshold")
    parser.add_argument("--shared-free-gib", type=float,
                        help="Explicitly permit sharing GPUs with at least this many GiB free")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()

    def check_host():
        if args.host_free_gib is not None and not args.dry_run:
            try:
                _require_host_memory(args.host_free_gib)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))

    check_host()
    pool = args.pool.resolve(strict=True)
    model = args.model.resolve(strict=True)
    output = args.output.resolve()
    tasks, _ = load_pool(pool / "manifest.json")
    validate_merged_snapshot(model)
    import verl
    from omegaconf import OmegaConf

    checkout = Path(verl.__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    pin = load_config(ROOT / "src/sql_agent_rl/revisions.toml")["rl"]["verl_commit"]
    if revision != pin or subprocess.check_output(
        ["git", "-C", checkout, "status", "--porcelain", "--", "verl"], text=True
    ).strip():
        parser.error("install and use the clean pinned veRL checkout")

    output.mkdir(mode=0o700)
    recipe = ROOT / "third_party/verl-recipe"
    entry = [sys.executable, "-m", "sql_agent_rl.rl.dapo_entry", str(recipe)]
    command = [*entry, "--config-path", str(output), "--config-name", "profile"]
    parquet = json.dumps([str(pool / "tasks.parquet")])
    command.extend([
        "actor_rollout_ref.model.path=" + json.dumps(str(model)),
        "actor_rollout_ref.rollout.agent.agent_loop_config_path=" + json.dumps(str(pool / "agent.yaml")),
        f"data.train_files={parquet}", f"data.val_files={parquet}",
        "++data.cache_dir=" + json.dumps(str(output / "dataset-cache")),
        "trainer.default_local_dir=" + json.dumps(str(output / "checkpoints")),
        "+trainer.sql_group_metrics_file=" + json.dumps(str(output / "groups.jsonl")),
        "+trainer.sql_boundary_metrics_file=" + json.dumps(str(output / "updates.jsonl")),
    ])
    if args.next_pool_from and (not args.resume or args.flywheel):
        parser.error("--next-pool-from requires a checkpoint and the fixed-pool training path")
    if args.resume:
        command.extend(["trainer.resume_mode=resume_path",
                        "trainer.resume_from_path=" + json.dumps(str(args.resume.resolve(strict=True)))])
    if args.finestep:
        command.append("algorithm.adv_estimator=finestep")
    if args.weight_probe:
        command.append("+trainer.sql_weight_probe=" + json.dumps(str(output / "weight-sync.json")))
    if args.wheel_state and not args.flywheel:
        parser.error("--wheel-state requires --flywheel")
    if args.flywheel:
        state = args.wheel_state.resolve() if args.wheel_state else output / "flywheel"
        command.append("trainer.sql_flywheel.directory=" + json.dumps(str(state)))
    command.extend(args.overrides)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(recipe), str(ROOT / "src"))),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled")
    env.pop("RAY_ADDRESS", None)
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="")
    base = subprocess.check_output(
        [*entry, "--cfg", "job", f"hydra.searchpath=[file://{checkout / 'verl/trainer/config'}]"],
        env=cpu_env, cwd=ROOT, text=True,
    )
    settings = [OmegaConf.create(base), OmegaConf.load(ROOT / "configs/rl/formal.yaml")]
    if args.profile in ("smoke", "smoke16k"):
        settings.append(OmegaConf.load(ROOT / "configs/rl/smoke.yaml"))
    if args.profile == "smoke16k":
        settings.append(OmegaConf.load(ROOT / "configs/rl/smoke16k.yaml"))
    profile = OmegaConf.merge(*settings)
    defaults = profile.trainer.pop("sql_flywheel_defaults")
    if args.flywheel:
        profile.trainer.sql_flywheel = OmegaConf.merge(defaults, {"directory": None})
    OmegaConf.save(profile, output / "profile.yaml")
    config = output / "resolved.yaml"
    with config.open("x") as stream:
        subprocess.run([*command, "--cfg", "job", "--resolve"], env=cpu_env,
                       cwd=output, stdout=stream, check=True)
    resolved = OmegaConf.load(config)
    if resolved.trainer.get("sql_assessment_only", False):
        parser.error("use assess.py for the independent difficulty assessment")
    validate_run(resolved, args.profile)
    manifest, environment = agent_binding(resolved)
    if Path(resolved.actor_rollout_ref.model.path).resolve() != model or manifest != pool / "manifest.json":
        parser.error("use --model and --pool to set the actual training inputs")
    weights = {path.name: file_sha256(path) for path in sorted(model.glob("*.safetensors"))}
    resolved.trainer.sql_base_weights = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    if args.resume:
        _configure_resume(resolved, args.resume.resolve(strict=True), args.next_pool_from, output, weights)
    OmegaConf.save(resolved, config)
    wheel = resolved.trainer.sql_flywheel
    if wheel is not None:
        if wheel.synthesis_backend not in {"self", "teacher", "none"}:
            parser.error("synthesis_backend must be self, teacher or none")
        if type(wheel.api_requests) is not int or wheel.api_requests < 0:
            parser.error("api_requests must be a nonnegative integer")
        if (wheel.synthesis_backend == "teacher") != (wheel.api_requests > 0):
            parser.error("only the explicit teacher backend requires a positive api_requests budget")
        if wheel.synthesis_backend == "self" and (
            type(wheel.synthesis_max_tokens) is not int or wheel.synthesis_max_tokens < 1
            or type(wheel.synthesis_round_tokens) is not int
            or wheel.synthesis_round_tokens < 4 * wheel.synthesis_max_tokens
        ):
            parser.error("self synthesis needs positive max tokens and a round budget for four calls")
    extra_paths = ()
    if args.retrieval_deps:
        extra_paths = (str(args.retrieval_deps.resolve(strict=True)),)
    if wheel and wheel.embedding_model:
        from importlib.util import find_spec

        sys.path.extend(extra_paths)
        if find_spec("faiss") is None:
            parser.error("the configured embedding retrieval requires the pinned FAISS wheel")
        model_directory = Path(wheel.embedding_model)
        embedding_weights = model_directory / "model.safetensors"
        if not embedding_weights.is_file() or file_sha256(embedding_weights) != EMBEDDING_SHA256:
            parser.error("provide the pinned local Qwen3-Embedding-0.6B snapshot")
    if not args.dry_run and len(tasks) < resolved.data.gen_batch_size:
        parser.error("training pool is smaller than the configured generation batch")
    source = output / "source"
    for relative in ("src", "third_party/verl-recipe", "configs"):
        shutil.copytree(ROOT / relative, source / relative,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    recipe = source / "third_party/verl-recipe"
    entry[-1] = str(recipe)
    env["PYTHONPATH"] = os.pathsep.join((str(recipe), str(source / "src"), *extra_paths))
    revisions = {"pool_manifest_sha256": file_sha256(manifest),
                 "environment_sha256": file_sha256(environment),
                 "model_index_sha256": file_sha256(model / "model.safetensors.index.json"),
                 "model_shards_sha256": weights,
                 "project": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"],
                                                     text=True).strip(),
                 "verl": revision,
                 "config_sha256": file_sha256(config),
                 "embedding_revision": Path(wheel.embedding_model).name if wheel and wheel.embedding_model else None,
                 "source_dirty": bool(subprocess.check_output(
                     ["git", "-C", ROOT, "status", "--porcelain", "--", "src", "third_party/verl-recipe", "configs"],
                     text=True,
                 ).strip())}
    (output / "revisions.json").write_text(json.dumps(revisions, indent=2) + "\n")
    if args.dry_run:
        print(config)
        return
    if args.shared_free_gib is not None and args.shared_free_gib <= 0:
        parser.error("--shared-free-gib must be positive")
    env["CUDA_VISIBLE_DEVICES"] = _gpu_uuids(
        env.get("CUDA_VISIBLE_DEVICES"), resolved.trainer.n_gpus_per_node, args.shared_free_gib,
    )
    env["SQL_RL_EMBEDDING_CUDA"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0]
    command = [*entry, "--config-path", str(output), "--config-name", "resolved"]
    wheel = resolved.trainer.sql_flywheel
    if wheel is None or not wheel.api_requests:
        env.pop("DEEPSEEK_API_KEY", None)
        command = ["bash", str(ROOT / "scripts/03_rl/local_only.sh"), "--", *command]
    elif not env.get("DEEPSEEK_API_KEY"):
        parser.error("set DEEPSEEK_API_KEY for the explicitly budgeted API stage")
    check_host()
    started = monotonic()
    log_path = output / "train.log"
    print(f"[rl] launching log={log_path}", file=sys.stderr, flush=True)
    with TemporaryDirectory(prefix="sqlray-", dir="/tmp") as ray_dir, log_path.open("x") as log:
        result = subprocess.run(command, env=dict(env, RAY_TMPDIR=ray_dir), cwd=output,
                                stdout=log, stderr=subprocess.STDOUT)
    (output / "train.exit").write_text(f"{result.returncode}\n")
    print(f"[rl] exit={result.returncode} elapsed_s={monotonic() - started:.1f} log={log_path}",
          file=sys.stderr, flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
