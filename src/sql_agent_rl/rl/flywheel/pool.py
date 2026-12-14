"""Build a small, explicitly selected BIRD Train pool for engineering."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from ...utils.artifact_io import atomic_text, file_sha256
from ...utils.split import check_training_task, split_train, FIXED_SPLIT_MANIFEST
from ...environment.agent import initial_messages
from ...environment.bird import Databases, Question, Task, load_tasks
from ...revisions import DEV_DATABASES, TRAIN_SHA256

AGENT_NAME = "bird_train_sql"


@lru_cache(maxsize=4)
def pinned_train_tasks(source: Path):
    if file_sha256(source) != TRAIN_SHA256:
        raise ValueError("RL requires the pinned BIRD Train source")
    partition = split_train(load_tasks(source, "train"), DEV_DATABASES)
    manifest = json.loads(FIXED_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if (manifest["train_file_sha256"] != TRAIN_SHA256
            or set(manifest["reserved_dev_db_ids"]) != DEV_DATABASES
            or manifest["train_db_ids"] != list(partition.train_db_ids)
            or manifest["validation_db_ids"] != list(partition.validation_db_ids)
            or manifest["train_tasks"] != len(partition.train)
            or manifest["validation_tasks"] != len(partition.validation)):
        raise ValueError("RL DB split does not match tracked manifest")
    return {task.question.task_id: task for task in partition.train}


def load_pool(path: Path):
    """Validate the local artifact and resolve Gold from the canonical source only."""
    run = json.loads(path.read_text())
    kind = run.get("kind")
    if kind not in {"bird_train_dapo_smoke", "bird_train_dapo"} or (
        run.get("split"), run.get("train_sha256")
    ) != ("train", TRAIN_SHA256):
        raise ValueError("expected a pinned BIRD Train pool")
    if file_sha256(path.parent / "tasks.parquet") != run["parquet_sha256"]:
        raise ValueError("RL pool parquet digest mismatch")
    source_tasks = pinned_train_tasks(Path(run["train_source"]))
    ids = run["task_ids"]
    if (not ids or (kind == "bird_train_dapo_smoke" and not 4 <= len(ids) <= 10)
            or len(ids) != len(set(ids)) or not set(ids) <= source_tasks.keys()):
        raise ValueError("RL pool tasks must be unique and in the local BIRD Train partition")
    tasks = {key: source_tasks[key] for key in ids}
    databases = Databases(Path(run["databases"]), {task.question.db_id for task in tasks.values()})
    return tasks, databases


def pool_rows(tasks, evaluator, *, max_prompt_tokens=1024, skip_ineligible=False, workers=1,
              on_checked=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("preflight workers must be a positive integer")

    def checked(task):
        preflight = check_training_task(task, evaluator.verifier, evaluator.template,
                                        max_prompt_tokens=max_prompt_tokens)
        # Optional progress callback runs in the worker thread, in completion order.
        if on_checked is not None:
            on_checked(task, preflight)
        return task, preflight

    if workers == 1:
        return _eligible_rows(map(checked, tasks), skip_ineligible)
    # map preserves source order, so filtering, parquet row indices and all
    # downstream fingerprints stay unchanged even when preflights finish out of order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return _eligible_rows(pool.map(checked, tasks), skip_ineligible)


def _eligible_rows(checked, skip_ineligible):
    rows, counts = [], {}
    for task, preflight in checked:
        key = task.question.task_id
        if not preflight.eligible:
            if skip_ineligible:
                continue
            raise ValueError(f"{key} failed SQL RL preflight: {preflight.reason}")
        rows.append({"prompt": initial_messages(task.question), "data_source": "bird_train",
                     "agent_name": AGENT_NAME, "extra_info": {"index": len(rows), "task_id": key}})
        counts[key] = preflight.prompt_tokens
    return rows, counts


def select_tasks(source: Path, task_ids: Sequence[str], excluded: set[str]):
    if not 4 <= len(task_ids) <= 10 or len(task_ids) != len(set(task_ids)):
        raise ValueError("select 4–10 unique explicit BIRD Train IDs")
    if excluded.intersection(task_ids):
        raise ValueError("RL smoke tasks overlap the excluded SFT tasks")
    source_tasks = pinned_train_tasks(source)
    if not set(task_ids) <= source_tasks.keys():
        raise ValueError("tasks must come from the BIRD Train DB training partition")
    return [source_tasks[key] for key in task_ids]


def agent_binding(config):
    """Locate the manifest and environment shared by the driver and SQL workers."""
    import yaml

    agent = config.actor_rollout_ref.rollout.agent
    registry = yaml.safe_load(Path(agent.agent_loop_config_path).read_text())
    entry, = registry
    if agent.default_agent_loop != AGENT_NAME or entry["name"] != AGENT_NAME or entry["_target_"] not in {
        "sql_agent_rl.rl.verl_agent.SQLAgentLoop", "sql_agent_rl.rl.agent.verl_agent.SQLAgentLoop",
    }:
        raise ValueError("expected the SQL AgentLoop registry")
    manifest = Path(entry["manifest"]).resolve(strict=True)
    files = config.data.train_files
    paths = [files] if isinstance(files, str) else list(files)
    if [Path(path).resolve(strict=True) for path in paths] != [manifest.parent / "tasks.parquet"]:
        raise ValueError("training parquet and SQL worker refer to different pools")
    return manifest, Path(entry["environment_config"]).resolve(strict=True)


def _synthetic_path(root, task_id):
    if not re.fullmatch(r"bird-train-(?:synthetic|reserve)-[0-9a-f]{32}", task_id):
        raise ValueError("invalid synthetic task id")
    return root / f"{task_id}.json"


def stage_synthetic_task(root, task):
    path = _synthetic_path(root, task.question.task_id)
    payload = json.dumps(asdict(task), sort_keys=True)
    try:
        with atomic_text(path, overwrite=False) as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_text() != payload:
            raise ValueError("synthetic task ID collision") from None


def read_synthetic_task(root, task_id, databases):
    data = json.loads(_synthetic_path(root, task_id).read_text())
    question = Question(**data["question"])
    if question.task_id != task_id or question.db_id not in databases:
        raise ValueError("synthetic task would escape the trusted Train partition")
    return Task(question, data["gold_sql"])
