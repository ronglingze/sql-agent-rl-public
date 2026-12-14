"""Stage 1: Base rollout, execution scoring and difficulty classification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
from pathlib import Path
import os
from urllib.parse import urlsplit

from ...utils.split import split_train
from .components.rollout import ROLLOUTS_PER_TASK, collect_base
from .components.draw_pool import RolloutPool, MAX_CONCURRENT_ROLLOUTS, validate_endpoint, validate_rollout_concurrency
from ...environment.agent import QwenTemplate, Trajectory, TRAJECTORY_FORMAT_VERSION
from ...environment.bird import Databases, load_tasks
from ...environment.tools import Environment, SYSTEM_PROMPT
from ...environment.verifier import Verdict
from ...evaluation import Evaluation, Evaluator, VLLMCompletions
from ...config import load_config
from ...utils.artifact_io import atomic_json, atomic_write, file_sha256 as digest
from .quality import Candidate
from ...utils.deepseek import ProviderError
from ...utils.progress import Progress, current, task_id as progress_task
from time import monotonic

from ...revisions import BASE_REVISION, DEV_DATABASES, TRAIN_SHA256


def system_prompt_sha256():
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def draw_seed(task_id, draw_id, seed=42):
    return int.from_bytes(hashlib.sha256(
        json.dumps([seed, task_id, draw_id]).encode()
    ).digest()[:4], "big") % (2**31)


def draw_identity(task, index, seed):
    return {"task_id": task.question.task_id, "db_id": task.question.db_id,
                "draw_id": index, "seed": seed}


def read_draw(path, task, index, seed):
    identity = draw_identity(task, index, seed)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["identity"] != identity:
        raise ValueError("checkpoint draw identity differs")
    item = Evaluation(Trajectory.from_dict(saved["trajectory"]),
                      Verdict(saved["reward"], saved["reason"]),
                      tuple(Trajectory.from_dict(t) for t in saved["earlier_attempts"]))
    if (item.trajectory.task_id, item.trajectory.db_id) != (identity["task_id"], identity["db_id"]):
        raise ValueError("checkpoint trajectory identity differs")
    if type(item.verdict.reward) is not int or item.verdict.reward not in (0, 1):
        raise ValueError("checkpoint draw must be scorable")
    return item


def checkpoint_draw(path, task, index, seed, evaluator, generator, *, score_prompt_limit=False,
                    generation_context=None):
    identity = draw_identity(task, index, seed)
    if path.exists():
        return read_draw(path, task, index, seed)
    item = evaluator.evaluate(task, generator, training=True)
    if score_prompt_limit and item.trajectory.status == "prompt_limit" and item.verdict.reward is None:
        item = replace(item, verdict=Verdict(0, "prompt_limit"))
    # Infrastructure failure is logged separately and retried on a resumed run.
    target = path if item.verdict.reward is not None else path.with_suffix(".failed.json")
    record = {"identity": identity, "trajectory": item.trajectory.to_dict(),
              "reward": item.verdict.reward, "reason": item.verdict.reason,
              "earlier_attempts": [t.to_dict() for t in item.earlier_attempts]}
    if generation_context is not None:
        # Diagnostics only: never part of Trajectory or the SFT export.
        record["generation_context"] = generation_context
    atomic_json(target, record)
    return item


def cache_key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def local_generator(endpoint, model, sampling, eos, *, mock=False):
    options = {"mock_transport": True} if mock else {}
    backend = VLLMCompletions(endpoint, model, sampling, eos, **options)
    progress = current.get()
    if progress is None:
        return backend

    def generate(prompt_ids, max_new_tokens, timeout):
        progress.begin_request()
        started = monotonic()
        usage = {}
        try:
            output_ids = backend(prompt_ids, max_new_tokens, timeout)
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(output_ids),
                     "total_tokens": len(prompt_ids) + len(output_ids)}
            return output_ids
        finally:
            progress.end_request(usage, monotonic() - started)

    return generate


def base_generators(task, args, evaluator, sampling, eos):
    task_id = task.question.task_id
    checkpoints = args.output / "draws"
    progress = current.get()

    def generator(index):
        seed = draw_seed(task_id, index)
        return local_generator(args.endpoint,
                               args.model, sampling | {"seed": seed}, eos,
                               mock=getattr(args, "mock_endpoint_for_testing", False))

    def evaluate_draw(index, backend):
        path = checkpoints / (cache_key(task_id, index) + ".json")
        cached = path.exists()
        item = checkpoint_draw(path, task, index, draw_seed(task_id, index), evaluator, backend)
        if progress:
            scope = progress_task.set(task_id)
            try:
                progress.event("sample", draw=f"{index + 1}/{ROLLOUTS_PER_TASK}", outcome=item.verdict.reason,
                               cached=cached)
            finally:
                progress_task.reset(scope)
        return item

    return generator, evaluate_draw


def process_base(task, args, evaluator, sampling, eos, draw_map=map):
    generator, evaluate_draw = base_generators(task, args, evaluator, sampling, eos)
    detail, base = collect_base(task, evaluator, generator, evaluate_draw=evaluate_draw, draw_map=draw_map)
    detail["retryable"] = (detail["preflight"] == "reference_environment_error"
                           or (base is not None and base.valid != len(base.draws)))
    return detail, []


def checkpoint_task(path, task, process):
    """Reuse finished tasks; do not cache infrastructure or pending-audit failures."""
    identity = {"task_id": task.question.task_id, "db_id": task.question.db_id}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["identity"] != identity or saved["detail"].get("retryable") is not False:
            raise ValueError("invalid completed task checkpoint")
        candidates = [Candidate(**row) for row in saved["candidates"]]
        if any((row.task_id, row.db_id) != (identity["task_id"], identity["db_id"])
               for row in candidates):
            raise ValueError("checkpoint candidate identity differs")
        return saved["detail"], candidates
    try:
        detail, candidates = process(task)
    except ProviderError as exc:
        # Do not export partial/unreviewed candidates for a task with a failed Judge.
        detail = identity | {"retryable": True, "reason": "provider_unavailable",
                             "provider_error": str(exc)}
        candidates = []
    if not detail["retryable"]:
        atomic_json(path, {"identity": identity, "detail": detail,
                           "candidates": [asdict(row) for row in candidates]})
    return detail, candidates


def load_train(train_file, split_manifest):
    # Use the recorded complete Dev DB list, not whatever happens to be cached today.
    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    train_hash = digest(train_file)
    if train_hash != TRAIN_SHA256 or manifest["train_file_sha256"] != train_hash:
        raise ValueError("Train file does not match pinned filtered BIRD data and split manifest")
    if set(manifest["reserved_dev_db_ids"]) != DEV_DATABASES:
        raise ValueError("split manifest must reserve all 11 official Dev databases")
    split = split_train(load_tasks(train_file, "train"), set(manifest["reserved_dev_db_ids"]))
    if (list(split.train_db_ids) != manifest["train_db_ids"]
            or list(split.validation_db_ids) != manifest["validation_db_ids"]):
        raise ValueError("DB split does not match manifest")
    return manifest, train_hash, split


def build(args):
    if not 1 <= args.max_concurrent_tasks <= 16 or not 1 <= args.num_tasks <= 6601:
        raise ValueError("max_concurrent_tasks must be 1..16 and num_tasks must be 1..6601")
    max_concurrent_rollouts = validate_rollout_concurrency(getattr(args, "max_concurrent_rollouts", 1))
    validate_endpoint(args.endpoint)
    mock = getattr(args, "mock_endpoint_for_testing", False)
    if mock:
        if (urlsplit(args.endpoint).scheme != "http"
                or urlsplit(args.endpoint).hostname not in {"127.0.0.1", "::1"}
                or getattr(args, "teacher", False) or getattr(args, "judge", False)
                or os.environ.get("SQL_AGENT_API_KEY")):
            raise ValueError("mock testing requires literal loopback HTTP and no external services or API key")
    if getattr(args, "teacher", False) or getattr(args, "judge", False):
        raise ValueError("run Teacher and quality as separate stages")
    if args.num_tasks > 10 and not args.allow_large:
        raise ValueError("more than 10 tasks requires explicit --allow-large")
    if args.model_revision != BASE_REVISION or args.tokenizer.name != BASE_REVISION:
        raise ValueError("use the pinned local base snapshot")
    manifest, train_hash, split = load_train(args.train_file, args.split_manifest)
    if not set(args.db_id).issubset(split.train_db_ids):
        raise ValueError("requested DB is not in Train partition")
    tasks = [t for t in split.train if not args.db_id or t.question.db_id in args.db_id]
    if args.task_id:
        requested = set(args.task_id)
        tasks = [t for t in tasks if t.question.task_id in requested]
        if len(requested) != len(args.task_id) or {t.question.task_id for t in tasks} != requested or len(tasks) > args.num_tasks:
            raise ValueError("task IDs must be unique Train tasks within selected DBs and limit")
    tasks = tasks[:args.num_tasks]
    if not tasks:
        raise ValueError("no Train tasks selected")
    dbs = Databases(args.databases, [t.question.db_id for t in tasks])
    config = load_config(args.config)
    sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    identity = {"format_version": 1, "stage": "base", "purpose": "base_rollouts_only",
                "trajectory_format_version": TRAJECTORY_FORMAT_VERSION,
                "data_split": "train", "generation": "mock" if mock else "real",
                "model": args.model, "model_revision": args.model_revision, "endpoint": args.endpoint,
                "train_sha256": train_hash, "data_revision": manifest["train_revision"],
                "split_sha256": digest(args.split_manifest), "config": config,
                "sampling": sampling, "seed": 42, "draws": ROLLOUTS_PER_TASK,
                "system_prompt_sha256": system_prompt_sha256(),
                "judge_enabled": False, "teacher_enabled": False,
                "task_ids": [t.question.task_id for t in tasks],
                "database_sha256": {db: digest(dbs.path(db)) for db in sorted({t.question.db_id for t in tasks})}}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_file = args.output / "run.json"
        if run_file.exists():
            if not args.resume or json.loads(run_file.read_text()) != identity:
                raise ValueError("resume requires identical run identity")
        else:
            if args.resume or any(p.name != ".lock" for p in args.output.iterdir()):
                raise ValueError("use a new empty output directory")
            atomic_json(run_file, identity)
        checkpoints = args.output / "draws"
        checkpoints.mkdir(exist_ok=True)
        template = QwenTemplate.load(args.tokenizer, args.model_revision, local_files_only=True)
        evaluator = Evaluator(Environment(dbs, config), template)
        eos = (template.chat_eos_token_id(),)
        completed = args.output / "completed"
        completed.mkdir(exist_ok=True)

        # The task and draw executors are separate; even width 1 is a global bound.
        progress = Progress("base", len(tasks), args.max_concurrent_tasks, args.output)
        try:
            with RolloutPool(max_concurrent_rollouts) as draws, ThreadPoolExecutor(max_workers=args.max_concurrent_tasks) as pool:
                def process(task):
                    path = completed / (cache_key(task.question.task_id) + ".json")
                    return progress.wrap(task, lambda: checkpoint_task(
                        path, task, lambda item: process_base(
                            item, args, evaluator, sampling, eos, draws.map)))

                details = [detail for detail, _ in pool.map(process, tasks)]
        finally:
            atomic_json(args.output / "progress.json", progress.summary())
        atomic_json(args.output / "decisions.json", details)
        return {"tasks": len(details), "hard_tasks": sum(d.get("difficulty") == "hard" for d in details),
                "valid_draws": sum(d.get("valid_samples", 0) for d in details),
                "retryable_tasks": sum(d["retryable"] for d in details)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", required=True, help="served model name; verify server weights separately")
    parser.add_argument("--model-revision", default=BASE_REVISION)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/completions",
                        help="Single official vLLM /v1/completions endpoint")
    parser.add_argument("--config", type=Path, default=Path("configs/environment.toml"))
    parser.add_argument("--db-id", action="append", default=[])
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--num-tasks", type=int, default=10, help="Total number of selected tasks (upper bound)")
    parser.add_argument("--max-concurrent-tasks", type=int, default=2, help="Maximum concurrent tasks (1..16)")
    parser.add_argument("--max-concurrent-rollouts", type=int, default=1,
                        help=f"Global concurrent draws (1..{MAX_CONCURRENT_ROLLOUTS}); each task still has {ROLLOUTS_PER_TASK} rollouts")
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--mock-endpoint-for-testing", action="store_true",
                        help="label a local fixture run as mock; later stages reject it")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
