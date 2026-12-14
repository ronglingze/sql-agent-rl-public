"""Shared checkpoint and source validation for offline cold-start stages."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import fcntl
import json
import os
from threading import Lock

from ....utils.artifact_io import atomic_json, atomic_write, file_sha256
from .. import base as batch
from .rollout import BaseSamples, ROLLOUTS_PER_TASK
from ....utils.progress import Progress, current
from ..quality import AuditDecision, FILTER_VERSION, JUDGE_VERSION, cap_candidates, judge
from ....environment.agent import QwenTemplate, TRAJECTORY_FORMAT_VERSION
from ....environment.bird import Databases
from ....environment.tools import Environment
from ....evaluation import Evaluator

VERSION = FILTER_VERSION
_REVIEW_LOCKS = tuple(Lock() for _ in range(64))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock_source(stack, root):
    if not (root / "run.json").is_file():
        raise ValueError("missing upstream run manifest")
    lock = stack.enter_context((root / ".lock").open("rb"))
    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)


def open_stage(stack, root, identity, resume):
    root.mkdir(parents=True, exist_ok=True)
    lock = stack.enter_context((root / ".lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = root / "run.json"
    if path.exists():
        if not resume or read_json(path) != identity:
            raise ValueError("resume requires identical stage identity")
    else:
        if resume or any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("use a new empty output directory")
        atomic_json(path, identity)


def distinct_paths(*paths):
    resolved = [p.resolve() for p in paths if p is not None]
    for i, left in enumerate(resolved):
        for right in resolved[i + 1:]:
            if left == right or left in right.parents or right in left.parents:
                raise ValueError("stage directories must be distinct and not nested")


def completed_run(root, stage, *, teacher_stage_version=None):
    run = read_json(root / "run.json")
    if (run.get("stage") != stage or run.get("generation") != "real"
            or run.get("data_split") != "train" or run.get("model_revision") != batch.BASE_REVISION
            or run.get("train_sha256") != batch.TRAIN_SHA256):
        raise ValueError("expected a real pinned Train " + stage + " run")
    if run.get("trajectory_format_version") != TRAJECTORY_FORMAT_VERSION:
        raise ValueError("trajectory format changed; start a new Base run and regenerate downstream stages")
    if run.get("system_prompt_sha256") != batch.system_prompt_sha256():
        raise ValueError("System Prompt changed; start a new Base run and regenerate downstream stages")
    if stage == "teacher" and run.get("stage_version") != (VERSION if teacher_stage_version is None else teacher_stage_version):
        raise ValueError("Teacher filtering version changed; use a new Teacher output directory")
    ids = run["task_ids"]
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or any(
            not i.startswith("bird-train-") for i in ids):
        raise ValueError("invalid source task IDs")
    decisions = read_json(root / "decisions.json")
    if ([d["task_id"] for d in decisions] != ids
            or any(d.get("retryable") is not False for d in decisions)):
        raise ValueError("finish and resume the upstream stage before continuing")
    return run, decisions


def source_digest(root, *directories, files=()):
    """Bind stage resumes to the actual upstream artifacts, not directory names."""
    paths = [root / "run.json", root / "decisions.json"]
    paths += [root / name for name in files]
    for name in directories:
        paths.extend(p for p in (root / name).glob("*.json") if not p.name.endswith(".failed.json"))
    return batch.cache_key(sorted((str(p.relative_to(root)), file_sha256(p)) for p in paths))


def load_base(args):
    root = args.base_run
    run, details = completed_run(root, "base")
    if (run.get("purpose") != "base_rollouts_only" or run.get("draws") != ROLLOUTS_PER_TASK
            or run.get("seed") != 42 or run.get("judge_enabled") is not False
            or run.get("teacher_enabled") is not False):
        raise ValueError("invalid Base-only run")
    manifest, train_hash, split = batch.load_train(args.train_file, args.split_manifest)
    if (run["train_sha256"] != train_hash or run["data_revision"] != manifest["train_revision"]
            or run["split_sha256"] != file_sha256(args.split_manifest)
            or args.tokenizer.name != batch.BASE_REVISION):
        raise ValueError("Base run data, split or tokenizer differs")
    tasks = {t.question.task_id: t for t in split.train}
    if not set(run["task_ids"]).issubset(tasks):
        raise ValueError("Base run contains non-Train tasks")
    selected = [tasks[i] for i in run["task_ids"]]
    db_ids = sorted({t.question.db_id for t in selected})
    dbs = Databases(args.databases, db_ids)
    if run["database_sha256"] != {db: file_sha256(dbs.path(db)) for db in db_ids}:
        raise ValueError("Base database snapshots differ")
    template = QwenTemplate.load(args.tokenizer, batch.BASE_REVISION, local_files_only=True)
    evaluator = Evaluator(Environment(dbs, run["config"]), template)
    return run, details, selected, evaluator


def saved_base(root, task, detail):
    if detail["db_id"] != task.question.db_id or detail["task_id"] != task.question.task_id:
        raise ValueError("Base task identity differs")
    if detail["preflight"] != "eligible":
        if detail.get("difficulty") is not None:
            raise ValueError("ineligible Base task cannot have a difficulty")
        return None
    task_id = task.question.task_id
    draws = tuple(batch.read_draw(root / "draws" / (batch.cache_key(task_id, i) + ".json"),
                                  task, i, batch.draw_seed(task_id, i)) for i in range(ROLLOUTS_PER_TASK))
    base = BaseSamples(draws)
    if (base.valid != ROLLOUTS_PER_TASK or any(d.trajectory.tokenizer_revision != batch.BASE_REVISION for d in draws)
            or base.difficulty != detail.get("difficulty")
            or base.successes != detail.get("successes") or base.valid != detail.get("valid_samples")
            or [d.verdict.reason for d in draws] != detail.get("draw_outcomes")):
        raise ValueError("saved Base draws and difficulty disagree")
    return base


def inherited_identity(run):
    return {k: run[k] for k in ("generation", "data_split", "model", "model_revision",
                               "data_revision", "train_sha256", "split_sha256", "database_sha256",
                               "config", "sampling", "seed", "draws", "system_prompt_sha256",
                                "trajectory_format_version")}


def parallel_tasks(args, tasks, process, *, stage, paid=True):
    directory = args.output / "completed"
    directory.mkdir(exist_ok=True)

    progress = Progress(stage, len(tasks), args.max_concurrent_tasks, args.output,
                        max_requests=getattr(args, "max_api_requests", None) if paid else None,
                        diagnostics=getattr(args, "private_diagnostics", True))

    def one(task):
        path = directory / (batch.cache_key(task.question.task_id) + ".json")
        return progress.wrap(task, lambda: batch.checkpoint_task(path, task, process))

    try:
        with ThreadPoolExecutor(max_workers=args.max_concurrent_tasks) as pool:
            return list(pool.map(one, tasks))
    finally:
        atomic_json(args.output / "progress.json", progress.summary())


def write_results(root, results):
    details = [detail for detail, _ in results]
    rows = [asdict(row) for _, candidates in results for row in candidates]
    atomic_json(root / "decisions.json", details)
    atomic_json(root / "uncapped_candidates.json", rows)
    return {"tasks": len(details), "candidates": len(rows),
            "retryable_tasks": sum(d["retryable"] for d in details)}


def review_key(messages, source, flags, gold_sql, *, effort=None, backend=None):
    parts = [VERSION, JUDGE_VERSION, effort, messages, source, flags, gold_sql]
    if backend is not None:
        parts.append(backend)
    return hashlib.sha256(json.dumps(parts,
                                    sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def review_candidate(chat, directory, messages, *, source, flags=(), gold_sql=None):
    key = review_key(messages, source, flags, gold_sql, effort=getattr(chat, "reasoning_effort", None),
                     backend=getattr(chat, "identity", None))
    path = directory / (key + ".json")
    with _REVIEW_LOCKS[int(key[:2], 16) % len(_REVIEW_LOCKS)]:
        cached = path.exists()
        if cached:
            decision = AuditDecision(**json.loads(path.read_text(encoding="utf-8")))
        else:
            decision = judge(chat, messages, source=source, flags=flags, gold_sql=gold_sql)
            atomic_json(path, asdict(decision))
    if progress := current.get():
        progress.event("review", source=source, outcome="passed" if decision.passed else "rejected",
                       cached=cached)
    return decision


def export_candidates(output, results):
    rows = cap_candidates(c for _, candidates in results for c in candidates)
    atomic_json(output / "candidates.json", [asdict(row) for row in rows])

    def write_rows(stream):
        for row in rows:
            stream.write(json.dumps(row.record, ensure_ascii=False, allow_nan=False) + "\n")

    atomic_write(output / "sft_candidates.jsonl", write_rows)
    return {"tasks": len(results), "self_candidates": sum(r.source == "self" for r in rows),
            "teacher_candidates": sum(r.source != "self" for r in rows),
            "hard_tasks": sum(d.get("difficulty") == "hard" for d, _ in results),
            "retryable_tasks": sum(d["retryable"] for d, _ in results)}


def add_input_args(parser):
    from argparse import BooleanOptionalAction
    from pathlib import Path
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-concurrent-tasks", type=int, default=2, help="Maximum concurrent tasks (1..16)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-api-requests", type=int,
                        help="Hard HTTP attempt limit for this invocation, including retries and Judge")
    parser.add_argument("--private-diagnostics", action=BooleanOptionalAction, default=True,
                        help="Keep failed provider outputs in a private run-local diagnostic file")


def paid_efforts(prior=None):
    """Separate SFT Teacher and Judge settings; Quality inherits its Teacher run."""
    prior = prior or {}
    settings = {key: os.environ.get(key.upper(), prior.get(key, "high"))
                for key in ("teacher_reasoning_effort", "judge_reasoning_effort")}
    if any(value not in {"low", "high", "max"} for value in settings.values()):
        raise ValueError("Teacher/Judge reasoning effort must be low, high or max")
    return settings


def effort_identity(settings):
    # Legacy manifests implicitly used High for both. Preserve their exact resume identity.
    return {key: value for key, value in settings.items() if value != "high"}


def judge_effort():
    effort = os.environ.get("JUDGE_REASONING_EFFORT", "low")
    if effort not in {"off", "low", "high", "max"}:
        raise ValueError("Judge reasoning effort must be off, low, high or max")
    return effort


def validate_task_concurrency(args):
    if not 1 <= args.max_concurrent_tasks <= 16:
        raise ValueError("max_concurrent_tasks must be 1..16")


def validate_paid_stage(args):
    validate_task_concurrency(args)
    if (limit := getattr(args, "max_api_requests", None)) is not None and limit < 1:
        raise ValueError("max API requests must be positive")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise ValueError("set DEEPSEEK_API_KEY before opting into paid stages")
