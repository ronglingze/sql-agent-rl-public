"""Concurrent benchmark prediction and offline scoring."""

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..environment.agent import QwenTemplate
from ..environment.bird import Databases, load_tasks
from ..environment.tools import Environment
from .benchmarks.bird import BirdScorer
from .benchmarks import spider
from .evaluator import Evaluator
from .inference import VLLMCompletions
from .runner import exclusive_output, input_identity, predict, score


def _generator(args, config):
    template = QwenTemplate.load(args.tokenizer, args.tokenizer_revision)
    generate = VLLMCompletions(args.endpoint, args.model, config["evaluation"],
                               stop_token_ids=(template.chat_eos_token_id(),))
    return template, generate


def _scorer(args, environment, db_ids, all_tasks):
    if args.benchmark == "bird":
        with args.tasks.open(encoding="utf-8") as stream:
            rows = ([json.loads(line) for line in stream if line.strip()]
                    if args.tasks.suffix == ".jsonl" else json.load(stream))
        difficulty = {t.question.task_id: row.get("difficulty")
                      for t, row in zip(all_tasks, rows, strict=True)}
        protocol = {"bird_ex": load_config(Path(__file__).parents[1] / "revisions.toml")["bird"]["scorer_commit"]}
        return BirdScorer(environment.sandbox), protocol, difficulty

    suite = spider.SuiteDatabases(args.test_suite, db_ids) if args.test_suite else None
    scorer = spider.SpiderScorer(environment.sandbox, suite)
    protocol = {
        "spider": spider.SCORER_COMMIT, "plug_value": False, "keep_distinct": False,
        "sqlparse": scorer.comparison.sqlparse.__version__, "permutation_seed": 42,
        "suite": suite.digests if suite else None,
    }
    return scorer, protocol, None


def _run(args, config, all_tasks, tasks, db_ids, databases):
    inputs = input_identity(args.benchmark, args.tasks, tasks, databases, config, args.data_revision)
    if args.stage == "prepare":
        return {"benchmark": args.benchmark, "tasks": len(tasks), "databases": len(db_ids),
                "source_sha256": inputs["source_sha256"]}
    environment = Environment(databases, config)
    if args.stage != "predict":
        scorer, protocol, difficulty = _scorer(args, environment, db_ids, all_tasks)
    with exclusive_output(args.output):
        if args.stage == "score":
            manifest = json.loads((args.output / "run.json").read_text(encoding="utf-8"))
            if manifest["inputs"] != inputs:
                raise ValueError("scoring inputs differ from the prediction run")
        else:
            manifest = {
                "inputs": inputs, "model": args.model, "model_revision": args.model_revision,
                "tokenizer": args.tokenizer, "tokenizer_revision": args.tokenizer_revision,
                "workers": args.workers,
            }
            template, generate = _generator(args, config)
            predict(args.output, [t.question for t in tasks], Evaluator(environment, template),
                    generate, manifest, workers=args.workers, resume=args.resume)
            if args.stage == "predict":
                return {"benchmark": args.benchmark, "predictions": len(tasks)}
        return score(args.output, tasks, manifest, scorer, protocol,
                     workers=args.workers, difficulty=difficulty)


def run(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate an existing Qwen3.5 vLLM endpoint")
    parser.add_argument("--stage", choices=["prepare", "predict", "score", "all"], default="all")
    parser.add_argument("--benchmark", choices=["bird", "spider"], default="bird")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--data-revision", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--tokenizer-revision")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--config", type=Path, default=Path("configs/environment.toml"))
    parser.add_argument("--db-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test-suite", type=Path, help="Spider scoring-only database directory")
    args = parser.parse_args(argv)
    if args.stage != "prepare" and not args.output:
        parser.error("--output is required")
    if args.stage in {"predict", "all"}:
        if not all((args.model, args.model_revision, args.tokenizer, args.tokenizer_revision)):
            parser.error("generation requires --model, --model-revision, --tokenizer and --tokenizer-revision")
    config = load_config(args.config)
    if args.workers is None:
        args.workers = config["execution"]["workers"]
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.resume and args.stage not in {"all", "predict"}:
        parser.error("--resume requires --stage all or predict")
    if args.test_suite and (args.benchmark != "spider" or args.stage not in {"score", "all"}):
        parser.error("--test-suite is for Spider scoring only")
    all_tasks = load_tasks(args.tasks, "dev") if args.benchmark == "bird" else spider.load_tasks(args.tasks)
    tasks = [task for task in all_tasks if not args.db_id or task.question.db_id in args.db_id]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        tasks = tasks[:args.limit]
    if not tasks:
        parser.error("no tasks selected")
    db_ids = sorted({task.question.db_id for task in tasks})
    databases = Databases(args.databases, db_ids)
    return _run(args, config, all_tasks, tasks, db_ids, databases)


def main(argv=None):
    print(json.dumps(run(argv), ensure_ascii=False), flush=True)
