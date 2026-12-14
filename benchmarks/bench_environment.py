"""CPU benchmark for a real local BIRD split; no model or API required."""

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.bird import Databases, load_tasks
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.environment.verifier import Verifier


def measure(items, operation, status):
    durations, statuses = [], Counter()
    for item in items:
        start = time.perf_counter()
        result = operation(item)
        durations.append((time.perf_counter() - start) * 1000)
        statuses[status(result)] += 1
    ordered = sorted(durations)
    return {
        "count": len(ordered),
        "mean_ms": statistics.mean(ordered),
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "operations_per_second": 1000 * len(ordered) / sum(ordered),
        "statuses": dict(statuses),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--config", type=Path, default=Path("configs/environment.toml"))
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    tasks = load_tasks(args.tasks, args.split)[:args.limit]
    if not tasks:
        parser.error("no tasks")
    ids = sorted({task.question.db_id for task in tasks})
    environment = Environment(Databases(args.databases, ids), load_config(args.config))
    verifier = Verifier(environment.sandbox)
    training = args.split == "train"

    def preflight(task):
        return verifier.score(task, None, training=training)

    report = {
        "split": args.split,
        "task_ids": [task.question.task_id for task in tasks],
        "config": environment.config,
        "schema_cold": measure(ids, environment.schema.warm, lambda _: "ok"),
        "schema_warm": measure(ids, environment.schema.warm, lambda _: "ok"),
        "sql_preview": measure(tasks, lambda task: environment.sandbox.preview(
            task.question.db_id, task.gold_sql, training=training), lambda result: result.status),
        "gold_cold": measure(tasks, preflight, lambda verdict: verdict.reason),
        "gold_repeat": measure(tasks, preflight, lambda verdict: verdict.reason),
        "reference_cache_entries": len(verifier._references),
        "reference_cache_estimated_bytes": verifier._retained_bytes,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
