#!/usr/bin/env python3
"""Preflight real BIRD training tasks and write a veRL parquet and private registry."""
import argparse
import json
from pathlib import Path
import sys
from threading import Lock
from time import monotonic

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import QwenTemplate
from sql_agent_rl.environment.bird import Databases
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator
from sql_agent_rl.revisions import BASE_REVISION, TRAIN_SHA256
from sql_agent_rl.rl.flywheel.pool import AGENT_NAME, file_sha256, pinned_train_tasks, pool_rows, select_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train-source", "databases", "tokenizer", "environment-config", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task-id", action="append")
    mode.add_argument("--all-train", action="store_true")
    p.add_argument("--sft-candidates", type=Path, help="Exclude SFT tasks for engineering smoke")
    p.add_argument("--workers", type=int, default=1,
                   help="Concurrent local SQL preflights (default: sequential)")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be a positive integer")
    source = a.train_source.resolve(strict=True)
    excluded = set()
    if a.sft_candidates:
        excluded = {row["task_id"] for row in json.loads(a.sft_candidates.read_text())}
        if not excluded or any(not isinstance(x, str) or not x.startswith("bird-train-") for x in excluded):
            p.error("--sft-candidates must identify existing BIRD Train candidates")
    if a.all_train:
        tasks = [task for key, task in pinned_train_tasks(source).items() if key not in excluded]
    else:
        if not excluded:
            p.error("the engineering pool requires --sft-candidates")
        tasks = select_tasks(source, a.task_id, excluded)
    databases = Databases(a.databases, {task.question.db_id for task in tasks})
    config = load_config(a.environment_config)
    template = QwenTemplate.load(a.tokenizer, BASE_REVISION, local_files_only=True)
    total = len(tasks)
    done = eligible = 0
    lock = Lock()
    started = monotonic()
    print(f"[preflight] 0/{total} workers={a.workers} event=start", file=sys.stderr, flush=True)

    def progress(task, result):
        nonlocal done, eligible
        with lock:
            done += 1
            eligible += int(result.eligible)
            elapsed = max(monotonic() - started, 1e-9)
            rate = done / elapsed
            print(f"[preflight] {done}/{total} workers={a.workers} "
                  f"eligible={eligible} skipped={done - eligible} "
                  f"tasks_per_min={rate * 60:.2f} elapsed_s={elapsed:.1f} "
                  f"eta_s={(total - done) / rate:.1f} task={task.question.task_id} "
                  f"status={result.reason}", file=sys.stderr, flush=True)

    rows, counts = pool_rows(tasks, Evaluator(Environment(databases, config), template),
                             max_prompt_tokens=config["interaction"]["max_prompt_tokens"] if a.all_train else 1024,
                             skip_ineligible=a.all_train, workers=a.workers, on_checked=progress)
    if not rows:
        p.error("no eligible Train tasks")
    kind = "bird_train_dapo" if a.all_train else "bird_train_dapo_smoke"
    output = a.output.resolve()
    output.mkdir(mode=0o700)
    parquet, manifest = output / "tasks.parquet", output / "manifest.json"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    run = {"kind": kind, "split": "train", "train_sha256": TRAIN_SHA256,
           "train_source": str(a.train_source.resolve()), "databases": str(a.databases.resolve()),
           "task_ids": list(counts), "prompt_tokens": counts, "parquet_sha256": file_sha256(parquet),
           "excluded_sft_candidates_sha256": file_sha256(a.sft_candidates) if a.sft_candidates else None,
           "tokenizer_revision": BASE_REVISION}
    manifest.write_text(json.dumps(run, indent=2) + "\n")
    (output / "agent.yaml").write_text(yaml.safe_dump([{
        "name": AGENT_NAME, "_target_": "sql_agent_rl.rl.agent.verl_agent.SQLAgentLoop",
        "manifest": str(manifest), "environment_config": str(a.environment_config.resolve()),
    }]))
    print(json.dumps({"tasks": len(rows), "prompt_tokens": counts}))


if __name__ == "__main__":
    main()
