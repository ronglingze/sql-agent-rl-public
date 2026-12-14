#!/usr/bin/env python3
"""CPU-only replay and re-scoring of up to three recorded submitted smoke trajectories."""
import argparse
import json
from pathlib import Path

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import QwenTemplate, Trajectory, replay
from sql_agent_rl.environment.bird import Databases, load_tasks
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator


def audit_record(record, task, evaluator):
    saved = Trajectory.from_dict(record["trajectory"])
    if (saved.task_id, saved.db_id) != (task.question.task_id, task.question.db_id):
        raise ValueError("record does not match the specified BIRD Train task")
    if saved.status != "submitted":
        raise ValueError("only submitted smoke trajectories can be compared with Golden")
    actual = replay(saved, task.question, evaluator.environment, evaluator.template, training=False)
    verdict = evaluator.verifier.score(task, actual.final_sql, training=False)
    reason = actual.status if verdict.reason == "not_submitted" else verdict.reason
    if (record["reward"], record["reason"]) != (verdict.reward, reason):
        raise ValueError("recomputed verdict disagrees with the recorded reward")
    return {"task_id": actual.task_id, "db_id": actual.db_id, "status": actual.status,
            "reward": verdict.reward, "reason": reason, "matches_replay": True,
            "not_sft_data": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="smoke_local.py result directory")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--train-db-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/environment.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run / "smoke.json").read_text(encoding="utf-8"))
    if meta.get("data_split", "train") != "train":
        parser.error("this replay path is BIRD Train only; Dev artifacts stay separate")
    if meta["purpose"] != "engineering_smoke_not_accuracy" or args.model_dir.name != meta["revision"]:
        parser.error("require a matching local tokenizer for the recorded engineering run")
    source = args.run / "predictions.jsonl"
    if source.stat().st_size > 8_388_608:
        parser.error("recording must not exceed 8 MiB")
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    task_ids = [row["task_id"] for row in records]
    if not 1 <= len(records) <= 3 or task_ids != meta["task_ids"] or len(set(task_ids)) != len(records):
        parser.error("the audit requires one to three unique tasks matching the run manifest")
    tasks = {task.question.task_id: task for task in load_tasks(args.train_json, "train")
             if task.question.task_id in task_ids}
    if set(tasks) != set(task_ids):
        parser.error("recorded tasks not found in BIRD Train")
    config = load_config(args.config)
    config["interaction"] = meta["interaction"]
    config["execution"].update(workers=1, environment_retries=0)
    template = QwenTemplate.load(args.model_dir, meta["revision"], local_files_only=True)
    dbs = Databases(args.train_db_dir, sorted({task.question.db_id for task in tasks.values()}))
    evaluator = Evaluator(Environment(dbs, config), template)
    result = [audit_record(row, tasks[row["task_id"]], evaluator) for row in records]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
