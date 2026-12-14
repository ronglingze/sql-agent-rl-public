#!/usr/bin/env python3
"""Inspect the actual assisted System Prompt; verify against recorded prompt token hashes."""
import argparse
import json
import os
from pathlib import Path

from sql_agent_rl.environment.agent import QwenTemplate, _digest
from sql_agent_rl.environment.bird import load_tasks
from sql_agent_rl.sft.data import assisted
from sql_agent_rl.sft.data.base import cache_key
from sql_agent_rl.utils.artifact_io import file_sha256


def inspect_record(record, task, template):
    trace = record["trajectory"]
    messages = trace["messages"]
    if (trace["task_id"], trace["db_id"]) != (task.question.task_id, task.question.db_id):
        raise ValueError("trajectory task identity mismatch")
    hinted = assisted.HintedTemplate(template, task.gold_sql)
    context = hinted.generation_context(task.question)
    saved = record.get("generation_context")
    if saved is not None and saved != context:
        raise ValueError("saved generation context differs from reconstructed context")
    visible = hinted.generation_messages(messages)
    if visible[0] != context["system_message"]:
        raise ValueError("recorded system message differs")
    # Each saved step starts with the next assistant message. Verify the full
    # model-visible prefix, including tool definitions and all earlier feedback.
    assistant_positions = [i for i, msg in enumerate(messages) if msg["role"] == "assistant"]
    steps = trace["steps"]
    if not steps or len(assistant_positions) != len(steps):
        raise ValueError("cannot verify all recorded prompt prefixes")
    for pos, step in zip(assistant_positions, steps):
        ids = template.render(visible[:pos], generation_prompt=True)
        if len(ids) != step["prompt_tokens"] or _digest(ids) != step["prompt_sha256"]:
            raise ValueError("prompt token hash mismatch; do not treat reconstruction as verified")
    return visible, "saved + verified" if saved is not None else "reconstructed + verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="teacher stage directory")
    parser.add_argument("--train-file", type=Path, default=Path("data/bird/train-filtered.jsonl"))
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--task", help="select a task ID")
    parser.add_argument("--draw", type=int, choices=range(4), default=0)
    parser.add_argument("--full", action="store_true", help="print full assistant/tool interaction")
    args = parser.parse_args()
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if (run["stage"] != "teacher"
            or run["teacher_runtime_version"] != assisted.ASSISTED_RUNTIME_VERSION
            or run["hint_prompt_sha256"] != cache_key(assisted.ASSISTED_PROMPT)):
        raise ValueError("incompatible assisted prompt version")
    if file_sha256(args.train_file) != run["train_sha256"]:
        raise ValueError("Train source hash mismatch")
    revision = run["model_revision"]
    tokenizer = args.tokenizer or Path(os.environ.get("SQL_AGENT_QWEN_TOKENIZER") or
        (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots" / revision))
    template = QwenTemplate.load(tokenizer, revision, local_files_only=True)
    selected = [t for t in load_tasks(args.train_file, "train")
                if t.question.task_id in run["task_ids"]
                and (args.task is None or t.question.task_id == args.task)]
    if not selected:
        parser.error("no matching assisted task")
    for task in selected:
        path = assisted.draw_path(args.run / "teacher", task, args.draw)
        record = json.loads(path.read_text(encoding="utf-8"))
        messages, provenance = inspect_record(record, task, template)
        print(f"\n{'=' * 60}\nTask: {task.question.task_id} | Draw: {args.draw}")
        print(f"Generation prompt: {provenance}")
        print(f"Verified prompt hashes: {len(record['trajectory']['steps'])}")
        for msg in messages if args.full else messages[:2]:
            print(f"\n===== {msg['role']} =====")
            for key in ("reasoning_content", "content", "tool_calls"):
                if key in msg:
                    print(f"{key}: {msg[key]}")
        print("\nFinal SQL:", record["trajectory"]["final_sql"])
        print("Reason:", record["reason"], "| Reward:", record["reward"])


if __name__ == "__main__":
    main()
