#!/usr/bin/env python3
"""Test real SelfSynthesis against an existing vLLM server; no RL training or pool update."""
import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace


def add_common_arguments(parser):
    parser.add_argument("--task-id", default="bird-train-5980")
    parser.add_argument("--skill", default="JOIN",
                        choices=("JOIN", "Filter", "Aggregation", "Subquery", "Ordering"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8001/v1/completions")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="vLLM served model name")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B",
                        help="Local tokenizer path or cached model ID matching the served weights")
    parser.add_argument("--train-source", type=Path, default=Path("data/bird/train-filtered.jsonl"))
    parser.add_argument("--databases", type=Path, default=Path("data/bird/train/train_databases"))
    parser.add_argument("--environment-config", type=Path, default=Path("configs/environment.toml"))
    parser.add_argument("--output", type=Path, help="New directory; defaults to runs/self-synthesis-manual-*")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=42)


def make_client(args, template):
    from sql_agent_rl.environment.agent import GenerationError
    from sql_agent_rl.evaluation import VLLMCompletions
    from sql_agent_rl.utils.deepseek import ProviderError

    class ExternalClient:
        async def generate(self, request_id, *, prompt_ids, sampling_params):
            sampling = {key: value for key, value in sampling_params.items()
                        if key not in {"max_tokens", "logprobs"}}
            backend = VLLMCompletions(args.endpoint, args.model, sampling,
                                      stop_token_ids=(template.chat_eos_token_id(),))
            print("\n正在调用模型...")
            try:
                tokens = backend(prompt_ids, sampling_params["max_tokens"], args.timeout)
            except GenerationError as exc:
                raise ProviderError(str(exc)) from exc
            print("模型输出:", template.tokenizer.decode(tokens, skip_special_tokens=True))
            return SimpleNamespace(token_ids=tokens)


    return ExternalClient()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.timeout <= 0:
        parser.error("max-tokens and timeout must be positive")

    from sql_agent_rl.config import load_config
    from sql_agent_rl.environment.agent import QwenTemplate
    from sql_agent_rl.environment.bird import Databases
    from sql_agent_rl.environment.tools import Environment
    from sql_agent_rl.evaluation import Evaluator
    from sql_agent_rl.revisions import BASE_REVISION
    from sql_agent_rl.rl.flywheel.pool import pinned_train_tasks
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis
    from sql_agent_rl.sft.data.components.draw_pool import validate_endpoint

    validate_endpoint(args.endpoint)
    tasks = pinned_train_tasks(args.train_source)
    if args.task_id not in tasks:
        parser.error("task-id must be in the pinned BIRD training partition")
    parent = tasks[args.task_id]
    db = parent.question.db_id
    originals = {key: task for key, task in tasks.items() if task.question.db_id == db}
    config = load_config(args.environment_config)
    limits = config["interaction"]
    max_context = limits["max_trajectory_tokens"]
    round_budget = 32768
    if args.max_tokens >= max_context or 4 * args.max_tokens > round_budget:
        parser.error("max-tokens exceeds the context or four-stage synthesis budget")
    template = QwenTemplate.load(args.tokenizer, BASE_REVISION, local_files_only=True)
    environment = Environment(Databases(args.databases, [db]), config)
    evaluator = Evaluator(environment, template)
    if args.output is None:
        Path("runs").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="self-synthesis-manual-", dir="runs"))
    else:
        root = args.output
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
    root = root.resolve()
    print("父题:", parent.question.question)
    print("Gold SQL:", parent.gold_sql)
    print("目标技能:", args.skill)
    print("日志目录:", root)
    (root / "run.json").write_text(json.dumps({
        "task_id": args.task_id, "db_id": db, "skill": args.skill,
        "endpoint": args.endpoint, "model": args.model, "tokenizer": args.tokenizer,
        "tokenizer_revision": BASE_REVISION, "max_context": max_context,
        "max_tokens": args.max_tokens, "round_token_budget": round_budget,
        "max_prompt_tokens": limits["max_prompt_tokens"], "timeout": args.timeout,
        "seed": args.seed, "train_source": str(args.train_source.resolve()),
        "databases": str(args.databases.resolve()), "config": config,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Catch sandbox/environment failures before spending any model tokens.
    preflight = environment.sandbox.execute(db, parent.gold_sql, training=True)
    if preflight.status != "ok":
        print("父题 SQL 执行失败:", preflight.status, preflight.reason)
        return 2


    spent = 0

    def charge(tokens):
        nonlocal spent
        spent += tokens

    synthesis = SelfSynthesis(
        evaluator, root, client=make_client(args, template), tokenizer=template.tokenizer,
        max_context=max_context, max_tokens=args.max_tokens,
        round_token_budget=round_budget, remaining=lambda: round_budget - spent,
        charge=charge, originals=originals.values(),
        max_prompt_tokens=limits["max_prompt_tokens"], seed=args.seed,
    )
    synthesis.begin_boundary(0, 0, originals)
    accepted = []
    for attempt, candidate in enumerate(synthesis.generate(parent, args.skill, 3, round_number=0), 1):
        print(f"\n========== 尝试 {attempt} ==========")
        if candidate is None:
            print("拒绝")
        else:
            accepted.append(candidate.task.question.task_id)
            print("通过:", candidate.task.question.task_id)
            print("新题:", candidate.task.question.question)
            print("Evidence:", candidate.task.question.evidence)
            print("Gold SQL:", candidate.task.gold_sql)
            print("独立解题 SQL:", candidate.independent_sql)

    outcomes = list(synthesis.outcomes.values())
    summary = {"attempts": len(outcomes), "accepted": len(accepted),
               "accepted_task_ids": accepted, "generated_tokens": spent,
               "journal": str(synthesis.journal)}
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print("\n========== 最终统计 ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n========== 审核结果 ==========")
    for outcome in outcomes:
        print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
