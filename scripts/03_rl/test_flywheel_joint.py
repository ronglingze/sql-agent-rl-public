#!/usr/bin/env python3
"""Exercise retrieval -> gap-only live synthesis -> isolated RL pool -> sampling."""
import argparse
import json
import os
from pathlib import Path
import random
import tempfile

from test_self_synthesis import add_common_arguments, make_client


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--embedding", type=Path, default=Path(os.environ.get(
        "EMBEDDING", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B"
                         / "snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"))))
    parser.add_argument("--scenario", choices=("all", "2", "1", "0"), default="all",
                        help="Number of eligible retrieval neighbors; all exercises all three")
    parser.add_argument("--pool-size", type=int, default=8, help="Small same-database fixture size")
    args = parser.parse_args()
    if not 3 <= args.pool_size <= 32 or args.max_tokens <= 0 or args.timeout <= 0:
        parser.error("require pool-size 3..32 and positive max-tokens/timeout")
    if not args.embedding.is_dir():
        parser.error("local embedding snapshot missing; specify --embedding")

    from sqlglot import parse_one
    from sqlglot.errors import SqlglotError

    from sql_agent_rl.config import load_config
    from sql_agent_rl.environment.agent import QwenTemplate
    from sql_agent_rl.environment.bird import Databases
    from sql_agent_rl.environment.tools import Environment
    from sql_agent_rl.evaluation import Evaluator
    from sql_agent_rl.revisions import BASE_REVISION
    from sql_agent_rl.rl.flywheel.pool import pinned_train_tasks, pool_rows, read_synthetic_task
    from sql_agent_rl.rl.flywheel.retrieval import SkeletonIndex
    from sql_agent_rl.rl.flywheel.state import CLAUSE_TYPES, Flywheel, Group, Retest
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis
    from sql_agent_rl.sft.data.components.draw_pool import validate_endpoint
    from sql_agent_rl.utils.split import check_training_task

    validate_endpoint(args.endpoint)
    config = load_config(args.environment_config)
    limits = config["interaction"]
    round_budget = 32768
    if args.max_tokens >= limits["max_trajectory_tokens"] or 4 * args.max_tokens > round_budget:
        parser.error("max-tokens exceeds the context or four-stage synthesis budget")
    tasks = pinned_train_tasks(args.train_source)
    if args.task_id not in tasks:
        parser.error("task-id must belong to the pinned training partition")
    parent = tasks[args.task_id]
    db = parent.question.db_id
    parent_tree = parse_one(parent.gold_sql, read="sqlite")
    clause = next((name for name, (kind, tag) in CLAUSE_TYPES.items()
                   if tag == args.skill and parent_tree.find(kind)), None)
    if clause is None:
        parser.error("parent Gold SQL must contain the requested skill")
    kind = CLAUSE_TYPES[clause][0]
    template = QwenTemplate.load(args.tokenizer, BASE_REVISION, local_files_only=True)
    evaluator = Evaluator(Environment(Databases(args.databases, [db]), config), template)

    def eligible(task):
        return check_training_task(task, evaluator.verifier, template,
                                   max_prompt_tokens=limits["max_prompt_tokens"]).eligible

    require(eligible(parent), "parent failed training preflight")
    # Use real, preflighted BIRD questions. Only the difficulty labels below
    # are controlled fixtures; this is not an estimate of policy success rates.
    others = sorted((t for key, t in tasks.items() if key != args.task_id and t.question.db_id == db),
                    key=lambda t: t.question.task_id)
    random.Random(args.seed).shuffle(others)
    neighbors, distractors = [], []
    for task in others:
        try:
            matches = parse_one(task.gold_sql, read="sqlite").find(kind) is not None
        except SqlglotError:
            continue
        if matches and len(neighbors) < 2:
            if eligible(task):
                neighbors.append(task)
        elif len(distractors) < args.pool_size - 3 and eligible(task):
            distractors.append(task)
        if len(neighbors) == 2 and len(distractors) == args.pool_size - 3:
            break
    require(len(neighbors) == 2 and len(distractors) == args.pool_size - 3,
            "not enough eligible real questions in parent database; choose another parent or smaller pool")
    originals = {t.question.task_id: t for t in [parent, *neighbors, *distractors]}
    neighbor_ids = [t.question.task_id for t in neighbors]
    if args.output is None:
        Path("runs").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="flywheel-joint-", dir="runs"))
    else:
        root = args.output
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
    root = root.resolve()
    print("日志目录:", root, flush=True)
    write_json(root / "run.json", {
        "parent": args.task_id, "db_id": db, "skill": args.skill, "originals": list(originals),
        "neighbor_ids": neighbor_ids, "embedding": str(args.embedding.resolve()),
        "endpoint": args.endpoint, "model": args.model, "tokenizer": args.tokenizer,
        "tokenizer_revision": BASE_REVISION, "seed": args.seed, "max_tokens": args.max_tokens,
        "config": config, "round_token_budget": round_budget, "difficulty": "controlled fixture",
        "training": False,
    })
    print("正在构建真实 CPU Embedding + FAISS 索引...", flush=True)
    index = SkeletonIndex(originals, str(args.embedding), batch_size=32, max_length=2048, device="cpu")
    scenarios = [2, 1, 0] if args.scenario == "all" else [int(args.scenario)]
    summaries = []
    for count in scenarios:
        folder = root / f"retrieved-{count}"
        folder.mkdir(mode=0o700)
        wheel = Flywheel(originals, seed=args.seed)
        chosen = set(neighbor_ids[:count])
        wheel.initialize({key: Retest((0, 0, 0, 0), clause) if key == args.task_id
                          else (0, 1, 0, 1) if key in chosen else (1, 1, 1, 1)
                          for key in originals})
        spent = 0
        calls = []

        def charge(tokens):
            nonlocal spent
            spent += tokens

        synth = SelfSynthesis(
            evaluator, folder, client=make_client(args, template), tokenizer=template.tokenizer,
            max_context=limits["max_trajectory_tokens"], max_tokens=args.max_tokens,
            round_token_budget=round_budget, remaining=lambda: round_budget - spent,
            charge=charge, originals=originals.values(), max_prompt_tokens=limits["max_prompt_tokens"],
            seed=args.seed,
        )
        synth.begin_boundary(0, 0, wheel.tasks)

        def generate(task, skill, gap):
            calls.append(gap)
            yield from synth.generate(task, skill, gap, round_number=0)

        print(f"\n========== 检索候选 {count} 道 ==========", flush=True)
        checkpoint = f"joint-retrieved-{count}"
        report = wheel.boundary(checkpoint, 0, verifier=evaluator.verifier,
                                retrieve=index.rank, generate=generate)
        write_json(folder / "boundary.json", report)
        trace = report["retrieval"][args.task_id]
        added, enqueued = set(report["added"]), set(report["enqueued"])
        require(set(trace["selected"]) == chosen, "retrieval did not select all eligible neighbors")
        require(calls == ([2 - count] if count < 2 else []), "incorrect synthesis gap trigger")
        require(report["generation_attempts"] <= 3, "per-parent attempt limit exceeded")
        require(enqueued == chosen | added == set(wheel.practice), "practice queue mismatch")
        require(set(wheel.tasks) == set(originals) | added, "RL task pool mismatch")
        require(all(wheel.stats[key].ema == 0.5 for key in chosen), "retrieved EMA changed")
        require(all(wheel.stats[key].ema is None for key in added), "synthetic EMA was prefilled")
        for key in added:
            require(read_synthetic_task(folder, key, {db}) == wheel.tasks[key],
                    "worker cannot load synthetic reference")
        snapshot = folder / "round-0.json"
        wheel.snapshot(snapshot)
        restored = Flywheel.restore(snapshot, originals, expected_checkpoint=checkpoint)
        require(restored.practice == wheel.practice and restored.tasks == wheel.tasks, "restore mismatch")
        sampled = set()
        # Exercise the production sampler and RL row export, then feed an
        # explicitly simulated mixed group to verify EMA initialization.
        for iteration in range(10):
            if sampled == enqueued:
                break
            keys = restored.sample(4)
            fresh = [key for key in keys if key in enqueued - sampled]
            if not fresh:
                continue
            rows, _ = pool_rows((restored.tasks[key] for key in fresh), evaluator,
                                max_prompt_tokens=limits["max_prompt_tokens"])
            require([row["extra_info"]["task_id"] for row in rows] == fresh, "RL row export mismatch")
            restored.observe(iteration, 0, [Group(key, (0, 1, 0, 0), used=True)
                                           for key in fresh], group_size=4)
            sampled.update(fresh)
        require(sampled == enqueued, "not all enqueued tasks reached RL sampling")
        require(all(restored.stats[key].ema == 0.25 for key in added), "new task EMA initialization failed")
        require(all(abs(restored.stats[key].ema - 0.45) < 1e-9 for key in chosen), "retrieved EMA update failed")
        require(not restored.practice, "used practice tasks not consumed")
        restored.snapshot(folder / "after-simulated-rollout.json")
        summary = {
            "retrieved": count, "synthesis_gap": 2 - count, "synthesis_calls": len(calls),
            "generation_attempts": report["generation_attempts"], "generated_tokens": spent,
            "synthetic_accepted": len(added), "enqueued": sorted(enqueued), "sampled": sorted(sampled),
            "pool_before": len(originals), "pool_after": len(wheel.tasks),
            "ema_after_simulated_rollout": {key: restored.stats[key].ema for key in sorted(sampled)},
            "flow_passed": True, "gap_filled": len(enqueued) == 2,
        }
        write_json(folder / "summary.json", summary)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    write_json(root / "summary.json", summaries)
    print("汇总:", root / "summary.json", flush=True)
    # Correctly rejected candidates are not a flow bug, but an unfilled
    # requested gap is an incomplete live synthesis acceptance.
    return 0 if all(x["gap_filled"] for x in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
