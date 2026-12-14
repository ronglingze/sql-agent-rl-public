#!/usr/bin/env python3
"""Rehearse one flywheel boundary with real BIRD SQLite and scripted SQL outputs."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import QwenTemplate
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator
from sql_agent_rl.revisions import BASE_REVISION
from sql_agent_rl.rl.flywheel.state import Candidate, Flywheel, Group, failure_clause
from sql_agent_rl.rl.flywheel.pool import AGENT_NAME, file_sha256, load_pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "tokenizer", "environment-config", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    tasks, db = load_pool(a.manifest)
    ids = {f"bird-train-{i}" for i in (10, 11, 12, 13, 15)}
    if set(tasks) != ids or {x.question.db_id for x in tasks.values()} != {"movie_platform"}:
        p.error("engineering fixture expects the five declared movie_platform BIRD Train tasks")
    evaluator = Evaluator(Environment(db, load_config(a.environment_config)),
                          QwenTemplate.load(a.tokenizer, BASE_REVISION, local_files_only=True))
    score = evaluator.verifier.score

    def verified(task, selections):
        # Deliberate fixture interventions, not independent model draws.
        return tuple(score(task, task.gold_sql if flag else "SELECT -987654321", training=True).reward
                     for flag in selections)

    bad_id, neighbor_id = "bird-train-11", "bird-train-15"
    synthetic = Task(Question("bird-train-synthetic-offline-fixture", "movie_platform",
                              "What is the title of the most popular film released in 2007?"),
                     "SELECT movie_title FROM movies WHERE movie_release_year = 2007 "
                     "ORDER BY movie_popularity DESC LIMIT 1")
    candidate = Candidate(synthetic,
                          "SELECT m.movie_title FROM movies AS m WHERE m.movie_release_year = 2007 "
                          "ORDER BY m.movie_popularity DESC LIMIT 1", True)
    wheel = Flywheel(tasks)
    wheel.initialize({
        key: verified(task, [1, 0, 0, 1] if key in {bad_id, neighbor_id} else [1, 1, 1, 1])
        for key, task in tasks.items()
    })
    failed_sql = "SELECT movie_title FROM movies WHERE movie_release_year = 2006 LIMIT 1"
    assert score(tasks[bad_id], failed_sql, training=True).reward == 0
    wheel.observe(1, 0, [Group(bad_id, verified(tasks[bad_id], [0, 0, 0, 0]),
                               clause=failure_clause(tasks[bad_id].gold_sql, failed_sql)),
                         Group(neighbor_id, (1, None, 0, 1))], group_size=4)

    generated = []

    def generator(task, diagnosis, gap):
        generated.append((task.question.task_id, diagnosis, gap))
        return [candidate]

    report = wheel.boundary("offline-fixture:round1", 1, verifier=evaluator.verifier, generate=generator)
    assert report["diagnoses"] == {bad_id: "Ordering"} and report["added"] == [synthetic.question.task_id]
    assert set(report["enqueued"]) == {neighbor_id, synthetic.question.task_id}
    a.output.mkdir(mode=0o700)
    state = a.output / "backend-state.json"
    wheel.snapshot(state)
    resumed = Flywheel.restore(state, tasks)
    # Two short sampler calls exercise across-batch quotas and exact resume.
    def next_round(active):
        first = active.rows(3, evaluator)
        matched = [row["extra_info"]["task_id"] for row in first
                   if row["extra_info"]["task_id"] in active.practice]
        assert matched
        active.observe(2, 1, [Group(key, verified(active.tasks[key], [1, 0, 0, 1]), used=True) for key in matched],
                       group_size=4)
        assert not set(matched) & active.practice.keys()
        return first, active.rows(3, evaluator)

    rows1, rows2 = next_round(resumed)
    rows = rows1 + rows2
    assert (rows1, rows2) == next_round(wheel)
    deliberately_sampled = {item["extra_info"]["task_id"] for item in rows}
    assert set(report["enqueued"]) <= deliberately_sampled
    parquet = a.output / "next-round.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    assert pq.read_table(parquet).to_pylist() == rows
    # Use the vendored veRL Dataset itself: this does not instantiate a worker
    # or imply SQLAgentLoop accepts this experimental synthetic registry.
    from omegaconf import OmegaConf
    from verl.utils.dataset.rl_dataset import RLHFDataset
    loaded = RLHFDataset(str(parquet), evaluator.template.tokenizer, OmegaConf.create({
        "filter_overlong_prompts": False, "return_raw_chat": True,
        "cache_dir": str(a.output / "dataset-cache"),
    }))
    assert len(loaded) == len(rows)
    assert [loaded[i]["extra_info"]["task_id"] for i in range(len(loaded))] == [
        row["extra_info"]["task_id"] for row in rows
    ]
    assert all(set(row) == {"prompt", "data_source", "agent_name", "extra_info"} for row in rows)
    assert synthetic.gold_sql not in json.dumps(rows)
    # Instantiate the real pinned worker and invoke it on the actual dataset row.
    # The only stub is the generation server; SQLite, tokenizer, reward, and the
    # upstream AgentLoopOutput object all run normally.
    from hydra.utils import instantiate
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap

    commands = iter([
        "<tool_call>\n<function=list_tables>\n</function>\n</tool_call>",
        "<tool_call>\n<function=submit_sql>\n<parameter=sql>\n"
        + candidate.independent_sql + "\n</parameter>\n</function>\n</tool_call>",
    ])
    sent = []

    class ScriptedServer:
        async def generate(self, *, request_id, prompt_ids, sampling_params):
            sent.append(evaluator.template.decode(prompt_ids))
            answer = "Check.\n</think>\n\n" + next(commands)
            output = evaluator.template.encode(answer)
            assert 0 < len(output) <= sampling_params["max_tokens"]
            return SimpleNamespace(token_ids=output, log_probs=None)

    config = DictConfigWrap(OmegaConf.create({
        "actor_rollout_ref": {"rollout": {
            "prompt_length": 2048, "response_length": 2048,
            "multi_turn": {"max_assistant_turns": 2, "max_tool_response_length": 640},
        }},
        "trainer": {"sql_group_metrics_file": str(a.output / "group-metrics.jsonl")},
    }))
    registry = OmegaConf.load(a.manifest.with_name("agent.yaml"))
    worker = instantiate(
        next(entry for entry in registry if entry.name == AGENT_NAME),
        manifest=str(a.manifest), environment_config=str(a.environment_config),
        trainer_config=config, data_config=DictConfigWrap(OmegaConf.create({})),
        server_manager=ScriptedServer(), tokenizer=evaluator.template.tokenizer,
        processor=None, dataset_cls=RLHFDataset, hf_model_type="qwen3_5",
    )
    item = next(loaded[i] for i in range(len(loaded))
                if loaded[i]["extra_info"]["task_id"] == synthetic.question.task_id)
    try:
        asyncio.run(worker.run({"temperature": 1.0}, **item))
    except ValueError as exc:
        assert "declared BIRD Train pool" in str(exc)
    else:
        raise AssertionError("the normal worker must reject offline synthetic tasks")
    expect = {"expected_sha256": file_sha256(state), "expected_checkpoint": report["checkpoint"]}
    for field, reason in (("expected_sha256", "digest"), ("expected_checkpoint", "checkpoint")):
        try:
            worker.load_cpu_replay_snapshot(state, **{**expect, field: "modified"})
        except ValueError as exc:
            assert reason + " mismatch" in str(exc)
        else:
            raise AssertionError("worker accepted a mismatched replay snapshot")
    worker.load_cpu_replay_snapshot(state, **expect)
    rolled = asyncio.run(worker.run({"temperature": 1.0}, **item))
    reward = rolled.extra_fields["reward_extra_info"]
    assert rolled.reward_score == 1.0 and reward["acc"] == 1
    assert rolled.extra_fields["sql_status"] == "submitted"
    assert rolled.extra_fields["sql_failure_clause"] == ""
    assert len(sent) == 2 and all(synthetic.gold_sql not in text for text in sent)
    assert 0 in rolled.response_mask and 1 in rolled.response_mask and rolled.response_mask[-1] == 1
    report.update(generation="scripted_offline_fixture", scoring="real_BIRD_Train_SQLite",
                  similarity="SQLGlot_AST_CPU", next_batch_ids=[
                      [row["extra_info"]["task_id"] for row in batch] for batch in (rows1, rows2)],
                  practice_after_simulated_update=resumed.practice, generator_calls=generated,
                  real_training=False, api_calls=0, gpu_runs=0, verl_dataset_rows=len(loaded),
                  scripted_worker_reward=rolled.reward_score, scripted_worker_generations=len(sent))
    (a.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
