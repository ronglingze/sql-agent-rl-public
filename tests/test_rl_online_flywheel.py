import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.flywheel import online
from sql_agent_rl.rl.flywheel.state import Group, Retest


@pytest.mark.mock
def test_two_rounds_publish_and_restore_active_pool(monkeypatch, tmp_path, school, qwen):
    pytest.importorskip("verl")
    tasks = {f"bird-train-{i}": Task(Question(f"bird-train-{i}", "school", str(i)),
                                    f"SELECT name FROM pupils WHERE id = {i + 1}") for i in range(3)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(online, "agent_binding", lambda _: (manifest, Path("configs/environment.toml")))
    monkeypatch.setattr(online, "load_pool", lambda _: (tasks, school))
    replies = [(0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)]
    config = SimpleNamespace(data=SimpleNamespace(seed=42, max_response_length=1024,
                                                  train_batch_size=1, gen_batch_size=2),
                             actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=4)),
                             trainer=SimpleNamespace(resume_mode="disable"))
    options = SimpleNamespace(directory=str(tmp_path / "wheel"), round_steps=1, rounds=2, skip_limit=5,
                              environment_retries=0, token_budget=100000, final_token_reserve=16384,
                              retest_limit=10, api_requests=0, embedding_model=None)

    widths = []

    def generate(batch):
        metadata = batch.non_tensor_batch["extra_info"]
        widths.append(len(metadata))
        scores = [x for _ in range(len(metadata) // 4) for x in replies.pop(0)]
        return SimpleNamespace(non_tensor_batch={
            "sql_assessment_task_id": [item["task_id"] for item in metadata],
            "acc": scores, "sql_generated_tokens": [100] * len(metadata),
            "sql_failure_clause": ["Where", "", "", ""] * (len(metadata) // 4),
        })

    trainer = SimpleNamespace(config=config, tokenizer=qwen.tokenizer, global_steps=0,
                              async_rollout_manager=SimpleNamespace(generate_sequences=generate))
    runtime = online.OnlineFlywheel(trainer, options)
    runtime.initialize()
    assert widths == [8, 4]
    assert runtime.tokens == 1200
    assert runtime.wheel.stats["bird-train-0"].ema == 0
    assert runtime.wheel.stats["bird-train-0"].all_wrong == 1
    assert runtime.wheel.version == 1 and runtime.round == 1
    assert set(runtime.wheel.practice) == {"bird-train-1", "bird-train-2"}
    assert not replies, "initialization was the only independent sampling before Round 1"
    runtime.groups = {"discard": Group("bird-train-0", (0, 0, 0, 0), clause="Where"),
                      "keep": Group("bird-train-1", (0, 1, 0, 0))}
    assert runtime.finish_attempt(step=1, generation_batches=2, used=("keep",))
    assert runtime.wheel.stats["bird-train-0"].all_wrong == 2
    trainer.global_steps = 1
    checkpoint = tmp_path / "global_step_1"
    runtime.save(checkpoint)
    runtime.boundary(1)
    assert runtime.round == 2 and runtime.wheel.version == 2
    assert runtime.tokens == 1200
    assert set(runtime.wheel.practice) == {"bird-train-1", "bird-train-2"}
    runtime.lock.close()
    config.trainer.resume_mode = "resume_path"
    config.trainer.resume_from_path = str(checkpoint)
    resumed = online.OnlineFlywheel(trainer, options)
    assert resumed.round == 2 and resumed.wheel.practice == runtime.wheel.practice
    assert resumed.tokens == runtime.tokens
    assert len(next(resumed.batches())) == 2



@pytest.mark.mock
@pytest.mark.parametrize("reported", [None, ["bird-train-2"] * 4 + ["bird-train-1"] * 4])
def test_batched_assessment_rejects_missing_or_reordered_result_ids(reported):
    tasks = [
        Task(Question(f"bird-train-{index}", "school", str(index)), "SELECT 1")
        for index in (1, 2)
    ]

    def repeat(times, *, interleave):
        assert (times, interleave) == (4, True)
        return None

    metadata = {} if reported is None else {"sql_assessment_task_id": reported}
    manager = SimpleNamespace(generate_sequences=lambda _: SimpleNamespace(non_tensor_batch=metadata))
    runtime = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
    runtime.trainer = SimpleNamespace(async_rollout_manager=manager)
    runtime.wheel = SimpleNamespace(initial={task.question.task_id for task in tasks})
    runtime._inputs = lambda *_args, **_kwargs: SimpleNamespace(repeat=repeat)

    with pytest.raises(RuntimeError, match="lost or reordered task IDs"):
        runtime._retest_many(tasks)


def test_online_new_task_waits_for_practice_and_initializes_from_its_training_group():
    from sql_agent_rl.rl.flywheel.state import Flywheel, Stats

    key, synthetic = "bird-train-1", "bird-train-synthetic-1"
    tasks = {key: Task(Question(key, "school", "Original"), "SELECT id FROM pupils")}
    state = Flywheel(tasks)
    state.initialize({key: Retest((0, 0, 1, 0))})
    state.tasks[synthetic] = Task(Question(synthetic, "school", "New"), "SELECT name FROM pupils")
    state.stats[synthetic] = Stats()
    state.parents[synthetic] = key
    assert state.sample(2) == [key]
    state.practice[synthetic] = 0
    batches = [state.sample(2) for _ in range(5)]
    assert any(synthetic in batch for batch in batches)
    state.observe(0, 2, [Group(synthetic, (0, 1, 0, 0), used=True)], group_size=4)
    assert state.stats[synthetic].ema == 0.25
    assert state.stats[synthetic].last_model == 2
    assert synthetic not in state.practice


@pytest.mark.integration
@pytest.mark.mock
def test_quality_approved_candidate_enters_online_pool_without_independent_rollout(qwen_evaluator):
    from sql_agent_rl.rl.flywheel.state import Candidate, Flywheel

    key, synthetic = "bird-train-1", "bird-train-synthetic-1"
    parent = Task(Question(key, "school", "Who has ID 1?"), "SELECT name FROM pupils WHERE id = 1")
    candidate = Task(Question(synthetic, "school", "Who has ID 2?"),
                     "SELECT name FROM pupils WHERE id = 2")
    wheel = Flywheel({key: parent})
    wheel.initialize({key: Retest((0, 0, 0, 0), "Where")})
    outcome = wheel.boundary(
        "before-round-1", 0, verifier=qwen_evaluator.verifier,
        generate=lambda *_: iter([Candidate(candidate, "SELECT name FROM pupils WHERE id IN (2)", True)]),
    )
    assert outcome["evaluated"] == {}
    assert outcome["added"] == [synthetic]
    assert wheel.stats[synthetic].ema is None and synthetic in wheel.practice
    wheel.observe(0, 0, [Group(synthetic, (0, 1, 0, 0), used=True)], group_size=4)
    assert wheel.stats[synthetic].ema == 0.25 and synthetic not in wheel.practice


@pytest.mark.mock
def test_assessment_journal_replays_results_and_reserves_interrupted_calls(tmp_path):
    journal = tmp_path / "initial.jsonl"
    task1 = Task(Question("bird-train-1", "school", "One"), "SELECT 1")
    task2 = Task(Question("bird-train-2", "school", "Two"), "SELECT 2")

    def runtime():
        value = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
        value.options = SimpleNamespace(token_budget=2000)
        value.assistant_limit, value.tokens = 100, 0
        return value

    first = runtime()

    def interrupted(task):
        if task == task2:
            raise RuntimeError("worker lost")
        first.tokens += 10
        return Retest((0, 0, 0, 1))

    first.retest = interrupted
    assess = first._assessments(journal, limit=2, reserved_for_final=0)
    assert assess(task1).rewards == (0, 0, 0, 1)
    with pytest.raises(RuntimeError, match="worker lost"):
        assess(task2)

    restarted = runtime()

    def repeat(task):
        assert task == task2
        restarted.tokens += 10
        return Retest((1, 0, 1, 0))

    restarted.retest = repeat
    assess = restarted._assessments(journal, limit=2, reserved_for_final=0)
    assert tuple(assess(task1).rewards) == (0, 0, 0, 1)
    assert assess(task2).rewards == (1, 0, 1, 0)
    assert restarted.tokens == 420


def test_batched_assessment_preserves_budget_and_cached_tasks(tmp_path):
    journal = tmp_path / "initial.jsonl"
    tasks = [Task(Question(f"bird-train-{i}", "school", str(i)), "SELECT 1") for i in range(3)]

    def runtime():
        value = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
        value.options = SimpleNamespace(token_budget=1000)
        value.assistant_limit, value.tokens = 100, 0
        return value

    original = runtime()
    seen = []
    def dispatch(batch):
        seen.append([t.question.task_id for t in batch])
        return {t.question.task_id: (Retest((0, 1, 0, 0)), 200) for t in batch}

    original._retest_many = dispatch
    assess = original._assessments(journal, limit=3, reserved_for_final=200, batched=True)
    result = assess(tasks)
    assert seen == [["bird-train-0", "bird-train-1"]]
    assert original.tokens == 400 and result["bird-train-2"].rewards == ()
    resumed = runtime()
    resumed._retest_many = dispatch
    assert resumed._assessments(journal, limit=3, reserved_for_final=200, batched=True)(
        tasks)["bird-train-2"].rewards == (0, 1, 0, 0)
    assert resumed.tokens == 600 and seen[-1] == ["bird-train-2"]


@pytest.mark.mock
def test_retrieval_reuses_only_identical_index_and_keeps_gpu_recovery(monkeypatch):
    from sql_agent_rl.rl.flywheel import retrieval

    events = []
    index_inputs = []

    def index(tasks, *_args, **kwargs):
        index_inputs.append(dict(tasks))
        with kwargs["encoding_context"]():
            if "fail" in tasks:
                raise ValueError("encoding failed")
        return object()

    monkeypatch.setattr(retrieval, "SkeletonIndex", index)
    runtime = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
    runtime._cached_retrieval = None
    runtime.options = SimpleNamespace(embedding_model="cache", embedding_batch=4,
                                      embedding_length=2048, embedding_device="cuda:0")
    runtime.trainer = SimpleNamespace(checkpoint_manager=SimpleNamespace(
        sleep_replicas=lambda: events.append("sleep"), update_weights=lambda: events.append("wake")))
    t = Task(Question("a", "school", "q"), "SELECT 1")
    u = Task(Question("b", "school", "q"), "SELECT 2")
    first = runtime._embedding_index({"a": t})
    assert runtime._embedding_index({"a": t}) is first
    assert len(index_inputs) == 1 and events == ["sleep", "wake"]
    changed = runtime._embedding_index({"a": t, "b": u})
    assert changed is not first
    assert runtime._embedding_index({"b": u, "a": t}) is changed
    runtime.options.embedding_length = 1024
    third = runtime._embedding_index({"a": t, "b": u})
    assert third is not changed
    with pytest.raises(ValueError, match="encoding failed"):
        runtime._embedding_index({"fail": t})
    assert runtime._embedding_index({"a": t, "b": u}) is third
    assert len(index_inputs) == 4 and events == ["sleep", "wake"] * 4


@pytest.mark.mock
@pytest.mark.parametrize("budget, expected", [(400, [("a",), ("b",)]), (800, [("a", "b")])])
def test_final_batches_keep_order_refund_and_restart(tmp_path, budget, expected):
    tasks = {k: Task(Question(k, "school", k), "SELECT 1") for k in ("a", "b")}
    wheel = SimpleNamespace(tasks=tasks, confirmed={"a": 0, "b": 0})
    runtime = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
    runtime.tokens, runtime.assistant_limit = 0, 100
    runtime.options = SimpleNamespace(final_tasks_per_batch=2, retest_limit=2, token_budget=budget)
    calls = []
    a, b = Retest((0, 0, 1, 0)), Retest((1, 1, 1, 1))
    fixture = {"a": a, "b": b}

    def retest(batch):
        keys = tuple(x.question.task_id for x in batch)
        calls.append(keys)
        # Zero is a valid refund. It makes room for the next full reservation.
        return {key: (fixture[key], 0) for key in keys}

    runtime._retest_many = retest
    path = tmp_path / "final.jsonl"
    evaluate = runtime._final_assessor(wheel, path)
    assert [evaluate(tasks[k]) for k in tasks] == [a, b]
    assert calls == expected and runtime.tokens == 0
    runtime.tokens = 0
    restored = runtime._final_assessor(wheel, path)
    assert [list(restored(tasks[k]).rewards) for k in tasks] == [list(a.rewards), list(b.rewards)]
    assert calls == expected and runtime.tokens == 0


@pytest.mark.mock
def test_standalone_assessment_publishes_only_initial_state_and_reuses_it(tmp_path):
    from sql_agent_rl.rl.flywheel.state import Flywheel

    tasks = {f"bird-train-{i}": Task(Question(f"bird-train-{i}", "school", str(i)), "SELECT 1")
             for i in range(3)}
    value = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
    value.root = tmp_path
    value.wheel = Flywheel(tasks)
    value.config = SimpleNamespace(data=SimpleNamespace(gen_batch_size=2, train_batch_size=1),
                                   actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=8)))
    value.trainer = SimpleNamespace(global_steps=0)
    value.options = SimpleNamespace(final_token_reserve=0)
    value.tokens, value.round = 100, 1
    value.progress = None
    outcomes = dict(zip(sorted(tasks), (Retest((0, 0, 0, 0)), Retest((0, 1, 0, 0)), Retest((1, 1, 1, 1)))))
    calls = []
    def assess(batch):
        calls.extend(t.question.task_id for t in batch)
        return {t.question.task_id: outcomes[t.question.task_id] for t in batch}
    value._assessments = lambda *a, **kw: assess
    value._snapshot = lambda path, *args: path.write_text("{}")
    value.boundary = lambda *a, **kw: pytest.fail("assessment must not publish Round 0")
    value.initialize(assessment_only=True)
    assert calls == sorted(tasks)
    assert (tmp_path / "initialized.json").is_file()
    assert not (tmp_path / "round-0.json").exists()
    summary = value.assessment_summary()
    assert summary["success_histogram"] == {"0": 1, "1": 1, "2": 0, "3": 0, "4": 1}
    assert summary["observed_mixed_rate_4"] == pytest.approx(1 / 3)
    assert summary["unassessed"] == 0
    value.initialize(assessment_only=True)
    assert calls == sorted(tasks)


@pytest.mark.integration
@pytest.mark.mock
def test_real_online_retrieval_and_incremental_cache(tmp_path, qwen_evaluator, capsys):
    """Real CPU Qwen embeddings/FAISS/SQLite, controlled EMA and one candidate."""
    pytest.importorskip("faiss")
    from sql_agent_rl.rl.flywheel.state import Candidate, Flywheel

    model = Path(os.environ.get("SQL_AGENT_EMBEDDING_MODEL", str(
        Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B"
        / "snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")))
    if not (model / "model.safetensors").is_file():
        pytest.skip("local Qwen3-Embedding-0.6B weights unavailable")

    parent, neighbor, new = "bird-train-1", "bird-train-2", "bird-train-synthetic-1"
    tasks = {
        parent: Task(Question(parent, "school", "Who has ID 1?"),
                     "SELECT name FROM pupils WHERE id = 1"),
        neighbor: Task(Question(neighbor, "school", "Who has ID 4?"),
                       "SELECT name FROM pupils WHERE id = 4"),
    }
    candidate = Candidate(
        Task(Question(new, "school", "Who has ID 2 or 3?"),
             "SELECT name FROM pupils WHERE id IN (2, 3)"),
        "SELECT name FROM pupils WHERE id = 2 OR id = 3", True,
    )
    wheel = Flywheel(tasks)
    wheel.initialize({parent: Retest((0, 0, 0, 0), "Where"),
                      neighbor: Retest((0, 1, 0, 1))})
    calls, events = [], []

    def generate(task, skill, slots, *, round_number):
        calls.append((task.question.task_id, skill, slots, round_number))
        yield candidate

    runtime = online.OnlineFlywheel.__new__(online.OnlineFlywheel)
    runtime.root, runtime.wheel, runtime.round = tmp_path, wheel, 1
    runtime.pool_digest, runtime.tokens, runtime.assistant_limit = "fixture", 0, 100
    runtime._cached_retrieval = None
    runtime.evaluator = qwen_evaluator
    runtime.synthesis = None
    runtime.self_synthesis = SimpleNamespace(
        begin_boundary=lambda *_: None, generate=generate, round_spent=0)
    runtime.options = SimpleNamespace(
        embedding_model=str(model), embedding_batch=4, embedding_length=2048,
        embedding_device="cpu", embedding_cache=str(tmp_path / "vectors.sqlite3"),
        embedding_min_similarity=0.90, final_token_reserve=4000,
        round_steps=1, skip_limit=5,
    )
    runtime.trainer = SimpleNamespace(checkpoint_manager=SimpleNamespace(
        sleep_replicas=lambda: events.append("sleep"),
        update_weights=lambda: events.append("wake"),
    ))

    runtime.boundary(0, initial=True)
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()
                if line.startswith("{")]
    report = next(message["flywheel"] for message in messages if "flywheel" in message)
    first = next(message["embedding_index"] for message in messages if "embedding_index" in message)
    trace = report["retrieval"][parent]
    assert trace["selected"] == [neighbor] and trace["above_threshold"] == 1
    assert trace["top_scores"][0]["score"] >= 0.90
    assert calls == [(parent, "Filter", 1, 0)]
    assert report["added"] == [new] and set(runtime.wheel.practice) == {neighbor, new}
    assert runtime.wheel.stats[new].ema is None
    assert first["unique_skeletons"] == first["encoded_skeletons"] == 1
    assert set(report["timing_seconds"]) == {
        "diagnosis", "retrieval", "synthesis", "validation", "final_retest", "review", "total"}
    assert all(value >= 0 for value in report["timing_seconds"].values())
    assert report["timing_seconds"]["final_retest"] == 0

    # The next online index build sees the accepted task, encoding only its
    # new skeleton. Rebuilding after clearing RAM must hit the disk cache.
    second = runtime._embedding_index(runtime.wheel.tasks)
    assert second.stats["cached_skeletons"] == second.stats["encoded_skeletons"] == 1
    assert runtime._embedding_index(runtime.wheel.tasks) is second
    runtime._cached_retrieval = None
    third = runtime._embedding_index(runtime.wheel.tasks)
    assert third.stats["cached_skeletons"] == 2 and third.stats["encoded_skeletons"] == 0
    assert third.rank(parent, [neighbor], min_score=0.90) == [neighbor]
    assert events == ["sleep", "wake"] * 2
