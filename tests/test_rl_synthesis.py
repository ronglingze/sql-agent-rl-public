import json
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.flywheel.synthesis import TeacherSynthesis


@pytest.mark.mock
@pytest.mark.integration
def test_synthesis_checks_real_sqlite_and_hides_gold_from_forward_request(qwen_evaluator, tmp_path):
    query = "SELECT name FROM pupils WHERE id BETWEEN 1 AND 2"
    answers = iter([{"sql": query}, {"question": "Which names have IDs 1 or 2?"},
                    {"sql": "SELECT name FROM pupils WHERE id IN (1, 2)"}, {"pass": True}])
    calls = []

    def complete(messages, **_):
        calls.append(messages)
        return {"content": json.dumps(next(answers))}

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    synth = TeacherSynthesis(qwen_evaluator, tmp_path, request_budget=12, max_prompt_tokens=1024,
                             chat=SimpleNamespace(complete=complete))
    candidate = synth.propose(parent, "Filter")
    assert candidate and candidate.semantic_approved
    assert query not in json.dumps(calls[2])
    assert set(json.loads(calls[2][1]["content"])) == {"schema", "question", "evidence"}
    assert synth.spent == 12
    assert synth.propose(parent, "Filter") is None
    assert len(calls) == 4


@pytest.mark.mock
def test_synthesis_stops_after_instantiation_for_normalized_duplicate(
    qwen_evaluator, tmp_path, monkeypatch,
):
    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    other = Task(Question("bird-train-2", "school", "Who has ID 2?"),
                 "SELECT name FROM pupils WHERE id = 2")
    calls = []

    def complete(messages, **_):
        calls.append(messages)
        assert len(calls) == 1, "duplicate SQL must not use any downstream call"
        return {"content": json.dumps({"sql": "select NAME from PUPILS where ID=2;"})}

    def unexpected_sql(*args, **kwargs):
        pytest.fail("known duplicate must not use a sandbox execution")

    monkeypatch.setattr(qwen_evaluator.environment.sandbox, "execute", unexpected_sql)
    synth = TeacherSynthesis(qwen_evaluator, tmp_path, request_budget=12, max_prompt_tokens=1024,
                             originals=[parent, other], chat=SimpleNamespace(complete=complete))
    assert synth.propose(parent, "Filter") is None
    assert len(calls) == 1
    assert synth.spent == 3
    assert not (tmp_path / "candidate-review.jsonl").exists()


@pytest.mark.mock
@pytest.mark.parametrize("budget, proposals", [(11, 0), (12, 1), (15, 2)])
def test_boundary_rechecks_budget_before_each_teacher_proposal(qwen_evaluator, tmp_path, budget, proposals):
    from sql_agent_rl.rl.flywheel.online import OnlineFlywheel
    from sql_agent_rl.rl.flywheel.state import Flywheel, Retest

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    calls = []

    def complete(messages, **_):
        calls.append(messages)
        # Duplicate or invalid proposals fail after just the first reserved stage.
        return {"content": json.dumps({"sql": parent.gold_sql})}

    runtime = OnlineFlywheel.__new__(OnlineFlywheel)
    runtime.root, runtime.round, runtime.tokens, runtime.assistant_limit = tmp_path, 1, 0, 10
    runtime.wheel = Flywheel({parent.question.task_id: parent})
    runtime.wheel.initialize({parent.question.task_id: Retest((0, 0, 0, 0), "Where")})
    runtime.evaluator = qwen_evaluator
    runtime.options = SimpleNamespace(embedding_model=None, final_token_reserve=40, round_steps=1, skip_limit=2)
    runtime._snapshot = lambda *_args, **_kwargs: None
    runtime.synthesis = TeacherSynthesis(qwen_evaluator, tmp_path, request_budget=budget,
                                        max_prompt_tokens=1024, chat=SimpleNamespace(complete=complete))
    runtime.boundary(0, initial=True)
    assert len(calls) == proposals
    assert runtime.synthesis.spent == 3 * proposals
    assert not (tmp_path / "candidate-review.jsonl").exists()
    assert len(runtime.wheel.tasks) == 1


@pytest.mark.mock
@pytest.mark.parametrize("evidence, approved", [
    ("", True),
    ("Use WHERE id BETWEEN 1 AND 2", False),
])
def test_live_policy_synthesis_uses_client_and_charges_actual_tokens(qwen_evaluator, tmp_path, evidence, approved):
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis

    query = "SELECT name FROM pupils WHERE id BETWEEN 1 AND 2"
    answers = iter([{"sql": query}, {"question": "Which names have IDs 1 or 2?", "evidence": evidence},
                    {"sql": "SELECT name FROM pupils WHERE id IN (1, 2)"},
                    {"pass": approved, "reason": "Both answer the question." if approved else "Evidence gives a SQL filter."}])
    tokenizer = qwen_evaluator.template.tokenizer
    calls, charged = [], [0]

    async def generate(request, *, prompt_ids, sampling_params):
        calls.append((tokenizer.decode(prompt_ids), sampling_params))
        return SimpleNamespace(token_ids=tokenizer.encode(json.dumps(next(answers)), add_special_tokens=False))

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    example = Task(Question("bird-train-2", "school", "Who has ID 4?", "LEGACY_HINT_SENTINEL"),
                   "SELECT name FROM pupils WHERE id = 4")
    synth = SelfSynthesis(qwen_evaluator, tmp_path, client=SimpleNamespace(generate=generate),
                          tokenizer=tokenizer, max_context=16384, max_tokens=128, round_token_budget=512,
                          remaining=lambda: 512 - charged[0], charge=lambda n: charged.__setitem__(0, charged[0] + n),
                          max_prompt_tokens=1024, originals=[parent, example])
    synth.begin_boundary(0, 0, {task.question.task_id: task for task in (parent, example)})
    candidate = synth.propose(parent, "Filter")
    if approved:
        assert candidate and candidate.semantic_approved
        assert candidate.task.question.evidence == ""
    else:
        assert candidate is None
        outcome, = synth.outcomes.values()
        assert outcome["rejection"]["reason"] == "semantic_rejected"
    assert query not in calls[2][0] and parent.gold_sql not in calls[2][0]
    assert len(calls) == 4 and calls[2][1]["temperature"] == 0
    assert "plausible analytical task" in calls[0][0]
    assert "Default to an empty evidence string" in calls[1][0]
    assert "Who has ID 4?" in calls[1][0] and "LEGACY_HINT_SENTINEL" not in calls[1][0]
    assert "Reject evidence that repeats the question" in calls[3][0]
    assert "incompatible units" in calls[3][0]
    rows = [json.loads(line) for line in synth.journal.read_text().splitlines()]
    assert 0 < charged[0] == synth.round_spent == sum(row["charged"] for row in rows) < 512
    assert not synth.can_propose()
    assert (tmp_path / "self-candidate-review.jsonl").exists() == approved
    assert not (tmp_path / "api-reservations.jsonl").exists()


@pytest.mark.mock
def test_local_boundary_admits_without_retest(qwen_evaluator, tmp_path):
    from sql_agent_rl.rl.flywheel.online import OnlineFlywheel
    from sql_agent_rl.rl.flywheel.state import Candidate, Flywheel, Retest

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    new = Task(Question("bird-train-synthetic-1", "school", "Who has ID 2?"),
               "SELECT name FROM pupils WHERE id = 2")
    runtime = OnlineFlywheel.__new__(OnlineFlywheel)
    runtime.root, runtime.round, runtime.tokens, runtime.assistant_limit = tmp_path, 1, 0, 10
    runtime.wheel = Flywheel({parent.question.task_id: parent})
    runtime.wheel.initialize({parent.question.task_id: Retest((0, 0, 0, 0), "Where")})
    runtime.evaluator = qwen_evaluator
    runtime.options = SimpleNamespace(embedding_model=None, final_token_reserve=40, round_steps=1, skip_limit=2)
    runtime._snapshot = lambda *_args, **_kwargs: None
    runtime.synthesis = None
    proposals = iter([Candidate(new, new.gold_sql, True), None, None])
    runtime.self_synthesis = SimpleNamespace(begin_boundary=lambda *_: None,
                                              generate=lambda *_, **__: proposals, round_spent=0)
    runtime.boundary(0, initial=True)
    assert runtime.wheel.stats[new.question.task_id].ema is None
    assert new.question.task_id in runtime.wheel.practice
    assert next(proposals, "exhausted") == "exhausted"  # two missing slots still permit only three tries


@pytest.mark.mock
def test_self_synthesis_feedback_and_attempt_cap_survive_restart(qwen_evaluator, tmp_path):
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis

    parent = Task(Question("bird-train-1", "school", "Group pupils by name"),
                  "SELECT name, COUNT(*) FROM pupils GROUP BY name")
    tasks = {parent.question.task_id: parent}
    tokenizer = qwen_evaluator.template.tokenizer
    prompts = []

    async def generate(request, *, prompt_ids, sampling_params):
        prompts.append(tokenizer.decode(prompt_ids))
        # Executable global aggregate, but does not train the specific GROUP BY skill.
        return SimpleNamespace(token_ids=tokenizer.encode(
            json.dumps({"sql": "SELECT COUNT(*) FROM pupils"}), add_special_tokens=False))

    def runtime():
        charged = [0]
        synth = SelfSynthesis(qwen_evaluator, tmp_path, client=SimpleNamespace(generate=generate),
                              tokenizer=tokenizer, max_context=16384, max_tokens=128,
                              round_token_budget=4096, remaining=lambda: 4096 - charged[0],
                              charge=lambda n: charged.__setitem__(0, charged[0] + n),
                              max_prompt_tokens=1024, originals=tasks.values())
        synth.begin_boundary(1, 100, tasks)
        return synth, charged

    first, charged = runtime()
    assert list(first.generate(parent, "Aggregation", 2, round_number=1)) == [None] * 3
    assert len(prompts) == 3
    assert "GROUP BY is mandatory" in prompts[0]
    assert "previous_failure" in prompts[1] and "missing_target_clause" in prompts[1]
    assert "previous_failure" in prompts[2]
    resumed, restored = runtime()
    assert list(resumed.generate(parent, "Aggregation", 2, round_number=1)) == [None] * 3
    assert len(prompts) == 3 and restored[0] == charged[0]
    rows = [json.loads(line) for line in resumed.journal.read_text().splitlines()]
    assert [row["attempt"] for row in rows if row.get("event") == "attempt_started"] == [1, 2, 3]
    assert all(row["model_step"] == 100 and row["parent"] == parent.question.task_id for row in rows)


@pytest.mark.mock
def test_self_synthesis_replays_approved_candidate_without_generation(qwen_evaluator, tmp_path):
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    tasks = {parent.question.task_id: parent}
    tokenizer = qwen_evaluator.template.tokenizer
    answers = iter([{"sql": "SELECT name FROM pupils WHERE id BETWEEN 1 AND 2"},
                    {"question": "Which names have IDs 1 or 2?"},
                    {"sql": "SELECT name FROM pupils WHERE id IN (1, 2)"},
                    {"pass": True, "reason": "Both answer the same question."}])
    calls = []

    async def generate(request, *, prompt_ids, sampling_params):
        calls.append(request)
        return SimpleNamespace(token_ids=tokenizer.encode(json.dumps(next(answers)), add_special_tokens=False))

    def runtime():
        charged = [0]
        synth = SelfSynthesis(qwen_evaluator, tmp_path, client=SimpleNamespace(generate=generate),
                              tokenizer=tokenizer, max_context=16384, max_tokens=128,
                              round_token_budget=4096, remaining=lambda: 4096 - charged[0],
                              charge=lambda n: charged.__setitem__(0, charged[0] + n),
                              max_prompt_tokens=1024, originals=tasks.values())
        synth.begin_boundary(1, 100, tasks)
        return synth, charged

    first, charged = runtime()
    candidate = next(first.generate(parent, "Filter", 2, round_number=1))
    assert candidate is not None
    resumed, restored = runtime()
    replayed = next(resumed.generate(parent, "Filter", 2, round_number=1))
    assert replayed == candidate and len(calls) == 4 and restored == charged


@pytest.mark.mock
def test_self_synthesis_interrupted_attempt_counts_on_resume(qwen_evaluator, tmp_path):
    from sql_agent_rl.rl.flywheel.synthesis import SelfSynthesis

    parent = Task(Question("bird-train-1", "school", "Who has ID 3?"),
                  "SELECT name FROM pupils WHERE id = 3")
    tasks = {parent.question.task_id: parent}
    tokenizer = qwen_evaluator.template.tokenizer
    calls = []

    async def interrupted(request, **kwargs):
        calls.append(request)
        raise RuntimeError("worker interrupted")

    async def reject(request, **kwargs):
        calls.append(request)
        return SimpleNamespace(token_ids=tokenizer.encode('{"sql": "SELECT 1"}', add_special_tokens=False))

    def runtime(client):
        charged = [0]
        synth = SelfSynthesis(qwen_evaluator, tmp_path, client=SimpleNamespace(generate=client),
                              tokenizer=tokenizer, max_context=16384, max_tokens=128,
                              round_token_budget=4096, remaining=lambda: 4096 - charged[0],
                              charge=lambda n: charged.__setitem__(0, charged[0] + n),
                              max_prompt_tokens=1024, originals=tasks.values())
        synth.begin_boundary(1, 100, tasks)
        return synth, charged

    first, charged = runtime(interrupted)
    with pytest.raises(RuntimeError, match="worker interrupted"):
        next(first.generate(parent, "Filter", 2, round_number=1))
    assert charged[0] == 128
    resumed, restored = runtime(reject)
    assert restored[0] == 128
    assert list(resumed.generate(parent, "Filter", 2, round_number=1)) == [None] * 3
    assert len(calls) == 3
