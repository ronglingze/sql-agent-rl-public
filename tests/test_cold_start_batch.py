from types import SimpleNamespace

import pytest

from sql_agent_rl.sft.data.base import checkpoint_draw, draw_seed
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.evaluation import Evaluation
from sql_agent_rl.environment.agent import Trajectory
from sql_agent_rl.environment.verifier import Verdict


def test_seed_independent_and_reproducible():
    assert len({draw_seed("bird-train-1", i) for i in range(4)}) == 4
    assert draw_seed("bird-train-1", 0) != draw_seed("bird-train-2", 0)
    assert draw_seed("bird-train-1", 0) == draw_seed("bird-train-1", 0)


def test_checkpoint_resumes_only_scored_draws(tmp_path):
    task = Task(Question("bird-train-1", "db", "Question"), "SELECT 1")
    trace = Trajectory(task.question.task_id, task.question.db_id, "rev", [])
    outcomes = iter([Evaluation(trace, Verdict(None, "environment_error")),
                     Evaluation(trace, Verdict(1, "match"))])
    calls = []
    def evaluate(*args, **kwargs):
        calls.append(1)
        return next(outcomes)
    evaluator = SimpleNamespace(evaluate=evaluate)
    path = tmp_path / "draw.json"
    assert checkpoint_draw(path, task, 0, 42, evaluator, None).verdict.reward is None
    assert not path.exists() and path.with_suffix(".failed.json").exists()
    assert checkpoint_draw(path, task, 0, 42, evaluator, None).verdict.reward == 1
    assert checkpoint_draw(path, task, 0, 42, evaluator, None).verdict.reward == 1
    assert len(calls) == 2


def test_task_checkpoint_isolates_provider_failure(tmp_path):
    from sql_agent_rl.sft.data.base import checkpoint_task
    from sql_agent_rl.utils.deepseek import ProviderError
    from sql_agent_rl.sft.data.quality import Candidate

    task = Task(Question("bird-train-1", "db", "Question"), "SELECT 1")
    path = tmp_path / "task.json"
    row = Candidate("bird-train-1", "db", "easy", "self", "digest", {"messages": []}, 1)
    calls = []

    def process(item):
        assert item == task
        calls.append(item)
        if len(calls) == 1:
            raise ProviderError("judge_invalid_output")
        return {"task_id": item.question.task_id, "retryable": False}, [row]

    detail, rows = checkpoint_task(path, task, process)
    assert detail["retryable"] and detail["reason"] == "provider_unavailable"
    assert not rows and not path.exists()
    assert checkpoint_task(path, task, process)[1] == [row]
    assert checkpoint_task(path, task, process)[1] == [row]
    assert len(calls) == 2


def test_unscorable_task_is_not_completed(tmp_path):
    from sql_agent_rl.sft.data.base import checkpoint_task

    task = Task(Question("bird-train-1", "db", "Question"), "SELECT 1")
    path = tmp_path / "task.json"
    assert checkpoint_task(path, task, lambda _: ({"retryable": True}, []))[0]["retryable"]
    assert not path.exists()


@pytest.mark.mock
@pytest.mark.integration
@pytest.mark.parametrize("max_concurrent_rollouts", [1, 4, 8])
def test_four_stages_resume_with_local_assisted_self(tmp_path, school, qwen, monkeypatch, max_concurrent_rollouts):
    import json
    from pathlib import Path
    from sql_agent_rl.sft.data import base as batch, assisted as teacher
    from sql_agent_rl.sft.data import quality, reconstruction as reconstruction_stage
    from sql_agent_rl.sft.data.components import common as stages
    from sql_agent_rl.utils.split import split_train
    from sql_agent_rl.utils.deepseek import ProviderError
    from sql_agent_rl.utils.progress import current
    from sql_agent_rl.environment.bird import load_tasks
    from sql_agent_rl.sft.data.quality import AuditDecision
    from helpers import answer, script

    train = tmp_path / "train.json"
    train.write_text(json.dumps([
        {"question_id": 1, "db_id": "school", "question": "First: list IDs.",
         "SQL": "SELECT id FROM pupils"},
        {"question_id": 2, "db_id": "school", "question": "Second: list IDs.",
         "SQL": "SELECT id FROM pupils"},
        {"question_id": 3, "db_id": "a-internal", "question": "Validation.", "SQL": "SELECT 1"},
    ]))
    train_hash = batch.digest(train)
    partition = split_train(load_tasks(train, "train"), {"official-dev"})
    assert partition.train_db_ids == ("school",)
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({
        "train_file_sha256": train_hash, "train_revision": "fixture",
        "reserved_dev_db_ids": ["official-dev"], "train_db_ids": partition.train_db_ids,
        "validation_db_ids": partition.validation_db_ids,
    }))
    monkeypatch.setattr(batch, "TRAIN_SHA256", train_hash)
    monkeypatch.setattr(batch, "DEV_DATABASES", frozenset({"official-dev"}))
    monkeypatch.setattr(batch.QwenTemplate, "load", lambda *a, **kw: qwen)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("SQL_AGENT_API_KEY", raising=False)
    generated, taught, reviewed, used_endpoints = [], [], [], []
    allow_review = False
    fail_assisted = True

    def backend(endpoint, model, sampling, eos, **kwargs):
        scripted = None

        def generate(prompt, *call):
            nonlocal scripted
            used_endpoints.append(endpoint)
            assert current.get() is not None
            if scripted is None:
                text = qwen.decode(prompt)
                if "Suggested database inspection targets" in text:
                    assert "First:" in text and "SELECT id FROM pupils" not in text
                    if fail_assisted and sampling["seed"] in {
                        draw_seed("bird-train-1", 6), draw_seed("bird-train-1", 7)
                    }:
                        from sql_agent_rl.environment.agent import GenerationError
                        raise GenerationError("fixture_backend_down")
                    taught.append(1)
                    sql = "SELECT id FROM pupils"
                else:
                    generated.append(1)
                    sql = "SELECT 7" if "First:" in text else "SELECT id FROM pupils"
                # Production Quality requires a successful execute_sql before submit_sql.
                scripted = script(qwen, [answer("execute_sql", "sql", sql),
                                         answer("submit_sql", "sql", sql)])
            return scripted(prompt, *call)
        return generate

    def forbidden(*a, **kw):
        pytest.fail("unexpected generation backend")

    class Chat:
        model = "fixture-teacher"

        def __init__(self, *, reasoning_effort="high"):
            self.reasoning_effort = reasoning_effort


    def judge(chat, messages, **kwargs):
        assert chat.reasoning_effort == "low"
        assert "Suggested database inspection targets" not in json.dumps(messages)
        progress = current.get()
        if not progress.begin_request():
            raise ProviderError("deepseek_request_limit")
        try:
            reviewed.append(kwargs["source"])
            if kwargs["source"] == "self" and not allow_review:
                raise ProviderError("judge_invalid_output")
            return AuditDecision(True, "fixture")
        finally:
            progress.end_request({"total_tokens": 1}, 0)

    monkeypatch.setattr(batch, "VLLMCompletions", backend)
    monkeypatch.setattr(stages, "judge", forbidden)
    monkeypatch.setattr(quality, "DeepSeekChat", Chat)
    from sql_agent_rl.sft.data.components import reconstruct as reconstruction
    local_rebuilt = []

    def local_reconstructor(endpoint, model, sampling, stop_token_ids):
        def generate(prompt, limit, timeout):
            assert "Suggested database inspection targets" not in qwen.decode(prompt)
            local_rebuilt.append(1)
            return qwen.encode('{"reasoning":"Submit the requested IDs."}<|im_end|>')
        return generate

    monkeypatch.setattr(reconstruction, "VLLMCompletions", local_reconstructor)

    args = SimpleNamespace(
        max_concurrent_tasks=2, max_concurrent_rollouts=max_concurrent_rollouts, num_tasks=2, teacher=False, judge=False, allow_large=False,
        model_revision=batch.BASE_REVISION, tokenizer=tmp_path / batch.BASE_REVISION,
        model="fixture", endpoint="http://127.0.0.1:8000/v1/completions",
        train_file=train, split_manifest=manifest, databases=tmp_path,
        config=Path(__file__).resolve().parents[1] / "configs" / "environment.toml",
        db_id=[], task_id=[], output=tmp_path / "base", resume=False,
    )
    base = batch.build(args)
    assert base == {"tasks": 2, "hard_tasks": 1, "valid_draws": 8, "retryable_tasks": 0}
    assert len(generated) == 8 and not taught and not reviewed
    stats = json.loads((args.output / "progress.json").read_text())
    assert stats["requests"] == stats["requests_with_usage"] == 16
    assert stats["usage"]["total_tokens"] > 0
    assert 1 <= stats["peak_in_flight"] <= max_concurrent_rollouts
    assert set(used_endpoints) == {args.endpoint}
    assert not (args.output / "sft_candidates.jsonl").exists()
    assert json.loads((args.output / "run.json").read_text())["generation"] == "real"
    args.resume = True
    args.max_concurrent_rollouts = 1 if max_concurrent_rollouts == 4 else 4
    assert batch.build(args) == base and len(generated) == 8
    assert json.loads((args.output / "progress.json").read_text())["requests"] == 0
    manifest = args.output / "run.json"
    original = manifest.read_text()
    stale = json.loads(original)
    assert stale.pop("system_prompt_sha256") == batch.system_prompt_sha256()
    manifest.write_text(json.dumps(stale))
    try:
        with pytest.raises(ValueError, match="identical run identity"):
            batch.build(args)
        with pytest.raises(ValueError, match="System Prompt changed"):
            stages.completed_run(args.output, "base")
    finally:
        manifest.write_text(original)

    # A separately marked Mock run cannot enter a paid or export stage.
    args.output = tmp_path / "mock"
    args.resume = False
    args.mock_endpoint_for_testing = True
    batch.build(args)
    args.base_run = args.output
    args.output = tmp_path / "teacher"
    with pytest.raises(ValueError, match="real pinned Train"):
        teacher.build(args)
    args.output = args.base_run
    args.resume = True
    args.mock_endpoint_for_testing = False
    with pytest.raises(ValueError, match="identical run identity"):
        batch.build(args)

    # Assisted Self needs vLLM but no DeepSeek key or paid request.
    args.base_run = tmp_path / "base"
    args.output = tmp_path / "teacher"
    args.resume = False
    args.max_api_requests = 1  # Must not limit local generation.
    assert teacher.build(args)["retryable_tasks"] == 1
    assert len(taught) == 2 and not reviewed
    args.resume = True
    fail_assisted = False
    result = teacher.build(args)
    assert result == {"tasks": 1, "valid_draws": 4, "matched_draws": 4, "retryable_tasks": 0}
    assert len(taught) == 4 and not reviewed
    for path in (args.output / "teacher").glob("*.json"):
        if path.name.endswith(".failed.json"):
            continue
        record = json.loads(path.read_text())
        context = record["generation_context"]
        original = record["trajectory"]["messages"][0]
        assert context["source"] == "gold_assisted"
        assert "Suggested database inspection targets" in context["hint"]
        assert context["system_message"]["content"] == original["content"] + context["hint"]
        assert "Suggested database inspection targets" not in json.dumps(record["trajectory"]["messages"])
        from sql_agent_rl.environment.agent import _digest
        ids = qwen.render([context["system_message"], record["trajectory"]["messages"][1]],
                          generation_prompt=True)
        assert _digest(ids) == record["trajectory"]["steps"][0]["prompt_sha256"]
    stats = json.loads((args.output / "progress.json").read_text())
    assert stats["request_limit"] is None
    assert stats["requests"] == stats["requests_with_usage"] == 4
    assert teacher.build(args) == result and len(taught) == 4
    args.teacher_run = args.output
    assert json.loads((args.teacher_run / "run.json").read_text())["purpose"] == "assisted_self_rollouts_only"

    # Reconstruction is independent: no Rollout, Judge, or paid requests.
    monkeypatch.setattr(batch, "VLLMCompletions", forbidden)
    args.output = tmp_path / "reconstruction"
    args.resume = False
    result = reconstruction_stage.build(args)
    assert result["retryable_tasks"] == 0 and result["reconstructed"] == 1
    assert len(local_rebuilt) == 2 and not reviewed
    assert not (args.output / "sft_candidates.jsonl").exists()
    stats = json.loads((args.output / "progress.json").read_text())
    assert stats["requests"] == 0 and stats["local_reconstruction"]["requests"] == 2
    args.resume = True
    assert reconstruction_stage.build(args) == result and len(local_rebuilt) == 2
    args.reconstruction_run = args.output
    # No subsequent Quality run is allowed to regenerate Think.
    monkeypatch.setattr(reconstruction, "VLLMCompletions", forbidden)
    monkeypatch.setattr(stages, "judge", judge)
    args.output = tmp_path / "quality"
    args.resume = False
    args.judge_backend = "deepseek"
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        quality.build(args)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-only")
    args.max_api_requests = 2
    result = quality.build(args)
    assert result["retryable_tasks"] == 1
    assert not (args.output / "sft_candidates.jsonl").exists()
    from sql_agent_rl.sft.data import selection
    with pytest.raises(ValueError, match="retryable tasks"):
        selection.build(args.output, tmp_path / "selection-partial")
    partial = selection.build(args.output, tmp_path / "selection-partial", allow_retryable=True)
    assert partial["retryable_tasks"] == 1
    assert reviewed.count("gold_assisted") == 1
    allow_review = True
    args.resume = True
    result = quality.build(args)
    assert result["retryable_tasks"] == 0
    from sql_agent_rl.sft.data import selection
    selection_root = tmp_path / "selection"
    assert not (args.output / "sft_candidates.jsonl").exists()
    selected = selection.build(args.output, selection_root)
    assert selected["self_candidates"] == 1 and selected["teacher_candidates"] == 1
    assert len(taught) == 4 and reviewed.count("gold_assisted") == 1
    assert len(local_rebuilt) == 2
    assert reviewed.count("self") == 2
    assert json.loads((args.output / "run.json").read_text())["judge_reasoning_effort"] == "low"
    monkeypatch.setenv("JUDGE_REASONING_EFFORT", "high")
    with pytest.raises(ValueError, match="identical stage identity"):
        quality.build(args)
    monkeypatch.delenv("JUDGE_REASONING_EFFORT")
    details = json.loads((args.output / "decisions.json").read_text())
    self_outcomes = next(d["candidate_outcomes"] for d in details if d["difficulty"] == "easy")
    assert [a.get("duplicate_of") for a in self_outcomes] == [None, 0, 0, 0]
    lines = (selection_root / "sft_candidates.jsonl").read_text().splitlines()
    assert len(lines) == 2 and all("Suggested database inspection targets" not in line for line in lines)
    assisted = next(d["candidate_outcomes"] for d in details if d["difficulty"] == "hard")
    assert [a.get("duplicate_of") for a in assisted] == [None, 0, 0, 0]
    exported = json.loads((selection_root / "manifest.json").read_text())
    assert exported["generation"] == "real" and exported["reviewed"] is False
    assert exported["dataset_sha256"] == batch.digest(selection_root / "sft_candidates.jsonl")

    # Compare default local Judge using the same independent reconstruction run.
    prior_quality = selection_root
    prior_cache = {p.name: p.read_bytes() for p in (args.reconstruction_run / "reconstructions").glob("*.json")}
    prior_reconstruction = (args.reconstruction_run / "decisions.json").read_bytes()
    prior_output = (prior_quality / "sft_candidates.jsonl").read_bytes()
    from sql_agent_rl.sft.data.components import local_judge

    def local_backend(endpoint, model, sampling, stop_token_ids):
        def generate(prompt, limit, timeout):
            assert "You are a strict Text-to-SQL training-data auditor" in qwen.decode(prompt)
            raise AssertionError("fixture Judge bypasses generation")
        return generate

    monkeypatch.setattr(local_judge, "VLLMCompletions", local_backend)
    monkeypatch.setattr(quality, "DeepSeekChat", forbidden)
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    def local_review(chat, messages, **kwargs):
        assert chat.identity["backend"] == "qwen_local"
        current.get().record_local_judge(10, 5, 0)
        return AuditDecision(True, "local fixture")
    monkeypatch.setattr(stages, "judge", local_review)
    args.output = tmp_path / "quality-local"
    args.resume = False
    del args.judge_backend  # Verify Qwen is the actual default.
    result = quality.build(args)
    assert result["retryable_tasks"] == 0
    assert selection.build(args.output, tmp_path / "selection-local")["teacher_candidates"] == 1
    assert len(local_rebuilt) == 2
    assert {p.name: p.read_bytes() for p in (args.reconstruction_run / "reconstructions").glob("*.json")} == prior_cache
    assert (args.reconstruction_run / "decisions.json").read_bytes() == prior_reconstruction
    assert (prior_quality / "sft_candidates.jsonl").read_bytes() == prior_output
    stats = json.loads((args.output / "progress.json").read_text())
    assert stats["requests"] == 0 and stats["local_judge"]["requests"] == 2
    assert "local_reconstruction" not in stats
    args.resume = True

    # Changing upstream bytes invalidates downstream resume, even when paths match.
    run_path = args.teacher_run / "run.json"
    run = json.loads(run_path.read_text())
    run_path.write_text(json.dumps(run | {"teacher_runtime_version": -1}))
    with pytest.raises(ValueError, match="Teacher run does not match Base run"):
        quality.build(args)
    run_path.write_text(json.dumps(run | {"extra": "changed"}))
    with pytest.raises(ValueError, match="Reconstruction run does not match Base and Teacher inputs"):
        quality.build(args)


@pytest.mark.parametrize(("endpoint", "judge", "teacher"), [
    ("https://example.invalid/v1/completions", False, False),
    ("http://127.0.0.1/v1/completions", True, False),
    ("http://127.0.0.1/v1/completions", False, True),
])
def test_mock_requires_loopback_without_paid_services(endpoint, judge, teacher):
    from sql_agent_rl.sft.data.base import build

    with pytest.raises(ValueError, match="literal loopback HTTP"):
        build(SimpleNamespace(max_concurrent_tasks=1, num_tasks=1, endpoint=endpoint, judge=judge, teacher=teacher,
                              mock_endpoint_for_testing=True))
