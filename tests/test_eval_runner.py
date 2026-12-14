"""Staged evaluation must preserve the shared evaluator and fail closed on stale output."""

import json
from threading import Barrier

import pytest

from helpers import CharacterTemplate, answer, script
from sql_agent_rl.environment.agent import GenerationError
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluation, Evaluator, Prediction, VLLMCompletions
from sql_agent_rl.evaluation import cli
from sql_agent_rl.evaluation.benchmarks.bird import BirdScorer
from sql_agent_rl.evaluation.metrics import summarize
from sql_agent_rl.evaluation.report import compare
from sql_agent_rl.evaluation.runner import exclusive_output, predict, score


def _manifest(tasks, model="base"):
    return {"inputs": {"benchmark": "bird", "task_ids": [t.question.task_id for t in tasks]},
            "tokenizer_revision": CharacterTemplate.revision, "model": model, "model_revision": "rev"}


def _tasks():
    return [Task(Question(str(i), "school", f"Question number {i}"), "SELECT id FROM pupils")
            for i in range(3)]


def _submit(template):
    return template.encode(answer("submit_sql", "sql", "SELECT id FROM pupils"))


def test_public_imports_and_exclusive_output(tmp_path):
    from sql_agent_rl.evaluation.evaluator import Evaluation as SharedEvaluation
    from sql_agent_rl.evaluation.inference import VLLMCompletions as Completions
    assert SharedEvaluation is Evaluation and Completions is VLLMCompletions
    with exclusive_output(tmp_path):
        with pytest.raises(ValueError, match="owns"):
            with exclusive_output(tmp_path):
                pytest.fail("second writer acquired the lock")


@pytest.mark.mock
@pytest.mark.integration
def test_prediction_matches_legacy_training_and_scoring(school, settings):
    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)
    task = _tasks()[0]

    def backend():
        calls = 0

        def generate(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise GenerationError("temporary_failure")
            return _submit(template)
        return generate

    old = evaluator.evaluate(task, backend())
    new = evaluator.predict(task.question, backend())
    assert old.verdict.reward == 1
    assert old.trajectory == new.trajectory and old.earlier_attempts == new.earlier_attempts
    assert len(new.earlier_attempts) == 1
    assert old.to_dict()["tokens"] == new.to_dict()["tokens"]
    assert Prediction.from_dict(new.to_dict()) == new
    assert evaluator.evaluate(task, backend(), training=True).verdict.reward == 1


@pytest.mark.mock
@pytest.mark.integration
def test_parallel_prediction_order_scoring_and_coverage(school, settings, tmp_path):
    template = CharacterTemplate()
    environment = Environment(school, settings)
    evaluator = Evaluator(environment, template)
    tasks = _tasks()
    tasks[1] = Task(tasks[1].question, "SELECT missing_reference_column FROM pupils")
    barrier = Barrier(2, timeout=10)

    def generate(prompt, *args):
        assert "missing_reference_column" not in template.decode(prompt)
        if "number 2" not in template.decode(prompt):
            barrier.wait()
        return _submit(template)

    output = tmp_path / "out"
    manifest = _manifest(tasks)
    with exclusive_output(output):
        predict(output, [t.question for t in tasks], evaluator, generate, manifest, workers=2)
    predictions = (output / "predictions.jsonl").read_text()
    assert "missing_reference_column" not in predictions
    records = [json.loads(line) for line in predictions.splitlines()]
    assert [row["task_id"] for row in records] == ["0", "1", "2"]
    assert all("execution" not in r and "reward" not in r for r in records)
    assert not (output / "scores.jsonl").exists()
    summary = score(output, tasks, manifest, BirdScorer(environment.sandbox), {}, workers=2)
    ex = summary["metrics"]["ex"]
    assert ex["coverage"] == 2 / 3 and ex["accuracy"] is None and ex["accuracy_on_scored"] == 1
    assert summary["submit_rate"] == 1 and summary["mean_tool_calls"] == 1
    assert summary["mean_assistant_tokens"] == len(_submit(template))
    assert compare([output])[0]["ex_common_count"] == 2
    (output / "scores.jsonl").write_text("")
    with pytest.raises(ValueError, match="digest"):
        compare([output])


@pytest.mark.mock
def test_resume_only_missing_and_reject_changes(school, settings, tmp_path):
    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)
    tasks = _tasks()
    questions = [t.question for t in tasks]
    manifest = _manifest(tasks)
    seen = []

    def generate(prompt, *args):
        seen.append(template.decode(prompt))
        if len(seen) == 2:
            raise RuntimeError("interrupted")
        return _submit(template)

    output = tmp_path / "pred"
    with exclusive_output(output):
        with pytest.raises(RuntimeError, match="interrupted"):
            predict(output, questions, evaluator, generate, manifest, workers=1)
        assert len(list((output / "completed").glob("*.json"))) == 1
        assert not (output / "predictions.jsonl").exists()
        with pytest.raises(ValueError, match="identity"):
            predict(output, questions, evaluator, generate, _manifest(tasks, "other"), workers=1, resume=True)
        predict(output, questions, evaluator, generate, manifest, workers=1, resume=True)
        predict(output, questions, evaluator, generate, manifest, workers=1, resume=True)
        assert len(seen) == 4 and sum("number 0" in p for p in seen) == 1
        (output / "predictions.jsonl").write_text("{}\n")
        with pytest.raises(ValueError, match="digest"):
            predict(output, questions, evaluator, generate, manifest, workers=1, resume=True)


def test_all_missing_is_not_zero_accuracy():
    row = {"metrics": {"ex": {"reward": None, "reason": "environment_error"}},
           "difficulty": "simple", "execution_status": None, "submitted": False,
           "tokens": {"assistant": 0}, "tool_calls": 0}
    summary = summarize([row])
    assert summary["metrics"]["ex"]["accuracy_on_scored"] is None
    assert summary["ex_by_difficulty"]["simple"]["missing"] == 1
    assert summary["execution_ok_per_submission"] is None


@pytest.mark.mock
@pytest.mark.integration
def test_default_and_staged_cli_offline_rescore(school, tmp_path, monkeypatch):
    data = tmp_path / "dev.json"
    data.write_text(json.dumps([{"db_id": "school", "question": "List ids.", "difficulty": "simple",
                                "SQL": "SELECT id FROM pupils"}]))
    common = ["--tasks", str(data), "--databases", str(tmp_path), "--data-revision", "fixture"]
    model = ["--model", "base", "--model-revision", "rev", "--tokenizer", "test",
             "--tokenizer-revision", CharacterTemplate.revision]
    template = CharacterTemplate()
    monkeypatch.setattr(cli, "_generator", lambda *_: (template, script(
        template, [answer("submit_sql", "sql", "SELECT id FROM pupils")])))
    cli.main([*common, *model, "--output", str(tmp_path / "combined")])
    combined = json.loads((tmp_path / "combined/metrics.json").read_text())
    assert combined["metrics"]["ex"]["correct"] == 1
    output = tmp_path / "staged"
    flags = [*common, "--output", str(output)]
    cli.main([*flags, *model, "--stage", "predict"])
    monkeypatch.setattr(cli, "_generator", lambda *_: pytest.fail("offline command requested a model"))
    cli.main([*flags, "--stage", "score"])
    assert json.loads((output / "metrics.json").read_text())["ex_by_difficulty"]["simple"]["accuracy"] == 1
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError, match="inputs differ"):
        cli.main([*flags, "--stage", "score"])


@pytest.mark.mock
@pytest.mark.integration
def test_multi_model_plan_compare_and_offline_rerun(school, tmp_path, monkeypatch):
    from sql_agent_rl.evaluation import plan

    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"db_id": "school", "question": "List ids.", "SQL": "SELECT id FROM pupils"}]))
    config = tmp_path / "settings.toml"
    config.write_text(f'''environment = "configs/environment.toml"
[bird]
tasks = "{tasks}"
databases = "{tmp_path}"
count = 1
db_count = 1
revision = "fixture"
''')
    models = tmp_path / "models.toml"
    models.write_text("".join(f'''[models.{name}]
model = "{name}"
revision = "fixture"
tokenizer = "fixture"
tokenizer_revision = "{CharacterTemplate.revision}"
endpoint = "http://localhost:8000/v1/completions"
''' for name in ("base", "sft")))
    out = tmp_path / "comparison-run"
    args = ["--models", str(models), "--settings", str(config), "--output", str(out), "--benchmark", "bird"]
    template = CharacterTemplate()

    def generator(opts, config):
        response = "SELECT id FROM pupils" if opts.model == "sft" else "SELECT 0"
        return template, script(template, [answer("submit_sql", "sql", response)])

    monkeypatch.setattr(cli, "_generator", generator)
    plan.main([*args, "--stage", "all"])
    summary = out / "comparison/bird/results.json"
    rows = json.loads(summary.read_text())
    assert [r["ex"] for r in rows] == [0, 1]
    assert [r["ex_on_common"] for r in rows] == [0, 1]
    monkeypatch.setattr(cli, "_generator", lambda *_: pytest.fail("scoring should be offline"))
    plan.main([*args, "--stage", "score"])
    assert json.loads(summary.read_text()) == rows
    metrics_file = out / "base/bird/metrics.json"
    metrics = json.loads(metrics_file.read_text())
    metrics["protocol"]["bird_ex"] = "different"
    metrics_file.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="protocols"):
        compare([out / "sft/bird", out / "base/bird"])


def test_plan_rejects_credential_in_endpoint(tmp_path):
    from sql_agent_rl.evaluation.plan import _models

    models = tmp_path / "models.toml"
    models.write_text('''[models.base]
model="m"
revision="r"
tokenizer="t"
tokenizer_revision="q"
endpoint="https://user:pass@example.invalid/v1/completions"
''')
    with pytest.raises(ValueError, match="credentials"):
        _models(models, True)


@pytest.mark.mock
@pytest.mark.integration
def test_training_scoring_never_uses_staged_adapter(school, settings, monkeypatch):
    from sql_agent_rl.evaluation import evaluator as shared

    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)
    calls = []

    def score(self, task, submission, *, training=False):
        calls.append((task.question.task_id, training))
        return shared.Verdict(1, "match")

    monkeypatch.setattr(shared.Verifier, "score", score)
    monkeypatch.setattr(BirdScorer, "__call__", lambda *_: pytest.fail("training entered batch scoring"))
    for mode in (True, False):
        result = evaluator.evaluate(_tasks()[0], lambda *_: _submit(template), training=mode)
        assert result.verdict.reward == 1
    assert calls == [("0", True), ("0", False)]


@pytest.mark.mock
def test_exhausted_generation_retries_remain_missing(school, settings):
    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)

    def failed(*args):
        raise GenerationError("temporary_failure")

    result = evaluator.evaluate(_tasks()[0], failed)
    assert result.verdict.reward is None and result.verdict.reason == "temporary_failure"
    assert len(result.earlier_attempts) == settings["execution"]["environment_retries"]
    assert all(t.status == "environment_error" for t in result.earlier_attempts)


@pytest.mark.mock
@pytest.mark.integration
def test_local_batch_workers_preserve_input_order(school, settings, tmp_path):
    from threading import Event

    first_waits = Event()
    second_done = Event()
    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)

    def generate(prompt, *args):
        if "number 0" in template.decode(prompt):
            first_waits.set()
            assert second_done.wait(10)
        elif "number 1" in template.decode(prompt):
            assert first_waits.wait(10)
            second_done.set()
        return _submit(template)

    result = evaluator.evaluate_batch(iter(_tasks()), generate, tmp_path / "parallel", workers=2)
    assert result["correct"] == 3
    lines = (tmp_path / "parallel/predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["task_id"] for line in lines] == ["0", "1", "2"]


def test_worker_pool_is_lazy_and_rejects_zero_workers():
    from sql_agent_rl.evaluation.scheduling import bounded_map

    seen = []

    def source():
        for i in range(5):
            seen.append(i)
            yield i

    stream = bounded_map(str, source(), 1)
    assert next(stream) == "0"
    stream.close()
    assert seen == [0]
    with pytest.raises(ValueError, match="positive"):
        list(bounded_map(str, [], 0))
