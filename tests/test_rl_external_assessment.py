"""External assessment uses the same reward and step-zero state protocol."""
from types import SimpleNamespace
import json

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.flywheel import external_assessment as external
from sql_agent_rl.rl.flywheel.state import Flywheel


def test_summarize_preserves_diagnostics_and_rejects_incomplete_group():
    rows = [(0, "Where", "SELECT 1", 10)] * 3 + [(None, "", None, 20)]
    result, tokens = external.summarize_draws(rows)
    assert result.rewards == (0, 0, 0) and result.clause == "Where"
    assert result.failed_submissions == ("SELECT 1",) and tokens == 50
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    wheel = Flywheel({"bird-train-1": task})
    wheel.initialize({"bird-train-1": result})
    assert wheel.stats["bird-train-1"].ema is None
    result, _ = external.summarize_draws(rows[:3] + [(1, "", None, 20)])
    wheel.initialize({"bird-train-1": result})
    assert wheel.stats["bird-train-1"].ema == 0.25


@pytest.mark.mock
@pytest.mark.parametrize("profile", ["formal", "smoke"])
def test_standalone_assessment_needs_no_training_client_and_resumes(profile, monkeypatch, school, tmp_path, capsys):
    pytest.importorskip("omegaconf")
    from sql_agent_rl.rl.flywheel import online

    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(online, "agent_binding", lambda _: (manifest, external.ROOT / "configs/environment.toml"))
    for module in (online, external):
        monkeypatch.setattr(module, "load_pool", lambda _: ({"bird-train-1": task}, school))
    draws = []

    def draw(task, index, *args):
        draws.append(index)
        return int(index == 0), "", None, 10

    monkeypatch.setattr(external, "assess_draw", draw)
    config = external.external_config(external.ROOT, profile, tmp_path, tmp_path / "wheel", 100000, None)
    trainer = SimpleNamespace(config=config, tokenizer=SimpleNamespace(chat_template="fixture"), global_steps=0)
    for _ in range(2):
        run = external.ExternalAssessment(trainer, config.trainer.sql_flywheel,
                                          endpoint="offline", served={"id": "fixture"}, concurrency=1)
        with run.lock:
            assert run.self_synthesis is run.synthesis is None
            run.initialize(assessment_only=True)
            assert run.wheel.stats["bird-train-1"].ema == 0.25
            assert run.tokens == 40
    assert draws == [0, 1, 2, 3]
    log = capsys.readouterr().out
    assert "resumed_valid_tasks=0 planned_draws=4" in log
    assert "draws=4/4 batch=4/4 valid_tasks=1/1" in log
    assert "resumed_valid_tasks=1 planned_draws=0" in log


@pytest.mark.mock
@pytest.mark.integration
def test_external_draw_real_sqlite_and_continuous_tokens(monkeypatch, qwen, qwen_evaluator, tmp_path):
    pytest.importorskip("verl.utils.tokenizer.continuous_token")
    from helpers import answer

    qwen_evaluator.environment.config["execution"]["environment_retries"] = 0
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    first = qwen.encode(answer("list_tables") + "<|im_end|>")
    final = qwen.encode(answer("submit_sql", "sql", "SELECT id FROM pupils") + "<|im_end|>")
    emitted = [first, final]
    prompts = []

    def generate(prompt, limit, timeout):
        result = emitted[len(prompts)]
        prompts.append(list(prompt))
        assert len(result) <= limit
        return result

    monkeypatch.setattr(external, "VLLMCompletions", lambda *a, **kw: generate)
    outcome = external.assess_draw(task, 0, qwen_evaluator, "http://localhost/v1/completions",
                                  "test", {"seed": 42}, 0, tmp_path)
    assert outcome == (1, "", None, len(first) + len(final))
    assert prompts[1][:len(prompts[0] + first)] == prompts[0] + first
    record, = tmp_path.glob("*.json")
    assert json.loads(record.read_text())["rollout"]["reward"] == 1


def test_progress_counts_completed_draws_and_only_valid_groups(monkeypatch, tmp_path, capsys):
    tasks = [Task(Question(f"bird-train-{i}", "school", "List IDs."), "SELECT id FROM pupils")
             for i in range(3)]
    originals = {task.question.task_id: task for task in tasks}
    run = external.ExternalAssessment.__new__(external.ExternalAssessment)
    run.wheel = Flywheel(originals)
    run.root = run.draw_dir = tmp_path
    run.concurrency = 128
    run.endpoint = "offline"
    run.served = {"id": "fixture"}
    run.evaluator = None
    run.sampling = {}
    run.options = SimpleNamespace(environment_retries=0)
    journal = [
        {"task": "bird-train-0", "charged": 40, "retest": {"rewards": [1, 0, 0, 0]}},
        {"task": "bird-train-1", "charged": 30, "retest": {"rewards": [1, 0, 0]}},
        {"task": "bird-train-2", "charged": 100},
    ]
    (tmp_path / "initial-draws.jsonl").write_text("\n".join(map(json.dumps, journal)) + "\n")

    def draw(task, index, *args):
        reward = None if task is tasks[2] and index == 3 else int(index == 0)
        return reward, "", None, 10

    monkeypatch.setattr(external, "assess_draw", draw)
    run._start_progress()
    results = run._retest_many(tasks[1:])
    assert list(results) == ["bird-train-1", "bird-train-2"]
    assert results["bird-train-1"][0].rewards == (1, 0, 0, 0)
    assert results["bird-train-2"][0].rewards == (1, 0, 0)
    log = capsys.readouterr().out
    assert "resumed_valid_tasks=1 planned_draws=8" in log
    assert "draws=8/8 batch=8/8 valid_tasks=2/3" in log
    assert "total_charged_tokens=80" in log
    assert sum(line.startswith("[assessment] draws=") for line in log.splitlines()) == 8


def test_external_concurrency_limit_is_independent_of_sft():
    assert external.MAX_ASSESSMENT_CONCURRENCY == 256
    for clients in (128, 192, 256):
        assert external.validate_rollout_concurrency(clients, limit=external.MAX_ASSESSMENT_CONCURRENCY) == clients
    with pytest.raises(ValueError, match="1..256"):
        external.validate_rollout_concurrency(257, limit=external.MAX_ASSESSMENT_CONCURRENCY)
    with pytest.raises(ValueError, match="1..64"):
        external.validate_rollout_concurrency(65)
    with external.RolloutPool(256, limit=external.MAX_ASSESSMENT_CONCURRENCY) as pool:
        assert pool.map(lambda index: index, range(256)) == tuple(range(256))
