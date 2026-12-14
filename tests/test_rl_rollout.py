from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.agent import GenerationError
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.agent.rollout import GeneratedTokens, rollout_sql


def evaluator(prompts, reward=1):
    def evaluate(task, collect, *, training):
        assert training
        for prompt in prompts:
            collect(prompt, 8, 1)
        return SimpleNamespace(
            verdict=SimpleNamespace(reward=reward),
            trajectory=SimpleNamespace(status="submitted", error_reason=None, messages=[None]*5),
        )
    return SimpleNamespace(environment=SimpleNamespace(config={"execution": {"environment_retries": 0}}),
                           evaluate=evaluate)


def test_rollout_masks_observations_and_preserves_emitted_tokens():
    task = Task(Question("bird-train-1", "fixture", "List IDs."), "SELECT id FROM pupils")
    turns = iter((GeneratedTokens([2, 3], [-0.1, -0.2]), GeneratedTokens([6], [-0.3])))
    out = rollout_sql(task, evaluator([[1], [1, 2, 3, 4, 5]]), lambda *args: next(turns))
    assert out.prompt_ids == [1] and out.response_ids == [2, 3, 4, 5, 6]
    assert out.response_mask == [1, 1, 0, 0, 1]
    assert out.response_logprobs == [-0.1, -0.2, 0.0, 0.0, -0.3]
    assert out.reward == 1


def test_rollout_does_not_train_on_changed_sampler_prefix_or_unscorable_result():
    task = Task(Question("bird-train-1", "fixture", "List IDs."), "SELECT id FROM pupils")
    with pytest.raises(GenerationError, match="policy_prefix_mismatch"):
        rollout_sql(task, evaluator([[1], [1, 9, 4]]), lambda *args: GeneratedTokens([2]))
    with pytest.raises(GenerationError, match="unscorable_sql_rollout"):
        rollout_sql(task, evaluator([[1]], reward=None), lambda *args: GeneratedTokens([2]))
    with pytest.raises(ValueError, match="Train only"):
        rollout_sql(Task(Question("bird-dev-1", "fixture", "List IDs."), "SELECT 1"),
                    evaluator([[1]]), lambda *args: GeneratedTokens([2]))


@pytest.mark.integration
@pytest.mark.mock
@pytest.mark.parametrize(("sql", "score"), [("SELECT id FROM pupils", 1), ("SELECT name FROM pupils", 0)])
def test_native_qwen_sql_tools_and_reward(qwen, qwen_evaluator, sql, score):
    from helpers import answer

    qwen_evaluator.environment.config["execution"]["environment_retries"] = 0
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    outputs = [
        qwen.encode(answer("list_tables") + "<|im_end|>"),
        qwen.encode(answer("execute_sql", "sql", "SELECT id FROM pupils") + "<|im_end|>"),
        qwen.encode(answer("submit_sql", "sql", sql) + "<|im_end|>"),
    ]
    remaining = iter(outputs)
    out = rollout_sql(task, qwen_evaluator, lambda *args: GeneratedTokens(next(remaining)))
    picked = [i for i,m in zip(out.response_ids,out.response_mask) if m]
    assert picked == [token for emitted in outputs for token in emitted]
    assert 0 in out.response_mask and out.reward == score and out.status == "submitted"


def test_official_async_client_argument_bridge(monkeypatch):
    import asyncio
    from sql_agent_rl.rl.agent.rollout import PolicyRollout, run_verl_sql_rollout

    task = Task(Question("bird-train-1", "fixture", "List IDs."), "SELECT id FROM pupils")
    engine = evaluator([[1]])
    engine.template = SimpleNamespace(chat_eos_token_id=lambda: 42)

    async def generate(*, request_id, prompt_ids, sampling_params):
        assert request_id == "fixture"
        assert prompt_ids == [1]
        assert sampling_params == {"stop_token_ids": [3, 42], "temperature": 1, "max_tokens": 8}
        return SimpleNamespace(token_ids=[2], log_probs=[-0.1])

    monkeypatch.setattr(PolicyRollout, "to_verl", lambda x, **kwargs: x)
    result = asyncio.run(run_verl_sql_rollout(
        task, engine, SimpleNamespace(generate=generate), {"stop_token_ids": [3], "temperature": 1},
        request_id="fixture",
    ))
    assert result.response_ids == [2] and result.response_mask == [1]
    assert result.response_logprobs == [-0.1] and result.reward == 1


@pytest.mark.parametrize(("enabled", "expected"), [(False, ""), (True, "Where")])
def test_async_bridge_forwards_failure_diagnostics(monkeypatch, enabled, expected):
    import asyncio
    from sql_agent_rl.rl.agent.rollout import PolicyRollout, run_verl_sql_rollout

    task = Task(Question("bird-train-1", "fixture", "List selected IDs."),
                "SELECT id FROM pupils WHERE id >= 2")
    engine = evaluator([[1]], reward=0)
    engine.template = SimpleNamespace(chat_eos_token_id=lambda: 42)

    def evaluate(task, collect, *, training):
        assert training
        collect([1], 8, 1)
        return SimpleNamespace(
            verdict=SimpleNamespace(reward=0, reason="mismatch"),
            trajectory=SimpleNamespace(status="submitted", final_sql="SELECT id FROM pupils",
                                       error_reason=None, messages=[None]),
        )

    async def generate(**kwargs):
        return SimpleNamespace(token_ids=[2], log_probs=[-0.1])

    engine.evaluate = evaluate
    monkeypatch.setattr(PolicyRollout, "to_verl", lambda x, **kwargs: x)
    result = asyncio.run(run_verl_sql_rollout(
        task, engine, SimpleNamespace(generate=generate), {},
        request_id="fixture", include_terminal_metrics=enabled,
    ))
    assert result.failure_clause == expected
    assert result.reward == 0 and result.response_mask == [1]


def test_generation_cap_counts_only_last_actual_sample():
    task = Task(Question("bird-train-1", "fixture", "List IDs."), "SELECT id FROM pupils")
    prompts = [[1], [1, 2, 3, 4, 5]]
    reply = iter([GeneratedTokens([2, 3]), GeneratedTokens(list(range(8)))])
    out = rollout_sql(task, evaluator(prompts), lambda *args: next(reply))
    assert out.last_generation_at_cap is True
    assert out.reward == 1


@pytest.mark.integration
@pytest.mark.mock
def test_failure_clause_only_for_opt_in_wrong_executed_submission(qwen, qwen_evaluator):
    from helpers import answer

    qwen_evaluator.environment.config["execution"]["environment_retries"] = 0
    task = Task(Question("bird-train-1", "school", "List selected IDs."),
                "SELECT id FROM pupils WHERE id >= 2")
    for enabled, sql, expected in [
        (True, "SELECT id FROM pupils", "Where"),
        (False, "SELECT id FROM pupils", ""),
        (True, task.gold_sql, ""),
        (True, "SELECT bad_column FROM pupils", ""),
    ]:
        responses = iter([qwen.encode(answer("submit_sql", "sql", sql) + "<|im_end|>")])
        output = rollout_sql(task, qwen_evaluator, lambda *args: GeneratedTokens(next(responses)),
                             diagnose_failure=enabled)
        assert output.failure_clause == expected
