"""Boundary regressions against the real pinned tokenizer and veRL builder."""

import pytest

from sql_agent_rl.environment.agent import GenerationError
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.agent.rollout import GeneratedTokens, continuous_sql_prompt, rollout_sql


@pytest.fixture
def continuous(qwen):
    upstream = pytest.importorskip("verl.utils.tokenizer.continuous_token")
    builder = upstream.QwenContinuousTokenBuilder(qwen.tokenizer)
    return continuous_sql_prompt(builder, qwen)


def list_tables(qwen, end):
    fixture = ("   whitespace fixture   \n</think>\n\nI will inspect the tables.\n\n"
               "<tool_call>\n<function=list_tables>\n</function>\n</tool_call>")
    return qwen.encode(fixture + ("<|im_end|>" if end else ""))


@pytest.mark.integration
@pytest.mark.mock
@pytest.mark.parametrize("sampled_eos", [True, False])
def test_preserves_native_sampled_ids_and_logprobs_with_tool_context(
    qwen, qwen_evaluator, continuous, sampled_eos,
):
    from helpers import answer

    evaluator = qwen_evaluator
    evaluator.environment.config["execution"]["environment_retries"] = 0
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    first = list_tables(qwen, sampled_eos)
    second = qwen.encode(answer("submit_sql", "sql", "SELECT id FROM pupils") + "<|im_end|>")
    emitted = [first, second]
    observed = []

    def generate(prompt, limit, _timeout):
        step = len(observed)
        tokens = emitted[step]
        assert len(tokens) <= limit
        observed.append(list(prompt))
        return GeneratedTokens(tokens, [(-0.1,-0.9)[step]]*len(tokens))

    # Before the fix, canonical full-history rendering trims the text and
    # replaces even the first sampled token. It must still fail closed.
    with pytest.raises(GenerationError, match="policy_prefix_mismatch"):
        rollout_sql(task, evaluator, generate)
    observed.clear()
    result = rollout_sql(task, evaluator, generate, extend_prompt=continuous)

    exact = observed[0] + first
    assert observed[1][:len(exact)] == exact
    assert result.prompt_ids == observed[0]
    added = observed[1][len(exact):]
    assert qwen.chat_eos_token_id() not in first[:-1]
    if not sampled_eos:
        assert added[0] == qwen.chat_eos_token_id()
    assert result.response_ids == first + added + second
    assert result.response_mask == [1]*len(first) + [0]*len(added) + [1]*len(second)
    assert result.response_logprobs == [-0.1]*len(first) + [0.0]*len(added) + [-0.9]*len(second)
    assert result.status == "submitted" and result.reward == 1


@pytest.mark.integration
@pytest.mark.mock
def test_overlength_tool_extension_not_sent_and_one_turn_unchanged(qwen, qwen_evaluator, continuous):
    from helpers import answer

    evaluator = qwen_evaluator
    evaluator.environment.config["execution"]["environment_retries"] = 0
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    evaluator.environment.config["interaction"].update(max_response_tokens=1024,
        max_final_turn_tokens=256, max_regular_turn_tokens=256)
    initial = []
    first = list_tables(qwen, False)

    def generate_once(prompt, _limit, _timeout):
        assert not initial, "never send a continuation that overflowed the available context"
        initial.extend(prompt)
        return GeneratedTokens(first, [-0.25]*len(first))

    def oversized(messages, message, prefix, emitted):
        return continuous(messages, message, prefix, emitted) + [42]*4096

    result = rollout_sql(task, evaluator, generate_once, extend_prompt=oversized)
    assert result.status == "budget_exhausted" and result.reward == 0
    assert result.prompt_ids == initial and result.response_ids == first
    assert result.response_mask == [1]*len(first)

    final = qwen.encode(answer("submit_sql", "sql", "SELECT id FROM pupils") + "<|im_end|>")
    def generate_final(prompt, _limit, _timeout):
        assert prompt == initial
        return GeneratedTokens(final, [-0.4]*len(final))

    assert rollout_sql(task, evaluator, generate_final) == rollout_sql(
        task, evaluator, generate_final, extend_prompt=continuous,
    )
    eos = qwen.chat_eos_token_id()
    with pytest.raises(GenerationError, match="policy_invalid_end_marker"):
        continuous([], {}, [eos, 42], [eos, 42])
