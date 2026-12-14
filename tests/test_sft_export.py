from dataclasses import replace
import json

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.tools import TOOLS
from sql_agent_rl.environment.verifier import Verdict
from sql_agent_rl.sft.data.components.export import export_self
from helpers import answer, script


@pytest.fixture
def corrected(qwen_evaluator, qwen):
    task = Task(Question("bird-train-1", "school", "List pupil IDs."),
                "SELECT id FROM pupils /* backend-only Gold marker */")
    calls = [
        answer("execute_sql", "sql", "SELECT unknown_column FROM pupils"),
        answer("get_schema", "tables", '["pupils"]').replace(
            "<tool_call>", "I will inspect the schema.\n\n<tool_call>", 1),
        answer("execute_sql", "sql", "SELECT id FROM pupils"),
        answer("submit_sql", "sql", " SELECT id FROM pupils  "),
    ]
    item = qwen_evaluator.evaluate(task, script(qwen, calls), training=True)
    assert item.verdict.reward == 1 and item.trajectory.steps[0].tool_status == "sql_error"
    return item


@pytest.mark.mock
@pytest.mark.integration
def test_export_preserves_native_tokens_feedback_and_one_loss_boundary(corrected, qwen):
    item = corrected
    output, tokens = export_self(item, qwen, max_sequence_tokens=16384, masked_steps=[0])
    actual = output["messages"]
    assert set(output) == {"tools", "messages"}
    assert output["tools"] == TOOLS
    assert actual[2]["loss"] is False
    assert actual[3] == {"role": "tool", "content": item.trajectory.messages[3]["content"]}
    assert "I will inspect the schema." in actual[4]["content"]
    assert item.trajectory.steps[1].content.strip() == "I will inspect the schema."
    assert item.trajectory.messages[4]["tool_calls"][0]["function"]["name"] == "get_schema"
    # Compare with the old, lossless native wire representation directly.
    from sql_agent_rl.environment.agent import qwen_wire_messages
    old_wire = qwen_wire_messages(item.trajectory.messages)
    expected = qwen.tokenizer.apply_chat_template(
        old_wire, tools=TOOLS, tokenize=False, add_generation_prompt=False, enable_thinking=True,
    )
    assert qwen.render(actual) == qwen.encode(expected)
    assert [i for i, msg in enumerate(actual) if "loss" in msg] == [2]
    assert all("Check the data." in msg["content"] for msg in actual if msg["role"] == "assistant")
    assert "backend-only Gold marker" not in json.dumps(output)
    assert tokens == len(qwen.render(actual)) and qwen.render(actual) == qwen.render(item.trajectory.messages)


@pytest.mark.mock
@pytest.mark.integration
def test_export_rejects_unverified_bad_budget_or_misaligned_labels(corrected, qwen):
    with pytest.raises(ValueError, match="verified"):
        export_self(replace(corrected, verdict=Verdict(0, "mismatch")), qwen, max_sequence_tokens=10000)
    with pytest.raises(ValueError, match="budget"):
        export_self(corrected, qwen, max_sequence_tokens=1)
    with pytest.raises(ValueError, match="non-final"):
        export_self(corrected, qwen, max_sequence_tokens=10000, masked_steps=[3])
    corrected.trajectory.messages[3]["tool_call_id"] = "wrong-feedback"
    with pytest.raises(ValueError, match="matching tool feedback"):
        export_self(corrected, qwen, max_sequence_tokens=10000)
