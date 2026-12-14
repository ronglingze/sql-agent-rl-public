import json

import pytest

from sql_agent_rl.environment.agent import GenerationError, Trajectory, parse_tool_call, replay, run_agent
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.sandbox import QueryResult
from sql_agent_rl.environment.tools import Environment, ToolResult
from sql_agent_rl.environment.verifier import Verifier

from helpers import CharacterTemplate, answer, script


def test_complete_calls_only():
    assert parse_tool_call(answer("get_schema", "tables", '["pupils"]').split("</think>")[1]) == (
        "get_schema", {"tables": ["pupils"]},
    )
    assert parse_tool_call("<tool_call><function=list_tables></function>") is None
    assert parse_tool_call("<tool_call><function=execute_sql><parameter=sql>select 1</function></tool_call>") is None
    call = "<tool_call><function=list_tables></function></tool_call>"
    assert parse_tool_call("I will inspect the tables.\n" + call) == ("list_tables", {})
    assert parse_tool_call(call + " trailing text") is None
    assert parse_tool_call(call + call) is None


@pytest.mark.mock
@pytest.mark.integration
def test_tenth_turn_submission_and_replay(school, settings):
    env = Environment(school, settings)
    q = Question("fixture", "school", "List names.", "Use pupils.")
    template = CharacterTemplate()
    outputs = [
        answer("list_tables"), answer("get_schema", "tables", '["pupils"]'),
        answer("execute_sql", "sql", "SELECT invalid FROM pupils"),
        answer("execute_sql", "sql", "SELECT name FROM pupils"),
        *[answer("list_tables")] * 5,
        answer("submit_sql", "sql", "SELECT name FROM pupils"),
    ]
    prompts = []
    trajectory = run_agent(q, env, template, script(template, outputs, prompts))
    assert len(trajectory.steps) == 10
    last = trajectory.steps[-1]
    assert last.final_turn and last.end == len(trajectory.assistant_token_ids)
    assert [step.start for step in trajectory.steps] == [0, *[step.end for step in trajectory.steps[:-1]]]
    assert trajectory.status == "submitted"
    assert trajectory.steps[2].tool_status == "sql_error"
    assert trajectory.steps[3].visible_cells[0]["value"] == "Ada"
    assert "Check the data." in prompts[-1] and "school-private-gold" not in "".join(prompts)
    assert json.loads(trajectory.messages[-2]["content"])["remaining_tool_turns"] == 0
    task = Task(q, "SELECT name FROM pupils /* school-private-gold */")
    assert Verifier(env.sandbox).score(task, trajectory.final_sql).reward == 1
    loaded = Trajectory.from_dict(json.loads(json.dumps(trajectory.to_dict())))
    assert replay(loaded, q, env, template) == trajectory


@pytest.mark.mock
@pytest.mark.integration
def test_exact_final_generation_budget_still_submits(school, settings):
    q = Question("fixture", "school", "What?", "")
    template = CharacterTemplate()
    final = answer("submit_sql", "sql", "SELECT 1") + "<|im_end|>"
    settings["interaction"].update(max_assistant_tokens=len(final), max_final_turn_tokens=len(final))
    trajectory = run_agent(q, Environment(school, settings), template, script(template, [final]))
    assert trajectory.steps[0].final_turn
    assert trajectory.steps[0].end == trajectory.steps[0].generation_limit
    assert trajectory.final_sql == "SELECT 1"


@pytest.mark.mock
@pytest.mark.integration
def test_final_other_tool_is_not_executed(school, settings):
    settings["interaction"]["max_assistant_turns"] = 1
    q = Question("fixture", "school", "What?", "")
    template = CharacterTemplate()
    trajectory = run_agent(q, Environment(school, settings), template, script(template, [answer("list_tables")]))
    assert trajectory.status == "final_non_submit"
    assert len(trajectory.messages) == 3


@pytest.mark.mock
def test_environment_failure_takes_precedence_over_expired_deadline(school, settings, monkeypatch):
    from types import SimpleNamespace
    from sql_agent_rl.environment import agent

    clock = [0.0]
    monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    env = Environment(school, settings)

    def failed_call(*args, **kwargs):
        clock[0] = settings["interaction"]["trajectory_timeout_seconds"] + 1
        return ToolResult({"error": "environment_error"},
                          query=QueryResult("environment_error", reason="worker_queue_timeout"),
                          environment_error=True)

    monkeypatch.setattr(env, "call", failed_call)
    template = CharacterTemplate()
    q = Question("fixture", "school", "List names.", "")
    trajectory = run_agent(q, env, template, script(template, [
        answer("execute_sql", "sql", "SELECT name FROM pupils"),
    ]))
    assert trajectory.status == "environment_error"
    assert trajectory.error_reason == "execute_sql:worker_queue_timeout"
    assert trajectory.steps[0].tool_status == "environment_error"


def test_parse_generation_boundary_variants():
    from sql_agent_rl.environment.agent import _split_generation

    output = answer("submit_sql", "sql", "SELECT 1")
    for raw in (output, output + "<|im_end|>", "<think>" + output + "<|im_end|>\n"):
        thinking, action = _split_generation(raw)
        assert thinking.strip() == "Check the data."
        assert parse_tool_call(action) == ("submit_sql", {"sql": "SELECT 1"})
    _, action = _split_generation("</think>\n<tool_call><function=list_tables></function></tool_call>")
    assert parse_tool_call(action) == ("list_tables", {})
    _, action = _split_generation("Unfinished thinking")
    assert parse_tool_call(action) is None
    _, action = _split_generation(output.removesuffix("</tool_call>"))
    assert parse_tool_call(action) is None


@pytest.mark.mock
def test_agent_reuses_exact_accepted_prompt(school, settings, monkeypatch):
    class CountingTemplate(CharacterTemplate):
        def __init__(self):
            self.generation_prompts = []

        def render(self, messages, *, generation_prompt=False):
            ids = super().render(messages, generation_prompt=generation_prompt)
            if generation_prompt:
                self.generation_prompts.append(tuple(ids))
            return ids

    environment = Environment(school, settings)
    monkeypatch.setattr(environment, "call", lambda question, name, arguments, **kwargs:
                        ToolResult({}, submission=arguments["sql"]) if name == "submit_sql" else
                        ToolResult({}, query=QueryResult("ok", ("id",), ((1,), (2,), (3,)))))
    settings["interaction"]["max_assistant_turns"] = 3
    question = Question("test", "school", "List ids.")
    template = CountingTemplate()
    outputs = [answer("execute_sql", "sql", "SELECT id FROM pupils"),
               answer("submit_sql", "sql", "SELECT id FROM pupils")]
    prompts = []
    result = run_agent(question, environment, template, script(template, outputs, prompts))
    assert result.status == "submitted"
    assert len(template.generation_prompts) == 4  # initial prompt + three candidate previews
    assert len(set(template.generation_prompts)) == 4
    expected = CharacterTemplate().render(result.messages[:-1], generation_prompt=True)
    assert prompts[-1] == CharacterTemplate().decode(expected)
    assert len(result.steps[0].visible_cells) == 3


@pytest.mark.mock
@pytest.mark.integration
def test_generation_error_code_survives(school, settings, qwen):
    def generate(*args):
        raise GenerationError("server_prompt_differs")
    result = run_agent(Question("test", "school", "List IDs."), Environment(school, settings), qwen, generate)
    assert result.status == "environment_error"
    assert result.error_reason == "server_prompt_differs"


@pytest.mark.mock
def test_structured_assistant_preserves_prose_and_wire_text(school, settings):
    from sql_agent_rl.environment.agent import qwen_wire_messages

    template = CharacterTemplate()
    q = Question("fixture", "school", "List names.", "")
    first = answer("list_tables").replace("<tool_call>", "I will inspect the tables.\n\n<tool_call>", 1)
    final = answer("submit_sql", "sql", "SELECT name FROM pupils")
    trajectory = run_agent(q, Environment(school, settings), template, script(template, [first, final]))
    assert trajectory.status == "submitted"
    assert trajectory.format_version == 2
    step, last = trajectory.steps
    assert step.reasoning_content.strip() == "Check the data."
    assert step.content.strip() == "I will inspect the tables."
    assert last.content == ""
    assert step.tool_calls == [{"id": "call_1", "type": "function",
                                "function": {"name": "list_tables", "arguments": {}}}]
    assert trajectory.messages[2] == step.to_message()
    wire = qwen_wire_messages(trajectory.messages)
    assert wire[2]["content"] == first.split("</think>", 1)[1]
    assert wire[4]["content"] == final.split("</think>", 1)[1]
    assert "tool_calls" not in wire[2] and "tool_call_text" not in wire[2]
    assert trajectory.assistant_token_ids == template.encode(first) + template.encode(final)
    record = trajectory.to_dict()
    assert "thinking" not in record["steps"][0] and "action" not in record["steps"][0]
    assert Trajectory.from_dict(json.loads(json.dumps(record))) == trajectory
    with pytest.raises(ValueError, match="regenerate"):
        Trajectory.from_dict(record | {"format_version": 1})
