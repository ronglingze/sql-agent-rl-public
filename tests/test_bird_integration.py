"""Opt-in acceptance with the official BIRD and Qwen3.5 artifacts."""

import importlib.util
import json

import pytest

from sql_agent_rl.environment.agent import replay, run_agent
from sql_agent_rl.environment.bird import Databases, load_tasks
from sql_agent_rl.environment.tools import Environment, TOOLS
from sql_agent_rl.environment.verifier import Verifier
from sql_agent_rl.evaluation import Evaluator
from helpers import answer, asset, script

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def dev_assets():
    root = asset("SQL_AGENT_BIRD_DEV")
    wanted = {"bird-dev-0", "bird-dev-717", "bird-dev-1312"}
    tasks = {task.question.task_id: task for task in load_tasks(root / "dev.json", "dev")
             if task.question.task_id in wanted}
    assert set(tasks) == wanted
    databases = Databases(root / "dev_databases", [task.question.db_id for task in tasks.values()])
    return databases, tasks


@pytest.fixture
def dev(settings, dev_assets):
    databases, tasks = dev_assets
    return Environment(databases, settings), tasks


@pytest.fixture(scope="module")
def official():
    source = asset("SQL_AGENT_BIRD_SCORER")
    spec = importlib.util.spec_from_file_location("official_bird_evaluation", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task_id", ["bird-dev-0", "bird-dev-717", "bird-dev-1312"])
def test_official_ex_parity(dev, task_id, official):
    env, tasks = dev
    task = tasks[task_id]
    path = env.sandbox.databases.path(task.question.db_id)
    verifier = Verifier(env.sandbox)
    compatible_sql = f"SELECT * FROM ({task.gold_sql.strip().rstrip(';')}) ORDER BY 1 DESC"
    for sql, expected in [(compatible_sql, 1), ("SELECT 'mismatch'", 0)]:
        reference = official.execute_model(sql, task.gold_sql, path, 0, 30.0)
        assert reference["res"] == verifier.score(task, sql).reward == expected


@pytest.mark.mock
def test_real_qwen_template_bird_tool_feedback_and_final_submission(dev, qwen):
    env, tasks = dev
    task = tasks["bird-dev-1312"]
    prompts = []
    sql = ("SELECT major_name FROM member JOIN major ON link_to_major = major_id "
           "WHERE first_name = 'Angela' AND last_name = 'Sanders'")
    calls = [answer("list_tables"), answer("get_schema", "tables", '["member","major"]'),
             answer("execute_sql", "sql", "SELECT bad_column FROM member"),
             answer("execute_sql", "sql", sql), *[answer("list_tables")] * 5,
             answer("submit_sql", "sql", sql)]
    item = Evaluator(env, qwen).evaluate(task, script(qwen, calls, prompts))
    trajectory = item.trajectory
    assert item.verdict.reward == 1, item.verdict.reason
    assert task.gold_sql not in "".join(prompts)
    assert trajectory.steps[2].tool_status == "sql_error"
    assert trajectory.steps[3].visible_cells and trajectory.steps[-1].final_turn
    assert 'Check the data.' in prompts[-1] and "<tool_response>" in prompts[-1]
    assert "<function=list_tables>" in prompts[1]
    assert "【Foreign keys】" in prompts[2]
    first = qwen.tokenizer.apply_chat_template(
        trajectory.messages[:2], tools=TOOLS, tokenize=True, add_generation_prompt=True,
        enable_thinking=True, return_dict=False,
    )
    assert first == qwen.render(trajectory.messages[:2], generation_prompt=True)
    first_step = trajectory.steps[0]
    incremental_prefix = first + trajectory.assistant_token_ids[first_step.start:first_step.end]
    second_prompt = qwen.render(trajectory.messages[:4], generation_prompt=True)
    assert second_prompt[:len(incremental_prefix)] == incremental_prefix
    assert all(step.prompt_tokens + step.generation_limit <= env.config["interaction"]["max_trajectory_tokens"]
               for step in trajectory.steps)
    assert trajectory.context_tokens <= env.config["interaction"]["max_trajectory_tokens"]
    assert replay(trajectory, task.question, env, qwen) == trajectory


@pytest.mark.mock
def test_real_qwen_budget_truncates_tool_json(school, settings, qwen):
    from sql_agent_rl.environment.bird import Question

    settings["interaction"]["max_tool_response_tokens"] = 100
    env = Environment(school, settings)
    question = Question("sqlite-qwen", "school", "List names.", "")
    sql = "SELECT name, hex(zeroblob(1000)) AS huge FROM pupils"
    outputs = [answer("execute_sql", "sql", sql), answer("submit_sql", "sql", "SELECT name FROM pupils")]
    result = run_agent(question, env, qwen, script(qwen, outputs))
    tool_message = result.messages[3]
    data = json.loads(tool_message["content"])
    assert data["truncated"] and data["columns"] == ["name", "huge"]
    assert len(qwen.encode(tool_message["content"])) <= 100
    assert result.steps[0].visible_cells == []
    assert result.final_sql == "SELECT name FROM pupils"


@pytest.mark.mock
@pytest.mark.parametrize(("response_cap", "thinking"), [(102, False), (106, True)])
def test_real_qwen_response_budget_advances_final_turn(school, settings, qwen, response_cap, thinking):
    from sql_agent_rl.environment.bird import Question

    settings["interaction"].update(max_response_tokens=response_cap, max_final_turn_tokens=50)
    env = Environment(school, settings)
    question = Question("sqlite-qwen", "school", "List names.", "")
    final = answer("submit_sql", "sql", "SELECT name FROM pupils")
    if not thinking:
        final = final[final.index("</think>"):]
    outputs = [answer("get_schema", "tables", '["pupils"]'), final]
    result = run_agent(question, env, qwen, script(qwen, outputs))
    assert [step.final_turn for step in result.steps] == [False, True]
    assert result.final_sql == "SELECT name FROM pupils"
    assert json.loads(result.messages[3]["content"])["remaining_tool_turns"] == 0
    assert result.context_tokens <= result.prompt_tokens + response_cap


def test_official_train_snapshot_and_gold(settings):
    root = asset("SQL_AGENT_BIRD_TRAIN")
    tasks = load_tasks(root / "train-filtered.jsonl", "train")
    assert len(tasks) == 6601
    task = next(task for task in tasks if task.question.db_id == "movie_platform")
    databases = Databases(root / "train" / "train_databases", ["movie_platform"])
    env = Environment(databases, settings)
    assert "movies" in env.schema.tables("movie_platform")
    schema = env.schema.get("movie_platform", ["movies"])
    assert "# Table: movies" in schema and "Primary Key" in schema
    verdict = Verifier(env.sandbox).score(task, task.gold_sql, training=True)
    assert verdict.reward == 1 and verdict.prediction.rows
