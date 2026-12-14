import json

import pytest

from sql_agent_rl.utils.split import split_train
from sql_agent_rl.sft.data.components.rollout import build_self_smoke, write_self_smoke
from sql_agent_rl.environment.bird import Question, Task
from helpers import answer, script


@pytest.mark.mock
@pytest.mark.integration
def test_self_smoke_connects_components_without_exporting_gold(qwen_evaluator, qwen, tmp_path):
    task = Task(Question("bird-train-1", "school", "List pupil IDs."),
                "SELECT id FROM pupils /* hidden backend reference */")
    val = Task(Question("bird-train-2", "a-internal", "Never sample validation."), "SELECT 1")
    split = split_train([task, val], {"official-dev"})
    assert split.train == (task,) and split.validation == (val,)
    calls = []

    def generate(question, index):
        calls.append((question.task_id, index))
        assert question == task.question
        return script(qwen, [answer("list_tables"), answer("submit_sql", "sql", "SELECT id FROM pupils")])

    result = build_self_smoke(split, qwen_evaluator, generate, db_ids={"school"}, task_limit=1)
    assert calls == [(task.question.task_id, index) for index in range(4)]
    assert len(result.rows) == 1 and result.rows[0].difficulty == "easy"
    assert result.decisions[0]["valid_samples"] == 4
    out = tmp_path / "dataset"
    write_self_smoke(result, out, generation="mock", source={"fixture": "school"})
    record = (out / "self.jsonl").read_text()
    assert "hidden backend reference" not in record and "bird-train-1" not in record
    assert set(json.loads(record)) == {"messages", "tools"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["generation"] == "mock" and manifest["purpose"] == "smoke_only_not_training_data"
    with pytest.raises(FileExistsError):
        write_self_smoke(result, out, generation="mock", source={})
    with pytest.raises(ValueError, match="Train databases"):
        build_self_smoke(split, qwen_evaluator, generate, db_ids={"a-internal"}, task_limit=1)
    with pytest.raises(ValueError, match="1–4 draws"):
        build_self_smoke(split, qwen_evaluator, generate, db_ids={"school"}, task_limit=1, samples=5)
