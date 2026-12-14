from pathlib import Path
import runpy

import pytest

from sql_agent_rl.environment.bird import Question, Task
from helpers import answer, script

_audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/01_data/audit_replay.py"))


@pytest.mark.mock
@pytest.mark.integration
def test_replay_recomputes_match_and_fails_on_invalid_claim(qwen_evaluator, qwen):
    task = Task(Question("bird-train-1", "school", "List pupil IDs."), "SELECT id FROM pupils")
    generate = script(qwen, [answer("list_tables"), answer("submit_sql", "sql", "SELECT id FROM pupils")])
    record = qwen_evaluator.evaluate(task, generate).to_dict()
    verified = _audit["audit_record"](record, task, qwen_evaluator)
    assert verified["matches_replay"] and verified["reward"] == 1 and verified["not_sft_data"]
    assert "SELECT" not in str(verified)
    with pytest.raises(ValueError, match="disagrees"):
        _audit["audit_record"](record | {"reward": 0}, task, qwen_evaluator)
