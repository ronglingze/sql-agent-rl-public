import json

import pytest

from sql_agent_rl.rl.runtime.telemetry import read_round_observations


def _fixture(tmp_path):
    events, batches = tmp_path / "events", tmp_path / "batches"
    logs = [
        dict(event="insufficient_groups_skip", last_completed_step=3, successful_iterations=0,
             consecutive_skips=1, generation_batches=1, end_reason=None),
        dict(event="accepted_iteration", last_completed_step=4, successful_iterations=1,
             consecutive_skips=0, generation_batches=2, end_reason="successful_iteration_limit"),
    ]
    group = dict(task_id="bird-train-11", acc=[1, 0], kept=True,
                 outcomes=[dict(status="submitted", last_generation_at_cap=False, acc=k, count=1) for k in (1, 0)])
    payload = [
        dict(step=4, generation_batch=1, groups=[{
            **group, "kept": False, "outcomes": [{**group["outcomes"][0], "status": "unknown"}],
        }]),
        dict(step=4, generation_batch=1, groups=[group]),
    ]
    return events, batches, logs, payload


def _read(events, batches, logs, payload):
    for path, rows in ((events, logs), (batches, payload)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return read_round_observations(events, batches, start_step=3, end_step=4,
                                   group_size=2, allowed_tasks={"bird-train-11"})


def test_complete_mixed_group_without_attributing_optimizer_use(tmp_path):
    rows = _read(*_fixture(tmp_path))
    assert [row.model for row in rows] == [3, 3]
    assert rows[0].groups == ()
    group, = rows[1].groups
    assert group.rewards == (1, 0) and group.used is False


def test_missing_or_unclosed_journal_is_not_ingested(tmp_path):
    events, batches, logs, payload = _fixture(tmp_path)
    with pytest.raises(ValueError, match="missing or out of order"):
        _read(events, batches, logs, payload[:1])
    with pytest.raises(ValueError, match="closure"):
        _read(events, batches, logs[:1], payload[:1])


def test_untrusted_task_fails_closed(tmp_path):
    events, batches, logs, payload = _fixture(tmp_path)
    payload[1]["groups"][0]["task_id"] = "bird-dev-1"
    with pytest.raises(ValueError, match="outside"):
        _read(events, batches, logs, payload)


def test_retest_cannot_invent_structural_error_for_unsubmitted_answers(tmp_path):
    from sql_agent_rl.rl.runtime.telemetry import read_local_retests

    path = tmp_path / "retest.jsonl"
    task = "bird-train-11"
    row = {"task_id": task, "acc": [0, 0, 0, 0], "kept": False, "outcomes": [
        {"status": "final_non_submit", "last_generation_at_cap": False, "acc": 0, "count": 4},
    ]}
    def read():
        path.write_text(json.dumps({"step": 4, "generation_batch": 1, "groups": [row]}) + "\n")
        return read_local_retests(path, model_step=4, allowed_tasks={task})

    assert read()[task].clause == ""
    row["failure_clauses"] = {"Where": 1}
    with pytest.raises(ValueError, match="exceeds"):
        read()
    row["outcomes"][0]["status"] = "submitted"
    assert read()[task].clause == "Where"
    row["failure_clauses"]["Join"] = 1
    assert read()[task].clause == ""
