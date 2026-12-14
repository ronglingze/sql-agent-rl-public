import json

import numpy as np
import pytest

from sql_agent_rl.rl.runtime.telemetry import write_actor_returned, write_group_diagnostics, write_prefilter


def membership(a, b):
    return {"uid": np.array(a, dtype=object),
            "extra_info": np.array([{"task_id": item, "prompt": "PRIVATE"} for item in b], dtype=object)}


def test_prefilter_and_actual_actor_batch_join_stable_ids(tmp_path):
    path = tmp_path / "metrics.jsonl"
    a, b = "bird-train-1", "bird-train-2"
    write_prefilter(path, step=3, attempt=1, membership=membership(["x", "x", "y", "y"], [a, a, b, b]),
                    scores={"x": [1, 0], "y": [1, 0]}, kept=["x", "y"])
    write_prefilter(path, step=3, attempt=2, membership=membership(["z", "z"], [a, a]),
                    scores={"z": [0, 0]}, kept=[])
    write_actor_returned(path, step=3, membership=membership(["y", "y"], [b, b]),
                         metrics={"actor/grad_norm": [2.0, 1.0]}, group_size=2)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [x["event"] for x in rows] == ["prefilter", "prefilter", "actor_returned"]
    assert [g["uid"] for g in rows[0]["groups"]] == ["x", "y"]
    assert rows[1]["groups"] == [{"uid": "z", "task_id": a, "acc": [0, 0], "selected_by_filter": False}]
    assert rows[2]["groups"] == [{"uid": "y", "task_id": b, "samples": 2, "complete": True}]
    assert rows[2]["gradient_observation"] == "positive"
    assert rows[2]["optimizer_group_attribution"] == "unverified"
    assert "PRIVATE" not in path.read_text()


def test_nonfinite_or_partial_actor_call_does_not_claim_used(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write_actor_returned(path, step=3, membership=membership(["x"], ["bird-train-0"]),
                         metrics={"actor/grad_norm": [1.0, float("nan")]}, group_size=2)
    event = json.loads(path.read_text())
    assert event["gradient_observation"] == "nonfinite"
    assert event["optimizer_group_attribution"] == "unverified"
    assert not event["groups"][0]["complete"]
    with pytest.raises(ValueError, match="multiple stable"):
        write_actor_returned(path, step=3, membership=membership(["x", "x"], ["bird-train-0", "bird-train-1"]),
                             metrics={}, group_size=2)


def test_checkpoint_telemetry_distinguishes_tracker_and_payload(tmp_path):
    from sql_agent_rl.rl.runtime.telemetry import write_checkpoint_returned

    path = tmp_path / "events"
    checkpoint = tmp_path / "global_step_5"
    (checkpoint / "actor").mkdir(parents=True)
    (checkpoint / "data.pt").touch()
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("4")
    write_checkpoint_returned(path, step=5, local_dir=tmp_path)
    tracker.write_text("5")
    write_checkpoint_returned(path, step=5, local_dir=tmp_path)
    first, second = map(json.loads, path.read_text().splitlines())
    assert first["actor_directory"] and first["dataloader_state"] and not first["tracker_matches"]
    assert second["tracker_matches"]


def test_diagnostics_records_actual_complete_groups_without_prompts(tmp_path):
    path = tmp_path / "groups.jsonl"
    for batch in (1, 2):
        write_group_diagnostics(
            path, step=1, batch=batch,
            group_scores={"a": [np.int64(0), np.int64(0)], "b": [np.int64(1), np.int64(0)]},
            kept=["b"], sample_metadata=[("a", {"task_id": "bird-train-11", "prompt": "omit"}),
                                         ("b", {"task_id": "bird-train-12", "sql": "omit"})],
        )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["generation_batch"] for r in rows] == [1, 2]
    assert rows[0]["groups"] == [
        {"uid": "a", "task_id": "bird-train-11", "acc": [0, 0], "kept": False},
        {"uid": "b", "task_id": "bird-train-12", "acc": [1, 0], "kept": True},
    ]
    assert "omit" not in path.read_text()


def test_group_outcomes_distinguish_status_cap_and_reward_privately(tmp_path):
    path = tmp_path / "groups.jsonl"
    write_group_diagnostics(
        path, step=1, batch=1, group_scores={"a": [0, 0, 0, 1], "b": [0]},
        kept=["a"], sample_metadata=[],
        sample_outcomes=[
            ("a", "parse_error", True, 0), ("a", "parse_error", True, 0),
            ("a", "submitted", False, 0), ("a", "submitted", False, 1),
            ("b", "arbitrary payload must not appear", None, 0),
        ],
    )
    groups = json.loads(path.read_text())["groups"]
    assert groups[0]["outcomes"] == [
        {"status": "parse_error", "last_generation_at_cap": True, "acc": 0, "count": 2},
        {"status": "submitted", "last_generation_at_cap": False, "acc": 0, "count": 1},
        {"status": "submitted", "last_generation_at_cap": False, "acc": 1, "count": 1},
    ]
    assert groups[1]["outcomes"] == [
        {"status": "unknown", "last_generation_at_cap": None, "acc": 0, "count": 1},
    ]
    assert "arbitrary payload" not in path.read_text()


def test_diagnostics_retains_only_whitelisted_wrong_submission_clauses(tmp_path):
    path = tmp_path / "groups.jsonl"
    write_group_diagnostics(
        path, step=1, batch=1, group_scores={"a": [0, 0, 0, 1]}, kept=["a"],
        sample_metadata=[("a", {"task_id": "bird-train-11"})],
        sample_clauses=[
            ("a", "Where", "submitted", 0),
            ("a", "Join", "submitted", 1),
            ("a", "Order", "parse_error", 0),
            ("a", "SELECT never_log_this", "submitted", 0),
        ],
    )
    assert json.loads(path.read_text())["groups"][0]["failure_clauses"] == {"Where": 1}
    assert "never_log_this" not in path.read_text()
