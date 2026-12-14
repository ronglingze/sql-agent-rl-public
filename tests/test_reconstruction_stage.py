"""Independent reconstruction stage and read-only Quality handoff."""
from types import SimpleNamespace

import pytest

from sql_agent_rl.sft.data.reconstruction import reconstruct_draws, reconstruction_map, trajectory_key


def sample(reward=1):
    from sql_agent_rl.environment.agent import initial_messages
    from sql_agent_rl.environment.bird import Question
    question = Question("bird-train-1", "school", "List IDs.")
    messages = initial_messages(question)
    trajectory = SimpleNamespace(messages=messages, steps=[object()],
                                 to_dict=lambda: {"messages": messages, "steps": ["fixture"]})
    return SimpleNamespace(question=question), SimpleNamespace(
        trajectory=trajectory, verdict=SimpleNamespace(reward=reward))


def test_only_correct_draws_are_reconstructed_and_duplicates_share_work():
    task, correct = sample()
    _, failed = sample(0)
    calls = []
    rows = reconstruct_draws(task, [correct, failed, correct],
                             lambda item: calls.append(item) or ("Inspect the IDs.",))
    assert calls == [correct]
    assert [row["draw_id"] for row in rows] == [0, 2]
    assert rows[1]["duplicate_of"] == 0
    assert reconstruction_map([correct, failed, correct], {"reconstruction_outcomes": rows}) == {
        trajectory_key(correct): ("Inspect the IDs.",)}


def test_reconstruction_handoff_rejects_missing_or_invalid_records():
    task, correct = sample()
    rows = reconstruct_draws(task, [correct], lambda _: ("Inspect the IDs.",))
    for changed in ([], [{**rows[0], "trajectory_sha256": "wrong"}],
                    [{**rows[0], "replacements": ["Use the gold SQL."]}]):
        with pytest.raises(ValueError):
            reconstruction_map([correct], {"reconstruction_outcomes": changed})
    rejected = reconstruct_draws(task, [correct], lambda _: None)
    assert reconstruction_map([correct], {"reconstruction_outcomes": rejected}) == {
        trajectory_key(correct): None}


def test_private_prompt_never_reaches_reconstructor():
    task, correct = sample()
    correct.trajectory.messages[0]["content"] = "PRIVATE"
    result = reconstruct_draws(task, [correct], lambda _: pytest.fail("private input reached model"))
    assert result[0]["reason"] == "private_prompt_in_input"
    assert result[0]["replacements"] is None


def test_reconstruction_progress_counts_unique_successes(tmp_path):
    from sql_agent_rl.utils.progress import Progress
    task, correct = sample()
    outcomes = reconstruct_draws(task, [correct, correct], lambda _: ("Inspect the IDs.",))
    progress = Progress("reconstruction", 1, 1, tmp_path)
    progress.wrap(task, lambda: ({"retryable": False, "preflight": "eligible",
                                 "reconstruction_outcomes": outcomes}, []))
    assert progress.accepted == 1 and progress.items == 1
