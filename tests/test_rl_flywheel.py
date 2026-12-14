import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.rl.flywheel.state import Candidate, Flywheel, Group, skeleton
from sql_agent_rl.rl.flywheel.pool import file_sha256


def task(i, sql="SELECT COUNT(*) FROM pupils WHERE id > 1", db="school"):
    return Task(Question(f"bird-train-{i}", db, "Question " + str(i)), sql)


def pool(n=4):
    originals = {item.question.task_id: item for item in (task(i) for i in range(n))}
    return Flywheel(originals), originals


def test_online_merges_complete_groups_once_and_ignores_infra():
    wheel, originals = pool()
    k0, k1, k2, k3 = originals
    wheel.initialize({k0: (1, 0, 1, 0), k1: (0, 0, None, 0),
                      k2: (1, 1, 0, 0), k3: (0, 0, 0, 0)})
    assert k1 not in wheel.sample(20)
    wheel.observe(1, 4, [Group(k0, (0, 0, 0, 0)), Group(k0, (1, 1, 0, 0)),
                         Group(k2, (1, None, 1, 1))], group_size=4)
    assert wheel.stats[k0].ema == pytest.approx(0.45)
    assert wheel.stats[k0].draws == 12 and wheel.stats[k0].last_model == 4
    assert wheel.stats[k0].solve_none and wheel.stats[k0].all_wrong == 0
    assert wheel.stats[k2].draws == 4 and not wheel.stats[k2].solve_none
    with pytest.raises(ValueError, match="once"):
        wheel.observe(1, 4, [], group_size=4)
    with pytest.raises(ValueError, match="complete mixed"):
        wheel.observe(2, 4, [Group(k0, (1, 1, 1, 1), used=True)], group_size=4)


def test_practice_consumption_and_resume_identical(tmp_path):
    wheel, originals = pool(15)
    for k in originals:
        wheel.initialize({k: (1, 0, 1, 0)})
    k0, k1 = list(originals)[:2]
    wheel.practice = {k0: 0, k1: 2}
    wheel.sample(1)
    path = tmp_path / "state.json"
    wheel.snapshot(path)
    resumed = Flywheel.restore(path, originals)
    assert wheel.sample(3) == resumed.sample(3)
    assert k0 in wheel.sample(3) or k0 in resumed.practice
    resumed.observe(1, 4, [Group(k0, (1, 1, 0, 0)), Group(k1, (0, None, 0, 0))], group_size=4)
    assert resumed.practice == {k0: 1, k1: 2}
    resumed.observe(2, 5, [Group(k0, (1, 1, 0, 0), used=True),
                            Group(k1, (0, 0, 0, 0))], group_size=4)
    assert resumed.practice == {}


@pytest.mark.mock
def test_round_validates_untrusted_candidates_and_preserves_pending_status(qwen_evaluator, tmp_path):
    original = [task(0), task(1, "SELECT COUNT(*) FROM pupils WHERE id >= 1")]
    originals = {x.question.task_id: x for x in original}
    wheel = Flywheel(originals)
    bad, neighbor = originals
    wheel.initialize({k: (1, 0, 1, 0) for k in originals})
    wheel.observe(1, 2, [Group(bad, (0, 0, 0, 0), clause="Where")], group_size=4)
    bad_db = Candidate(task("synthetic-heldout", db="dev_db"), "SELECT 1", True)
    equivalent_duplicate = Candidate(task("synthetic-dup"), "SELECT 3", True)
    valid = Candidate(task("synthetic-good", "SELECT COUNT(*) FROM pupils WHERE id >= 4"),
                      "SELECT COUNT(*) FROM pupils WHERE id = 4", True)
    report = wheel.boundary("sha-1", 2, verifier=qwen_evaluator.verifier,
                            generate=lambda *args: [bad_db, equivalent_duplicate, valid])
    new = valid.task.question.task_id
    assert report["added"] == [new] and set(report["enqueued"]) == {neighbor, new}
    assert report["generation_attempts"] == 3 and wheel.parents == {new: bad}
    assert wheel.stats[new].ema is None and report["evaluated"] == {}
    path = tmp_path / "backend.json"
    wheel.snapshot(path)
    expected = {"expected_sha256": file_sha256(path), "expected_checkpoint": "sha-1"}
    assert Flywheel.restore(path, originals, **expected).tasks[new] == valid.task
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        Flywheel.restore(path, originals, **{**expected, "expected_checkpoint": "other"})
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="digest mismatch"):
        Flywheel.restore(path, originals, **expected)
    assert skeleton(original[0].gold_sql) == skeleton(valid.task.gold_sql.replace(">=", ">"))
    with pytest.raises(ValueError, match="new"):
        wheel.boundary("sha-1", 2, verifier=None)


def test_adapter_failure_keeps_live_state():
    wheel, originals = pool()
    bad = next(iter(originals))
    wheel.initialize({k: (1, 0, 1, 0) for k in originals})
    wheel.observe(1, 1, [Group(bad, (0, 0, 0, 0), clause="Where")], group_size=4)
    before = wheel.stats[bad].ema, wheel.event

    def break_retrieval(*_):
        raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider"):
        wheel.boundary("retryable", 1, verifier=None, retrieve=break_retrieval)
    assert before == (wheel.stats[bad].ema, wheel.event) and not wheel.checkpoints


def test_only_latest_failures_feed_round_mining_and_final_retest():
    from sql_agent_rl.rl.flywheel.state import Retest

    wheel, originals = pool(2)
    bad, neighbor = originals
    wheel.initialize({k: (1, 0, 1, 0) for k in originals})
    wheel.observe(1, 1, [Group(bad, (0, 0, 0, 0)),
                        Group(neighbor, (0, 0, 0, 0), clause="Where"),
                        Group(neighbor, (0, 0, 0, 1))], group_size=4)
    report = wheel.boundary("first-round", 1, verifier=None)
    assert report["enqueued"] == [] and set(report["diagnoses"]) == {bad}
    wheel.observe(2, 2, [Group(bad, (0, 0, 0, 0), clause="Where")], group_size=4)
    report = wheel.boundary("second-round", 2, verifier=None)
    assert report["enqueued"] == [neighbor] and report["evaluated"] == {}

    def assess(task):
        assert task.question.task_id == bad
        return Retest((1, 1, 0, 1))

    final = wheel.boundary("final", 3, verifier=None, final_retest=assess)
    assert final["evaluated"] == {bad: 0.75}


@pytest.mark.mock
@pytest.mark.parametrize("available", [2, 1, 0])
def test_retrieve_before_top_k_then_fill_only_missing_slots(available, tmp_path):
    from types import SimpleNamespace
    from sql_agent_rl.rl.flywheel.state import Retest

    # The old ordering would return five easy/wrong-skill items before
    # the eligible neighbors, incorrectly calling synthesis even when full.
    parent = task(0, "SELECT name FROM pupils WHERE id = 10")
    easy = [task(i, f"SELECT name FROM pupils WHERE id = {i}") for i in range(1, 6)]
    wrong_skill = [task(i, f"SELECT name FROM pupils LIMIT {i}") for i in range(6, 11)]
    neighbors = [task(i, f"SELECT name FROM pupils WHERE id = {i}") for i in (11, 12)]
    originals = {x.question.task_id: x for x in [parent, *easy, *wrong_skill, *neighbors]}
    bad = parent.question.task_id
    eligible = [x.question.task_id for x in neighbors[:available]]
    wheel = Flywheel(originals)
    wheel.initialize({k: (1, 1, 1, 1) for k in originals if k != bad and k not in eligible
                      and k not in {x.question.task_id for x in wrong_skill}})
    wheel.initialize({x.question.task_id: (0, 1, 0, 1) for x in wrong_skill})
    wheel.initialize({k: (0, 1, 0, 1) for k in eligible})
    wheel.initialize({bad: Retest((0, 0, 0, 0), "Where")})
    ranked = [x.question.task_id for x in [*easy, *wrong_skill, *neighbors]]
    calls, generated = [], []

    def retrieve(key, candidates):
        assert key == bad and set(candidates) == set(eligible)
        return [k for k in ranked if k in candidates]

    def generate(task_, skill, gap):
        assert task_ == parent and skill == "Filter"
        calls.append(gap)
        for i in range(gap):
            new = task(f"synthetic-{i}", f"SELECT name FROM pupils WHERE id = {100 + i}")
            generated.append(new.question.task_id)
            yield Candidate(new, new.gold_sql, True)

    verifier = SimpleNamespace(score=lambda *args, **kwargs: SimpleNamespace(reward=1))
    report = wheel.boundary("boundary", 0, verifier=verifier, retrieve=retrieve, generate=generate)
    assert calls == ([2 - available] if available < 2 else [])
    assert report["retrieval"][bad]["selected"] == eligible
    assert report["retrieval"][bad]["synthesis_gap"] == 2 - available
    assert report["added"] == generated
    assert set(report["enqueued"]) == set(eligible + generated) == set(wheel.practice)
    assert all(wheel.stats[k].ema == 0.5 for k in eligible)
    assert all(wheel.stats[k].ema is None for k in generated)
    assert set(wheel.tasks) == set(originals) | set(generated)
    path = tmp_path / "state.json"
    wheel.snapshot(path)
    restored = Flywheel.restore(path, originals, expected_checkpoint="boundary")
    assert restored.practice == wheel.practice
    assert set(eligible + generated) <= set(restored.sample(10))
    restored.observe(0, 0, [Group(k, (0, 1, 0, 0), used=True)
                             for k in eligible + generated], group_size=4)
    assert all(restored.stats[k].ema == pytest.approx(0.45) for k in eligible)
    assert all(restored.stats[k].ema == 0.25 for k in generated)
    assert not restored.practice


@pytest.mark.mock
@pytest.mark.parametrize("available", [0, 1, 2])
def test_reserve_fills_only_remaining_slots_and_survives_resume(tmp_path, available):
    from sql_agent_rl.rl.flywheel.state import Retest

    wheel, originals = pool()
    bad, *others = originals
    wheel.initialize({bad: Retest((0, 0, 0, 0), "Where")})
    wheel.initialize({k: (0, 1, 0, 1) for k in others})
    candidate = task("reserve-1", "SELECT name FROM pupils WHERE id = 20")
    key = candidate.question.task_id
    gaps = []

    def reserve(parent, kind, active):
        assert available < 2 and parent == bad and key not in active
        yield task("reserve-duplicate")
        yield task("reserve-other", candidate.gold_sql, db="outside")
        yield candidate

    report = wheel.boundary("round0", 0, verifier=None, reserve=reserve,
                            retrieve=lambda *_: others[:available],
                            generate=lambda _, tag, gap: gaps.append(gap) or [])
    assert gaps == ([1] if available == 0 else [])
    assert report["added"] == ([key] if available < 2 else [])
    path = tmp_path / "state.json"
    wheel.snapshot(path)
    restored = Flywheel.restore(path, originals, expected_checkpoint="round0")
    assert restored.tasks == wheel.tasks
    assert set(restored.practice) == set(others[:available] + report["added"])
    if available < 2:
        assert restored.stats[key].ema is None
        restored.observe(0, 0, [Group(key, (0, 1, 0, 0), used=True)], group_size=4)
        assert restored.stats[key].ema == 0.25 and key not in restored.practice
