import pytest

from sql_agent_rl.utils.split import check_training_task, split_train
from sql_agent_rl.environment.bird import Databases, Question, Task, load_tasks
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.environment.verifier import Verifier

from helpers import CharacterTemplate, answer, asset, script


def make_task(db: str, index: int, *, split: str = "train") -> Task:
    return Task(Question(f"bird-{split}-{index}", db, "Count the pupils."), "SELECT 42")


def test_partition_stays_disjoint_and_is_independent_of_task_order():
    tasks = [make_task(f"db{i % 11}", i) for i in range(31)]
    a = split_train(tasks, {"official_dev"})
    b = split_train(list(reversed(tasks)), {"official_dev"})
    assert a.train_db_ids == b.train_db_ids
    assert a.validation_db_ids == b.validation_db_ids
    assert len(a.validation_db_ids) == 1
    assert not set(a.train_db_ids).intersection(a.validation_db_ids)
    assert {t.question.db_id for t in a.train} == set(a.train_db_ids)
    assert {t.question.db_id for t in a.validation} == set(a.validation_db_ids)
    assert set(a.train).union(a.validation) == set(tasks)


@pytest.mark.parametrize("tasks,reserved,error", [
    ([make_task("a", 0), make_task("b", 1)], {"a"}, "Dev database IDs"),
    ([make_task("a", 0, split="dev"), make_task("b", 1)], {"outside"}, "Train task IDs"),
    ([make_task("a", 0), make_task("b", 0)], {"outside"}, "Train task IDs"),
    ([make_task("a", 0)], {"outside"}, "at least two"),
    ([make_task("a", 0), make_task("b", 1)], set(), "leakage check"),
])
def test_partition_rejects_leakage_and_invalid_groups(tasks, reserved, error):
    with pytest.raises(ValueError, match=error):
        split_train(tasks, reserved)


@pytest.mark.integration
def test_real_train_file_split_and_prefilter(settings, qwen):
    train_root = asset("SQL_AGENT_BIRD_TRAIN")
    dev_db_ids = {p.name for p in (asset("SQL_AGENT_BIRD_DEV") / "dev_databases").iterdir()
                  if (p / f"{p.name}.sqlite").is_file()}
    split = split_train(load_tasks(train_root / "train-filtered.jsonl", "train"), dev_db_ids)
    assert len(split.train) + len(split.validation) == 6601
    assert len(split.validation_db_ids) == 7
    assert not (set(split.train_db_ids) | set(split.validation_db_ids)) & dev_db_ids

    # Only touch one already-extracted training database. Dev supplies names, not queries.
    subset = [t for t in split.train if t.question.db_id == "movie_platform"][:3]
    assert len(subset) == 3
    dbs = Databases(train_root / "train" / "train_databases", {"movie_platform"})
    verifier = Verifier(Environment(dbs, settings).sandbox)
    results = [check_training_task(task, verifier, qwen, max_prompt_tokens=4096) for task in subset]
    assert all(result.eligible and 0 < result.prompt_tokens < 4096 for result in results)
    # Use the same real prompt and SQLite sandbox for failure classification.
    assert check_training_task(subset[0], verifier, qwen, max_prompt_tokens=1).reason == "prompt_limit"
    empty = Task(subset[0].question, "SELECT 1 WHERE 0")
    assert check_training_task(empty, verifier, qwen, max_prompt_tokens=4096).reason == (
        "invalid_reference:empty"
    )


@pytest.mark.mock
@pytest.mark.integration
@pytest.mark.parametrize(("answers", "difficulty", "valid", "successes"), [
    (["SELECT id FROM pupils"] * 4, "easy", 4, 4),
    (["SELECT id FROM pupils", "SELECT 7", "SELECT 7", "SELECT missing FROM pupils"], "medium", 4, 1),
    (["SELECT 7"] * 4, "hard", 4, 0),
    ([None] + ["SELECT id FROM pupils"] * 3, None, 3, 3),
])
def test_base_sampling_reuses_training_verifier_and_distinguishes_missing_draws(
    school, settings, answers, difficulty, valid, successes
):
    from sql_agent_rl.sft.data.components.rollout import sample_base
    from sql_agent_rl.environment.agent import GenerationError
    from sql_agent_rl.evaluation import Evaluator

    task = Task(Question("bird-train-0", "school", "List ids."), "SELECT id FROM pupils")
    template = CharacterTemplate()
    evaluator = Evaluator(Environment(school, settings), template)
    seen = []
    failures = []

    def fail(prompt, _limit, _timeout):
        failures.append(prompt)
        raise GenerationError("test provider failure")

    def factory(index):
        seen.append(index)
        sql = answers[index]
        return fail if sql is None else script(template, [answer("submit_sql", "sql", sql)])

    result = sample_base(task, evaluator, factory)
    assert seen == list(range(4))
    assert len(result.draws) == 4
    assert (result.difficulty, result.valid, result.successes) == (difficulty, valid, successes)
    assert len(result.self_candidates) == (successes if difficulty in {"easy", "medium"} else 0)
    if difficulty is None:
        assert len(failures) == 1 + settings["execution"]["environment_retries"]
        assert result.draws[0].verdict.reward is None


def test_parallel_base_draws_preserve_draw_index():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from sql_agent_rl.sft.data.components.rollout import sample_base

    task = Task(Question("bird-train-0", "school", "List ids."), "SELECT id FROM pupils")
    gate = Barrier(4)

    def score(index, draw):
        gate.wait(timeout=5)
        return (index, draw)

    with ThreadPoolExecutor(max_workers=4) as executor:
        result = sample_base(task, None, lambda i: 10 + i, evaluate_draw=score, draw_map=executor.map)
    assert result.draws == ((0, 10), (1, 11), (2, 12), (3, 13))
