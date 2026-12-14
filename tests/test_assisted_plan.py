"""Regression coverage for the production schema-exploration plan."""
from sql_agent_rl.sft.data.assisted import (
    ASSISTED_PROMPT, FALLBACK, HintedTemplate, exploration_plan,
)


def test_plan_exposes_schema_targets_not_answer():
    sql = (
        "SELECT AVG(T2.cast_num) FROM movies AS T1 "
        "INNER JOIN movies2actors AS T2 ON T1.movieid = T2.movieid "
        "WHERE T1.country = 'USA'"
    )
    plan = exploration_plan(sql)
    assert '"movies"' in plan
    assert '"movies2actors"' in plan
    assert '"movies.movieid"' in plan
    assert '"movies2actors.movieid"' in plan
    assert '"movies.country"' in plan
    assert '"movies2actors.cast_num"' in plan
    assert 'Inspect measure fields' in plan
    assert 'Inspect filter fields' in plan
    assert "USA" not in plan
    assert "SELECT" not in plan
    assert "AVG(" not in plan
    assert "T1." not in plan
    assert plan == exploration_plan(sql)


def test_scoped_aliases_are_not_confused():
    plan = exploration_plan(
        "SELECT x.title FROM movies x WHERE EXISTS "
        "(SELECT 1 FROM actors x WHERE x.name = 'secret-value')"
    )
    assert '"movies.title"' in plan
    assert '"actors.name"' in plan
    assert '"movies.name"' not in plan
    assert "secret-value" not in plan


def test_cte_and_using_targets():
    plan = exploration_plan(
        "WITH candidates AS (SELECT movieid FROM movies) "
        "SELECT COUNT(*) FROM candidates JOIN movies2actors USING (movieid)"
    )
    assert '"movies"' in plan
    assert '"movies2actors"' in plan
    assert '"candidates"' not in plan
    assert 'relationship keys' in plan
    assert '"movieid"' in plan
    assert 'granularity' in plan
    assert 'COUNT(' not in plan


def test_invalid_or_nonquery_sql_falls_back_without_raw_text():
    assert exploration_plan("SELECT FROM (") == FALLBACK
    assert exploration_plan("DELETE FROM movies") == FALLBACK


def test_hint_is_in_generation_messages_only():
    template = HintedTemplate(object(), "SELECT x FROM t WHERE x = 'secret'")
    messages = [
        {"role": "system", "content": "Original system"},
        {"role": "user", "content": "Question"},
    ]
    generation = template.generation_messages(messages)
    assert messages[0]["content"] == "Original system"
    assert generation[1:] == messages[1:]
    assert ASSISTED_PROMPT in generation[0]["content"]
    assert '"t"' in generation[0]["content"]
    assert "secret" not in generation[0]["content"]
