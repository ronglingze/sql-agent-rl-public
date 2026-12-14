from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.sft.data.quality import (AuditDecision, Candidate, cap_candidates, check_self,
                                       confirmed_error_steps, selected_for_audit)
from sql_agent_rl.environment.tools import Environment
from helpers import answer, script


@pytest.mark.mock
@pytest.mark.integration
def test_self_replays_tool_feedback_and_audits_flagged_samples(qwen_evaluator, qwen):
    task = Task(Question("bird-train-0", "school", "List pupils."), "SELECT id FROM pupils")
    submit = answer("submit_sql", "sql", task.gold_sql)
    repeated = qwen_evaluator.evaluate(task, script(qwen, [answer("list_tables")] * 3 + [submit]), training=True)
    no_audit = check_self(repeated, task, qwen_evaluator, qwen, difficulty="medium", max_sequence_tokens=16384)
    assert no_audit.candidate is None and no_audit.reason == "audit_required"
    seen = []

    def review(out, flags):
        assert out == repeated
        seen.append(flags)
        return True

    accepted = check_self(repeated, task, qwen_evaluator, qwen, difficulty="medium",
                          max_sequence_tokens=16384, audit=review)
    assert accepted.candidate.source == "self" and seen == [("repeated_tool_feedback",)]
    repeated.trajectory.messages[3]["content"] = '{"invented":"feedback"}'
    changed = check_self(repeated, task, qwen_evaluator, qwen, difficulty="medium",
                         max_sequence_tokens=16384, audit=review)
    assert changed.candidate is None and changed.reason == "feedback_replay_mismatch"
    assert len(seen) == 1


def test_cap_is_per_task_deduplicated_and_order_independent():
    def row(i, difficulty, source, j):
        return Candidate(f"bird-train-{i}", "db", difficulty, source, f"process-{j}",
                         {"version": j}, 20)

    candidates = [row(0, "hard", "gold_assisted", 0), row(0, "hard", "independent", 0),
                  row(0, "hard", "independent", 1), row(0, "hard", "gold_assisted", 2),
                  *[row(1, "medium", "self", j) for j in range(3)],
                  *[row(2, "easy", "self", j) for j in range(2)],
                  row(3, "medium", "self", 0)]
    result = cap_candidates(candidates)
    assert result == cap_candidates(reversed(candidates))
    assert Counter(row.task_id for row in result) == {
        "bird-train-0": 2, "bird-train-1": 2, "bird-train-2": 1, "bird-train-3": 1,
    }
    assert all(row.source == "independent" for row in result if row.task_id == "bird-train-0")
    with pytest.raises(ValueError, match="BIRD Train"):
        cap_candidates([replace(candidates[0], task_id="bird-dev-1")])
    with pytest.raises(ValueError, match="source"):
        cap_candidates([replace(candidates[0], source="self")])


@pytest.mark.parametrize("indices,evidence,expected", [
    ((0,), ("SQL error",), True),
    ((True,), ("invalid index",), False),
    ((1,), ("final step",), False),
    ((0,), (), False),
    ((), (), True),
])
def test_audit_masks_are_shared_and_fail_closed(indices, evidence, expected):
    from sql_agent_rl.sft.data.quality import AuditDecision, valid_audit

    assert valid_audit(AuditDecision(True, "review", indices, evidence), 2) is expected



def test_reasoning_repetition_metric_and_flags():
    from sql_agent_rl.sft.data.quality import word_repetition_ratio, quality_flags
    phrase = "one two three four five six seven eight nine ten"
    assert word_repetition_ratio(["too short"]) == 0
    assert word_repetition_ratio([phrase]) == 0
    assert word_repetition_ratio([phrase, phrase]) == pytest.approx(2 / 11)
    assert word_repetition_ratio([phrase] * 4) == 1.0
    assert quality_flags(["submit"], [phrase] * 4) == ("repeated_reasoning_text",)
    assert quality_flags(["same"] * 3 + ["submit"], [phrase] * 4) == (
        "repeated_tool_feedback", "repeated_reasoning_text")


def test_exact_groups_do_not_merge_different_reasoning():
    from sql_agent_rl.sft.data.quality import exact_groups
    a = {"reasoning_content": "first", "content": "", "tool_calls": ["submit"]}
    b = {"reasoning_content": "second", "content": "", "tool_calls": ["submit"]}
    assert exact_groups([(0, a), (1, b), (2, dict(a))], lambda x: x) == [
        [(0, a), (2, a)], [(1, b)]]


@pytest.mark.integration
@pytest.mark.mock
def test_native_assisted_feedback_and_export_isolation(school, settings, qwen):
    from sql_agent_rl.sft.data.assisted import HintedTemplate
    from sql_agent_rl.sft.data.quality import check_self
    from sql_agent_rl.evaluation import Evaluator
    from helpers import answer, script

    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    env = Environment(school, settings)
    hinted = HintedTemplate(qwen, task.gold_sql)
    native = Evaluator(env, qwen)
    generator = script(qwen, [answer("list_tables"), answer("submit_sql", "sql", task.gold_sql)])

    def generate(prompt, *args):
        assert "Suggested database inspection targets" in qwen.decode(prompt)
        return generator(prompt, *args)

    item = Evaluator(env, hinted).evaluate(task, generate, training=True)
    assert item.verdict.reward == 1
    assert "Suggested database inspection targets" not in json.dumps(item.trajectory.messages)
    kwargs = dict(difficulty="hard", source="gold_assisted", replay_template=hinted,
                  max_sequence_tokens=16384)
    assert check_self(item, task, native, qwen, **kwargs).reason == "reconstruction_required"
    kwargs["reconstruct"] = lambda _: ("Inspect the listed tables.", "Submit the requested IDs.")
    accepted = check_self(item, task, native, qwen, **kwargs,
                          audit_reconstructed=lambda *_: AuditDecision(True, "checked"))
    assert accepted.candidate and "Suggested database inspection targets" not in json.dumps(accepted.candidate.record)
    rejected = check_self(item, task, native, qwen, **kwargs,
                          audit_reconstructed=lambda *_: AuditDecision(False, "leak"))
    assert rejected.reason == "audit_rejected"
    changed = deepcopy(item)
    changed.trajectory.messages[3]["content"] = '{"tables":["fabricated"]}'
    assert check_self(changed, task, native, qwen, **kwargs,
                      audit_reconstructed=lambda *_: pytest.fail("fabricated feedback reached Judge")).candidate is None


def test_repetition_flags_include_prose_but_not_tool_arguments():
    from sql_agent_rl.sft.data.quality import assistant_text, quality_flags

    sentence = "one two three four five six seven eight nine ten eleven twelve"
    prose = " ".join([sentence] * 6)
    assert "repeated_reasoning_text" in quality_flags([], [assistant_text("", prose)])
    assert "repeated_reasoning_text" not in quality_flags(
        [], [assistant_text("Short analysis.", "")])


def test_mask_only_confirmed_nonfinal_errors():
    trajectory = SimpleNamespace(steps=[
        SimpleNamespace(tool_status=status)
        for status in ("sql_error", "unknown_tool", "timeout", "ok", "submitted")
    ])
    assert confirmed_error_steps(trajectory) == (0, 1)


def test_audit_sampling_is_deterministic():
    selected = [i for i in range(1000) if selected_for_audit(f"bird-train-{i}", "medium", 0)]
    assert 60 < len(selected) < 140
    assert selected == [i for i in range(1000) if selected_for_audit(f"bird-train-{i}", "medium", 0)]


@pytest.mark.mock
@pytest.mark.integration
def test_real_template_masks_failed_sql_automatically(qwen_evaluator, qwen):
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    outputs = [answer("execute_sql", "sql", "SELECT missing_column FROM pupils"),
               answer("submit_sql", "sql", "SELECT id FROM pupils")]
    item = qwen_evaluator.evaluate(task, script(qwen, outputs), training=True)
    assert item.verdict.reward == 1
    result = check_self(item, task, qwen_evaluator, qwen, difficulty="medium", max_sequence_tokens=16384)
    assert result.candidate is not None
    assert result.candidate.record["messages"][2]["loss"] is False
    assert "loss" not in result.candidate.record["messages"][-1]


@pytest.mark.integration
@pytest.mark.mock
def test_production_quality_requires_prior_success_and_full_audit(qwen_evaluator, qwen):
    task = Task(Question("bird-train-1", "school", "List IDs."), "SELECT id FROM pupils")
    submit = answer("submit_sql", "sql", task.gold_sql)
    kwargs = dict(difficulty="medium", max_sequence_tokens=16384, strict_quality=True)
    direct = qwen_evaluator.evaluate(task, script(qwen, [submit]), training=True)
    assert direct.verdict.reward == 1
    assert check_self(direct, task, qwen_evaluator, qwen, **kwargs).reason == "no_successful_execution"
    verified = qwen_evaluator.evaluate(task, script(qwen, [
        answer("execute_sql", "sql", task.gold_sql), submit]), training=True)
    assert check_self(verified, task, qwen_evaluator, qwen, **kwargs).reason == "audit_required"
    result = check_self(verified, task, qwen_evaluator, qwen, **kwargs,
                        audit=lambda *_: AuditDecision(True, "checked"))
    assert result.candidate and result.audit.passed


def test_production_quality_ranks_masks_and_deduplicates_normalized_processes():
    def row(name, masks, repeats=0, normalized=""):
        messages = [{"role": "assistant", **({"loss": False} if masked else {})}
                    for masked in masks]
        return Candidate("bird-train-1", "db", "hard", "gold_assisted", name,
                         {"messages": messages}, 20, normalized, repeats)
    clean = row("clean", [False, False], normalized="same")
    duplicate = row("dup", [True, False], normalized="same")
    corrected = row("corrected", [True, False], repeats=0)
    redundant = row("redundant", [True, True, False], repeats=2)
    assert cap_candidates([redundant, duplicate, corrected, clean]) == [clean, corrected]
    assert cap_candidates([clean, corrected, duplicate, redundant]) == [clean, corrected]


def test_normalized_sql_repeat_and_conservative_mask():
    from sql_agent_rl.sft.data.quality import normalized_sql, repeated_step_indices
    assert normalized_sql("select id from pupils;") == normalized_sql("SELECT id FROM pupils")
    assert normalized_sql("SELECT 'A'") != normalized_sql("SELECT 'a'")
    assert repeated_step_indices(("a", "a", "a", "b", "a", "final")) == (2,)
    assert repeated_step_indices(("a", "b", "a", "b", "a", "final")) == ()
