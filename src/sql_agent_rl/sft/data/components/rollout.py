"""Bounded integration entry point for cold-start Self data smoke tests."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ....utils.split import TrainSplit, check_training_task
from ....environment.agent import Generator
from ....environment.bird import Question, Task
from ....evaluation import Evaluation, Evaluator
from ..quality import AuditDecision, Candidate, cap_candidates, check_self, exact_groups


ROLLOUTS_PER_TASK = 4


@dataclass(frozen=True)
class BaseSamples:
    draws: tuple[Evaluation, ...]

    @property
    def valid(self) -> int:
        return sum(draw.verdict.reward is not None for draw in self.draws)

    @property
    def successes(self) -> int:
        return sum(draw.verdict.reward == 1 for draw in self.draws)

    @property
    def difficulty(self) -> str | None:
        if not self.draws or self.valid != len(self.draws):
            return None
        if not self.successes:
            return "hard"
        return "easy" if self.successes == self.valid else "medium"

    @property
    def self_candidates(self) -> tuple[Evaluation, ...]:
        if self.difficulty not in {"easy", "medium"}:
            return ()
        return tuple(draw for draw in self.draws if draw.verdict.reward == 1)


def sample_base(
    task: Task, evaluator: Evaluator, generator_for_draw: Callable[[int], Generator], *, samples: int = ROLLOUTS_PER_TASK,
    evaluate_draw: Callable[[int, Generator], Evaluation] | None = None, draw_map=map,
) -> BaseSamples:
    """Record fixed independent draws; only complete, scorable groups define difficulty."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if not task.question.task_id.startswith("bird-train-"):
        raise ValueError("expected a BIRD Train task")
    evaluate_draw = evaluate_draw or (lambda _, generate: evaluator.evaluate(task, generate, training=True))
    def one(index):
        return evaluate_draw(index, generator_for_draw(index))

    return BaseSamples(tuple(draw_map(one, range(samples))))


@dataclass(frozen=True)
class SelfSmokeResult:
    rows: tuple[Candidate, ...]
    decisions: tuple[dict, ...]


def collect_base(
    task: Task, evaluator: Evaluator, generator_for_draw: Callable[[int], Generator],
    *, samples: int = ROLLOUTS_PER_TASK, evaluate_draw=None, draw_map=map,
) -> tuple[dict, BaseSamples | None]:
    """Preflight, generate and score only; no quality review or API calls."""
    interaction = evaluator.environment.config["interaction"]
    pre = check_training_task(task, evaluator.verifier, evaluator.template,
                              max_prompt_tokens=interaction["max_prompt_tokens"])
    detail = {"task_id": task.question.task_id, "db_id": task.question.db_id,
              "preflight": pre.reason, "prompt_tokens": pre.prompt_tokens}
    if not pre.eligible:
        return detail, None
    base = sample_base(task, evaluator, generator_for_draw, samples=samples,
                       evaluate_draw=evaluate_draw, draw_map=draw_map)
    detail.update(difficulty=base.difficulty, successes=base.successes, valid_samples=base.valid,
                  draw_outcomes=[draw.verdict.reason for draw in base.draws])
    return detail, base


def qualify_draws(task, evaluator, draws, *, difficulty, source="self",
                  audit=None, audit_selected=None, replay_template=None,
                  reconstruct=None, audit_reconstructed=None, strict_quality=False):
    """Group exact candidates before shared native replay and quality review."""
    interaction = evaluator.environment.config["interaction"]
    candidates, outcomes = [], []
    groups = exact_groups(
        ((i, item) for i, item in enumerate(draws) if item.verdict.reward == 1),
        lambda item: item.trajectory.to_dict(),
    )
    for group in groups:
        index, item = group[0]
        selected = any(audit_selected and audit_selected(
            task.question.task_id, difficulty, i) for i, _ in group)
        result = check_self(
            item, task, evaluator, evaluator.template, difficulty=difficulty,
            max_sequence_tokens=interaction["max_trajectory_tokens"], audit=audit,
            audit_selected=selected, source=source, replay_template=replay_template,
            reconstruct=reconstruct, audit_reconstructed=audit_reconstructed,
            strict_quality=strict_quality,
        )
        for i, _ in group:
            outcome = {"draw_id": i, "reason": result.reason, "flags": result.flags,
                       "audit": asdict(result.audit) if result.audit else None}
            if i != index:
                outcome["duplicate_of"] = index
            outcomes.append(outcome)
        if result.candidate is not None:
            candidates.append(result.candidate)
    outcomes.sort(key=lambda row: row["draw_id"])
    return candidates, outcomes


def qualify_self(task, evaluator, detail, base, *, audit=None, audit_selected=None, strict_quality=False):
    """Qualify saved ordinary Self draws without running a generation backend."""
    detail = dict(detail)
    candidates, outcomes = [], []
    difficulty = base.difficulty if base is not None else None
    if difficulty in {"easy", "medium"}:
        candidates, outcomes = qualify_draws(
            task, evaluator, base.draws, difficulty=difficulty, audit=audit,
            audit_selected=audit_selected, strict_quality=strict_quality,
        )
    detail["candidate_outcomes"] = outcomes
    return detail, candidates


def collect_self(
    task: Task, evaluator: Evaluator, generator_for_draw: Callable[[int], Generator],
    *, samples: int = ROLLOUTS_PER_TASK, evaluate_draw=None, audit=None, audit_selected=None,
) -> tuple[dict, list[Candidate], BaseSamples | None]:
    detail, base = collect_base(task, evaluator, generator_for_draw,
                                samples=samples, evaluate_draw=evaluate_draw)
    if base is not None:
        detail, candidates = qualify_self(task, evaluator, detail, base, audit=audit,
                                          audit_selected=audit_selected)
    else:
        candidates = []
    return detail, candidates, base


def build_self_smoke(
    split: TrainSplit,
    evaluator: Evaluator,
    generator_for_draw: Callable[[Question, int], Generator],
    *,
    db_ids: set[str],
    task_limit: int,
    samples: int = ROLLOUTS_PER_TASK,
    audit: Callable[[Evaluation, tuple[str, ...]], bool | AuditDecision] | None = None,
) -> SelfSmokeResult:
    """Wire a small Train-only slice together, without attempting Teacher tasks."""
    if not 1 <= task_limit <= 10:
        raise ValueError("Self smoke supports 1–10 tasks")
    if not 1 <= samples <= 4:
        raise ValueError("Self smoke supports 1–4 draws per task")
    if not db_ids or not db_ids.issubset(split.train_db_ids):
        raise ValueError("Self smoke must use only Train databases")
    selected = [task for task in split.train if task.question.db_id in db_ids][:task_limit]
    if not selected:
        raise ValueError("no training tasks selected")
    decisions, candidates = [], []
    for task in selected:
        detail, rows, _ = collect_self(
            task, evaluator, lambda index: generator_for_draw(task.question, index),
            samples=samples, audit=audit,
        )
        decisions.append(detail)
        candidates.extend(rows)
    return SelfSmokeResult(tuple(cap_candidates(candidates)), tuple(decisions))


def write_self_smoke(
    result: SelfSmokeResult, output: Path, *, generation: str, source: dict,
) -> None:
    """Keep training rows separate from provenance; never overwrite an existing run."""
    if generation not in {"mock", "real"}:
        raise ValueError("explicitly record whether generation was mock or real")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "self.jsonl").open("x", encoding="utf-8") as stream:
        for row in result.rows:
            stream.write(json.dumps(row.record, ensure_ascii=False) + "\n")
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "purpose": "smoke_only_not_training_data",
            "generation": generation,
            "source": source,
            "task_count": len(result.decisions),
            "selected_rows": len(result.rows),
            "selected_by_difficulty": Counter(row.difficulty for row in result.rows),
            "native_token_counts": [row.native_tokens for row in result.rows],
            "decisions": result.decisions,
        }, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
