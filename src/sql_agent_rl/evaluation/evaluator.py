"""Shared trajectory generation and the original BIRD evaluation API."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..environment.agent import Generator, QwenTemplate, Trajectory, run_agent
from ..environment.bird import Question, Task
from ..environment.tools import Environment, json_cell
from ..environment.verifier import Verdict, Verifier
from .scheduling import bounded_map


@dataclass(frozen=True)
class Prediction:
    """All attempts for one question. No reference answer or verifier result."""

    trajectory: Trajectory
    earlier_attempts: tuple[Trajectory, ...] = ()

    def to_dict(self):
        return self._record({})

    def _record(self, scoring):
        attempts = (*self.earlier_attempts, self.trajectory)
        return {
            "task_id": self.trajectory.task_id,
            "db_id": self.trajectory.db_id,
            "prediction_sql": self.trajectory.final_sql,
            **scoring,
            "tokens": {
                "prompt": sum(attempt.prompt_tokens for attempt in attempts),
                "assistant": sum(len(attempt.assistant_token_ids) for attempt in attempts),
                "tool": sum(attempt.tool_tokens for attempt in attempts),
                "context": self.trajectory.context_tokens,
                "template_delta": self.trajectory.template_delta_tokens,
            },
            "trajectory": self.trajectory.to_dict(),
            "earlier_attempts": [attempt.to_dict() for attempt in self.earlier_attempts],
        }

    @classmethod
    def from_dict(cls, record):
        return cls(Trajectory.from_dict(record["trajectory"]),
                   tuple(Trajectory.from_dict(item) for item in record["earlier_attempts"]))


@dataclass(frozen=True)
class Evaluation:
    trajectory: Trajectory
    verdict: Verdict
    earlier_attempts: tuple[Trajectory, ...] = ()

    def to_dict(self):
        result = self.verdict.prediction
        prediction = Prediction(self.trajectory, self.earlier_attempts)
        return prediction._record({
            "execution": None if result is None else {
                "status": result.status, "reason": result.reason,
                "columns": result.columns, "rows": [[json_cell(value) for value in row] for row in result.rows],
            },
            "reward": self.verdict.reward,
            "reason": self.verdict.reason,
        })


def generation_failure(trajectory):
    if trajectory.status == "environment_error":
        return Verdict(None, trajectory.error_reason or "environment_error")
    if trajectory.status == "prompt_limit":
        return Verdict(None, "project_restriction:initial_prompt")
    return None


def bird_verdict(verifier, task, trajectory, *, training=False):
    failure = generation_failure(trajectory)
    if failure is not None:
        return failure
    verdict = verifier.score(task, trajectory.final_sql, training=training)
    if verdict.reason == "not_submitted":
        return Verdict(0, trajectory.status)
    return verdict


class Evaluator:
    def __init__(self, environment: Environment, template: QwenTemplate):
        self.environment = environment
        self.template = template
        self.verifier = Verifier(environment.sandbox)

    def predict(self, question: Question, generate: Generator, *, training: bool = False,
                extend_prompt=None) -> Prediction:
        # Only Question is passed into the online interaction.
        retries = self.environment.config["execution"]["environment_retries"]
        earlier = []
        for attempt in range(retries + 1):
            trajectory = run_agent(question, self.environment, self.template, generate,
                                   training=training, extend_prompt=extend_prompt)
            if trajectory.status != "environment_error":
                break
            if attempt < retries:
                earlier.append(trajectory)
        return Prediction(trajectory, tuple(earlier))

    def evaluate(self, task: Task, generate: Generator, *, training: bool = False,
                 extend_prompt=None) -> Evaluation:
        prediction = self.predict(task.question, generate, training=training, extend_prompt=extend_prompt)
        verdict = bird_verdict(self.verifier, task, prediction.trajectory, training=training)
        return Evaluation(prediction.trajectory, verdict, prediction.earlier_attempts)

    def evaluate_batch(self, tasks: Iterable[Task], generate: Generator, output: Path, *, workers=1) -> dict:
        """Write the original scored JSONL in input order. Opt in to thread-safe generation."""
        def evaluate_one(task):
            return self.evaluate(task, generate)

        output.mkdir(parents=True, exist_ok=True)
        total = correct = scored = 0
        missing = Counter()
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for item in bounded_map(evaluate_one, tasks, workers, ordered=True):
                json.dump(item.to_dict(), stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
                stream.flush()
                total += 1
                if item.verdict.reward is None:
                    missing[item.verdict.reason] += 1
                else:
                    scored += 1
                    correct += item.verdict.reward
        summary = {
            "total": total, "scored": scored, "correct": correct, "missing": total - scored,
            "coverage": scored / total if total else None,
            "ex_on_scored": correct / scored if scored else None,
            "missing_reasons": dict(missing),
        }
        with (output / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        return summary
