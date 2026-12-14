"""Opt-in DAPO round accounting. This does not publish or swap a task pool."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class RoundProgress:
    successful_limit: int = 100
    skip_limit: int = 5
    successful: int = 0
    consecutive_skips: int = 0
    generation_batches: int = 0
    end_reason: str | None = None

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.successful_limit, self.skip_limit)):
            raise ValueError("round limits must be positive integers")

    def finish_attempt(self, *, updated: bool, generation_batches: int) -> str | None:
        """Record a completed sampling attempt, not an infrastructure failure."""
        if self.end_reason is not None:
            raise RuntimeError("round already closed; create a fresh round after handoff")
        if type(updated) is not bool or type(generation_batches) is not int or generation_batches < 1:
            raise ValueError("expected an update decision and positive generation batch count")
        self.generation_batches += generation_batches
        if updated:
            self.successful += 1
            self.consecutive_skips = 0
            if self.successful >= self.successful_limit:
                self.end_reason = "successful_iteration_limit"
        else:
            self.consecutive_skips += 1
            if self.consecutive_skips >= self.skip_limit:
                self.end_reason = "insufficient_groups_limit"
        return self.end_reason

    def journal(self, path: str, *, updated: bool, generation_batches: int, pending_step: int) -> bool:
        ended = self.finish_attempt(updated=updated, generation_batches=generation_batches)
        record = {
            "event": "accepted_iteration" if updated else "insufficient_groups_skip",
            "last_completed_step": pending_step if updated else pending_step - 1,
            "successful_iterations": self.successful,
            "consecutive_skips": self.consecutive_skips,
            "generation_batches": self.generation_batches,
            "end_reason": ended,
        }
        with Path(path).open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        return ended is not None
