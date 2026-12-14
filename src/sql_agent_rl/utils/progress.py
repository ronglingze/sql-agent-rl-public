"""Live data-stage counters and private, opt-in provider diagnostics."""
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
from threading import Lock
from time import monotonic

current = ContextVar("data_progress", default=None)
task_id = ContextVar("data_progress_task", default=None)
draw_id = ContextVar("data_progress_draw", default=None)


class Progress:
    def __init__(self, stage, total, workers, output, *, max_requests=None, diagnostics=False):
        self.stage, self.total, self.workers = stage, total, workers
        self.output = Path(output)
        self.max_requests = max_requests
        self.diagnostics = diagnostics
        self.done = self.active = self.requests = self.tokens = self.known_usage = 0
        self.items = self.accepted = self.in_flight = self.peak_in_flight = 0
        self.started = monotonic()
        self.lock = Lock()
        self.usage = {}
        self.api_seconds = 0.0
        self.local_requests = self.local_tokens = self.local_failures = 0
        self.local_seconds = 0.0
        self.judge_requests = self.judge_tokens = self.judge_failures = 0
        self.judge_seconds = 0.0
        self.diagnostic_error = False

    def _line(self, event, **fields):
        elapsed = monotonic() - self.started
        eta = round(elapsed / self.done * (self.total - self.done)) if self.done else "?"
        stats = (f"tasks={self.done}/{self.total} active={self.active}/{self.workers} "
                 f"requests={self.requests} in_flight={self.in_flight} tokens={self.tokens} "
                 f"usage={self.known_usage}/{self.requests} "
                 f"elapsed_s={elapsed:.1f} api_s={self.api_seconds:.1f} eta_s={eta}")
        if self.local_requests:
            stats += f" local_requests={self.local_requests} local_tokens={self.local_tokens}"
        if self.judge_requests:
            stats += f" local_judge_requests={self.judge_requests} local_judge_tokens={self.judge_tokens}"
        detail = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
        print(f"[{self.stage}] {event} {stats} {detail}", file=sys.stderr, flush=True)

    def wrap(self, task, operation, *, difficulty=None):
        scope = current.set(self)
        identity = task_id.set(task.question.task_id)
        with self.lock:
            self.active += 1
        try:
            detail, rows = operation()
            with self.lock:
                self.done += not detail["retryable"]
                if self.stage == "reconstruction":
                    draws = [row for row in detail.get("reconstruction_outcomes", [])
                             if "duplicate_of" not in row]
                    qualified = sum(row["reason"] == "reconstructed" for row in draws)
                else:
                    draws = detail.get("candidate_outcomes", detail.get("teacher_outcomes", []))
                    qualified = len(rows)
                self.accepted += qualified
                self.items += len(draws)
                self._line("task", task=task_id.get(), difficulty=detail.get("difficulty") or difficulty or "unknown",
                           outcome="retryable" if detail["retryable"] else detail["preflight"],
                           base_matches=detail.get("successes"),
                           draw_outcomes=detail.get("draw_outcomes") if self.stage == "base" else None,
                           qualified=qualified,
                           qualified_total=self.accepted,
                           qualified_per_draw=f"{self.accepted / self.items:.1%}" if self.items else "?")
            return detail, rows
        finally:
            with self.lock:
                self.active -= 1
            task_id.reset(identity)
            current.reset(scope)

    def begin_request(self):
        with self.lock:
            if self.max_requests is not None and self.requests >= self.max_requests:
                return False
            self.requests += 1
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            return True

    def end_request(self, usage, seconds):
        with self.lock:
            self.in_flight -= 1
            self.api_seconds += seconds
            if type(usage.get("total_tokens")) is int and usage["total_tokens"] >= 0:
                self.known_usage += 1
                self.tokens += usage["total_tokens"]
            for key, value in usage.items():
                if type(value) is int and value >= 0:
                    self.usage[key] = self.usage.get(key, 0) + value

    def record_local_request(self, prompt_tokens, completion_tokens, seconds, *, failed=False):
        """Local reconstruction is independent of the paid API attempt limit."""
        with self.lock:
            self.local_requests += 1
            self.local_tokens += prompt_tokens + completion_tokens
            self.local_seconds += seconds
            self.local_failures += bool(failed)

    def record_local_judge(self, prompt_tokens, completion_tokens, seconds, *, failed=False):
        with self.lock:
            self.judge_requests += 1
            self.judge_tokens += prompt_tokens + completion_tokens
            self.judge_seconds += seconds
            self.judge_failures += bool(failed)

    def event(self, kind, **fields):
        with self.lock:
            self._line(kind, task=task_id.get(), **fields)

    def diagnose(self, kind, **fields):
        if not self.diagnostics:
            return
        # Serialize response data only. Never pass requests, headers or exception objects.
        record = {"event": kind, "task_id": task_id.get(), "draw": draw_id.get(), **fields}
        secrets = [key for env in ("DEEPSEEK_API_KEY", "SQL_AGENT_API_KEY")
                   if (key := os.environ.get(env))]
        line = json.dumps(record)
        for secret in secrets:
            line = line.replace(json.dumps(secret)[1:-1], "[REDACTED]")
        with self.lock:
            if self.diagnostic_error:
                return
            try:
                flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW
                fd = os.open(self.output / "provider_diagnostics.jsonl", flags, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(line + "\n")
            except OSError:
                self.diagnostic_error = True
                self._line("diagnostic_write_failed")

    def summary(self):
        return {
            "requests": self.requests, "requests_with_usage": self.known_usage,
            "usage": self.usage, "request_limit": self.max_requests,
            "api_seconds": self.api_seconds, "wall_seconds": monotonic() - self.started,
            "completed": self.done, "total": self.total, "peak_in_flight": self.peak_in_flight,
            "diagnostic_write_failed": self.diagnostic_error,
            **({"local_reconstruction": {"requests": self.local_requests,
                                          "tokens": self.local_tokens,
                                          "failures": self.local_failures,
                                          "seconds": self.local_seconds}}
               if self.local_requests else {}),
            **({"local_judge": {"requests": self.judge_requests, "tokens": self.judge_tokens,
                               "failures": self.judge_failures, "seconds": self.judge_seconds}}
               if self.judge_requests else {}),
        }
