"""One shared rollout executor; vLLM handles all GPU scheduling."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import copy_context
from urllib.parse import urlsplit

MAX_CONCURRENT_ROLLOUTS = 64


def validate_rollout_concurrency(value, *, limit=MAX_CONCURRENT_ROLLOUTS):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"max_concurrent_rollouts must be 1..{limit}")
    return value


def validate_endpoint(value):
    """Accept one official vLLM completion URL, not a client-side server list."""
    if not value or value != value.strip() or "," in value:
        raise ValueError("expected one vLLM /v1/completions endpoint")
    url = urlsplit(value)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None
            or url.fragment or url.query or not url.path.endswith("/v1/completions")):
        raise ValueError("expected one HTTP(S) vLLM /v1/completions endpoint without credentials")
    if url.port is not None and not 1 <= url.port <= 65535:
        raise ValueError("invalid vLLM endpoint port")
    return value


class RolloutPool:
    """Bound total active trajectories independently of task concurrency."""

    def __init__(self, max_concurrent_rollouts, *, limit=MAX_CONCURRENT_ROLLOUTS):
        self._executor = ThreadPoolExecutor(
            max_workers=validate_rollout_concurrency(max_concurrent_rollouts, limit=limit))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._executor.shutdown(wait=True)

    def map(self, fn, indices):
        # Propagate task/progress context into each rollout thread and preserve
        # draw order. Finish this task's submitted draws before propagating an error.
        futures = [self._executor.submit(copy_context().run, fn, i) for i in indices]
        wait(futures)
        return tuple(future.result() for future in futures)
