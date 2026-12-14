"""Bound independent questions in flight. One agent always runs its turns in order."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context


def bounded_map(fn, items, workers, *, ordered=False):
    """Stream results to one writer without queuing an entire benchmark."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    remaining = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Dict insertion order tracks the input sequence for legacy JSONL streams.
        pending = {}
        while True:
            for _ in range(workers - len(pending)):
                try:
                    item = next(remaining)
                except StopIteration:
                    break
                pending[pool.submit(copy_context().run, fn, item)] = None
            if not pending:
                return
            if ordered:
                ready = (next(iter(pending)),)
            else:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                del pending[future]
                yield future.result()
