"""Independent benchmark runs. Prediction never sees the reference or test suite."""

from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
import hashlib
import json
import sys
from time import monotonic

from ..environment.agent import TRAJECTORY_FORMAT_VERSION
from ..environment.tools import TOOL_VERSION, SYSTEM_PROMPT, TOOLS
from ..utils.artifact_io import atomic_json, atomic_text, file_sha256
from .evaluator import Prediction
from .metrics import summarize
from .scheduling import bounded_map


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def input_identity(benchmark, source, tasks, databases, config, data_revision):
    """Bind a run to its ordered subset, database bytes, schema metadata and agent contract."""
    snapshots = {}
    for db_id in sorted({task.question.db_id for task in tasks}):
        path = databases.path(db_id)
        descriptions = path.parent / "database_description"
        snapshots[db_id] = {
            "sqlite": file_sha256(path),
            "csv": {p.name: file_sha256(p) for p in sorted(descriptions.glob("*.csv"))
                    if p.is_file() and p.resolve() == p},
        }
    return {
        "benchmark": benchmark, "data_revision": data_revision, "source_sha256": file_sha256(source),
        "databases": snapshots, "task_ids": [t.question.task_id for t in tasks],
        "config": config, "trajectory_version": TRAJECTORY_FORMAT_VERSION,
        "tool_version": TOOL_VERSION, "prompt_sha256": fingerprint([SYSTEM_PROMPT, TOOLS]),
    }


@contextmanager
def exclusive_output(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another evaluation owns this directory") from exc
        yield


def _validate(record, question, revision):
    prediction = Prediction.from_dict(record)
    for attempt in (*prediction.earlier_attempts, prediction.trajectory):
        if (attempt.task_id, attempt.db_id, attempt.tokenizer_revision) != (
            question.task_id, question.db_id, revision
        ):
            raise ValueError("prediction task, database or tokenizer differs")
    if prediction.to_dict() != record:
        raise ValueError("inconsistent prediction and trajectory")
    return prediction


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_line(stream, record):
    stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")


def _progress(stage, done, total, workers, started, initial=0, **fields):
    elapsed = monotonic() - started
    count = done - initial
    rate = count / elapsed if elapsed > 0 else 0.0
    eta = "0.0" if done == total else f"{(total - done) / rate:.1f}" if rate else "?"
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{stage}] {done}/{total} workers={workers} elapsed_s={elapsed:.1f} "
          f"tasks_per_min={rate * 60:.2f} eta_s={eta}"
          + (f" {detail}" if detail else ""), file=sys.stderr, flush=True)


def predict(output, questions, evaluator, generate, manifest, *, workers, resume=False):
    """Collect one atomic shard per completed question, then publish in input order."""
    ids = [q.task_id for q in questions]
    if not ids or len(set(ids)) != len(ids) or ids != manifest["inputs"]["task_ids"]:
        raise ValueError("expected distinct questions matching the run")
    run_path = output / "run.json"
    shards = output / "completed"
    if run_path.exists():
        if not resume:
            raise FileExistsError("run exists, use --resume or choose a new directory")
        if _read(run_path) != manifest:
            raise ValueError("resume identity mismatch")
    else:
        if any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("expected a fresh output directory")
        atomic_json(run_path, manifest)
    revision = manifest["tokenizer_revision"]
    if (output / "predictions.meta.json").exists():
        verify_predictions(output, manifest)
        return
    shards.mkdir(exist_ok=True)
    identity = fingerprint(manifest)

    def path(index):
        return shards / f"{index:06d}.json"

    def generate_one(item):
        index, question = item
        started = monotonic()
        prediction = evaluator.predict(question, generate)
        return index, prediction.to_dict(), monotonic() - started

    missing = [item for item in enumerate(questions) if not path(item[0]).exists()]
    done = initial = len(questions) - len(missing)
    started = monotonic()
    total = len(questions)
    assistant_tokens = 0
    _progress("predict", done, total, workers, started, initial, event="start", resumed=initial)
    for index, record, task_seconds in bounded_map(generate_one, missing, workers):
        _validate(record, questions[index], revision)
        atomic_json(path(index), {"run": identity, "record": record, "digest": fingerprint(record)})
        done += 1
        assistant_tokens += record["tokens"]["assistant"]
        _progress("predict", done, total, workers, started, initial,
                  task=questions[index].task_id, status=record["trajectory"]["status"],
                  task_s=f"{task_seconds:.1f}", assistant_tokens=record["tokens"]["assistant"],
                  retries=len(record["earlier_attempts"]),
                  assistant_tokens_per_s=f"{assistant_tokens / max(monotonic() - started, 1e-9):.2f}")

    final = output / "predictions.jsonl"
    with atomic_text(final) as stream:
        for index, question in enumerate(questions):
            part = _read(path(index))
            if part["run"] != identity or part["digest"] != fingerprint(part["record"]):
                raise ValueError("inconsistent prediction shard")
            _validate(part["record"], question, revision)
            _write_line(stream, part["record"])
    atomic_json(output / "predictions.meta.json", {"run": identity, "sha256": file_sha256(final)})
    # The sealed JSONL is sufficient for any subsequent scoring run.
    for index in range(len(questions)):
        path(index).unlink()
    _progress("predict", total, total, workers, started, initial,
              event="sealed", new_tasks=total - initial, assistant_tokens=assistant_tokens)


def verify_predictions(output, manifest):
    final = output / "predictions.jsonl"
    meta = _read(output / "predictions.meta.json")
    if meta != {"run": fingerprint(manifest), "sha256": file_sha256(final)}:
        raise ValueError("prediction digest or run mismatch")
    return meta


def score(output, tasks, manifest, scorer, protocol, *, workers, difficulty=None):
    """Score frozen predictions offline. Results never enter model-visible inputs."""
    meta = verify_predictions(output, manifest)

    def one(item):
        task, line = item
        record = json.loads(line)
        prediction = _validate(record, task.question, manifest["tokenizer_revision"])
        trajectory = prediction.trajectory
        verdicts = scorer(task, trajectory)
        result = verdicts["ex"].prediction
        return {
            "task_id": trajectory.task_id, "db_id": trajectory.db_id,
            "difficulty": (difficulty or {}).get(trajectory.task_id),
            "submitted": trajectory.final_sql is not None,
            "execution_status": result.status if result is not None else None,
            "tokens": record["tokens"],
            "tool_calls": sum(len(step.tool_calls) for attempt in
                              (*prediction.earlier_attempts, trajectory) for step in attempt.steps),
            "metrics": {key: {"reward": v.reward, "reason": v.reason} for key, v in verdicts.items()},
        }

    with (output / "predictions.jsonl").open(encoding="utf-8") as stream:
        rows = {}
        started = monotonic()
        total = len(tasks)
        _progress("score", 0, total, workers, started, event="start")
        for row in bounded_map(one, zip(tasks, stream, strict=True), workers):
            rows[row["task_id"]] = row
            _progress("score", len(rows), total, workers, started,
                      task=row["task_id"], ex=row["metrics"]["ex"]["reward"])
    ordered = [rows[task_id] for task_id in manifest["inputs"]["task_ids"]]
    summary = summarize(ordered)
    scores = output / "scores.jsonl"
    with atomic_text(scores) as stream:
        for row in ordered:
            _write_line(stream, row)
    atomic_json(output / "metrics.json", {
        "predictions": meta, "protocol": protocol, "scores_sha256": file_sha256(scores), **summary,
    })
    _progress("score", total, total, workers, started, event="saved")
    return summary
