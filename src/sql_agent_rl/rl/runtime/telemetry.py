"""Private rollout and checkpoint telemetry and its offline readers."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite
from numbers import Real
from pathlib import Path

from ..flywheel.state import Group, Retest


def _append(path, item):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, allow_nan=False) + "\n")


SQL_FAILURE_CLAUSES = {"Join", "Subquery", "Group", "Where", "Order", "Limit"}
SQL_TERMINAL = {"submitted", "parse_error", "final_non_submit", "invalid_submission",
                "budget_exhausted", "trajectory_timeout"}


def write_group_diagnostics(path, *, step, batch, group_scores, kept, sample_metadata,
                            sample_outcomes=(), sample_clauses=()):
    task_ids = {}
    for uid, info in sample_metadata:
        if isinstance(info, dict) and isinstance(info.get("task_id"), str):
            task = info["task_id"]
            if task.startswith("bird-train-"):
                task_ids[uid] = task
    counters = defaultdict(Counter)
    for uid, status, cap, acc in sample_outcomes:
        status = status if isinstance(status, str) and (status in SQL_TERMINAL or status == "environment_error") else "unknown"
        cap = cap if type(cap) is bool else None
        acc = int(acc) if acc in (0, 1) else None
        counters[uid][(status, cap, acc)] += 1
    clauses = defaultdict(Counter)
    for uid, clause, status, acc in sample_clauses:
        if isinstance(clause, str) and clause in SQL_FAILURE_CLAUSES and status == "submitted" and acc == 0:
            clauses[uid][clause] += 1
    accepted = set(kept)
    item = {"step": int(step), "generation_batch": int(batch), "groups": [
        {"uid": str(uid), "task_id": task_ids.get(uid),
         "acc": [int(value) if value in (0, 1) else None for value in scores],
         "kept": uid in accepted}
        for uid, scores in group_scores.items()
    ]}
    for uid, group in zip(group_scores, item["groups"]):
        if uid in counters:
            group["outcomes"] = [
                {"status": status, "last_generation_at_cap": cap, "acc": acc, "count": count}
                for (status, cap, acc), count in counters[uid].items()
            ]
        if uid in clauses:
            group["failure_clauses"] = dict(clauses[uid])
    _append(path, item)


def _groups(metadata):
    groups = defaultdict(list)
    for uid, info in zip(metadata["uid"], metadata["extra_info"], strict=True):
        task = info.get("task_id") if isinstance(info, dict) else None
        if isinstance(uid, str) and isinstance(task, str) and task.startswith("bird-train-"):
            groups[uid].append(task)
        else:
            raise ValueError("unexpected SQL DAPO UID/task metadata")
    if any(len(set(tasks)) != 1 for tasks in groups.values()):
        raise ValueError("one DAPO UID maps to multiple stable task IDs")
    return groups


def _write(path, event, step, **data):
    _append(path, {"event": event, "step": int(step), **data})


def write_prefilter(path, *, step, attempt, membership, scores, kept):
    groups, accepted = _groups(membership), set(kept)
    if groups.keys() != scores.keys():
        raise ValueError("prefilter group metadata disagrees with recorded rewards")
    _write(path, "prefilter", step, generation_batch=int(attempt), groups=[
        {"uid": uid, "task_id": tasks[0], "selected_by_filter": uid in accepted,
         "acc": [int(value) if value in (0, 1) else None for value in scores[uid]]}
        for uid, tasks in groups.items()
    ])


def _grad_observation(value):
    if isinstance(value, Real):
        number = float(value)
        if not isfinite(number):
            return "nonfinite"
        return "positive" if number > 0 else "nonpositive"
    if not isinstance(value, (list, tuple)) or not value:
        return "unavailable"
    statuses = {_grad_observation(item) for item in value}
    if "nonfinite" in statuses:
        return "nonfinite"
    if statuses == {"positive"}:
        return "positive"
    return "not_all_positive"


def write_actor_returned(path, *, step, membership, metrics, group_size):
    groups = _groups(membership)
    _write(path, "actor_returned", step,
           groups=[{"uid": uid, "task_id": tasks[0], "samples": len(tasks),
                    "complete": len(tasks) == group_size} for uid, tasks in groups.items()],
           gradient_observation=_grad_observation(metrics.get("actor/grad_norm")),
           optimizer_group_attribution="unverified")


def write_checkpoint_returned(path, *, step, local_dir):
    root = Path(local_dir)
    checkpoint = root / f"global_step_{int(step)}"
    tracker = root / "latest_checkpointed_iteration.txt"
    tracker_matches = tracker.is_file() and tracker.read_text().strip() == str(int(step))
    _write(path, "checkpoint_returned", step, name=checkpoint.name,
           tracker_matches=tracker_matches, actor_directory=(checkpoint / "actor").is_dir(),
           dataloader_state=(checkpoint / "data.pt").is_file())


@dataclass(frozen=True)
class Observation:
    model: int
    groups: tuple[Group, ...]


def _jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def _group(row, group_size, allowed_tasks):
    key, rewards = row["task_id"], row["acc"]
    if key not in allowed_tasks:
        raise ValueError("round contains a task outside its declared pool")
    if len(rewards) != group_size or any(type(x) is not int or x not in (0, 1) for x in rewards):
        return None
    outcomes = Counter()
    for item in row.get("outcomes", ()):
        score, count = item["acc"], item["count"]
        if (item["status"] not in SQL_TERMINAL or type(item["last_generation_at_cap"]) is not bool
                or type(score) is not int or score not in (0, 1)
                or type(count) is not int or count < 1):
            return None
        outcomes[score] += count
    if outcomes != Counter(rewards):
        return None
    # Retention by DAPO does not establish which optimizer minibatch used this group.
    return Group(key, tuple(rewards))


def read_round_observations(events, diagnostics, *, start_step, end_step, group_size, allowed_tasks):
    """Require a closed round and exact batch coverage before returning observations."""
    if (type(start_step) is not int or type(end_step) is not int or not 0 <= start_step <= end_step
            or type(group_size) is not int or group_size < 2):
        raise ValueError("invalid round contract")
    progress = list(_jsonl(events))
    batches = iter(_jsonl(diagnostics))
    model, batch_count, completed, skips = start_step, 0, 0, 0
    observations = []
    for index, event in enumerate(progress):
        kind, total, reason = event["event"], event["generation_batches"], event["end_reason"]
        if type(total) is not int or total <= batch_count:
            raise ValueError("round batch counts must increase")
        if kind == "accepted_iteration":
            next_model, completed, skips = model + 1, completed + 1, 0
            expected_reason = "successful_iteration_limit"
        elif kind == "insufficient_groups_skip":
            next_model, skips = model, skips + 1
            expected_reason = "insufficient_groups_limit"
        else:
            raise ValueError("unrecognized round event")
        if (event["last_completed_step"], event["successful_iterations"], event["consecutive_skips"]) != (
            next_model, completed, skips,
        ) or reason != (expected_reason if index == len(progress) - 1 else None):
            raise ValueError("round event counters or closure do not match")
        groups = []
        for offset in range(1, total - batch_count + 1):
            batch = next(batches, None)
            if batch is None or (batch["step"], batch["generation_batch"]) != (model + 1, offset):
                raise ValueError("round diagnostics are missing or out of order")
            for row in batch["groups"]:
                group = _group(row, group_size, allowed_tasks)
                if group is not None:
                    groups.append(group)
        observations.append(Observation(model, tuple(groups)))
        model, batch_count = next_model, total
    if not progress or model != end_step or next(batches, None) is not None:
        raise ValueError("round journal does not match its final committed step or diagnostics")
    return tuple(observations)


def read_local_retests(diagnostics, *, model_step, allowed_tasks):
    """Read one complete independent four-draw assessment per task.

    The caller binds the log to a successful local inference run and checkpoint.
    Repeated or incomplete rows are not silently treated as additional evidence.
    """
    results = {}
    for index, batch in enumerate(_jsonl(diagnostics), 1):
        if (batch["step"], batch["generation_batch"]) != (model_step, index):
            raise ValueError("retest does not match the checkpoint or batch sequence")
        for row in batch["groups"]:
            key = row["task_id"]
            if key in results:
                raise ValueError("retest task has more than one assessment")
            group = _group(row, 4, allowed_tasks)
            if group is None or row["kept"] is not False:
                raise ValueError("invalid or incomplete inference-only retest")
            clauses = row.get("failure_clauses", {})
            if (not isinstance(clauses, dict) or any(
                clause not in SQL_FAILURE_CLAUSES or type(count) is not int or count < 1
                for clause, count in clauses.items()
            )):
                raise ValueError("invalid failure-clause evidence")
            submitted_wrong = sum(
                item["count"] for item in row["outcomes"]
                if item["status"] == "submitted" and item["acc"] == 0
            )
            if sum(clauses.values()) > submitted_wrong:
                raise ValueError("failure-clause evidence exceeds wrong SQL submissions")
            results[key] = Retest(group.rewards, next(iter(clauses)) if len(clauses) == 1 else "")
    if not results:
        raise ValueError("missing retest results")
    return results
