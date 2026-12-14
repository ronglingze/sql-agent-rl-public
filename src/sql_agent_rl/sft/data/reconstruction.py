"""Stage 3: reconstruct assisted Think offline, without Judge or SFT export."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json

from ...environment.agent import initial_messages
from ...utils.artifact_io import atomic_json
from ...utils.progress import current
from . import base as batch
from .assisted import stage_identity, read_assisted_draws
from .components import common as stages
from .components.draw_pool import validate_endpoint
from .components.reconstruct import QwenReconstructor, reconstruct_assisted, valid_reasoning, VERSION, PROMPT, SAMPLING
from .quality import exact_groups

STAGE_VERSION = 1


def load_teacher(args, run, details, tasks):
    """Validate that the immutable assisted run belongs to the same Base run."""
    smoke = getattr(args, "exploration_smoke", False)
    teacher, teacher_details = stages.completed_run(
        args.teacher_run, "teacher", teacher_stage_version=5 if smoke else None)
    base_sha = stages.source_digest(args.base_run, "draws")
    hard_ids = [d["task_id"] for d in details if d.get("difficulty") == "hard"]
    if smoke:
        selected = set(teacher["task_ids"])
        hard_ids = [i for i in hard_ids if i in selected]
        if not hard_ids or hard_ids != teacher["task_ids"]:
            raise ValueError("exploration smoke requires an ordered subset of Base hard tasks")
    expected = stage_identity(run, hard_ids, teacher.get("endpoint")) | {"base_sha256": base_sha}
    if smoke:
        expected |= {"stage_version": 5, "teacher_runtime_version": 4,
                     "purpose": "golden_exploration_ablation_only",
                     "ablation_mode": "golden_exploration"}
    if any(teacher.get(k) != v for k, v in expected.items()):
        raise ValueError("Teacher run does not match Base run")
    by_id = {task.question.task_id: task for task in tasks}
    hard = [by_id[i] for i in hard_ids]
    teacher_sha = stages.source_digest(args.teacher_run, "teacher",
                                       files=("uncapped_candidates.json",))
    return teacher, teacher_details, hard, base_sha, teacher_sha


def trajectory_key(item):
    return hashlib.sha256(json.dumps(item.trajectory.to_dict(), sort_keys=True,
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def reconstruct_draws(task, draws, reconstruct):
    """Only execution-correct draws; exact duplicate trajectories share one reconstruction."""
    groups = exact_groups(
        ((i, item) for i, item in enumerate(draws) if item.verdict.reward == 1),
        lambda item: item.trajectory.to_dict())
    outcomes = []
    for group in groups:
        first, item = group[0]
        key = trajectory_key(item)
        if item.trajectory.messages[:2] != initial_messages(task.question):
            reason, replacements = "private_prompt_in_input", None
        else:
            replacements = reconstruct(item)
            reason = "reconstructed" if replacements is not None else "unjustifiable_action"
            if replacements is not None and (len(replacements) != len(item.trajectory.steps)
                    or not all(valid_reasoning(t) for t in replacements)):
                raise ValueError("invalid reconstruction result")
        for i, _ in group:
            row = {"draw_id": i, "trajectory_sha256": key, "reason": reason,
                   "replacements": list(replacements) if replacements is not None else None}
            if i != first:
                row["duplicate_of"] = first
            outcomes.append(row)
        if progress := current.get():
            progress.event("reconstruction", draw=first + 1, outcome=reason)
    return sorted(outcomes, key=lambda row: row["draw_id"])


def reconstruction_map(draws, detail):
    """Read immutable replacements, fail closed on missing, altered or mismatched draws."""
    rows = detail["reconstruction_outcomes"]
    expected = {i: item for i, item in enumerate(draws) if item.verdict.reward == 1}
    if [row["draw_id"] for row in rows] != sorted(expected):
        raise ValueError("Reconstruction does not cover every matched assisted draw")
    mapping = {}
    for row in rows:
        item = expected[row["draw_id"]]
        key = trajectory_key(item)
        if row["trajectory_sha256"] != key:
            raise ValueError("Reconstruction trajectory fingerprint differs")
        reason, values = row["reason"], row["replacements"]
        if reason == "reconstructed":
            if (not isinstance(values, list) or len(values) != len(item.trajectory.steps)
                    or not all(valid_reasoning(value) for value in values)):
                raise ValueError("invalid saved replacement reasoning")
            values = tuple(values)
        elif reason not in {"unjustifiable_action", "private_prompt_in_input"} or values is not None:
            raise ValueError("invalid reconstruction decision")
        if key in mapping and mapping[key] != values:
            raise ValueError("inconsistent duplicate reconstruction")
        mapping[key] = values
    return mapping


def source_identity(run, hard, base_sha, teacher_sha, *, smoke):
    return stages.inherited_identity(run) | {
        "stage": "reconstruction", "stage_version": STAGE_VERSION,
        "purpose": "assisted_think_reconstruction_only",
        "task_ids": [t.question.task_id for t in hard],
        "base_sha256": base_sha, "teacher_sha256": teacher_sha,
        "reconstruction_version": VERSION,
        "reconstruction_prompt_sha256": batch.cache_key(PROMPT),
        "exploration_smoke": smoke,
    }


def load_reconstruction(args, run, hard, base_sha, teacher_sha):
    manifest, details = stages.completed_run(args.reconstruction_run, "reconstruction")
    expected = source_identity(run, hard, base_sha, teacher_sha,
                               smoke=getattr(args, "exploration_smoke", False))
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Reconstruction run does not match Base and Teacher inputs")
    backend = manifest.get("reconstruction_backend", {})
    expected_backend = {"backend": "qwen_local", "model": run["model"],
                        "revision": run["model_revision"], "sampling": SAMPLING,
                        "max_context_tokens": run["config"]["interaction"]["max_trajectory_tokens"],
                        "enable_thinking": False}
    if any(backend.get(k) != v for k, v in expected_backend.items()):
        raise ValueError("Reconstruction backend identity differs")
    validate_endpoint(backend.get("endpoint"))
    return manifest, details


def build(args):
    stages.validate_task_concurrency(args)
    stages.distinct_paths(args.base_run, args.teacher_run, args.output)
    with ExitStack() as stack:
        stages.lock_source(stack, args.base_run)
        stages.lock_source(stack, args.teacher_run)
        run, details, tasks, evaluator = stages.load_base(args)
        teacher, teacher_details, hard, base_sha, teacher_sha = load_teacher(args, run, details, tasks)
        endpoint = validate_endpoint(getattr(args, "endpoint", None) or teacher["endpoint"])
        backend = QwenReconstructor(evaluator.template, endpoint, run["model"],
                                    run["config"]["interaction"]["max_trajectory_tokens"])
        identity = source_identity(run, hard, base_sha, teacher_sha,
                                   smoke=getattr(args, "exploration_smoke", False))
        identity["reconstruction_backend"] = backend.identity
        stages.open_stage(stack, args.output, identity, args.resume)
        directory = args.output / "reconstructions"
        directory.mkdir(exist_ok=True)
        by_id = {d["task_id"]: d for d in teacher_details}

        def process(task):
            detail = dict(by_id[task.question.task_id])
            draws = read_assisted_draws(args.teacher_run / "teacher", task, detail)
            detail["reconstruction_outcomes"] = reconstruct_draws(
                task, draws, lambda item: reconstruct_assisted(backend, directory, item))
            detail["retryable"] = False
            return detail, []

        results = stages.parallel_tasks(args, hard, process, stage="reconstruction", paid=False)
        summary = stages.write_results(args.output, results)
        unique = [row for detail, _ in results for row in detail.get("reconstruction_outcomes", [])
                  if "duplicate_of" not in row]
        counts = Counter(row["reason"] for row in unique)
        summary |= {"unique_matched_draws": len(unique), "reconstructed": counts["reconstructed"],
                    "rejected": len(unique) - counts["reconstructed"], "by_reason": dict(counts)}
        atomic_json(args.output / "statistics.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages.add_input_args(parser)
    parser.add_argument("--teacher-run", type=Path, required=True)
    parser.add_argument("--endpoint", help="Local vLLM endpoint; defaults to Teacher")
    parser.add_argument("--exploration-smoke", action="store_true",
                        help="Reconstruct only the completed historical D ablation; never formal training")
    print(json.dumps(build(parser.parse_args()), ensure_ascii=False))


if __name__ == "__main__":
    main()
