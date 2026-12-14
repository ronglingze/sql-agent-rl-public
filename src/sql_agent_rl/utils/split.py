"""DB-level BIRD Train partitioning and backend-only cold-start preflight."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

from .artifact_io import file_sha256
from ..environment.agent import QwenTemplate, initial_messages
from ..environment.bird import Task, load_tasks
from ..environment.verifier import Verifier

VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42
FIXED_SPLIT_MANIFEST = Path(__file__).resolve().parents[3] / "configs/data/cold-start-split.json"


@dataclass(frozen=True)
class TrainSplit:
    train: tuple[Task, ...]
    validation: tuple[Task, ...]
    train_db_ids: tuple[str, ...]
    validation_db_ids: tuple[str, ...]


def split_train(tasks: list[Task], reserved_db_ids: set[str], *, seed: int = SPLIT_SEED) -> TrainSplit:
    """Keep every task for the same database in exactly one split."""
    if not reserved_db_ids:
        raise ValueError("provide the independent BIRD Dev database IDs for the leakage check")
    db_ids = sorted({task.question.db_id for task in tasks})
    task_ids = {task.question.task_id for task in tasks}
    if len(task_ids) != len(tasks) or any(not task_id.startswith("bird-train-") for task_id in task_ids):
        raise ValueError("expected unique BIRD Train task IDs")
    if shared := reserved_db_ids.intersection(db_ids):
        raise ValueError(f"BIRD Dev database IDs found in Train input: {', '.join(sorted(shared))}")
    if len(db_ids) < 2:
        raise ValueError("DB-level validation requires at least two Train databases")
    # Nearest 10%, with at least one DB in either split. Split before subsetting tasks.
    count = min(len(db_ids) - 1, max(1, int(len(db_ids) * VALIDATION_FRACTION + 0.5)))
    validation = set(random.Random(seed).sample(db_ids, count))
    return TrainSplit(
        train=tuple(task for task in tasks if task.question.db_id not in validation),
        validation=tuple(task for task in tasks if task.question.db_id in validation),
        train_db_ids=tuple(db_id for db_id in db_ids if db_id not in validation),
        validation_db_ids=tuple(db_id for db_id in db_ids if db_id in validation),
    )


@dataclass(frozen=True)
class Preflight:
    prompt_tokens: int
    reason: str

    @property
    def eligible(self) -> bool:
        return self.reason == "eligible"


def check_training_task(
    task: Task, verifier: Verifier, template: QwenTemplate, *, max_prompt_tokens: int
) -> Preflight:
    """Run the same model-visible initial prompt and training Gold validation as rollout."""
    prompt = template.render(initial_messages(task.question), generation_prompt=True)
    tokens = len(prompt)
    if tokens > max_prompt_tokens:
        return Preflight(tokens, "prompt_limit")
    reference = verifier.score(task, None, training=True)
    return Preflight(tokens, "eligible" if reference.reason == "not_submitted" else reference.reason)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the BIRD Train DB split; does not generate data.")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--train-revision", required=True)
    parser.add_argument("--dev-db-root", type=Path, required=True,
                        help="Official Dev database directory, used only for DB names; no Dev SQL is read.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reserved = {p.name for p in args.dev_db_root.iterdir() if (p / f"{p.name}.sqlite").is_file()}
    partition = split_train(load_tasks(args.train_file, "train"), reserved)
    manifest = {
        "train_revision": args.train_revision,
        "train_file_sha256": file_sha256(args.train_file),
        "seed": SPLIT_SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "train_db_ids": partition.train_db_ids,
        "validation_db_ids": partition.validation_db_ids,
        "reserved_dev_db_ids": sorted(reserved),
        "train_tasks": len(partition.train),
        "validation_tasks": len(partition.validation),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
