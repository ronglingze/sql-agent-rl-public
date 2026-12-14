"""Stage 5: offline per-instance capping of already reviewed Quality candidates."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

from .quality import CAPS, Candidate, QUALITY_FILTER_VERSION
from .components import common as stages
from ...utils.artifact_io import atomic_json, file_sha256


def build(quality_run: Path, output: Path, *, allow_retryable=False):
    """Reuse accepted candidates without calling a model or modifying Quality."""
    stages.distinct_paths(quality_run, output)
    with ExitStack() as stack:
        stages.lock_source(stack, quality_run)
        run = stages.read_json(quality_run / "run.json")
        if (run.get("stage") != "quality" or run.get("generation") != "real"
                or run.get("data_split") != "train"
                or run.get("quality_filter_version") != QUALITY_FILTER_VERSION
                or run.get("purpose") != "self_candidates_pending_full_quality_review"
                or run.get("audit_all_candidates") is not True):
            raise ValueError("expected the current real Train Quality run")
        details = stages.read_json(quality_run / "decisions.json")
        ids = run["task_ids"]
        if ([d["task_id"] for d in details] != ids or len(set(ids)) != len(ids)
                or any(type(d.get("retryable")) is not bool for d in details)):
            raise ValueError("Quality decisions must cover the full run")
        retryable = [d["task_id"] for d in details if d["retryable"]]
        if retryable and not allow_retryable:
            raise ValueError(f"{len(retryable)} retryable tasks; resume Quality or explicitly pass --allow-retryable")
        raw = stages.read_json(quality_run / "uncapped_candidates.json")
        rows = [Candidate(**row) for row in raw]
        by_task = {d["task_id"]: d for d in details}
        grouped = defaultdict(list)
        for row in rows:
            d = by_task.get(row.task_id)
            if d is None or row.db_id != d["db_id"] or row.difficulty != d.get("difficulty"):
                raise ValueError("candidate does not match Quality task identity")
            grouped[row.task_id].append(row)
        if not rows:
            raise ValueError("no qualified SFT candidates")
        # Uncapped candidates contain only accepted draws, including accepted
        # siblings of failed draws on retryable tasks.
        identity = run | {
            "stage": "selection", "selection_version": 1,
            "quality_source_sha256": stages.source_digest(
                quality_run, files=("uncapped_candidates.json",)),
            "quality_run_sha256": file_sha256(quality_run / "run.json"),
            "quality_decisions_sha256": file_sha256(quality_run / "decisions.json"),
            "uncapped_candidates_sha256": file_sha256(quality_run / "uncapped_candidates.json"),
            "caps": CAPS, "selection_seed": 42,
            "allow_retryable": allow_retryable, "retryable_task_ids": retryable,
        }
        stages.open_stage(stack, output, identity, (output / "run.json").is_file())
        summary = stages.export_candidates(
            output, [(d, grouped[d["task_id"]]) for d in details])
        selected = stages.read_json(output / "candidates.json")
        coverage = Counter(row["task_id"] for row in selected)
        stats = summary | {
            "uncapped_candidates": len(rows), "candidates": len(selected),
            "by_difficulty_before": dict(Counter(row.difficulty for row in rows)),
            "by_difficulty": dict(Counter(row["difficulty"] for row in selected)),
            "by_source": dict(Counter(row["source"] for row in selected)),
            "unique_tasks": len(coverage),
            "native_tokens": sum(row["native_tokens"] for row in selected),
            "selected_masked_steps": sum(
                message.get("loss") is False for row in selected
                for message in row["record"]["messages"] if message["role"] == "assistant"),
            "per_task_retained_by_difficulty": {
                difficulty: dict(Counter(coverage[d["task_id"]] for d in details
                                         if d.get("difficulty") == difficulty))
                for difficulty in CAPS
            },
        }
        atomic_json(output / "statistics.json", stats)
        atomic_json(output / "manifest.json", {
            "purpose": ("sft_reconstruction_smoke_only" if run.get("exploration_smoke")
                        else "sft_dataset_pending_human_review"),
            "generation": "real", "reviewed": False,
            "model_revision": run["model_revision"], "data_revision": run["data_revision"],
            "selected_rows": len(selected),
            "dataset_sha256": file_sha256(output / "sft_candidates.jsonl"),
            "run_sha256": file_sha256(output / "run.json"),
            "candidates_sha256": file_sha256(output / "candidates.json"),
            "quality_source_sha256": identity["quality_source_sha256"],
            "retryable_tasks": len(retryable),
        })
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-retryable", action="store_true",
                        help="Retain only already accepted candidates; record unresolved tasks.")
    args = parser.parse_args()
    print(json.dumps(build(args.quality_run, args.output,
                           allow_retryable=args.allow_retryable), ensure_ascii=False))


if __name__ == "__main__":
    main()
