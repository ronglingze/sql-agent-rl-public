#!/usr/bin/env python3
"""Precompute deduplicated SQL skeleton vectors for the pinned RL Train partition."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, default=Path("data/bird/train-filtered.jsonl"))
    parser.add_argument("--embedding", type=Path, default=Path(os.environ.get(
        "EMBEDDING", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B"
                         / "snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"))))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--cache", type=Path, default=Path(".cache/sql-embedding/vectors.sqlite3"))
    args = parser.parse_args()

    from sql_agent_rl.rl.flywheel.pool import pinned_train_tasks
    from sql_agent_rl.rl.flywheel.retrieval import SkeletonIndex

    tasks = pinned_train_tasks(args.train_source)
    print("题库:", len(tasks), "缓存:", args.cache.resolve(), "设备:", args.device, flush=True)
    index = SkeletonIndex(tasks, str(args.embedding), batch_size=args.batch_size,
                          max_length=args.max_length, device=args.device, cache_path=args.cache,
                          direct_device=True)
    print(json.dumps(index.stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
