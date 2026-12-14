#!/usr/bin/env python3
"""Audit ms-swift training tokens and masks for exported JSONL rows; no weights."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import monotonic

from sql_agent_rl.utils.artifact_io import atomic_text
from sql_agent_rl.environment.agent import QwenTemplate
from sql_agent_rl.config import load_config
from sql_agent_rl.sft.encoding import training_template

PROFILE = Path(__file__).resolve().parents[2] / "configs" / "sft" / "default.toml"


def audit_row(record, training, native, *, revision, row):
    if not isinstance(record, dict) or set(record) != {"messages", "tools"}:
        raise ValueError(f"row {row}: expected only exported messages and tools")
    encoded = training.encode(deepcopy(record))
    ids, labels = encoded["input_ids"], encoded["labels"]
    weights = encoded.get("loss_scale")
    if weights is None:
        weights = [int(label != -100) for label in labels]
    if not len(ids) == len(labels) == len(weights) or any(
        label not in (-100, token) or (weight > 0) != (label != -100)
        for token, label, weight in zip(ids, labels, weights)
    ):
        raise ValueError("invalid training labels or loss weights")
    native_ids = native.render(record["messages"])
    prefix = next((index for index, (a, b) in enumerate(zip(ids, native_ids)) if a != b),
                  min(len(ids), len(native_ids)))
    return {
        "revision": revision, "row": row, "input_ids": ids, "labels": labels,
        "loss_weights": weights, "native_input_ids": native_ids, "common_prefix_tokens": prefix,
    }

def audit_all(source, destination, training, native, *, revision, report=None):
    """Stream JSONL, publish only a full report and never overwrite a prior audit."""
    if destination.exists():
        raise FileExistsError(destination)
    tokens = supervised = 0
    count = 0
    with atomic_text(destination, overwrite=False, sync=False) as output, source.open(encoding="utf-8") as records:
        for count, line in enumerate(records, 1):
            result = audit_row(json.loads(line), training, native, revision=revision, row=count)
            output.write(json.dumps(result) + "\n")
            if report:
                tokens += len(result["input_ids"])
                supervised += sum(label != -100 for label in result["labels"])
                if count % 100 == 0:
                    report(count, tokens, supervised)
        if not count:
            raise ValueError("data contains no rows")
    if report and count % 100:
        report(count, tokens, supervised)
    return count


def main():
    opts = load_config(PROFILE)["swift"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--row", type=int, help="one-based physical JSONL line (default: 1)")
    selection.add_argument("--all-rows", action="store_true", help="audit every row once and write JSONL")
    parser.add_argument("--max-length", type=int, default=opts["max_length"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    row = 1 if args.row is None else args.row
    if not args.model_dir.is_dir() or row < 1 or args.max_length < 1:
        parser.error("require a local model directory, positive row and positive token budget")
    if args.output.exists():
        parser.error("audit output already exists")
    if not args.all_rows:
        with args.data.open(encoding="utf-8") as source:
            line = next((text for index, text in enumerate(source, 1) if index == row), None)
        if line is None:
            parser.error("data contains no such row")

    training = training_template(args.model_dir, opts, max_length=args.max_length)
    native = QwenTemplate.load(args.model_dir, args.revision, local_files_only=True)
    if args.all_rows:
        started = monotonic()
        print("[sft] encoding_started", file=sys.stderr, flush=True)

        def report(rows, tokens, supervised):
            print(f"[sft] encoded_rows={rows} tokens={tokens} supervised_tokens={supervised} "
                  f"elapsed_s={monotonic() - started:.1f}", file=sys.stderr, flush=True)

        count = audit_all(args.data, args.output, training, native, revision=args.revision, report=report)
        print(f"audited_rows={count}")
        return

    dump = audit_row(json.loads(line), training, native, revision=args.revision, row=row)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(dump, output)
        output.write("\n")
    print(f"swift_tokens={len(dump['input_ids'])} native_tokens={len(dump['native_input_ids'])} "
          f"shared_prefix={dump['common_prefix_tokens']} "
          f"supervised_tokens={sum(label != -100 for label in dump['labels'])}")


if __name__ == "__main__":
    main()
