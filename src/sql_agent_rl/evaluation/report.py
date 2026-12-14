"""Compare complete benchmark runs without loading a tokenizer or launching a model."""

import argparse
import csv
import json
from pathlib import Path

from ..utils.artifact_io import atomic_json, atomic_text, file_sha256
from .metrics import common_scored_ex, summarize
from .runner import verify_predictions


def compare(outputs):
    rows = []
    by_metric = {}
    identity = None
    for output in outputs:
        manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
        metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        current = (manifest["inputs"], manifest["tokenizer_revision"], metrics["protocol"])
        if identity is not None and identity != current:
            raise ValueError("cannot compare different inputs, tokenizers or scoring protocols")
        identity = current
        if metrics["predictions"] != verify_predictions(output, manifest):
            raise ValueError("stale metrics")
        path = output / "scores.jsonl"
        if file_sha256(path) != metrics["scores_sha256"]:
            raise ValueError("scores digest mismatch")
        with path.open(encoding="utf-8") as stream:
            scores = [json.loads(line) for line in stream]
        if [s["task_id"] for s in scores] != manifest["inputs"]["task_ids"]:
            raise ValueError("incomplete or reordered scores")
        summary = summarize(scores)
        row = {"benchmark": manifest["inputs"]["benchmark"], "model": manifest["model"],
               "revision": manifest["model_revision"], "total": summary["total"]}
        for metric, values in summary["metrics"].items():
            by_metric.setdefault(metric, []).append({s["task_id"]: s["metrics"][metric]["reward"] for s in scores})
            row[metric] = values["accuracy"]
            row[metric + "_on_scored"] = values["accuracy_on_scored"]
            row[metric + "_coverage"] = values["coverage"]
            row[metric + "_missing"] = values["missing"]
        for key in ("submit_rate", "execution_ok_per_submission", "mean_assistant_tokens", "mean_tool_calls"):
            row[key] = summary[key]
        rows.append(row)
    for key, runs in by_metric.items():
        common = common_scored_ex(runs)
        for row, accuracy in zip(rows, common["ex"], strict=True):
            row[key + "_common_count"] = common["count"]
            row[key + "_on_common"] = accuracy
    return rows


def write_report(runs, output):
    rows = compare(runs)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "results.json", rows)
    with atomic_text(output / "results.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.runs, args.output)


if __name__ == "__main__":
    main()
