"""Evaluate named models on existing endpoints. No implicit training or GPU launch."""

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from ..config import load_config
from . import cli
from .report import write_report


def _models(path, generation):
    models = load_config(path)["models"]
    if not models:
        raise ValueError("empty evaluation plan")
    for name, spec in models.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name == "comparison":
            raise ValueError("use a unique local directory name for each model")
        if generation:
            if not all(isinstance(spec.get(k), str) and spec[k].strip()
                       for k in ("model", "revision", "tokenizer", "tokenizer_revision", "endpoint")):
                raise ValueError("missing generation settings")
            url = urlsplit(spec["endpoint"])
            if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                    or url.password is not None or url.query or url.fragment
                    or not url.path.endswith("/v1/completions")):
                raise ValueError("invalid vLLM endpoint, credentials must stay out of the plan")
    return models


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=Path("configs/eval/default.toml"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/eval"))
    parser.add_argument("--benchmark", action="append", choices=["bird", "spider"])
    parser.add_argument("--stage", required=True, choices=["prepare", "predict", "score", "all"])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tsa", action="store_true", help="require the Spider test suite for scoring")
    args = parser.parse_args(argv)
    settings = load_config(args.settings)
    generation = args.stage in {"predict", "all"}
    scoring = args.stage in {"score", "all"}
    if args.resume and not generation:
        parser.error("resume applies only to prediction")
    names = args.benchmark or ["bird", "spider"]
    if args.tsa and (not scoring or "spider" not in names):
        parser.error("TSA requires Spider scoring")
    if args.stage != "prepare" and not args.models:
        parser.error("supply --models with the model names")
    inputs = {}
    for name in dict.fromkeys(names):
        data = settings[name]
        flags = ["--benchmark", name, "--config", settings["environment"],
                 "--tasks", data["tasks"], "--databases", data["databases"],
                 "--data-revision", data["revision"]]
        if args.workers is not None:
            flags.extend(["--workers", str(args.workers)])
        summary = cli.run([*flags, "--stage", "prepare"])
        if summary["tasks"] != data["count"] or summary["databases"] != data["db_count"]:
            raise ValueError(f"unexpected Dev dataset size for {name}")
        if "tasks_sha256" in data and summary["source_sha256"] != data["tasks_sha256"]:
            raise ValueError(f"unexpected task file for {name}")
        print(json.dumps(summary), flush=True)
        if args.limit is not None:
            flags.extend(["--limit", str(args.limit)])
        inputs[name] = flags
    if args.stage == "prepare":
        return
    models = _models(args.models, generation)
    if generation:
        for label, model in models.items():
            model_args = ["--model", model["model"], "--model-revision", model["revision"],
                          "--tokenizer", model["tokenizer"], "--tokenizer-revision", model["tokenizer_revision"],
                          "--endpoint", model["endpoint"]]
            if args.resume:
                model_args.append("--resume")
            for name, flags in inputs.items():
                output = args.output / label / name
                print(f"Predicting {label} / {name}", flush=True)
                cli.main([*flags, *model_args, "--stage", "predict", "--output", str(output)])
    if scoring:
        for name, flags in inputs.items():
            outputs = []
            extra = ["--test-suite", settings[name]["test_suite"]] if args.tsa and name == "spider" else []
            for label in models:
                output = args.output / label / name
                print(f"Scoring {label} / {name}", flush=True)
                cli.main([*flags, *extra, "--stage", "score", "--output", str(output)])
                outputs.append(output)
            write_report(outputs, args.output / "comparison" / name)


if __name__ == "__main__":
    main()
