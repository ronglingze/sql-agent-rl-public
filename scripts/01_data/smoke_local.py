#!/usr/bin/env python3
"""Run up to three BIRD tasks with a pinned local Qwen for engineering only."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import GenerationError, QwenTemplate
from sql_agent_rl.environment.bird import Databases, load_tasks
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator

from sql_agent_rl.revisions import BASE_REVISION


def smoke_config(config, device):
    """Shorten engineering runs without altering the frozen evaluation protocol."""
    config = deepcopy(config)
    interaction = config["interaction"]
    if device == "cpu":
        interaction.update(max_assistant_turns=1, max_final_turn_tokens=32,
                           max_assistant_tokens=32, trajectory_timeout_seconds=50)
    else:
        interaction.update(max_assistant_turns=5, max_regular_turn_tokens=256,
                           max_final_turn_tokens=384, max_assistant_tokens=1408,
                           trajectory_timeout_seconds=90)
    config["execution"].update(workers=1, environment_retries=0)
    return config


def generation_stops(template, model_eos):
    configured = [model_eos] if isinstance(model_eos, int) else (model_eos or [])
    return list(dict.fromkeys([template.chat_eos_token_id(), *configured]))


class LocalQwen:
    def __init__(self, model, torch, device, template):
        self.model, self.torch, self.device = model, torch, device
        self.eos_ids = generation_stops(template, model.generation_config.eos_token_id)

    def __call__(self, prompt_ids, max_new_tokens, timeout):
        inputs = self.torch.tensor([prompt_ids], device=self.device)
        with self.torch.inference_mode():
            result = self.model.generate(
                input_ids=inputs, attention_mask=self.torch.ones_like(inputs),
                do_sample=False, max_new_tokens=max_new_tokens, max_time=timeout,
                eos_token_id=self.eos_ids, pad_token_id=self.eos_ids[0],
            )
        completion = result[0, len(prompt_ids):].tolist()
        if not completion:
            raise GenerationError("empty_completion")
        return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-json", type=Path)
    source.add_argument("--dev-json", type=Path, help="evaluation only; never use for training data")
    roots = parser.add_mutually_exclusive_group(required=True)
    roots.add_argument("--train-db-dir", type=Path)
    roots.add_argument("--dev-db-dir", type=Path)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/environment.toml"))
    args = parser.parse_args()
    if args.model_dir.name != BASE_REVISION or not args.model_dir.is_dir():
        parser.error("use the pinned local Qwen3.5-4B snapshot")
    split = "train" if args.train_json is not None else "dev"
    questions = args.train_json if split == "train" else args.dev_json
    db_root = args.train_db_dir if split == "train" else args.dev_db_dir
    if db_root is None:
        parser.error("use matching Train or Dev paths for questions and databases")
    requested = args.task_id
    if len(set(requested)) != len(requested) or len(requested) > (1 if args.device == "cpu" else 3):
        parser.error("specify unique task IDs: one on CPU, up to three on one GPU")
    if args.output.exists():
        parser.error("require a new output directory")
    eligible = {t.question.task_id: t for t in load_tasks(questions, split)
                if t.question.task_id in requested}
    if set(eligible) != set(requested):
        parser.error(f"one or more task IDs missing from BIRD {split.title()}")
    tasks = [eligible[task_id] for task_id in requested]
    try:
        dbs = Databases(db_root, [task.question.db_id for task in tasks])
    except (OSError, ValueError) as exc:
        parser.error(f"BIRD {split.title()} database preflight: {exc}")
    config = smoke_config(load_config(args.config), args.device)

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or "," in visible:
            parser.error("expose one verified idle physical GPU by UUID")

    import torch
    from transformers import AutoModelForImageTextToText

    if args.device == "cpu":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    else:
        if torch.cuda.device_count() != 1:
            parser.error("exactly one CUDA device must be visible")
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config["evaluation"]["seed"])
    start = time.monotonic()
    template = QwenTemplate.load(args.model_dir, BASE_REVISION, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={"": args.device},
    ).eval()
    setup_seconds = time.monotonic() - start
    print(f"Loaded local model in {setup_seconds:.2f}s on {args.device}", flush=True)
    evaluator = Evaluator(Environment(dbs, config), template)
    summary = evaluator.evaluate_batch(tasks, LocalQwen(model, torch, args.device, template), args.output)
    metadata = {
        "purpose": "engineering_smoke_not_accuracy", "revision": BASE_REVISION, "device": args.device,
        "data_split": split, "not_sft_data": True,
        "setup_seconds": setup_seconds, "wall_seconds": time.monotonic() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
        "interaction": config["interaction"], "task_ids": requested,
    }
    with (args.output / "smoke.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
