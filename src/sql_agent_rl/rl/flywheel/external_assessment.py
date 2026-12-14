"""Standalone RL difficulty assessment on a running vLLM completions server."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from types import SimpleNamespace
from urllib.request import Request, urlopen
from uuid import uuid4

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import GenerationError, QwenTemplate
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator, VLLMCompletions
from sql_agent_rl.revisions import BASE_REVISION
from sql_agent_rl.sft.data.base import draw_seed
from sql_agent_rl.sft.data.components.draw_pool import (
    RolloutPool, validate_endpoint, validate_rollout_concurrency,
)
from sql_agent_rl.utils.artifact_io import atomic_json, file_sha256
from ..agent.rollout import GeneratedTokens, continuous_sql_prompt, rollout_sql
from ..runtime.configuration import rollout_environment_config, validate_merged_snapshot
from .online import OnlineFlywheel
from .pool import load_pool
from .state import Retest


ROOT = Path(__file__).resolve().parents[4]
MAX_ASSESSMENT_CONCURRENCY = 256


def served_model(endpoint, name, model, *, confirmed=False, context_limit=0):
    """Check advertised model identity; aliases require operator attestation."""
    headers = {}
    if key := os.environ.get("SQL_AGENT_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(endpoint.removesuffix("/completions") + "/models", headers=headers)
    with urlopen(request, timeout=15) as response:
        cards = json.load(response)["data"]
    selected = [card for card in cards if name is None or card["id"] == name]
    if len(selected) != 1:
        raise ValueError("select exactly one served model using --served-model")
    card = selected[0]
    root = card.get("root")
    if not confirmed and not (root and Path(root).is_absolute() and Path(root).resolve() == model):
        raise ValueError("server model path is not the local snapshot; verify server weights "
                         "and pass --confirm-server-weights explicitly")
    maximum = card.get("max_model_len")
    if maximum is not None and maximum < context_limit:
        raise ValueError("vLLM context limit is smaller than the selected RL profile")
    return {"id": card["id"], "root": root, "max_model_len": maximum}


def external_config(root, profile, pool, output, budget, batch):
    from omegaconf import OmegaConf

    config = OmegaConf.load(root / "configs/rl/formal.yaml")
    if profile == "smoke":
        config = OmegaConf.merge(config, OmegaConf.load(root / "configs/rl/smoke.yaml"))
    options = config.trainer.pop("sql_flywheel_defaults")
    options.directory = str(output)
    options.token_budget = budget if budget is not None else options.token_budget
    options.final_token_reserve = 0
    options.synthesis_backend = "none"  # Standalone assessment has no training client.
    if batch is not None:
        options.initial_tasks_per_batch = batch
    config.trainer.sql_flywheel = options
    config.trainer.sql_assessment_only = True
    config.actor_rollout_ref.rollout.agent.agent_loop_config_path = str(pool / "agent.yaml")
    config.data.train_files = [str(pool / "tasks.parquet")]
    return config


def assess_draw(task, index, evaluator, endpoint, model, sampling, retries, output):
    """Use the exact RL token-context bridge and count all attempts, including failures."""
    from verl.utils.tokenizer.continuous_token import QwenContinuousTokenBuilder

    seed = draw_seed(task.question.task_id, index, sampling["seed"])
    backend = VLLMCompletions(endpoint, model, {**sampling, "seed": seed},
                              (evaluator.template.chat_eos_token_id(),))
    charged = 0

    def generate(prompt, limit, timeout):
        nonlocal charged
        try:
            tokens = backend(prompt, limit, timeout)
        except GenerationError:
            charged += limit
            raise
        charged += min(len(tokens), limit)
        return GeneratedTokens(tokens)

    result = None
    for attempt in range(retries + 1):
        before = charged
        result = None
        record = {"task_id": task.question.task_id, "draw": index, "seed": seed,
                  "attempt": attempt}
        try:
            extend = continuous_sql_prompt(QwenContinuousTokenBuilder(evaluator.template.tokenizer),
                                           evaluator.template)
            result = rollout_sql(task, evaluator, generate, extend_prompt=extend,
                                 diagnose_failure=True, retain_failure=True, allow_incomplete=True)
            record["rollout"] = asdict(result)
        except GenerationError as exc:
            record["error"] = str(exc)
        record["charged"] = charged - before
        atomic_json(output / f"{task.question.task_id}-{index}-{uuid4().hex}.json", record)
        if result is not None and result.reward in (0, 1):
            break
    if result is None:
        return None, "", None, charged
    return result.reward, result.failure_clause, result.failed_submission, charged


def summarize_draws(rows):
    if len(rows) != 4:
        raise ValueError("expected four draws per assessment group")
    rewards = tuple(int(reward) for reward, _, _, _ in rows if reward in (0, 1))
    clauses = {clause for _, clause, _, _ in rows if clause}
    failures = tuple(dict.fromkeys(sql for _, _, sql, _ in rows if sql))[:2]
    return Retest(rewards, next(iter(clauses)) if len(clauses) == 1 else "", failures), sum(
        tokens for _, _, _, tokens in rows
    )


class ExternalAssessment(OnlineFlywheel):
    """Reuse the production EMA, budget journal and step-zero snapshot unchanged."""

    def __init__(self, trainer, options, *, endpoint, served, concurrency):
        super().__init__(trainer, options)
        self.endpoint, self.served, self.concurrency = endpoint, served, concurrency
        data = self.config.data
        rollout = self.config.actor_rollout_ref.rollout
        turns = rollout.multi_turn
        # Replace the driver evaluator with the same effective limits as a SQL worker.
        config = rollout_environment_config(self.evaluator.environment.config,
                                            data.max_prompt_length, data.max_response_length,
                                            turns.max_assistant_turns, turns.max_tool_response_length)
        _, databases = load_pool(self.manifest)
        self.evaluator = Evaluator(Environment(databases, config), self.evaluator.template)
        self.sampling = {key: rollout[key] for key in ("seed", "temperature", "top_p", "top_k")}
        self.draw_dir = self.root / "draws"
        self.draw_dir.mkdir(mode=0o700, exist_ok=True)
        identity = {"backend": "external-vllm", "endpoint": endpoint, "served": served,
                    "prompt_protocol": "rl-continuous-qwen-v1"}
        path = self.root / "external-assessment.json"
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError("external assessment server identity changed")
        else:
            if any((self.root / name).exists() for name in ("initial-draws.jsonl", "initialized.json")):
                raise ValueError("cannot resume a legacy assessment in external vLLM mode")
            atomic_json(path, identity)
        self._start_progress()

    def _start_progress(self):
        # Read the same complete groups accepted by the assessment journal.
        # Progress is observational: reservations, rewards and EMA are not modified.
        self._valid_tasks = {key for key in self.wheel.initial if self.wheel.stats[key].ema is not None}
        journal = self.root / "initial-draws.jsonl"
        if journal.exists():
            for line in journal.read_text().splitlines():
                item = json.loads(line)
                rewards = item.get("retest", {}).get("rewards", ())
                if len(rewards) == 4 and all(r in (0, 1) for r in rewards) and item["task"] in self.wheel.initial:
                    self._valid_tasks.add(item["task"])
        self._total_tasks = len(self.wheel.initial)
        self._planned_draws = 4 * (self._total_tasks - len(self._valid_tasks))
        self._draws_done = self._charged_tokens = 0
        self._progress_started = monotonic()
        self._progress_lock = Lock()
        print(f"[assessment] event=start tasks={self._total_tasks} "
              f"resumed_valid_tasks={len(self._valid_tasks)} planned_draws={self._planned_draws} "
              f"concurrency={self.concurrency}", flush=True)

    def _retest_many(self, tasks):
        jobs = [(task, index) for task in tasks for index in range(4)]
        batch_done = 0
        group_rewards = {}
        print(f"[assessment] event=batch_start batch_tasks={len(tasks)} batch_draws={len(jobs)} "
              f"valid_tasks={len(self._valid_tasks)}/{self._total_tasks}", flush=True)

        def run(job):
            nonlocal batch_done
            task, index = job
            started = monotonic()
            row = assess_draw(task, index, self.evaluator, self.endpoint, self.served["id"],
                              self.sampling, self.options.environment_retries, self.draw_dir)
            key = task.question.task_id
            reward, _, _, charged = row
            with self._progress_lock:
                batch_done += 1
                self._draws_done += 1
                self._charged_tokens += charged
                rewards = group_rewards.setdefault(key, [])
                rewards.append(reward)
                if len(rewards) == 4 and all(r in (0, 1) for r in rewards):
                    self._valid_tasks.add(key)
                elapsed = max(monotonic() - self._progress_started, 1e-9)
                rate = self._draws_done / elapsed
                eta = max(0, self._planned_draws - self._draws_done) / rate
                print(f"[assessment] draws={self._draws_done}/{self._planned_draws} "
                      f"batch={batch_done}/{len(jobs)} valid_tasks={len(self._valid_tasks)}/{self._total_tasks} "
                      f"task={key} draw={index + 1}/4 reward={reward} "
                      f"charged_tokens={charged} total_charged_tokens={self._charged_tokens} "
                      f"charged_tokens_per_s={self._charged_tokens / elapsed:.2f} "
                      f"draws_per_min={rate * 60:.2f} elapsed_s={elapsed:.1f} "
                      f"draw_s={monotonic() - started:.1f} eta_s={eta:.1f}", flush=True)
            return row

        with RolloutPool(self.concurrency, limit=MAX_ASSESSMENT_CONCURRENCY) as executor:
            rows = executor.map(run, jobs)
        results = {}
        for offset, task in enumerate(tasks):
            key = task.question.task_id
            results[key] = summarize_draws(rows[offset * 4:offset * 4 + 4])
            result, tokens = results[key]
            print(json.dumps({"task": key, "rewards": result.rewards,
                              "charged_assistant_tokens": tokens}), flush=True)
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "formal"), required=True)
    for name in ("pool", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--served-model", help="Model name advertised by /v1/models")
    parser.add_argument("--confirm-server-weights", action="store_true",
                        help="Attest that server weights match --model when using an alias")
    parser.add_argument("--concurrency", type=int, default=16,
                        help=f"Concurrent trajectories (1..{MAX_ASSESSMENT_CONCURRENCY})")
    parser.add_argument("--batch-tasks", type=int)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="Resume the same assessment output with unchanged identity")
    args = parser.parse_args()
    validate_endpoint(args.endpoint)
    validate_rollout_concurrency(args.concurrency, limit=MAX_ASSESSMENT_CONCURRENCY)
    if args.batch_tasks is not None and args.batch_tasks < 1:
        parser.error("--batch-tasks must be positive")
    model, pool = args.model.resolve(strict=True), args.pool.resolve(strict=True)
    root = args.output.resolve()
    output = root / "flywheel"
    if root.exists() != args.resume:
        parser.error("use a new output directory or explicitly pass --resume")
    print(f"[assessment] event=validate_model model={model}", flush=True)
    validate_merged_snapshot(model, allow_linked_base=True)
    config = external_config(ROOT, args.profile, pool, output, args.token_budget, args.batch_tasks)
    options = config.trainer.sql_flywheel
    if options.token_budget <= 0:
        parser.error("provide a positive --token-budget (required for formal)")
    rollout = config.actor_rollout_ref.rollout
    served = served_model(args.endpoint, args.served_model, model,
                          confirmed=args.confirm_server_weights, context_limit=rollout.max_model_len)
    template = QwenTemplate.load(model, BASE_REVISION, local_files_only=True)
    print("[assessment] event=hash_model_weights", flush=True)
    weights = {path.name: file_sha256(path) for path in sorted(model.glob("*.safetensors"))}
    config.trainer.sql_base_weights = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    root.mkdir(mode=0o700, parents=True, exist_ok=args.resume)
    trainer = SimpleNamespace(config=config, tokenizer=template.tokenizer, global_steps=0)
    print(f"[assessment] event=load_pool pool={pool}", flush=True)
    assessment = ExternalAssessment(trainer, options, endpoint=args.endpoint, served=served,
                                    concurrency=args.concurrency)
    try:
        assessment.initialize(assessment_only=True)
    finally:
        assessment.lock.close()


if __name__ == "__main__":
    main()
