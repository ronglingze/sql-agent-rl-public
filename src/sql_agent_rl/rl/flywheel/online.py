"""Train-side scheduling and checkpoint-bound flywheel transactions."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

from sql_agent_rl.config import load_config
from sql_agent_rl.environment.agent import QwenTemplate, initial_messages
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator
from sql_agent_rl.revisions import BASE_REVISION
from sql_agent_rl.utils.artifact_io import atomic_text
from ..runtime.round_progress import RoundProgress
from .pool import AGENT_NAME, agent_binding, file_sha256, load_pool
from .state import Flywheel, Group, Retest


class OnlineFlywheel:
    def __init__(self, trainer, options):
        self.trainer, self.options = trainer, options
        self.config = trainer.config
        self.root = Path(options.directory)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = (self.root / "training.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = self.config.trainer
        base = config.get("sql_base_weights") if hasattr(config, "get") else getattr(config, "sql_base_weights", None)
        identity = self.root / "base.sha256"
        if base is not None:
            if identity.is_file():
                if identity.read_text().strip() != base:
                    raise ValueError("flywheel state requires the original merged SFT base")
            else:
                identity.write_text(base + "\n")
        self.manifest, environment = agent_binding(self.config)
        originals, databases = load_pool(self.manifest)
        config = load_config(environment)
        self.assistant_limit = min(config["interaction"]["max_assistant_tokens"],
                                   self.config.data.max_response_length) * (1 + options.environment_retries)
        self.evaluator = Evaluator(Environment(databases, config), QwenTemplate(trainer.tokenizer, BASE_REVISION))
        self.pool_digest = file_sha256(self.manifest)
        self.round = 1
        self.tokens = 0
        self.finished = False
        self.progress = self._new_progress()
        self.wheel = Flywheel(originals, seed=self.config.data.seed)
        self.groups = {}
        self._cached_retrieval = None
        self.reserve = None
        source = getattr(options, "reserve_train_source", None)
        if source and not getattr(self.config.trainer, "sql_assessment_only", False):
            from .reserve import ReservePool
            if not options.embedding_model:
                raise ValueError("reserve retrieval requires an embedding model")
            self.reserve = ReservePool(source, originals)
        self.synthesis = None
        self.self_synthesis = None
        backend = getattr(options, "synthesis_backend", "teacher" if options.api_requests else "none")
        if backend == "self":
            from .synthesis import SelfSynthesis

            self.self_synthesis = SelfSynthesis(
                self.evaluator, self.root, client=trainer.llm_server_manager.get_client(),
                tokenizer=trainer.tokenizer, max_context=self.config.actor_rollout_ref.rollout.max_model_len,
                max_tokens=options.synthesis_max_tokens, round_token_budget=options.synthesis_round_tokens,
                remaining=lambda: options.token_budget - options.final_token_reserve - self.tokens,
                charge=self._charge_synthesis, max_prompt_tokens=self.config.data.max_prompt_length,
                originals=originals.values(), seed=self.config.data.seed,
            )
        elif backend == "teacher":
            from .synthesis import TeacherSynthesis

            self.synthesis = TeacherSynthesis(
                self.evaluator, self.root, request_budget=options.api_requests,
                max_prompt_tokens=self.config.data.max_prompt_length,
                originals=originals.values(), seed=self.config.data.seed,
            )
        if options.token_budget <= options.final_token_reserve or options.retest_limit < 1:
            raise ValueError("flywheel requires explicit rollout and retest budgets")
        self._restore(originals)
        self._assessment_identity(environment, base)

    def _assessment_identity(self, environment, base):
        """Bind reusable step-zero assessments to the policy and scoring settings."""
        identity_path = self.root / "assessment-identity.json"
        assessment_only = getattr(self.config.trainer, "sql_assessment_only", False)
        if not assessment_only and not identity_path.exists():
            return
        rollout = self.config.actor_rollout_ref.rollout
        data = self.config.data
        identity = {
            "protocol": "initial-assessment-v1", "base": base, "pool": self.pool_digest,
            "environment": file_sha256(Path(environment)),
            "draws_per_task": 4, "seed": rollout.seed,
            "temperature": rollout.temperature, "top_p": rollout.top_p, "top_k": rollout.top_k,
            "prompt_length": data.max_prompt_length, "response_length": data.max_response_length,
            "max_assistant_turns": rollout.multi_turn.max_assistant_turns,
            "max_tool_response_length": rollout.multi_turn.max_tool_response_length,
            "environment_retries": self.options.environment_retries,
        }
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("assessment policy, pool or rollout settings changed; use a new assessment directory")
        else:
            if any((self.root / name).exists() for name in ("initialized.json", "round-0.json", "initial-draws.jsonl")):
                raise ValueError("use a new directory for the standalone assessment, not existing legacy state")
            with atomic_text(identity_path) as stream:
                json.dump(identity, stream, indent=2)
        if not assessment_only and not (self.root / "initialized.json").is_file():
            raise ValueError("standalone assessment is incomplete; finish assess.py before RL training")
        if not assessment_only and self.tokens >= self.options.token_budget - self.options.final_token_reserve:
            raise ValueError("training token budget must include the saved assessment cost and remaining training")

    def _charge_synthesis(self, tokens):
        self.tokens += tokens

    def _new_progress(self):
        return RoundProgress(self.options.round_steps, self.options.skip_limit)

    def _restore(self, originals):
        if self.config.trainer.resume_mode != "resume_path":
            for path in (self.root / "round-0.json", self.root / "initialized.json"):
                if path.is_file():
                    self.wheel, metadata = self._read(path, originals)
                    self.tokens = metadata["tokens"]
                    break
            return
        checkpoint = Path(self.config.trainer.resume_from_path)
        state = checkpoint / "flywheel.json"
        if not state.exists():
            raise ValueError("online flywheel resume requires its associated checkpoint state")
        self.wheel, metadata = self._read(state, originals)
        pending = metadata["progress"]["end_reason"]
        if pending and (published := self.root / f"round-{metadata['round']}.json").is_file():
            wheel, new_state = self._read(published, originals)
            if new_state["step"] != metadata["step"] or new_state["round"] != metadata["round"] + 1:
                raise ValueError("published pool does not match the loaded checkpoint")
            self.wheel, metadata = wheel, new_state
        self.round, self.tokens = metadata["round"], metadata["tokens"]
        self.progress = RoundProgress(**metadata["progress"])
        self.finished = metadata.get("finished", False)

    def _read(self, path, originals):
        state = json.loads(path.read_text())
        metadata = state["runtime"]
        if (metadata.get("protocol"), metadata["step"], metadata["pool"]) != (
            "round-before-v2", self.trainer.global_steps, self.pool_digest,
        ):
            raise ValueError("flywheel state does not match checkpoint step or original pool")
        wheel = Flywheel.restore(path, originals)
        reserve = getattr(self, "reserve", None)
        if wheel.version and metadata.get("reserve_sha256") != getattr(reserve, "digest", None):
            raise ValueError("reserve source changed after first flywheel boundary")
        for key in wheel.parents:
            if key.startswith("bird-train-reserve-") and (
                    reserve is None or reserve.tasks.get(key) != wheel.tasks[key]):
                raise ValueError("untrusted reserve task in checkpoint")
        return wheel, metadata

    def _snapshot(self, path, step, wheel, round_number, progress, *, finished=False):
        wheel.snapshot(path, runtime=dict(protocol="round-before-v2", step=step, pool=self.pool_digest, round=round_number,
                                          reserve_sha256=getattr(getattr(self, "reserve", None), "digest", None),
                                          tokens=self.tokens, progress=asdict(progress), finished=finished))

    def save(self, checkpoint):
        checkpoint.mkdir(parents=True, exist_ok=True)
        self._snapshot(checkpoint / "flywheel.json", self.trainer.global_steps, self.wheel, self.round, self.progress)

    def _inputs(self, tasks, *, boundary_retest=False):
        from verl import DataProto
        from verl.utils.dataset.rl_dataset import collate_fn
        import torch

        return DataProto.from_single_dict(collate_fn([
            {"dummy_tensor": torch.zeros(1, dtype=torch.uint8),
             "raw_prompt": initial_messages(task.question),
             "data_source": "bird_train", "agent_name": AGENT_NAME,
             "extra_info": {"task_id": task.question.task_id, "boundary_retest": boundary_retest}, "index": index}
            for index, task in enumerate(tasks)
        ]))

    def _charge(self, result):
        metadata = result.non_tensor_batch
        self.tokens += sum(metadata["sql_generated_tokens"])

    def _retest_many(self, tasks):
        from .pool import stage_synthetic_task

        keys = [task.question.task_id for task in tasks]
        for task in tasks:
            if task.question.task_id not in self.wheel.initial:
                stage_synthetic_task(self.root, task)
        inputs = self._inputs(tasks, boundary_retest=True).repeat(4, interleave=True)
        metadata = self.trainer.async_rollout_manager.generate_sequences(inputs).non_tensor_batch
        expected = [key for key in keys for _ in range(4)]
        actual = list(metadata.get("sql_assessment_task_id", ()))
        if actual != expected:
            raise RuntimeError("assessment rollout lost or reordered task IDs")
        replies = zip(metadata["acc"], metadata["sql_generated_tokens"], metadata["sql_failure_clause"],
                      metadata.get("sql_failed_submission", [None] * len(expected)), strict=True)
        rows = list(replies)
        if len(rows) != len(expected):
            raise RuntimeError("assessment rollout returned an incomplete batch")
        result = {}
        for index, key in enumerate(keys):
            group = rows[index * 4:index * 4 + 4]
            scores = tuple(int(score) for score, _, _, _ in group if score in (0, 1))
            clauses = {clause for _, _, clause, _ in group if clause}
            failures = tuple(dict.fromkeys(sql for _, _, _, sql in group if sql))[:2]
            tokens = sum(int(tokens) for _, tokens, _, _ in group)
            result[key] = Retest(scores, next(iter(clauses)) if len(clauses) == 1 else "", failures), tokens
        return result

    def retest(self, task):
        result, tokens = self._retest_many([task])[task.question.task_id]
        self.tokens += tokens
        return result

    def _assessments(self, journal, *, limit, reserved_for_final, batched=False,
                     batch_event="initial_rollout_batch", include_unassessed=True, retry_incomplete=False):
        """Reuse saved task results and charge interrupted dispatch reservations."""
        cache = {}
        if journal.exists():
            for line in journal.read_text().splitlines():
                item = json.loads(line)
                self.tokens += item["charged"]
                if "retest" in item:
                    result = Retest(**item["retest"])
                    if not retry_incomplete or (len(result.rewards) == 4 and all(x in (0, 1) for x in result.rewards)):
                        cache[item["task"]] = result

        def record(rows):
            with journal.open("a") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        def assess_many(tasks):
            pending = {task.question.task_id: task for task in tasks if task.question.task_id not in cache}
            reserve = 4 * self.assistant_limit
            available = self.options.token_budget - self.tokens - reserved_for_final
            size = max(0, min(len(pending), limit - len(cache), available // reserve))
            submitted = list(pending)[:size]
            if submitted:
                record({"task": key, "charged": reserve} for key in submitted)
                if batched:
                    started = perf_counter()
                    results = self._retest_many([pending[key] for key in submitted])
                    if list(results) != submitted:
                        raise RuntimeError("assessment results do not match reserved tasks")
                    print(json.dumps({batch_event: {
                        "tasks": len(submitted), "draws": 4 * len(submitted),
                        "tokens": sum(tokens for _, tokens in results.values()),
                        "seconds": round(perf_counter() - started, 3),
                    }}), flush=True)
                else:
                    key, = submitted
                    before = self.tokens
                    result = self.retest(pending[key])
                    results = {key: (result, self.tokens - before)}
                    self.tokens = before
                record({"task": key, "charged": tokens - reserve, "retest": asdict(result)}
                       for key, (result, tokens) in results.items())
                self.tokens += sum(tokens for _, tokens in results.values())
                cache.update((key, result) for key, (result, _) in results.items()
                             if not retry_incomplete or (len(result.rewards) == 4 and all(x in (0, 1) for x in result.rewards)))
            return {task.question.task_id: cache.get(task.question.task_id, Retest(()))
                    for task in tasks if include_unassessed or task.question.task_id in cache}

        if batched:
            return assess_many
        return lambda task: assess_many([task])[task.question.task_id]

    def assessment_summary(self):
        """Report measured four-draw outcomes and a plug-in estimate for training group size."""
        rates = [self.wheel.stats[key].ema for key in self.wheel.initial]
        known = [rate for rate in rates if rate is not None]
        histogram = Counter(int(round(rate * 4)) for rate in known)
        n = self.config.actor_rollout_ref.rollout.n
        count = len(known)
        mixed = sum(histogram[k] for k in (1, 2, 3))
        estimate = sum(1 - p ** n - (1 - p) ** n for p in known) / count if count else None
        return {
            "tasks": len(rates), "assessed": count, "unassessed": len(rates) - count,
            "draws_per_task": 4,
            "success_histogram": {str(k): histogram[k] for k in range(5)},
            "hard": histogram[0], "medium": mixed, "easy": histogram[4],
            "observed_mixed_rate_4": mixed / count if count else None,
            "mean_success_rate": sum(known) / count if count else None,
            "training_rollouts_per_task": n, "estimated_mixed_rate_for_training_n": estimate,
            "estimate_note": "Plug-in estimate from four trials per task; uniform sampling, not actual weighted RL hit rate.",
            "charged_assistant_tokens": self.tokens,
        }

    def initialize(self, *, assessment_only=False):
        from .pool import stage_synthetic_task

        if assessment_only and (self.trainer.global_steps != 0 or self.wheel.version):
            raise ValueError("standalone assessment requires untouched step-zero SFT state")

        for key in self.wheel.parents:
            stage_synthetic_task(self.root, self.wheel.tasks[key])
        if self.wheel.version:
            return
        initial_state = self.root / "initialized.json"
        if not initial_state.exists():
            width = getattr(self.options, "initial_tasks_per_batch", None)
            width = self.config.data.gen_batch_size if width is None else width
            if type(width) is not int or width < 1:
                raise ValueError("initial_tasks_per_batch must be a positive integer")
            assess = self._assessments(self.root / "initial-draws.jsonl", limit=len(self.wheel.initial),
                                       reserved_for_final=self.options.final_token_reserve, batched=True,
                                       retry_incomplete=assessment_only)
            keys = [key for key in sorted(self.wheel.initial) if self.wheel.stats[key].ema is None]
            for start in range(0, len(keys), width):
                self.wheel.initialize(assess([self.wheel.tasks[key] for key in keys[start:start + width]]))
            if not assessment_only or all(self.wheel.stats[key].ema is not None for key in self.wheel.initial):
                self._snapshot(initial_state, 0, self.wheel, self.round, self.progress)
        if assessment_only:
            summary = self.assessment_summary()
            with atomic_text(self.root / "assessment-summary.json") as stream:
                json.dump(summary, stream, indent=2)
            print(json.dumps({"initial_assessment": summary}), flush=True)
            if summary["unassessed"]:
                raise RuntimeError("assessment incomplete; resume assess.py with the same wheel state and sufficient budget")
            return
        if sum(stat.ema is not None for stat in self.wheel.stats.values()) < self.config.data.train_batch_size:
            raise RuntimeError("flywheel has too few fully assessed training tasks")
        self.boundary(0, initial=True)

    def batches(self):
        group_size = self.config.actor_rollout_ref.rollout.n
        while True:
            remaining = self.options.token_budget - self.options.final_token_reserve - self.tokens
            size = min(self.config.data.gen_batch_size, remaining // (group_size * self.assistant_limit))
            if size < 1:
                return
            observed = defaultdict(list)
            for group in self.groups.values():
                if len(group.rewards) == group_size and None not in group.rewards:
                    observed[group.task_id].extend(group.rewards)
            rates = {key: sum(rewards) / len(rewards) for key, rewards in observed.items()}
            keys = self.wheel.sample(size, rates)
            yield self._inputs(self.wheel.tasks[key] for key in keys)

    def collect(self, batch, scores):
        self._charge(batch)
        data = batch.non_tensor_batch
        task_ids, clauses, failures = {}, defaultdict(set), defaultdict(list)
        submissions = data.get("sql_failed_submission", [None] * len(data["uid"]))
        for uid, extra, clause, failed_sql in zip(
            data["uid"], data["extra_info"], data["sql_failure_clause"], submissions, strict=True,
        ):
            task_ids[uid] = extra["task_id"]
            if clause:
                clauses[uid].add(clause)
            if failed_sql and failed_sql not in failures[uid] and len(failures[uid]) < 2:
                failures[uid].append(failed_sql)
        for uid, values in scores.items():
            self.groups[uid] = Group(
                task_ids[uid], tuple(int(x) if x in (0, 1) else None for x in values),
                clause=next(iter(clauses[uid])) if len(clauses[uid]) == 1 else "",
                failed_submissions=tuple(failures[uid]),
            )

    def finish_attempt(self, *, step, generation_batches, used=(), updated=None):
        selected = set(used)
        updated = bool(selected) if updated is None else updated
        if not updated and all(None in group.rewards for group in self.groups.values()):
            raise RuntimeError("flywheel paused after incomplete rollout groups")
        self.wheel.observe(
            self.wheel.last_iteration + 1, step - 1,
            (replace(group, used=uid in selected) for uid, group in self.groups.items()),
            group_size=self.config.actor_rollout_ref.rollout.n,
        )
        self.groups.clear()
        return self.progress.finish_attempt(updated=updated, generation_batches=generation_batches)

    def _embedding_index(self, tasks):
        from .retrieval import DEFAULT_CACHE, SkeletonIndex

        options = self.options
        settings = (options.embedding_model, options.embedding_batch,
                    options.embedding_length, options.embedding_device,
                    getattr(options, "embedding_cache", str(DEFAULT_CACHE)))
        fingerprint = settings, tuple((key, tasks[key].gold_sql) for key in sorted(tasks))
        if self._cached_retrieval is not None and self._cached_retrieval[0] == fingerprint:
            return self._cached_retrieval[1]

        @contextmanager
        def encoding_context():
            manager = self.trainer.checkpoint_manager
            manager.sleep_replicas()
            try:
                yield
            finally:
                manager.update_weights()

        index = SkeletonIndex(tasks, settings[0], batch_size=settings[1],
                              max_length=settings[2], device=settings[3],
                              cache_path=settings[4], encoding_context=encoding_context)
        self._cached_retrieval = fingerprint, index
        if hasattr(index, "stats"):
            print(json.dumps({"embedding_index": index.stats}), flush=True)
        return index

    def _final_assessor(self, wheel, journal):
        width = getattr(self.options, "final_tasks_per_batch", 1)
        if type(width) is not int or not 1 <= width <= 4:
            raise ValueError("final_tasks_per_batch must be 1..4")
        if width == 1:
            return self._assessments(journal, limit=self.options.retest_limit, reserved_for_final=0)
        assess_many = self._assessments(journal, limit=self.options.retest_limit, reserved_for_final=0,
                                        batched=True, batch_event="final_retest_batch", include_unassessed=False)
        keys = tuple(wheel.confirmed)
        positions = {key: pos for pos, key in enumerate(keys)}
        ready = {}

        def assess(task):
            key = task.question.task_id
            if key not in ready:
                pos = positions[key]
                # Only cache the actually assessed tasks. A later item that
                # initially did not fit may fit after the first task's refund.
                ready.update(assess_many([wheel.tasks[x] for x in keys[pos:pos + width]]))
            return ready.pop(key, Retest(()))

        return assess

    def boundary(self, step, *, final=False, initial=False):
        boundary_started = perf_counter()
        wheel = deepcopy(self.wheel)
        index = None
        stage = 0 if initial else self.round
        assess = None
        if final:
            assess = self._final_assessor(wheel, self.root / f"final-{stage}-step-{step}.jsonl")

        similarity_log = {}
        min_similarity = getattr(self.options, "embedding_min_similarity", 0.90)
        if not 0 <= min_similarity <= 1:
            raise ValueError("embedding_min_similarity must be in [0, 1]")

        reserve = getattr(self, "reserve", None)

        def get_index():
            nonlocal index
            if index is None:
                tasks = wheel.tasks if reserve is None else reserve.tasks | wheel.tasks
                index = self._embedding_index(tasks)
            return index

        def reserve_candidates(key, kind, active):
            yield from reserve.candidates(key, kind, active, get_index(), min_similarity,
                                          self.evaluator, self.config.data.max_prompt_length)

        def retrieve(key, eligible):
            if not eligible:
                similarity_log[key] = {"min_similarity": min_similarity, "above_threshold": 0, "top_scores": []}
                return []
            ranked = get_index().rank_with_scores(key, eligible)
            qualified = [candidate for candidate, score in ranked if score >= min_similarity]
            similarity_log[key] = {"min_similarity": min_similarity, "above_threshold": len(qualified),
                                   "top_scores": [{"task_id": candidate, "score": score}
                                                  for candidate, score in ranked[:5]]}
            return qualified

        local = getattr(self, "self_synthesis", None)
        if local is not None and not final:
            local.begin_boundary(stage, step, wheel.tasks)

        def generate(parent, skill, slots):
            if local is not None:
                yield from local.generate(parent, skill, slots, round_number=stage)
                return
            yield from self.synthesis.pending(parent)
            for _ in range(slots * 3):
                if not self.synthesis.can_propose():
                    break
                self.synthesis.propose(parent, skill, round_number=stage)
                # Each attempted generation consumes one slot in the
                # round budget, even when staged for later human review.
                yield None

        started = perf_counter()
        result = wheel.boundary(f"round-{stage}-step-{step}", step,
                                verifier=self.evaluator.verifier, final_retest=assess,
                                retrieve=retrieve if self.options.embedding_model else None,
                                reserve=reserve_candidates if reserve is not None and not final else None,
                                generate=generate if (local is not None or self.synthesis) and not final else None,
                                diagnose=self.synthesis.diagnose if self.synthesis else None,
                                confirm_limit=self.options.final_token_reserve // (4 * self.assistant_limit))
        if reserve is not None and not final:
            from .pool import stage_synthetic_task
            promoted = [key for key in result["added"] if key in reserve.tasks]
            for key in promoted:
                stage_synthetic_task(self.root, wheel.tasks[key])
            result["reserve_added"] = promoted
        for key, details in similarity_log.items():
            result["retrieval"][key].update(details)
        review_started = perf_counter()
        if self.synthesis is not None and not final:
            self.synthesis.review_sample(stage, seed=self.wheel.seed)
        result["timing_seconds"]["review"] = round(perf_counter() - review_started, 6)
        progress = self._new_progress()
        after = self.round if initial else self.round + 1
        self._snapshot(self.root / f"round-{stage}.json", step, wheel, after, progress, finished=final)
        self.wheel, self.round, self.progress = wheel, after, progress
        self.finished = final
        result["timing_seconds"]["total"] = round(perf_counter() - boundary_started, 6)
        event = {"flywheel": result, "assistant_tokens": self.tokens, "final": final}
        if local is not None and not final:
            event["self_synthesis_tokens"] = local.round_spent
        if final:
            event["final_retest_seconds"] = round(perf_counter() - started, 3)
        print(json.dumps(event), flush=True)
