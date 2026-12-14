"""Pinned veRL worker adapter, imported lazily by the worker's Hydra registry."""
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase

from ...config import load_config
from ...environment.agent import QwenTemplate
from ...environment.tools import Environment
from ...evaluation import Evaluator
from ...revisions import BASE_REVISION
from ..flywheel.pool import load_pool, read_synthetic_task
from .rollout import run_verl_sql_rollout
from ..runtime.configuration import rollout_environment_config


@lru_cache(maxsize=4)
def _worker_environment(manifest, environment_config, tokenizer, prompt, response, turns, tool_tokens):
    tasks, databases = load_pool(Path(manifest))
    config = rollout_environment_config(load_config(environment_config), prompt, response, turns, tool_tokens)
    return tasks, Evaluator(Environment(databases, config), QwenTemplate(tokenizer, BASE_REVISION))


class SQLAgentLoop(AgentLoopBase):
    def __init__(self, *, manifest, environment_config, **kwargs):
        super().__init__(**kwargs)
        r = self.rollout_config
        self.tasks, self.evaluator = _worker_environment(
            manifest, environment_config, self.tokenizer, r.prompt_length, r.response_length,
            r.multi_turn.max_assistant_turns, r.multi_turn.max_tool_response_length,
        )

    def load_cpu_replay_snapshot(self, snapshot, *, expected_sha256, expected_checkpoint):
        """Explicit engineering-only adapter; normal trainer config never calls it."""
        from ..flywheel.state import Flywheel

        if not expected_sha256 or not expected_checkpoint:
            raise ValueError("a digest and checkpoint are required for replay")
        pool = Flywheel.restore(snapshot, self.tasks, expected_sha256=expected_sha256,
                                expected_checkpoint=expected_checkpoint)
        for key in pool.parents:
            task = pool.tasks[key]
            if self.evaluator.verifier.score(task, task.gold_sql, training=True).reward != 1:
                raise ValueError("invalid synthetic reference in replay snapshot")
        self.tasks = pool.tasks

    async def run(self, sampling_params, **kwargs):
        extra = kwargs.get("extra_info") or {}
        task_id = extra.get("task_id")
        task = self.tasks.get(task_id)
        wheel = self.config.trainer.get("sql_flywheel")
        if wheel is not None and kwargs.get("data_source") == "bird_train" and isinstance(task_id, str):
            if task is None and (task_id.startswith("bird-train-synthetic-") or (
                    task_id.startswith("bird-train-reserve-") and wheel.get("reserve_train_source"))):
                databases = {item.question.db_id for item in self.tasks.values()}
                task = read_synthetic_task(Path(wheel.directory), task_id, databases)
        if task is None or kwargs.get("data_source") != "bird_train":
            raise ValueError("SQL rollout requires a task in the declared BIRD Train pool")
        # Ignore the dataset's raw prompt here. Rebuild from the trusted Question
        # and only pass token IDs (never Gold or reward metadata) to the model.
        algorithm = getattr(self.config, "algorithm", {})
        retest = extra.get("boundary_retest", False)
        finestep = None if retest or algorithm.get("adv_estimator") != "finestep" else algorithm.get("sql_finestep")
        output = await run_verl_sql_rollout(
            task, self.evaluator, self.server_manager, sampling_params, request_id=uuid4().hex,
            continuous_builder=self.continuous_token_builder, finestep=finestep,
            include_terminal_metrics=wheel is not None or bool(self.config.trainer.get("sql_group_metrics_file")),
            retries=wheel.environment_retries if wheel is not None else 0,
            allow_incomplete=wheel is not None, retain_failure=wheel is not None,
        )
        # veRL may strip request metadata when its reward worker is enabled.
        if retest:
            output.extra_fields["sql_assessment_task_id"] = task_id
        return output
