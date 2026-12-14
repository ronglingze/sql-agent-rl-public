"""Pack verified SQL Environment rollouts for the pinned veRL AgentLoopOutput."""
import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
import math

from sql_agent_rl.environment.agent import GenerationError, qwen_wire_messages
from sql_agent_rl.environment.bird import Task
from sql_agent_rl.environment.tools import TOOLS
from sql_agent_rl.evaluation import Evaluator


@dataclass(frozen=True)
class GeneratedTokens:
    ids: list[int]
    logprobs: list[float] | None = None


@dataclass(frozen=True)
class PolicyRollout:
    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None
    reward: int | None
    status: str
    num_turns: int
    last_generation_at_cap: bool = False
    failure_clause: str = ""
    credit_steps: list | None = None
    generated_tokens: int = 0
    failed_submission: str | None = None

    def to_verl(self, *, include_terminal_metrics=False):
        """Build the real upstream object only inside the pinned RL environment."""
        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput

        extras = {"reward_extra_info": {"acc": self.reward}, "sql_status": self.status,
                  "sql_generated_tokens": self.generated_tokens}
        if include_terminal_metrics:
            extras["sql_last_generation_at_cap"] = self.last_generation_at_cap
            extras["sql_failure_clause"] = self.failure_clause
        if self.failed_submission is not None:
            extras["sql_failed_submission"] = self.failed_submission
        if self.credit_steps is not None:
            extras["sql_credit_steps"] = self.credit_steps
        return AgentLoopOutput(
            prompt_ids=self.prompt_ids, response_ids=self.response_ids,
            response_mask=self.response_mask, response_logprobs=self.response_logprobs,
            reward_score=float(self.reward or 0), num_turns=self.num_turns,
            metrics=AgentLoopMetrics(),
            extra_fields=extras,
        )


def rollout_sql(
    task: Task, evaluator: Evaluator,
    generate: Callable[[list[int], int, float], GeneratedTokens], *, extend_prompt=None, diagnose_failure=False,
    finestep=None, allow_incomplete=False, retain_failure=False,
) -> PolicyRollout:
    """Retain exact generation prefixes and verify SQL only in the backend.

    Alternate template text is never substituted for emitted action tokens. An
    incompatible prefix or unscorable execution must not become a DAPO failure
    or a misaligned gradient; the caller can retry or discard its entire group.
    """
    if not task.question.task_id.startswith("bird-train-"):
        raise ValueError("RL rollouts are BIRD Train only")
    prompt_ids, runtime, mask, logprobs = [], [], [], []
    has_logprobs = None
    last_generation_at_cap = False
    generated_tokens = 0

    def collect(prompt, limit, timeout):
        nonlocal generated_tokens, has_logprobs, last_generation_at_cap
        if not prompt_ids:
            prompt_ids.extend(prompt)
        if runtime and prompt[:len(runtime)] != runtime:
            raise GenerationError("policy_prefix_mismatch")
        previous = len(runtime) or len(prompt_ids)
        try:
            result = generate(prompt, limit, timeout)
        except GenerationError:
            # A cancelled request may have generated tokens before timing out.
            generated_tokens += limit
            raise
        if isinstance(result, GeneratedTokens) and isinstance(result.ids, list):
            generated_tokens += min(len(result.ids), limit)
        if (not isinstance(result, GeneratedTokens) or not result.ids or len(result.ids) > limit
                or any(type(token) is not int or token < 0 for token in result.ids)):
            raise GenerationError("invalid_policy_tokens")
        last_generation_at_cap = len(result.ids) == limit
        available = result.logprobs is not None
        if ((has_logprobs is not None and has_logprobs != available)
                or (available and (len(result.ids) != len(result.logprobs)
                                   or not all(math.isfinite(x) for x in result.logprobs)))):
            raise GenerationError("invalid_policy_logprobs")
        has_logprobs = available
        context = len(prompt) - previous
        mask.extend([0] * context)
        mask.extend([1] * len(result.ids))
        if available:
            logprobs.extend([0.0] * context)
            logprobs.extend(result.logprobs)
        runtime[:] = [*prompt, *result.ids]
        return result.ids

    # Failed infrastructure attempts must not concatenate bytes into one policy sequence.
    if evaluator.environment.config["execution"]["environment_retries"] != 0:
        raise ValueError("use zero environment retries inside one RL rollout; retry the group instead")
    options = {} if extend_prompt is None else {"extend_prompt": extend_prompt}
    item = evaluator.evaluate(task, collect, training=True, **options)
    response = runtime[len(prompt_ids):]
    if item.verdict.reward not in (0, 1) or not mask:
        if allow_incomplete and prompt_ids:
            return PolicyRollout(prompt_ids, response, mask, logprobs if has_logprobs else None,
                                 None, "environment_error", len(item.trajectory.messages),
                                 generated_tokens=generated_tokens)
        raise GenerationError(item.trajectory.error_reason or "unscorable_sql_rollout")
    if len(response) != len(mask) or not mask[-1]:
        raise GenerationError("unaligned_sql_rollout")
    clause = ""
    if (diagnose_failure and item.verdict.reward == 0 and item.trajectory.status == "submitted"
            and item.verdict.reason == "mismatch"):
        from ..flywheel.state import failure_clause

        clause = failure_clause(task.gold_sql, item.trajectory.final_sql)
    credit_steps = None
    if finestep is not None:
        from ..credit.finestep import step_rewards

        reference = evaluator.verifier._reference(task, True, None)
        if reference.status != "ok":
            raise GenerationError("unavailable_finestep_reference")
        credit_steps = step_rewards(item.trajectory, reference.rows, finestep["epsilon"])
    failed = item.trajectory.final_sql if retain_failure and item.verdict.reason == "mismatch" else None
    return PolicyRollout(prompt_ids, response, mask, logprobs if has_logprobs else None,
                         item.verdict.reward, item.trajectory.status, len(item.trajectory.messages),
                         last_generation_at_cap, clause, credit_steps, generated_tokens, failed)


def continuous_sql_prompt(builder, template):
    """Attach native Qwen tool context without re-encoding sampled actions."""
    eos = template.chat_eos_token_id()

    def extend(history, tool_message, prefix, emitted):
        if not emitted or eos in emitted[:-1]:
            raise GenerationError("policy_invalid_end_marker")
        # A complete tool call can end at a length stop without the model's
        # EOS. Add only the structural terminator; it is not policy output.
        framed = prefix if emitted[-1] == eos else [*prefix, eos]
        try:
            wire = qwen_wire_messages(history)
            merged = builder.merge_context_tokens(wire, [*wire, tool_message], framed, tools=TOOLS)
        except ValueError:
            raise GenerationError("policy_context_boundary") from None
        tokens = merged.token_ids
        if len(tokens) <= len(framed) or tokens[:len(framed)] != framed:
            raise GenerationError("policy_prefix_mismatch")
        return tokens

    return extend


async def run_verl_sql_rollout(task, evaluator, server_manager, sampling_params, *,
                               request_id, continuous_builder=None, include_terminal_metrics=False,
                               finestep=None, retries=0, allow_incomplete=False, retain_failure=False):
    """Bridge veRL's asynchronous generation client and the synchronous SQL sandbox."""
    loop = asyncio.get_running_loop()
    stop_ids = list(dict.fromkeys([
        *(sampling_params.get("stop_token_ids") or []), evaluator.template.chat_eos_token_id(),
    ]))

    def generate(prompt, limit, timeout):
        params = {**sampling_params, "max_tokens": limit, "stop_token_ids": stop_ids}
        request = asyncio.run_coroutine_threadsafe(
            server_manager.generate(request_id=request_id, prompt_ids=prompt, sampling_params=params),
            loop,
        )
        try:
            result = request.result(timeout=timeout)
        except TimeoutError:
            request.cancel()
            raise GenerationError("sql_policy_generation_timeout") from None
        return GeneratedTokens(result.token_ids, result.log_probs)

    extend_prompt = (continuous_sql_prompt(continuous_builder, evaluator.template)
                     if continuous_builder is not None else None)
    tokens = 0
    for _ in range(retries + 1):
        rollout = await asyncio.to_thread(
            rollout_sql, task, evaluator, generate, extend_prompt=extend_prompt,
            diagnose_failure=include_terminal_metrics, finestep=finestep, allow_incomplete=allow_incomplete,
            retain_failure=retain_failure,
        )
        tokens += rollout.generated_tokens
        if rollout.reward is not None:
            break
    return replace(rollout, generated_tokens=tokens).to_verl(include_terminal_metrics=include_terminal_metrics)
