"""Token-budgeted Qwen3.5 tool interaction with a token-ID generation callback."""

import hashlib
import json
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from .bird import Question
from .tools import SYSTEM_PROMPT, TOOLS, TOOL_VERSION, Environment, feedback

TRAJECTORY_FORMAT_VERSION = 2
_END = "<|im_end|>"
_CALL = re.compile(r"\s*<tool_call>\s*<function=([a-zA-Z_][\w]*)>(.*?)</function>\s*</tool_call>\s*", re.S)
_PARAMETER = re.compile(r"\s*<parameter=([a-zA-Z_][\w]*)>(.*?)</parameter>", re.S)


class Generator(Protocol):
    def __call__(self, prompt_ids: list[int], max_new_tokens: int, timeout: float) -> list[int]: ...


class GenerationError(RuntimeError):
    """Generation service failed to provide a valid token response."""


def parse_tool_call(text: str) -> tuple[str, dict] | None:
    if text.count("<tool_call>") != 1:
        return None
    prefix, _, markup = text.partition("<tool_call>")
    if any(tag in prefix for tag in ("</tool_call>", "<function=", "<parameter=")):
        return None
    match = _CALL.fullmatch("<tool_call>" + markup)
    if not match:
        return None
    name, body = match.groups()
    values = {}
    offset = 0
    while body[offset:].strip():
        parameter = _PARAMETER.match(body, offset)
        if not parameter:
            return None
        key, raw = parameter.groups()
        if key in values:
            return None
        value = raw.removeprefix("\n").removesuffix("\n")
        if key == "tables":
            try:
                decoded = json.loads(value)
                if isinstance(decoded, list) and all(isinstance(table, str) for table in decoded):
                    value = decoded
            except json.JSONDecodeError:
                pass  # The tool reports an invalid argument and allows repair.
        values[key] = value
        offset = parameter.end()
    return name, values


def _split_generation(text):
    text = text.rstrip().removesuffix(_END)
    reasoning, end, post_think = text.removeprefix("<think>").partition("</think>")
    return (reasoning, post_think) if end else (reasoning, "")


def _split_tool_text(text: str) -> tuple[str, str]:
    """Separate optional prose from tool markup without dropping any characters."""
    prefix, marker, suffix = text.partition("<tool_call>")
    if not marker:
        return text, ""
    if not prefix.strip():
        return "", text
    return prefix, marker + suffix


def qwen_wire_messages(messages: list[dict]) -> list[dict]:
    """Adapt structured history to the existing lossless Qwen text rendering.

    Do not regenerate tool markup from parsed arguments: whitespace, JSON and
    SQL spelling must remain exactly as in the sampled post-Thinking text.
    Exported ms-swift messages already contain their full assistant text.
    """
    result = []
    for message in messages:
        if message.get("role") != "assistant" or "tool_call_text" not in message:
            result.append(message)
            continue
        wire = dict(message)
        wire["content"] += wire.pop("tool_call_text")
        calls = wire.pop("tool_calls")
        if calls:
            wire["tool_call_id"] = calls[0]["id"]
        result.append(wire)
    return result


def _digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def initial_messages(question: Question) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.question}\nEvidence: {question.evidence}"},
    ]


class QwenTemplate:
    def __init__(self, tokenizer, revision: str):
        if not tokenizer.chat_template:
            raise ValueError("a Qwen3.5 chat template is required")
        self.tokenizer = tokenizer
        self.revision = revision

    @classmethod
    def load(cls, location: str | Path, revision: str, *, local_files_only=False):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            location, revision=revision, local_files_only=local_files_only, trust_remote_code=False,
        )
        return cls(tokenizer, revision)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def chat_eos_token_id(self) -> int:
        ids = self.encode(_END)
        if len(ids) != 1 or ids[0] != self.tokenizer.eos_token_id:
            raise ValueError("expected the pinned Qwen chat EOS to be one tokenizer EOS token")
        return ids[0]

    def render(self, messages: list[dict], *, generation_prompt=False) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            qwen_wire_messages(messages), tools=TOOLS, tokenize=False, add_generation_prompt=generation_prompt,
            enable_thinking=True,
        )
        return self.encode(text)


@dataclass
class Step:
    start: int
    end: int
    raw_output: str
    reasoning_content: str
    content: str
    tool_calls: list[dict]
    prompt_tokens: int
    prompt_sha256: str
    generation_limit: int
    final_turn: bool
    tool_status: str | None = None
    visible_cells: list[dict] = field(default_factory=list)
    next_prompt_prefix_matches: bool | None = None

    @property
    def tool_call_text(self) -> str:
        return _split_tool_text(_split_generation(self.raw_output)[1])[1]

    @property
    def tool_call_id(self) -> str | None:
        return self.tool_calls[0]["id"] if self.tool_calls else None

    @property
    def tool(self) -> str | None:
        return self.tool_calls[0]["function"]["name"] if self.tool_calls else None

    @property
    def arguments(self) -> dict | None:
        return self.tool_calls[0]["function"]["arguments"] if self.tool_calls else None

    def to_message(self) -> dict:
        return {"role": "assistant", "reasoning_content": self.reasoning_content,
                "content": self.content, "tool_calls": deepcopy(self.tool_calls),
                "tool_call_text": self.tool_call_text}


@dataclass
class Trajectory:
    task_id: str
    db_id: str
    tokenizer_revision: str
    messages: list[dict]
    tool_version: str = TOOL_VERSION
    format_version: int = TRAJECTORY_FORMAT_VERSION
    steps: list[Step] = field(default_factory=list)
    assistant_token_ids: list[int] = field(default_factory=list)
    final_sql: str | None = None
    status: str = "budget_exhausted"
    prompt_tokens: int = 0
    tool_tokens: int = 0
    context_tokens: int = 0
    template_delta_tokens: int = 0
    error_reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict):
        if (record.get("format_version") != TRAJECTORY_FORMAT_VERSION
                or record.get("tool_version") != TOOL_VERSION):
            raise ValueError("unsupported trajectory or tool version; regenerate with a new run directory")
        return cls(**(record | {"steps": [Step(**step) for step in record["steps"]]}))


def run_agent(question: Question, environment: Environment, template: QwenTemplate,
              generate: Generator, *, training=False, extend_prompt=None) -> Trajectory:
    cfg = environment.config["interaction"]
    if cfg["max_parallel_tool_calls"] != 1 or not cfg["preserve_thinking"]:
        raise ValueError("the SQL tool protocol requires single calls and preserved Thinking")
    deadline = time.monotonic() + cfg["trajectory_timeout_seconds"]
    messages = initial_messages(question)
    trajectory = Trajectory(question.task_id, question.db_id, template.revision, messages)
    first_prompt = template.render(messages, generation_prompt=True)
    trajectory.prompt_tokens = len(first_prompt)
    trajectory.context_tokens = len(first_prompt)
    if len(first_prompt) > cfg["max_prompt_tokens"]:
        trajectory.status = "prompt_limit"
        return trajectory
    context_cap = min(cfg["max_trajectory_tokens"], len(first_prompt) + cfg["max_response_tokens"])
    # A backend may omit EOS and spacing around the Thinking delimiter.
    # Reserve room for the canonical template to add that framing.
    closing = len(template.encode(f"\n</think>\n\n{_END}\n")) - len(template.encode("</think>"))
    min_tool_call = len(template.encode(
        "</think>\n\n<tool_call>\n<function=list_tables>\n</function>\n</tool_call>"
    ))
    min_submission = len(template.encode(
        "</think>\n\n<tool_call>\n<function=submit_sql>\n"
        "<parameter=sql>\nSELECT 1\n</parameter>\n</function>\n</tool_call>"
    ))
    final_reserve = cfg["max_final_turn_tokens"]
    limit_turns = cfg["max_assistant_turns"]
    force_final = False
    previous_prefix = None
    prompt = first_prompt

    for turn in range(limit_turns):
        if previous_prefix is not None:
            trajectory.steps[-1].next_prompt_prefix_matches = (
                prompt[:len(previous_prefix)] == previous_prefix
            )
        available = min(context_cap - len(prompt) - closing,
                        cfg["max_assistant_tokens"] - len(trajectory.assistant_token_ids))
        if available <= 0:
            break
        remaining = limit_turns - turn - 1
        final_turn = force_final or remaining == 0 or available < final_reserve + min_tool_call
        max_new = min(final_reserve, available) if final_turn else min(
            cfg["max_regular_turn_tokens"], available - final_reserve
        )
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            trajectory.status = "trajectory_timeout"
            break
        try:
            ids = generate(prompt, max_new, timeout)
            if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
                raise GenerationError("invalid_token_ids")
            if len(ids) > max_new:
                raise GenerationError("generation_exceeded_budget")
            raw = template.decode(ids)
        except (GenerationError, OSError, ValueError) as exc:
            # Internal GenerationError codes are stable, never include raw API bodies.
            code = str(exc) if isinstance(exc, GenerationError) else ""
            trajectory.status = "environment_error"
            trajectory.error_reason = (code if re.fullmatch(r"[a-z][a-z0-9_]{0,79}", code)
                                       else type(exc).__name__)
            break
        reasoning, post_think = _split_generation(raw)
        content, _ = _split_tool_text(post_think)
        call = parse_tool_call(post_think)
        tool_calls = ([] if call is None else [
            {"id": f"call_{turn + 1}", "type": "function",
             "function": {"name": call[0], "arguments": call[1]}}
        ])
        start = len(trajectory.assistant_token_ids)
        trajectory.assistant_token_ids.extend(ids)
        step = Step(start, start + len(ids), raw, reasoning, content, tool_calls,
                    len(prompt), _digest(prompt), max_new, final_turn)
        trajectory.steps.append(step)
        previous_prefix = prompt + ids
        messages.append(step.to_message())
        if time.monotonic() >= deadline:
            trajectory.status = "trajectory_timeout"
            break
        if call is None:
            trajectory.status = "parse_error"
            break

        if final_turn and step.tool != "submit_sql":
            trajectory.status = "final_non_submit"
            break
        result = environment.call(question, step.tool, step.arguments, training=training, deadline=deadline)
        if result.submission is not None:
            step.tool_status = "submitted"
            trajectory.final_sql = result.submission
            trajectory.status = "submitted"
            break
        if result.environment_error:
            step.tool_status = "environment_error"
            reason = result.query.reason if result.query is not None else "schema_environment"
            trajectory.status = "environment_error"
            trajectory.error_reason = f"{step.tool}:{reason}"
            break
        if time.monotonic() >= deadline:
            trajectory.status = "trajectory_timeout"
            break
        step.tool_status = result.data.get("error", "ok")
        if final_turn:
            trajectory.status = "invalid_submission"
            break

        def tool_message(content):
            return {"role": "tool", "content": content, "tool_call_id": step.tool_call_id}

        assistant_room = cfg["max_assistant_tokens"] - len(trajectory.assistant_token_ids)

        # Keep only the last accepted candidate: a rejected larger preview must
        # not evict the exact prompt that will be used by the next generation.
        cached_content = None
        cached_prompt = None
        cached_tokens = 0

        def fits(content, reserve):
            nonlocal cached_content, cached_prompt, cached_tokens
            if content == cached_content:
                return len(cached_prompt) + reserve + closing <= context_cap
            tool_tokens = len(template.encode(content))
            if tool_tokens > cfg["max_tool_response_tokens"]:
                return False
            next_message = tool_message(content)
            if extend_prompt is None:
                candidate = template.render([*messages, next_message], generation_prompt=True)
            else:
                candidate = extend_prompt(messages, next_message, previous_prefix, ids)
            if len(candidate) + reserve + closing > context_cap:
                return False
            cached_content, cached_prompt, cached_tokens = content, candidate, tool_tokens
            return True

        # Prefer feedback that retains the full submission reserve. If template
        # overhead exhausted part of it, still allow a reduced final turn.
        reserve = min(final_reserve, assistant_room)
        remaining_tools = min(remaining - 1, max(0, assistant_room - final_reserve) // min_tool_call)
        content, cells = feedback(result, remaining_tools, environment.config["execution"]["preview_rows"],
                                  lambda value: fits(value, reserve))
        force_final = remaining_tools == 0
        if not force_final and (content is None or not fits(content, final_reserve + min_tool_call)):
            force_final = True
            content, cells = feedback(result, 0, environment.config["execution"]["preview_rows"],
                                      lambda value: fits(value, reserve))
        if content is None:
            # Do not spend the reduced submission allowance on a richer preview.
            content, cells = '{"remaining_tool_turns":0,"truncated":true}', []
            if not fits(content, min_submission):
                break
        # Keep exactly the candidate whose rendered/extended tokens fit.
        assert content == cached_content and cached_prompt is not None
        messages.append(tool_message(content))
        step.visible_cells = cells
        trajectory.tool_tokens += cached_tokens
        prompt = cached_prompt

    trajectory.context_tokens = (len(template.render(messages)) if extend_prompt is None else
                                 max(len(prompt), len(previous_prefix or ())))
    trajectory.template_delta_tokens = (trajectory.context_tokens - trajectory.prompt_tokens
                                        - len(trajectory.assistant_token_ids) - trajectory.tool_tokens)
    return trajectory


def replay(trajectory: Trajectory, question: Question, environment: Environment,
           template: QwenTemplate, *, training=False) -> Trajectory:
    """Re-run saved actions against the same database snapshot and check prompts."""
    if trajectory.tokenizer_revision != template.revision:
        raise ValueError("tokenizer revision differs from the recorded rollout")
    steps = iter(trajectory.steps)

    def recorded(prompt, limit, _timeout):
        step = next(steps, None)
        if step is None or step.prompt_sha256 != _digest(prompt) or step.generation_limit != limit:
            raise GenerationError("replay_prompt_mismatch")
        return trajectory.assistant_token_ids[step.start:step.end]

    actual = run_agent(question, environment, template, recorded, training=training)
    expected, observed = trajectory.to_dict(), actual.to_dict()
    if observed != expected:
        raise ValueError("replayed trajectory differs from the saved record")
    return actual
