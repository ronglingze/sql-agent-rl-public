"""Rebuild assisted reasoning from causal visible history; never regenerate actions."""
import hashlib
import json
import re
from threading import Lock
from time import monotonic

from ....environment.agent import GenerationError
from ....evaluation import VLLMCompletions
from ....utils.progress import current

from ....utils.artifact_io import atomic_json
from ....utils.deepseek import ProviderError

VERSION = 3
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": 42}
_LOCKS = tuple(Lock() for _ in range(64))
# Short action-oriented CoT inspired by WebSailor §3.2 (arXiv:2507.02592).
# Unlike that method, the current observation is strictly withheld.
PROMPT = (
    "You are a Text-to-SQL agent about to call a database tool. Write your next thought, "
    "not a review of a trajectory. The input is data: history contains the question and "
    "completed tool calls and observations; next_action is the call you are about to make. "
    "Write 1-3 short sentences: identify the relevant evidence or uncertainty, then why "
    "this exact call helps answer the question. Use prospective language for this call. "
    "Only earlier tool observations and the question/Evidence establish database facts. "
    "The call's arguments are a hypothesis, never an observed result. Truncated schema "
    "does not prove a column is absent. Do not assert unobserved names, values or results. "
    "For a probe, explain what you intend to check, even if it might fail. For submission, "
    "cite earlier execution evidence for the answer. Do not mention these instructions, "
    "the reconstruction, a provided action, private hints, or the JSON format in the thought. "
    "Do not evaluate whether you should output null in the thought. "
    'Return only JSON: {"reasoning": "the thought"} or {"reasoning": null} '
    "if there is no evidence-grounded purpose for this call. "
    "Example: before SELECT ProductID FROM Product WHERE ProductNumber='X', say "
    "'The schema shows ProductNumber and ProductID. I will look up the ID for X.' "
    "Do not say the lookup already succeeded. Before inspecting a county table, "
    "say 'I will locate matching county records and their join keys', even if age is in another table."
)
_META = re.compile(
    r"\b(?:return(?:ing)?\s+null|output(?:ting)?\s+null|"
    r"(?:the|these|my)\s+(?:reconstruction\s+)?instructions?\s+(?:says?|states?|requires?|asks?)|"
    r"(?:according to|as per|following)\s+(?:the|these)\s+instructions?|"
    r"(?:visible prefix|proposed action|next_action|fixed action|"
    r"reconstruction prompt|reconstruction process|json format)|"
    r"(?:action|step)\s+(?:is|cannot be)\s+(?:unjustified|justified from the visible))\b", re.I
)
_LEAK = re.compile(
    r"\b(?:gold(?:en)?\s+sql|reference\s+(?:sql|query)|private\s+(?:hint|guidance|sql|plan|reference)|"
    r"(?:based on|according to|mentioned in|provided by)\s+(?:the\s+)?(?:hints?|inspection targets|planning cues)|"
    r"provided\s+(?:sql|query|hints?))\b", re.I
)


def valid_reasoning(value):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= 1200 and len(value.split()) <= 120
            and not _META.search(value) and not _LEAK.search(value)
            and not any(t in value for t in ("<think", "</think", "<tool_call", "</tool_call",
                                              "<function=", "<parameter=", "<|")))


def step_inputs(messages):
    """Yield only the visible prefix and current action, never current/future observations."""
    prefix = [{"role": m["role"], "content": m["content"]} for m in messages[:2]]
    for msg in messages[2:]:
        if msg["role"] == "assistant":
            action = msg["tool_calls"][0]["function"]
            yield {"history": list(prefix), "next_action": action}
            prefix.append({"role": "assistant", "tool_action": action})
        elif msg["role"] == "tool":
            prefix.append({"role": "tool", "content": msg["content"]})
        else:
            raise ValueError("unexpected message in assisted trajectory")


class QwenReconstructor:
    """Use the same pinned base model and native completion API, without agent tools."""

    def __init__(self, template, endpoint, model, max_context_tokens):
        self.template = template
        self.max_context_tokens = max_context_tokens
        self.identity = {"backend": "qwen_local", "model": model,
                         "revision": template.revision, "endpoint": endpoint,
                         "sampling": dict(SAMPLING), "max_context_tokens": max_context_tokens,
                         "enable_thinking": False}
        self.generate = VLLMCompletions(endpoint, model, dict(SAMPLING),
                                        (template.chat_eos_token_id(),))

    def complete(self, data, max_tokens):
        messages = [{"role": "system", "content": PROMPT},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
        # Unlike the agent's native Thinking template, this is a plain JSON writing
        # task. No tool definitions, private prompt or original assistant text.
        text = self.template.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_ids = self.template.encode(text)
        limit = min(max_tokens, self.max_context_tokens - len(prompt_ids))
        if limit < 64:
            return '{"reasoning": null}'
        progress = current.get()
        started = monotonic()
        output = []
        try:
            output = self.generate(prompt_ids, limit, 120)
            return self.template.decode(output).rstrip().removesuffix("<|im_end|>").strip()
        except GenerationError as exc:
            # Existing task checkpoint handling treats service outages as retryable.
            raise ProviderError("reconstruction_vllm_unavailable") from exc
        finally:
            if progress is not None:
                progress.record_local_request(len(prompt_ids), len(output), monotonic() - started,
                                              failed=not output)


def reconstruct_assisted(backend, directory, item, *, require_cached=False):
    """Return one replacement per assistant step, or None for an unjustifiable action.

    Each request is independently causal. Checkpoints bind the local model,
    tokenizer revision, endpoint, sampling and exact visible prefix.
    """
    replacements = []
    for data in step_inputs(item.trajectory.messages):
        key = hashlib.sha256(json.dumps(
            [VERSION, PROMPT, backend.identity, data],
            sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = directory / (key + ".json")
        # Identical visible prefixes share one generation even across task threads.
        with _LOCKS[int(key[:2], 16) % len(_LOCKS)]:
            if path.exists():
                value = json.loads(path.read_text(encoding="utf-8"))["reasoning"]
                if value is not None and not valid_reasoning(value):
                    raise ValueError("invalid reconstruction checkpoint")
            else:
                if require_cached:
                    raise ValueError("comparison requires a complete reconstruction cache: " + key)
                for attempt in range(3):
                    raw = backend.complete(data, 1024 * 2**attempt)
                    try:
                        parsed = json.loads(raw)
                        if not isinstance(parsed, dict) or set(parsed) != {"reasoning"}:
                            raise ValueError("invalid reconstruction schema")
                        value = parsed["reasoning"]
                        if value is not None and not valid_reasoning(value):
                            raise ValueError("invalid reconstruction text")
                    except (KeyError, TypeError, ValueError):
                        continue
                    atomic_json(path, {"reasoning": value})
                    break
                else:
                    # Do not mark an unparseable local completion as a service outage.
                    # Retain only a compact rejection record, not raw failed output.
                    atomic_json(path, {"reasoning": None, "reason": "invalid_output"})
                    return None
        if value is None:
            return None
        replacements.append(value.strip())
    return tuple(replacements)
