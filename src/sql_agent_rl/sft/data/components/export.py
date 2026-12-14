"""Export verified Self trajectories without backend metadata or extra model calls."""

from collections.abc import Iterable
from copy import deepcopy

from ....environment.agent import QwenTemplate, _split_generation, _split_tool_text, parse_tool_call
from ....environment.tools import TOOLS, TOOL_VERSION
from ....evaluation import Evaluation
from .reconstruct import valid_reasoning


def reconstructed_messages(trajectory, replacements):
    if len(replacements) != len(trajectory.steps) or not all(valid_reasoning(t) for t in replacements):
        raise ValueError("invalid reconstructed reasoning")
    messages = deepcopy(trajectory.messages)
    for i, (step, text) in enumerate(zip(trajectory.steps, replacements)):
        msg = messages[2 + 2 * i]
        msg["reasoning_content"] = text.strip()
        msg["content"] = ""
        msg["tool_call_text"] = step.tool_call_text
    return messages


def export_self(
    item: Evaluation, template: QwenTemplate, *,
    max_sequence_tokens: int, masked_steps: Iterable[int] = (), reasoning_replacements=None,
) -> tuple[dict, int]:
    """Return an ms-swift record and native template token count.

    masked_steps are zero-based, confirmed by the caller. Quality/audit and
    ms-swift's final label/token validation are separate from this export.
    """
    trajectory = item.trajectory
    if (item.verdict.reward != 1 or trajectory.status != "submitted"
            or not trajectory.task_id.startswith("bird-train-")):
        raise ValueError("only verified, submitted BIRD Train trajectories can be exported")
    if (trajectory.tokenizer_revision != template.revision
            or trajectory.tool_version != TOOL_VERSION):
        raise ValueError("trajectory template/tool provenance does not match export")
    steps = trajectory.steps
    messages = trajectory.messages
    masks = set(masked_steps)
    if (not steps or any(type(index) is not int or not 0 <= index < len(steps) - 1
                         for index in masks)):
        raise ValueError("masked_steps must be non-final assistant step indices")
    if (len(messages) != 2 * len(steps) + 1
            or [message.get("role") for message in messages[:2]] != ["system", "user"]):
        raise ValueError("unexpected trajectory message layout")
    rebuilt = (reconstructed_messages(trajectory, reasoning_replacements)
               if reasoning_replacements is not None else None)
    exported = [{"role": msg["role"], "content": msg["content"]} for msg in messages[:2]]
    for index, step in enumerate(steps):
        assistant = messages[2 + index * 2]
        last = index == len(steps) - 1
        reasoning, post_think = _split_generation(step.raw_output)
        content, _ = _split_tool_text(post_think)
        if (assistant != step.to_message() or not step.tool_call_id
                or reasoning != step.reasoning_content or content != step.content
                or len(step.tool_calls) != 1):
            raise ValueError("assistant message and structured step do not match")
        parsed = parse_tool_call(post_think)
        if (not parsed or parsed != (step.tool, step.arguments)
                or (step.tool == "submit_sql") != last
                or (last and (step.tool_status != "submitted"
                               or parsed[1].get("sql") != trajectory.final_sql))):
            raise ValueError("trajectory must end with exactly one valid submission")
        if rebuilt is not None:
            post_think = step.tool_call_text
        think = (rebuilt[2 + 2 * index]["reasoning_content"] if rebuilt is not None
                 else step.reasoning_content).strip()
        if "<think>" in think or "</think>" in think:
            raise ValueError("unexpected nested Thinking markup")
        msg = {"role": "assistant", "content": f"<think>\n{think}\n</think>\n\n{post_think.strip()}"}
        if index in masks:
            msg["loss"] = False
        exported.append(msg)
        if not last:
            tool = messages[3 + 2 * index]
            if tool.get("role") != "tool" or tool.get("tool_call_id") != step.tool_call_id:
                raise ValueError("missing matching tool feedback")
            exported.append({"role": "tool", "content": tool["content"]})
    export_tokens = template.render(exported)
    if export_tokens != template.render(rebuilt if rebuilt is not None else messages):
        raise ValueError("export changes the pinned native template's token encoding")
    if not 0 < len(export_tokens) <= max_sequence_tokens:
        raise ValueError("native training sequence exceeds token budget")
    return {"messages": exported, "tools": deepcopy(TOOLS)}, len(export_tokens)
