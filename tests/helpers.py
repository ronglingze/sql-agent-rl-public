"""Helpers for scripted generations and opt-in local test assets."""

import json
import os
from pathlib import Path

import pytest


def asset(name):
    if not (value := os.environ.get(name)):
        pytest.skip(f"set {name} for official-artifact acceptance")
    path = Path(value)
    assert path.exists(), f"{name}: missing {path}"
    return path


class CharacterTemplate:
    revision = "test-characters"

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def render(self, messages, *, generation_prompt=False):
        from sql_agent_rl.environment.agent import qwen_wire_messages
        return self.encode(json.dumps(qwen_wire_messages(messages)) + ("<think>\n" if generation_prompt else ""))


def answer(name, argument=None, value=None):
    param = f"<parameter={argument}>\n{value}\n</parameter>\n" if argument else ""
    return f"Check the data.\n</think>\n\n<tool_call>\n<function={name}>\n{param}</function>\n</tool_call>"


def script(template, outputs, prompts=None):
    remaining = iter(outputs)

    def generate(prompt_ids, max_new_tokens, timeout):
        assert timeout > 0
        if prompts is not None:
            prompts.append(template.decode(prompt_ids))
        ids = template.encode(next(remaining))
        assert len(ids) <= max_new_tokens
        return ids

    return generate
