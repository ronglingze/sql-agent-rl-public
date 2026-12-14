import json
from types import SimpleNamespace

import pytest

from sql_agent_rl.sft.data.components.reconstruct import reconstruct_assisted, step_inputs, valid_reasoning, QwenReconstructor


def sample():
    def action(name, arguments):
        return {"role": "assistant", "reasoning_content": "Based on the hints: SECRET",
                "content": "SECRET", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
    return SimpleNamespace(trajectory=SimpleNamespace(messages=[
        {"role": "system", "content": "Normal system"},
        {"role": "user", "content": "Question: list IDs"},
        action("list_tables", {}),
        {"role": "tool", "content": '{"tables":["pupils"]}'},
        action("get_schema", {"tables": ["pupils"]}),
        {"role": "tool", "content": '{"schema":"FUTURE_ID_COLUMN"}'},
        action("execute_sql", {"sql": "SELECT id FROM pupils"}),
    ]))


def test_step_inputs_are_causal_and_remove_original_reasoning():
    inputs = list(step_inputs(sample().trajectory.messages))
    assert len(inputs) == 3
    assert "pupils" not in json.dumps(inputs[0])
    assert "FUTURE_ID_COLUMN" not in json.dumps(inputs[1])
    assert "FUTURE_ID_COLUMN" in json.dumps(inputs[2])
    assert "SECRET" not in json.dumps(inputs)


def test_reconstruction_caches_and_rejects_unjustifiable_actions(tmp_path):
    class Backend:
        identity = {"backend": "qwen_local", "model": "fixture"}
        def __init__(self):
            self.calls = 0
        def complete(self, data, max_tokens):
            self.calls += 1
            return json.dumps({"reasoning": None if self.calls == 2 else "Inspect available tables."})
    backend = Backend()
    assert reconstruct_assisted(backend, tmp_path, sample()) is None
    assert backend.calls == 2
    assert reconstruct_assisted(backend, tmp_path, sample()) is None
    assert backend.calls == 2


def test_rejects_explicit_leakage_and_markup():
    assert not valid_reasoning("Based on the hints, inspect pupils.")
    assert not valid_reasoning("Use the reference SQL.")
    assert not valid_reasoning("Use the gold SQL.")
    assert not valid_reasoning("Use the golden SQL.")
    assert not valid_reasoning("Inspect <tool_call>.")
    assert valid_reasoning("List tables to locate the requested data.")


def test_qwen_reconstruction_uses_no_tools_and_separate_budget(monkeypatch, tmp_path):
    from sql_agent_rl.sft.data.components import reconstruct as module
    from sql_agent_rl.utils.progress import Progress, current

    calls = []
    class Template:
        revision = "pinned"
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: render(messages, kwargs))
        def encode(self, text):
            return list(text.encode())
        def decode(self, ids):
            return bytes(ids).decode()
        def chat_eos_token_id(self):
            return 99

    def render(messages, kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        text = json.dumps(messages)
        assert "SECRET" not in text and "FUTURE_ID_COLUMN" not in text
        return text

    def backend(endpoint, model, sampling, stop_token_ids):
        assert sampling["temperature"] == 0.0 and stop_token_ids == (99,)
        def generate(ids, limit, timeout):
            calls.append((ids, limit))
            return list(b'{"reasoning":"Inspect available tables."}<|im_end|>')
        return generate

    monkeypatch.setattr(module, "VLLMCompletions", backend)
    model = QwenReconstructor(Template(), "http://127.0.0.1:8000/v1/completions", "Qwen", 16384)
    progress = Progress("quality", 1, 1, tmp_path, max_requests=1)
    assert progress.begin_request()
    progress.end_request({}, 0)
    scope = current.set(progress)
    try:
        assert json.loads(model.complete(next(step_inputs(sample().trajectory.messages)), 1024))["reasoning"]
    finally:
        current.reset(scope)
    assert len(calls) == 1 and progress.requests == 1
    assert progress.summary()["local_reconstruction"]["requests"] == 1


def test_invalid_local_output_rejected_and_cached(tmp_path):
    class Backend:
        identity = {"backend": "qwen_local", "model": "fixture"}
        calls = 0
        def complete(self, data, max_tokens):
            self.calls += 1
            return "not JSON"
    backend = Backend()
    assert reconstruct_assisted(backend, tmp_path, sample()) is None
    assert backend.calls == 3
    assert reconstruct_assisted(backend, tmp_path, sample()) is None
    assert backend.calls == 3


def test_local_service_failure_is_retryable(monkeypatch, tmp_path):
    from sql_agent_rl.sft.data.components import reconstruct as module
    from sql_agent_rl.environment.agent import GenerationError
    from sql_agent_rl.utils.deepseek import ProviderError

    class Backend:
        identity = {"backend": "qwen_local"}
        def complete(self, data, max_tokens):
            raise ProviderError("reconstruction_vllm_unavailable")
    with pytest.raises(ProviderError):
        reconstruct_assisted(Backend(), tmp_path, sample())
    assert not list(tmp_path.iterdir())


def test_rejects_reconstruction_meta_reasoning():
    assert not valid_reasoning("Wait, the instruction says to return null.")
    assert not valid_reasoning("The proposed action is unjustified.")
    assert not valid_reasoning(" ".join(["word"] * 121))
    assert valid_reasoning("I will look up the county's zip codes to find the join keys.")


def test_read_only_comparison_fails_on_missing_reconstruction(tmp_path):
    class Backend:
        identity = {"backend": "qwen_local", "model": "fixture"}
        def complete(self, data, max_tokens):
            pytest.fail("comparison must never generate missing reasoning")
    with pytest.raises(ValueError, match="complete reconstruction cache"):
        reconstruct_assisted(Backend(), tmp_path, sample(), require_cached=True)
    assert not list(tmp_path.iterdir())
