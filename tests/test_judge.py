"""DeepSeek Judge wire contract, output validation, request budget and caching."""
import json

import pytest

from sql_agent_rl.utils.deepseek import DeepSeekChat, ProviderError
from sql_agent_rl.sft.data.quality import judge
from sql_agent_rl.sft.data.quality import AuditDecision


@pytest.mark.mock
@pytest.mark.parametrize("effort", ["off", "low", "high", "max"])
def test_deepseek_payload_and_review_mask(monkeypatch, effort):
    import httpx
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")

    def handle(request):
        body = json.loads(request.content)
        assert request.url.host == "api.deepseek.com"
        assert request.url.path == "/chat/completions"
        assert body["model"] == "deepseek-flash"
        if effort == "off":
            assert body["thinking"] == {"type": "disabled"}
            assert "reasoning_effort" not in body
        else:
            assert body["thinking"] == {"type": "enabled"}
            assert body["reasoning_effort"] == effort
        assert "temperature" not in body
        assert body["response_format"] == {"type": "json_object"}
        assert body["max_tokens"] == 8192
        result = {"pass": True, "reason": "bad column", "masked_steps": [0], "evidence": ["SQLite error"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        decision = judge(DeepSeekChat(http_client=http, reasoning_effort=effort), [], source="self")
    assert decision.passed and decision.masked_steps == (0,)


@pytest.mark.mock
def test_sdk_does_not_follow_redirect_or_retry_client_error(monkeypatch):
    import httpx
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    seen = []

    def handle(request):
        seen.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://example.invalid/"})

    with httpx.Client(transport=httpx.MockTransport(handle), follow_redirects=False) as http:
        with pytest.raises(ProviderError, match="deepseek_http_307"):
            DeepSeekChat(http_client=http).complete([], max_tokens=32)
    assert seen == ["https://api.deepseek.com/chat/completions"]


def test_no_api_key_fails_before_network(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="missing_deepseek_api_key"):
        DeepSeekChat().complete([], max_tokens=32)


@pytest.mark.mock
def test_deepseek_wire_budget_counts_network_retries_and_records_usage(tmp_path, monkeypatch):
    import httpx
    from sql_agent_rl.utils import deepseek
    from sql_agent_rl.utils.progress import Progress, current

    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")
    monkeypatch.setattr(deepseek.time, "sleep", lambda _: None)
    requests = []

    def handle(request):
        requests.append(1)
        if len(requests) == 1:
            raise httpx.ReadTimeout("fixture-secret", request=request)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length", "message": {"content": "partial"}}],
            "usage": {"total_tokens": 42, "prompt_cache_hit_tokens": 10},
        })

    progress = Progress("quality", 1, 1, tmp_path, max_requests=2, diagnostics=True)
    scope = current.set(progress)
    try:
        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            chat = DeepSeekChat(http_client=http)
            assert chat.complete([], max_tokens=32)["finish_reason"] == "length"
            with pytest.raises(ProviderError, match="deepseek_request_limit"):
                chat.complete([], max_tokens=32)
    finally:
        current.reset(scope)
    assert len(requests) == 2 and progress.in_flight == 0
    assert progress.summary()["requests_with_usage"] == 1
    assert progress.summary()["usage"]["prompt_cache_hit_tokens"] == 10
    diagnostics = tmp_path / "provider_diagnostics.jsonl"
    assert "fixture-secret" not in diagnostics.read_text()
    assert diagnostics.stat().st_mode & 0o777 == 0o600


@pytest.mark.mock
def test_concurrent_identical_judge_inputs_share_one_request(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from sql_agent_rl.sft.data.components import common

    concurrent = Barrier(4)
    calls = []
    decision = AuditDecision(True, "checked")

    def review(*args, **kwargs):
        calls.append(1)
        return decision

    monkeypatch.setattr(common, "judge", review)

    def run(_):
        concurrent.wait(timeout=5)
        return common.review_candidate(None, tmp_path, [{"role": "user", "content": "Test"}],
                                       source="self")

    with ThreadPoolExecutor(max_workers=4) as pool:
        decisions = list(pool.map(run, range(4)))
    assert all(item.passed and item.reason == decision.reason for item in decisions)
    assert calls == [1]


@pytest.mark.mock
@pytest.mark.parametrize("finish_reasons,expected_caps,passes", [
    (["length", "stop"], [8192, 16384], True),
    (["length", "length", "length"], [8192, 16384, 32768], False),
    (["stop", "stop"], [8192, 8192], True),
])
def test_judge_expands_only_truncated_generation(finish_reasons, expected_caps, passes):
    caps = []
    valid = {"pass": True, "reason": "checked", "masked_steps": [], "evidence": []}

    class Chat:
        def complete(self, messages, *, max_tokens, json_output):
            assert json_output is True
            caps.append(max_tokens)
            finish = finish_reasons[len(caps) - 1]
            content = json.dumps(valid) if passes and len(caps) == len(finish_reasons) else ""
            return {"finish_reason": finish, "content": content}

    if passes:
        assert judge(Chat(), [], source="self").passed
    else:
        with pytest.raises(ProviderError, match="judge_invalid_output"):
            judge(Chat(), [], source="self")
    assert caps == expected_caps


def test_judge_defaults_to_low_and_validates_modes(monkeypatch):
    from sql_agent_rl.sft.data.components.common import judge_effort
    monkeypatch.delenv("JUDGE_REASONING_EFFORT", raising=False)
    assert judge_effort() == "low"
    for effort in ("off", "low", "high", "max"):
        monkeypatch.setenv("JUDGE_REASONING_EFFORT", effort)
        assert judge_effort() == effort
    monkeypatch.setenv("JUDGE_REASONING_EFFORT", "medium")
    with pytest.raises(ValueError, match="Judge reasoning effort"):
        judge_effort()


def test_assisted_judge_requires_all_steps_and_rejects_future_evidence():
    trajectory = [
        {"role": "user", "content": "Find product X"},
        {"role": "assistant", "reasoning_content": "The lookup already succeeded.",
         "tool_calls": [{"function": {"name": "execute_sql", "arguments": {"sql": "SELECT id FROM Product"}}}]},
        {"role": "tool", "content": '{"rows":[[712]]}'},
        {"role": "assistant", "reasoning_content": "The result is 712."},
    ]
    replies = [
        {"pass": True, "reason": "checked", "masked_steps": [], "evidence": [],
         "step_reviews": [{"step": 0, "verdict": "ok", "evidence": "checked"}]},
        {"pass": False, "reason": "future evidence", "masked_steps": [], "evidence": [],
         "step_reviews": [{"step": 0, "verdict": "reject", "evidence": "Lookup has not run yet"},
                          {"step": 1, "verdict": "ok", "evidence": "Step 0 returned 712"}]},
    ]
    class Chat:
        def complete(self, messages, **kwargs):
            data = json.loads(messages[1]["content"])
            assert "reference_sql_for_audit_only" not in data
            assert data["messages"][1]["step"] == 0
            assert data["messages"][2]["observation_after_step"] == 0
            assert data["messages"][3]["step"] == 1
            return {"content": json.dumps(replies.pop(0)), "finish_reason": "stop"}
    decision = judge(Chat(), trajectory, source="gold_assisted", gold_sql="SECRET")
    assert not decision.passed and not replies
    assert decision.evidence == ("step 0 (reject): Lookup has not run yet",)


def test_local_judge_uses_non_thinking_and_categorical_schema(monkeypatch, qwen, tmp_path):
    import json
    from sql_agent_rl.sft.data.components import local_judge
    from sql_agent_rl.sft.data.quality import judge
    from sql_agent_rl.utils.progress import Progress, current

    calls = []
    def backend(endpoint, model, sampling, stop_token_ids):
        assert sampling["temperature"] == 0 and stop_token_ids == (qwen.chat_eos_token_id(),)
        def generate(ids, limit, timeout):
            prompt = qwen.decode(ids)
            assert "</think>" in prompt and "Audit this Text-to-SQL trajectory" in prompt
            schema = sampling["structured_outputs"]["json"]
            assert schema["required"] == ["labels"]
            assert schema["properties"]["labels"]["minItems"] == 1
            assert schema["properties"]["labels"]["maxItems"] == 1
            assert "ungrounded" in schema["properties"]["labels"]["items"]["enum"]
            calls.append(limit)
            result = {"labels": ["ok"]}
            return qwen.encode(json.dumps(result) + "<|im_end|>")
        return generate
    monkeypatch.setattr(local_judge, "VLLMCompletions", backend)
    model = local_judge.QwenJudge(qwen, "http://127.0.0.1:8000/v1/completions", "Qwen", 16384)
    progress = Progress("quality", 1, 1, tmp_path, max_requests=0)
    token = current.set(progress)
    try:
        result = judge(model, [{"role": "assistant", "content": "test"}], source="gold_assisted")
        assert result.passed
    finally:
        current.reset(token)
    assert calls == [1024] and progress.requests == 0
    assert progress.summary()["local_judge"]["requests"] == 1


@pytest.mark.parametrize("labels,passed,masks", [
    (["ok", "ok"], True, ()),
    (["wrong_action", "ok"], True, (0,)),
    (["severe_repeat", "ok"], True, (0,)),
    (["ungrounded", "ok"], False, ()),
    (["leakage", "ok"], False, ()),
    (["ok", "misaligned"], False, ()),
    (["ok", "wrong_action"], False, ()),
    (["ok", "unverified_final"], False, ()),
])
def test_local_step_judge_derives_decision_and_never_masks_final(labels, passed, masks):
    class Chat:
        step_only = True
        initial_max_tokens = 1024
        def complete(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            assert data["step_count"] == 2
            assert "SECRET" not in messages[-1]["content"]
            return {"content": json.dumps({"labels": labels}), "finish_reason": "stop"}
    for source in ("gold_assisted", "self"):
        result = judge(Chat(), [{"role": "assistant"}, {"role": "assistant"}],
                       source=source, gold_sql="SECRET")
        assert result.passed is passed and result.masked_steps == masks
        assert result.evidence == tuple(f"step {i}: {v}" for i, v in enumerate(labels) if v != "ok")


@pytest.mark.parametrize("value", [{"labels": ["ok"]}, {"labels": ["ok", "unknown"]},
                                  {"labels": ["ok", "ok"], "pass": True}])
def test_local_step_judge_rejects_invalid_coverage_without_repeating(value):
    calls = []
    class Chat:
        step_only = True
        initial_max_tokens = 1024
        def complete(self, messages, **kwargs):
            calls.append(1)
            return {"content": json.dumps(value), "finish_reason": "stop"}
    with pytest.raises(ProviderError, match="judge_invalid_output"):
        judge(Chat(), [{"role": "assistant"}, {"role": "assistant"}], source="gold_assisted")
    assert calls == [1]

def test_quality_cli_defaults_to_qwen(monkeypatch):
    import sys
    from sql_agent_rl.sft.data import quality

    # Intercept parsing/building without loading data, GPU or API credentials.
    parsed = []
    monkeypatch.setattr(quality, "build", lambda args: parsed.append(args) or {})
    from sql_agent_rl.sft.data.components import common
    monkeypatch.setattr(common, "add_input_args", lambda parser: None)
    for flags, expected in (([], "qwen"), (["--judge-backend", "deepseek"], "deepseek")):
        monkeypatch.setattr(sys, "argv", ["quality", "--teacher-run", "teacher", "--reconstruction-run", "reconstruction", *flags])
        quality.main()
        assert parsed[-1].judge_backend == expected


def test_quality_build_defaults_to_local_validation(monkeypatch):
    from types import SimpleNamespace
    from sql_agent_rl.sft.data import quality
    from sql_agent_rl.sft.data.components import common

    class ReachedLocalValidation(Exception):
        pass

    def local(args):
        raise ReachedLocalValidation

    def paid(args):
        pytest.fail("default Quality must not enter paid validation")

    monkeypatch.setattr(common, "validate_task_concurrency", local)
    monkeypatch.setattr(common, "validate_paid_stage", paid)
    with pytest.raises(ReachedLocalValidation):
        quality.build(SimpleNamespace())


def test_local_judge_context_fallback_keeps_causal_observations():
    class Chat:
        step_only = True
        initial_max_tokens = 1024
        def complete(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            if "target_step" not in data:
                raise ProviderError("judge_context_budget_exhausted")
            target = data["target_step"]
            assert data["step_count"] == 1
            earlier = [m for m in data["messages"] if m["role"] == "assistant" and m["step"] < target]
            assert all("reasoning_content" not in m for m in earlier)
            assert all(m.get("step", -1) <= target for m in data["messages"])
            assert all(m.get("observation_after_step", -1) <= target for m in data["messages"])
            if target == 1:
                assert any(m.get("content") == {"rows": [[1]]} for m in data["messages"])
            return {"content": json.dumps({"labels": ["wrong_action" if target == 0 else "ok"]}),
                    "finish_reason": "stop"}
    trace = [{"role": "user", "content": "IDs"},
             {"role": "assistant", "reasoning_content": "prior thought"},
             {"role": "tool", "content": '{"rows":[[1]]}'},
             {"role": "assistant", "reasoning_content": "submit"}]
    result = judge(Chat(), trace, source="self")
    assert result.passed and result.masked_steps == (0,)


def test_local_judge_unreviewable_context_is_not_retryable():
    class Chat:
        step_only = True
        initial_max_tokens = 1024
        def complete(self, messages, **kwargs):
            raise ProviderError("judge_context_budget_exhausted")
    result = judge(Chat(), [{"role": "assistant"}], source="self")
    assert not result.passed and result.reason == "judge_context_unreviewable"



def test_local_judge_truncated_full_review_uses_step_fallback():
    class Chat:
        step_only = True
        initial_max_tokens = 1024
        def complete(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            if "target_step" not in data:
                return {"content": "", "finish_reason": "length"}
            return {"content": '{"labels":["ok"]}', "finish_reason": "stop"}
    result = judge(Chat(), [{"role": "assistant"}, {"role": "assistant"}], source="self")
    assert result.passed and not result.masked_steps
