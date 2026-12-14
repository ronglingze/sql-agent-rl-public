import io
import json

import pytest

from sql_agent_rl.environment.agent import GenerationError
from sql_agent_rl.environment.bird import Question, Task
from sql_agent_rl.environment.tools import Environment
from sql_agent_rl.evaluation import Evaluator, VLLMCompletions, common_scored_ex
from helpers import CharacterTemplate, answer, script


@pytest.mark.mock
@pytest.mark.integration
def test_batch_saves_scored_and_missing_with_complete_trajectory(school, settings, tmp_path):
    template = CharacterTemplate()
    environment = Environment(school, settings)
    evaluator = Evaluator(environment, template)
    tasks = [Task(Question("a", "school", "List ids.", ""), "SELECT id FROM pupils"),
             Task(Question("b", "school", "List ids.", ""), "SELECT invalid_gold FROM pupils")]
    generate = script(template, [answer("submit_sql", "sql", "SELECT id FROM pupils")] * 2)
    summary = evaluator.evaluate_batch(tasks, generate, tmp_path / "out")
    assert summary["coverage"] == 0.5 and summary["ex_on_scored"] == 1.0
    first, second = [json.loads(line) for line in (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()]
    assert first["reward"] == 1 and first["execution"]["rows"] == [[1], [2], [3], [4]]
    assert first["tokens"]["assistant"] == first["trajectory"]["steps"][0]["end"]
    assert second["reward"] is None and second["reason"].startswith("invalid_reference:")
    assert "invalid_gold" not in json.dumps(second["trajectory"])
    assert (tmp_path / "out" / "summary.json").exists()


def test_common_scored_metrics():
    assert common_scored_ex([{"a": 1, "b": None, "c": 0}, {"a": 0, "d": 1, "c": 0}]) == {
        "count": 2, "ex": [0.5, 0.0],
    }


@pytest.mark.mock
def test_vllm_completion_sends_token_ids_and_reads_model_ids(monkeypatch, settings):
    from sql_agent_rl import evaluation

    def response(request, timeout):
        request_payload = json.loads(request.data)
        assert timeout == 10 and request_payload["prompt"] == [1, 2]
        assert request_payload["return_token_ids"] is True
        assert request_payload["stop_token_ids"] == [248046]
        assert request_payload["add_special_tokens"] is False
        assert request_payload["max_tokens"] == 8
        assert request_payload["temperature"] == 0 and request_payload["seed"] == 42
        return io.BytesIO(b'{"choices":[{"prompt_token_ids":[1,2],"token_ids":[3,4]}]}')

    monkeypatch.setattr(evaluation, "urlopen", response)
    assert VLLMCompletions("http://localhost/v1/completions", "model", settings["evaluation"], (248046,))(
        [1, 2], 8, 10,
    ) == [3, 4]


@pytest.mark.mock
@pytest.mark.parametrize(("echo", "error"), [
    (None, "server_missing_prompt_token_ids"),
    ([1, 2, 3], "server_prompt_differs"),
])
def test_vllm_requires_exact_prompt_ids(monkeypatch, echo, error):
    from sql_agent_rl import evaluation

    def response(request, timeout):
        choice = {"token_ids": [5]}
        if echo is not None:
            choice["prompt_token_ids"] = echo
        return io.BytesIO(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(evaluation, "urlopen", response)
    backend = VLLMCompletions("http://localhost/v1/completions", "model", {})
    with pytest.raises(GenerationError, match=error):
        backend([1, 2], 8, 10)


@pytest.mark.mock
def test_mock_vllm_ignores_proxies_redirects_and_authorization(monkeypatch):
    from types import SimpleNamespace
    from sql_agent_rl import evaluation

    monkeypatch.setenv("SQL_AGENT_API_KEY", "fixture-never-send")

    def open_fixture(request, timeout):
        assert request.get_header("Authorization") is None
        return io.BytesIO(b'{"choices":[{"prompt_token_ids":[1],"token_ids":[2]}]}')

    def opener(proxy, redirect):
        assert proxy.proxies == {}
        assert redirect.redirect_request() is None
        return SimpleNamespace(open=open_fixture)

    monkeypatch.setattr(evaluation, "build_opener", opener)
    assert VLLMCompletions("http://127.0.0.1/v1/completions", "fixture", {}, mock_transport=True)(
        [1], 8, 10,
    ) == [2]
