"""Token-preserving completion requests shared with data generation."""

import json
import os
from dataclasses import dataclass
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request

from ..environment.agent import GenerationError


class _NoFixtureRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class VLLMCompletions:
    """Use the pinned vLLM completion API with an already-rendered token prompt."""

    endpoint: str
    model: str
    sampling: dict
    stop_token_ids: tuple[int, ...] = ()
    mock_transport: bool = False

    def __call__(self, prompt_ids, max_new_tokens, timeout):
        from . import build_opener, urlopen

        payload = {
            **self.sampling, "model": self.model, "prompt": prompt_ids, "n": 1, "stream": False,
            "max_tokens": max_new_tokens, "return_token_ids": True, "add_special_tokens": False,
        }
        if self.stop_token_ids:
            payload["stop_token_ids"] = list(self.stop_token_ids)
        headers = {"Content-Type": "application/json"}
        if self.mock_transport:
            open_response = build_opener(ProxyHandler({}), _NoFixtureRedirects()).open
        else:
            open_response = urlopen
            if key := os.environ.get("SQL_AGENT_API_KEY"):
                headers["Authorization"] = f"Bearer {key}"
        request = Request(self.endpoint, json.dumps(payload).encode(), headers)
        try:
            with open_response(request, timeout=timeout) as response:
                choice, = json.load(response)["choices"]
            if choice.get("prompt_token_ids") is None:
                raise GenerationError("server_missing_prompt_token_ids")
            if choice["prompt_token_ids"] != prompt_ids:
                raise GenerationError("server_prompt_differs")
            if choice.get("token_ids") is None:
                raise GenerationError("server_missing_token_ids")
            if not isinstance(choice["token_ids"], list) or not choice["token_ids"]:
                raise GenerationError("server_empty_or_invalid_token_ids")
            return choice["token_ids"]
        except (OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
            raise GenerationError("vllm_completion_failed") from exc
