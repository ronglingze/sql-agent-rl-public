"""DeepSeek Chat Completions via the official OpenAI Python SDK."""
import json
import os
import time
from threading import Lock

from .progress import current


class ProviderError(RuntimeError):
    """Safe provider error code, never a raw response or authorization header."""


class DeepSeekChat:
    model = "deepseek-flash"
    endpoint = "https://api.deepseek.com"

    def __init__(self, *, http_client=None, reasoning_effort="high"):
        if reasoning_effort not in {"off", "low", "high", "max"}:
            raise ValueError("reasoning effort must be off, low, high or max")
        self.reasoning_effort = reasoning_effort
        self._http_client = http_client
        self._client = None
        self._lock = Lock()

    def _sdk(self, key):
        import httpx
        from openai import OpenAI

        with self._lock:
            if self._client is None:
                # The application owns retries so every wire attempt has a budget slot.
                self._client = OpenAI(
                    api_key=key, base_url=self.endpoint, max_retries=0,
                    http_client=self._http_client or httpx.Client(follow_redirects=False),
                )
            elif self._client.api_key != key:
                raise ProviderError("deepseek_api_key_changed")
            return self._client

    def complete(self, messages, *, max_tokens, tools=None, deadline=None, json_output=False):
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ProviderError("missing_deepseek_api_key")
        try:
            from openai import APIConnectionError, APIStatusError
            client = self._sdk(key)
        except ImportError:
            raise ProviderError("deepseek_sdk_missing") from None

        thinking = self.reasoning_effort != "off"
        options = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "stream": False, "extra_body": {"thinking": {
                       "type": "enabled" if thinking else "disabled"}}}
        if thinking:
            options["reasoning_effort"] = self.reasoning_effort
        if tools is not None:
            options["tools"] = tools
        if json_output:
            options["response_format"] = {"type": "json_object"}

        for attempt in range(3):
            timeout = 120 if deadline is None else min(120, deadline - time.monotonic())
            if timeout <= 0:
                raise ProviderError("deepseek_deadline")
            progress = current.get()
            if progress and not progress.begin_request():
                raise ProviderError("deepseek_request_limit")
            started = time.monotonic()
            usage, raw = {}, None
            try:
                # Use the SDK's raw response: preserve provider-specific fields unchanged.
                response = client.chat.completions.with_raw_response.create(
                    **options, timeout=timeout)
                raw = response.http_response.content
                body = json.loads(raw)
                if isinstance(body.get("usage"), dict):
                    usage = body["usage"]
                choice, = body["choices"]
                message = choice["message"]
                if not isinstance(message, dict):
                    raise ValueError("bad message")
                return message | {"finish_reason": choice.get("finish_reason")}
            except APIStatusError as exc:
                code = f"deepseek_http_{exc.status_code}"
                if progress and progress.diagnostics:
                    progress.diagnose("http_error", code=code, raw=exc.response.text[:16384])
                if exc.status_code != 429 and exc.status_code < 500:
                    raise ProviderError(code) from None
            except APIConnectionError:
                code = "deepseek_network_error"
                if progress:
                    progress.diagnose("network_error", code=code)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                code = "deepseek_response_schema"
                if progress:
                    progress.diagnose("response_schema", exception=type(exc).__name__,
                                      raw=raw.decode(errors="replace") if raw is not None else None)
                raise ProviderError(code) from None
            finally:
                if progress:
                    progress.end_request(usage, time.monotonic() - started)
            if attempt < 2:
                delay = 2**attempt
                if deadline is not None and time.monotonic() + delay >= deadline:
                    break
                time.sleep(delay)
        raise ProviderError(code)

