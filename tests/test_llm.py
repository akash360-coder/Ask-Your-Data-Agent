"""Tests for provider selection and Gemini retry behavior."""

from types import SimpleNamespace

import pytest
from google import genai
from google.genai import errors

from agent import llm


def test_provider_defaults_to_gemini(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(llm, "_complete_gemini", lambda system, messages: "gemini")
    monkeypatch.setattr(
        llm, "_complete_anthropic", lambda system, messages: "anthropic"
    )

    assert llm._complete("system", []) == "gemini"


def test_anthropic_provider_is_selected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(llm, "_complete_gemini", lambda system, messages: "gemini")
    monkeypatch.setattr(
        llm, "_complete_anthropic", lambda system, messages: "anthropic"
    )

    assert llm._complete("system", []) == "anthropic"


@pytest.mark.parametrize(
    ("provider", "key_name"),
    [
        ("gemini", "GEMINI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ],
)
def test_missing_provider_key_names_required_setting(
    monkeypatch: pytest.MonkeyPatch, provider: str, key_name: str
):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match=key_name):
        llm._complete("system", [])


def _rate_limit_error() -> errors.APIError:
    return errors.APIError(
        429,
        {"error": {"status": "RESOURCE_EXHAUSTED", "message": "rate limit"}},
    )


def test_gemini_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[dict[str, object]] = []
    delays: list[int] = []

    class FakeModels:
        def generate_content(self, **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            if len(calls) == 1:
                raise _rate_limit_error()
            if len(calls) == 2:
                raise errors.APIError(
                    503,
                    {"error": {"status": "UNAVAILABLE", "message": "overloaded"}},
                )
            return SimpleNamespace(text='{"refuse":true,"reason":"Done."}')

    class FakeClient:
        def __init__(self, *, api_key: str):
            assert api_key == "test-key"
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(llm.time, "sleep", delays.append)

    text = llm._complete_gemini(
        "system prompt",
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Prior answer"},
        ],
    )

    assert text == '{"refuse":true,"reason":"Done."}'
    assert delays == [2, 4]
    assert len(calls) == 3
    assert calls[-1]["model"] == "gemini-2.5-flash"
    assert calls[-1]["contents"] == [
        {"role": "user", "parts": [{"text": "Question"}]},
        {"role": "model", "parts": [{"text": "Prior answer"}]},
    ]
    config = calls[-1]["config"]
    assert config.system_instruction == "system prompt"
    assert config.response_mime_type == "application/json"
    assert config.temperature == 0


def test_gemini_retry_exhaustion_raises_busy_error(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = 0
    delays: list[int] = []

    class FakeModels:
        def generate_content(self, **_kwargs: object) -> None:
            nonlocal calls
            calls += 1
            raise _rate_limit_error()

    class FakeClient:
        def __init__(self, *, api_key: str):
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(llm.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match=llm.MODEL_BUSY_MESSAGE):
        llm._complete_gemini("system", [])

    assert calls == 4
    assert delays == [2, 4, 8]


def test_gemini_daily_quota_is_not_retried(monkeypatch: pytest.MonkeyPatch):
    calls = 0
    delays: list[int] = []

    class FakeModels:
        def generate_content(self, **_kwargs: object) -> None:
            nonlocal calls
            calls += 1
            raise errors.APIError(
                429,
                {
                    "error": {
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "PerDay quota: requests per day. Retry in 24 hours.",
                        "details": [{"retryDelay": "24h"}],
                    }
                },
            )

    class FakeClient:
        def __init__(self, *, api_key: str):
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "server-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(llm.time, "sleep", delays.append)

    with pytest.raises(
        RuntimeError,
        match=r"^DAILY_QUOTA:gemini-test retry delay: 24h",
    ):
        llm._complete_gemini("system", [])

    assert calls == 1
    assert delays == []


@pytest.mark.parametrize(
    ("code", "status", "message"),
    [
        (400, "INVALID_ARGUMENT", "API_KEY_INVALID"),
        (401, "UNAUTHENTICATED", "Invalid API key"),
        (403, "PERMISSION_DENIED", "API key is not authorized"),
    ],
)
def test_gemini_auth_errors_are_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    status: str,
    message: str,
):
    calls = 0
    delays: list[int] = []

    class FakeModels:
        def generate_content(self, **_kwargs: object) -> None:
            nonlocal calls
            calls += 1
            raise errors.APIError(
                code,
                {"error": {"status": status, "message": message}},
            )

    class FakeClient:
        def __init__(self, *, api_key: str):
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(llm.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match=r"^AUTH_ERROR:"):
        llm._complete_gemini("system", [])

    assert calls == 1
    assert delays == []


def test_gemini_uses_per_request_key_without_changing_server_key(
    monkeypatch: pytest.MonkeyPatch,
):
    observed_keys: list[str] = []

    class FakeModels:
        def generate_content(self, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(text="response")

    class FakeClient:
        def __init__(self, *, api_key: str):
            observed_keys.append(api_key)
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "server-key")
    monkeypatch.setattr(genai, "Client", FakeClient)

    assert llm._complete_gemini("system", [], api_key="session-key") == "response"
    assert observed_keys == ["session-key"]
    assert llm.os.environ["GEMINI_API_KEY"] == "server-key"
