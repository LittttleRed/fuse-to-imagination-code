"""Tests for OpenAI-compatible VLM JSON facades."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, BadRequestError

from provider import vlm
from provider.retry import (
    CircuitBreakerPolicy,
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
    TransportRetryPolicy,
)


class _FakeCompletions:
    """Record one chat-completion request and return a configured response."""

    def __init__(self, response: object) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """Return the configured response after recording request arguments."""

        self.calls.append(kwargs)
        return self._response


class _FakeChat:
    """Expose the chat-completions resource expected by the provider."""

    def __init__(self, response: object) -> None:
        self.completions = _FakeCompletions(response)


class _FakeClient:
    """Expose the chat resource expected by the provider."""

    def __init__(self, response: object) -> None:
        self.chat = _FakeChat(response)


class _FakeAsyncCompletions:
    """Record one asynchronous chat-completion request."""

    def __init__(self, response: object) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        """Return the configured response after recording request arguments."""

        self.calls.append(kwargs)
        return self._response


class _FakeAsyncChat:
    """Expose the asynchronous chat-completions resource."""

    def __init__(self, response: object) -> None:
        self.completions = _FakeAsyncCompletions(response)


class _FakeAsyncClient:
    """Expose the asynchronous chat resource expected by the provider."""

    def __init__(self, response: object) -> None:
        self.chat = _FakeAsyncChat(response)


class _SequenceCompletions:
    """Return or raise one configured outcome per synchronous request."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = outcomes
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """Consume the next outcome after recording the request."""

        self.calls.append(kwargs)
        outcome = self._outcomes[len(self.calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _SequenceClient:
    """Expose sequence-backed synchronous chat completions."""

    def __init__(self, outcomes: list[object]) -> None:
        self.chat = SimpleNamespace(completions=_SequenceCompletions(outcomes))


class _SequenceAsyncCompletions:
    """Return or raise one configured outcome per asynchronous request."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = outcomes
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        """Consume the next outcome after recording the request."""

        self.calls.append(kwargs)
        outcome = self._outcomes[len(self.calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _SequenceAsyncClient:
    """Expose sequence-backed asynchronous chat completions."""

    def __init__(self, outcomes: list[object]) -> None:
        self.chat = SimpleNamespace(completions=_SequenceAsyncCompletions(outcomes))


def _response(content: str) -> object:
    """Build a minimal OpenAI-style chat response."""

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ]
    )


def _response_with_usage(content: str) -> object:
    """Build a response with standard OpenAI token and cache accounting."""

    response = _response(content)
    response.usage = SimpleNamespace(
        prompt_tokens=123,
        completion_tokens=17,
        total_tokens=140,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=96,
            cache_write_tokens=27,
        ),
    )
    return response


def _bad_request(message: str) -> BadRequestError:
    """Build one OpenAI error with the nested body returned by DashScope."""

    body = {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "code": "invalid_parameter_error",
        }
    }
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(
        400,
        request=request,
        content=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    return BadRequestError("Error code: 400", response=response, body=body)


def _request_prompt_cache_breakpoint_count(request: dict[str, object]) -> int:
    """Count explicit cache boundaries in one captured SDK request."""

    messages = request.get("messages")
    if not isinstance(messages, list):
        return 0
    return sum(
        isinstance(part, dict) and "prompt_cache_breakpoint" in part
        for message in messages
        if isinstance(message, dict)
        for part in (
            message.get("content") if isinstance(message.get("content"), list) else ()
        )
    )


def _qwen_json_generation_error() -> BadRequestError:
    """Build the retryable Qwen JSON-mode generation failure."""

    return _bad_request(
        "<400> InternalError.Algo.InvalidParameter: Model output became abnormal "
        "while generating a JSON response for response_format. The generation "
        "was aborted because the partial output may be incomplete or invalid JSON."
    )


def test_invoke_vlm_json_maps_request_and_parses_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(_response('{"tool_use":{"name":"stop"}}'))
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "vlm-test")
    messages = [
        vlm.text_message("system", "return JSON"),
        vlm.multimodal_message(
            "user",
            text="choose images",
            image_urls=["https://example.invalid/1.png"],
        ),
    ]

    payload = vlm.invoke_vlm_json(messages, temperature=0.2)

    assert payload == {"tool_use": {"name": "stop"}}
    assert client.chat.completions.calls == [
        {
            "model": "vlm-test",
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
    ]


def test_invoke_vlm_json_async_maps_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeAsyncClient(_response('{"ok":true}'))
    monkeypatch.setattr(vlm, "_async_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "vlm-test")
    messages = [vlm.text_message("user", "return JSON")]

    payload = asyncio.run(
        vlm.invoke_vlm_json_async(messages, request_timeout_seconds=17.0)
    )

    assert payload == {"ok": True}
    assert client.chat.completions.calls == [
        {
            "model": "vlm-test",
            "messages": messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "timeout": 17.0,
        }
    ]


def test_openai_prompt_cache_marks_messages_and_request_options() -> None:
    """Build explicit cache boundaries without changing message text."""

    system = vlm.text_message(
        "system",
        "stable instructions",
        prompt_cache_breakpoint=True,
    )
    user = vlm.multimodal_message(
        "user",
        text="inspect images",
        image_urls=["https://example.invalid/1.png"],
        prompt_cache_breakpoint=True,
    )

    assert system == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "stable instructions",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        ],
    }
    user_content = user["content"]
    assert isinstance(user_content, list)
    assert user_content[-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert vlm.vlm_json_request_options(
        "gpt-6.1-sol",
        prompt_cache=True,
        prompt_cache_key="usr_stable_record",
    ) == {
        "response_format": {"type": "json_object"},
        "prompt_cache_key": "usr_stable_record",
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
    }


def test_prompt_cache_key_is_stable_and_scope_isolated() -> None:
    """Build opaque keys that remain stable within one logical conversation."""

    first = vlm.build_prompt_cache_key("write_interleave_reasoning", "record-1")

    assert first == vlm.build_prompt_cache_key(
        "write_interleave_reasoning",
        "record-1",
    )
    assert first != vlm.build_prompt_cache_key(
        "target_view_planner",
        "record-1",
    )
    assert first != vlm.build_prompt_cache_key(
        "write_interleave_reasoning",
        "record-2",
    )
    assert first.startswith("usr_")
    assert "record-1" not in first


def test_invoke_vlm_json_async_forwards_prompt_cache_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send the explicit cache policy through Chat Completions unchanged."""

    client = _FakeAsyncClient(_response('{"ok":true}'))
    monkeypatch.setattr(vlm, "_async_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "gpt-6.1-sol")

    payload = asyncio.run(
        vlm.invoke_vlm_json_async(
            [vlm.text_message("user", "return JSON")],
            prompt_cache=True,
            prompt_cache_key="usr_stable_record",
        )
    )

    assert payload == {"ok": True}
    assert client.chat.completions.calls[0]["prompt_cache_options"] == {
        "mode": "explicit",
        "ttl": "30m",
    }
    assert client.chat.completions.calls[0]["prompt_cache_key"] == "usr_stable_record"


def test_openai_prompt_cache_rejects_unsupported_compatible_model() -> None:
    """Do not leak OpenAI-only request fields to Qwen-compatible endpoints."""

    with pytest.raises(ValueError, match="GPT-5.6 or GPT-6"):
        vlm.vlm_json_request_options("qwen3.8-max", prompt_cache=True)


@pytest.mark.parametrize(
    "rejected_field",
    ("prompt_cache_options", "prompt_cache_breakpoint"),
)
def test_explicit_prompt_cache_falls_back_once_for_unsupported_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    rejected_field: str,
) -> None:
    """Retry without extensions and remember the endpoint's negative capability."""

    client = _SequenceAsyncClient(
        [
            _bad_request(f"{rejected_field} is not supported on this model"),
            _response('{"first":true}'),
            _response('{"second":true}'),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(vlm, "_async_client_for_config", lambda config: client)
    monkeypatch.setattr(
        vlm,
        "emit_provider_event",
        lambda event, **fields: events.append((event, fields)),
    )
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://cache-unsupported.example/v1",
        model="gpt-6.1-sol",
    )
    messages = [
        vlm.text_message(
            "system",
            "stable prefix",
            prompt_cache_breakpoint=True,
        ),
        vlm.text_message("user", "return JSON"),
    ]
    vlm._clear_prompt_cache_capability_cache()  # noqa: SLF001

    try:
        first = asyncio.run(
            vlm.invoke_vlm_json_async(
                messages,
                config=config,
                prompt_cache=True,
                prompt_cache_key="usr_stable_record",
            )
        )
        second = asyncio.run(
            vlm.invoke_vlm_json_async(
                messages,
                config=config,
                prompt_cache=True,
                prompt_cache_key="usr_stable_record",
            )
        )
    finally:
        vlm._clear_prompt_cache_capability_cache()  # noqa: SLF001

    assert first == {"first": True}
    assert second == {"second": True}
    calls = client.chat.completions.calls
    assert calls[0]["prompt_cache_options"] == {
        "mode": "explicit",
        "ttl": "30m",
    }
    assert "prompt_cache_options" not in calls[1]
    assert "prompt_cache_options" not in calls[2]
    assert all(call["prompt_cache_key"] == "usr_stable_record" for call in calls)
    assert _request_prompt_cache_breakpoint_count(calls[0]) == 1
    assert _request_prompt_cache_breakpoint_count(calls[1]) == 0
    assert _request_prompt_cache_breakpoint_count(calls[2]) == 0
    assert sum(event == "provider_prompt_cache_fallback" for event, _ in events) == 1


def test_image_data_url_reuses_unchanged_path_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid rereading and re-encoding an immutable image within one process."""

    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"image-payload")
    reads = 0
    original_read_bytes = Path.read_bytes

    def counted_read_bytes(path: Path) -> bytes:
        nonlocal reads
        reads += 1
        return original_read_bytes(path)

    vlm._clear_image_data_url_cache()  # noqa: SLF001
    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)

    first = vlm.image_data_url(image_path, "image/png")
    second = vlm.image_data_url(image_path, "image/png")

    assert first == second
    assert first == (
        "data:image/png;base64," + base64.b64encode(b"image-payload").decode("ascii")
    )
    assert reads == 1
    vlm._clear_image_data_url_cache()  # noqa: SLF001


def test_invoke_vlm_json_retries_qwen_json_generation_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a provider-side JSON generation abort and return the next result."""

    client = _SequenceClient([_qwen_json_generation_error(), _response('{"ok":true}')])
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "qwen3.8-max")

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return JSON")],
        retry_policy=vlm.VLMJsonRetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.0,
        ),
    )

    assert payload == {"ok": True}
    assert len(client.chat.completions.calls) == 2
    assert all(
        call["extra_body"] == {"enable_thinking": False}
        for call in client.chat.completions.calls
    )


def test_invoke_vlm_json_async_exhausts_qwen_json_generation_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep exhausted provider JSON aborts scoped to the current record."""

    client = _SequenceAsyncClient([_qwen_json_generation_error() for _ in range(3)])
    monkeypatch.setattr(vlm, "_async_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "qwen3.8-max")

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            vlm.invoke_vlm_json_async(
                [vlm.text_message("user", "return JSON")],
                retry_policy=vlm.VLMJsonRetryPolicy(
                    max_attempts=3,
                    initial_delay_seconds=0.0,
                ),
            )
        )
    assert captured.value.reason_code == "response_format_generation_aborted"
    assert captured.value.attempts == 3
    assert len(client.chat.completions.calls) == 3


def test_invoke_vlm_json_sync_exhausts_qwen_json_generation_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply the same record-scoped classification in the sync facade."""

    client = _SequenceClient([_qwen_json_generation_error() for _ in range(3)])
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "qwen3.8-max")

    with pytest.raises(ProviderContentRejectedError) as captured:
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "return JSON")],
            retry_policy=vlm.VLMJsonRetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
            ),
        )

    assert captured.value.reason_code == "response_format_generation_aborted"
    assert captured.value.attempts == 3
    assert len(client.chat.completions.calls) == 3


def test_invoke_vlm_json_retries_invalid_response_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a successful response containing more than one JSON value."""

    client = _SequenceClient(
        [
            _response('{"tool_use": {"name": "stop"}} {"extra": true}'),
            _response('{"tool_use": {"name": "stop"}}'),
        ]
    )
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "vlm-test")

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return one JSON object")],
        retry_policy=vlm.VLMJsonRetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.0,
        ),
    )

    assert payload == {"tool_use": {"name": "stop"}}
    assert len(client.chat.completions.calls) == 2


def test_invoke_vlm_json_retries_non_object_json_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a valid JSON value whose top level is not an object."""

    client = _SequenceClient([_response("[]"), _response('{"ok":true}')])
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "qwen3.8-27b")

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return one JSON object")],
        retry_policy=vlm.VLMJsonRetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.0,
        ),
    )

    assert payload == {"ok": True}
    assert len(client.chat.completions.calls) == 2


def test_invoke_vlm_json_async_retries_non_object_json_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a non-object JSON value on the asynchronous pipeline path."""

    client = _SequenceAsyncClient([_response("[]"), _response('{"ok":true}')])
    monkeypatch.setattr(vlm, "_async_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "qwen3.8-27b")

    payload = asyncio.run(
        vlm.invoke_vlm_json_async(
            [vlm.text_message("user", "return one JSON object")],
            retry_policy=vlm.VLMJsonRetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
            ),
        )
    )

    assert payload == {"ok": True}
    assert len(client.chat.completions.calls) == 2


def test_invoke_vlm_json_async_exhausts_invalid_response_content_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise the final malformed response after three asynchronous attempts."""

    client = _SequenceAsyncClient([_response("not JSON") for _ in range(3)])
    monkeypatch.setattr(vlm, "_async_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "vlm-test")

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            vlm.invoke_vlm_json_async(
                [vlm.text_message("user", "return one JSON object")],
                retry_policy=vlm.VLMJsonRetryPolicy(
                    max_attempts=3,
                    initial_delay_seconds=0.0,
                ),
            )
        )

    assert captured.value.to_dict() == {
        "error_type": "ProviderContentRejectedError",
        "provider": "openai_compatible",
        "operation": "chat.completions.create",
        "attempts": 3,
        "reason_code": "invalid_json_response",
    }
    assert len(client.chat.completions.calls) == 3


def test_invoke_vlm_json_does_not_retry_other_bad_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not conceal deterministic model, media, or parameter failures."""

    client = _SequenceClient([_bad_request("The requested model is not supported")])
    monkeypatch.setattr(vlm, "_client", lambda: client)
    monkeypatch.setenv("VLM_MODEL", "bad-model")

    with pytest.raises(BadRequestError, match="Error code: 400"):
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "return JSON")],
            retry_policy=vlm.VLMJsonRetryPolicy(
                max_attempts=3,
                initial_delay_seconds=0.0,
            ),
        )

    assert len(client.chat.completions.calls) == 1


def test_vlm_json_retry_policy_serializes_complete_behavior() -> None:
    """Expose retry attempts, backoff, and error scope in build metadata."""

    assert vlm.VLMJsonRetryPolicy().to_dict() == {
        "max_attempts": 3,
        "initial_delay_seconds": 1.0,
        "backoff_multiplier": 2.0,
        "retryable_errors": [
            "response_format_generation_aborted",
            "invalid_json_response",
        ],
    }


@pytest.mark.parametrize(
    "model",
    ["qwen3.8-max", "QWEN3.8-27B", "qwen/qwen3.8-2.4t-a95b"],
)
def test_qwen_3_8_json_requests_disable_thinking(model: str) -> None:
    """Disable the default Qwen3.8 thinking mode for structured extraction."""

    assert vlm.vlm_json_request_options(model) == {
        "response_format": {"type": "json_object"},
        "extra_body": {"enable_thinking": False},
    }


def test_other_vlm_json_requests_do_not_receive_qwen_options() -> None:
    """Avoid leaking DashScope extension fields to other compatible providers."""

    assert vlm.vlm_json_request_options("gpt-5.5") == {
        "response_format": {"type": "json_object"}
    }


def test_invoke_vlm_json_allows_explicit_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(_response('{"ok":true}'))
    monkeypatch.setattr(vlm, "_client", lambda: client)

    vlm.invoke_vlm_json([vlm.text_message("user", "return JSON")], model="override")

    assert client.chat.completions.calls[0]["model"] == "override"


def test_invoke_vlm_json_accepts_explicit_provider_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind provider requests to explicit config instead of ambient env."""

    client = _FakeClient(_response('{"ok":true}'))
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return JSON")],
        config=vlm.VLMConfig(
            api_key="test-key",
            base_url="https://vlm.example/v1",
            model="vlm-configured",
        ),
    )

    assert payload == {"ok": True}
    assert client.chat.completions.calls[0]["model"] == "vlm-configured"


def test_vlm_completed_event_records_role_and_provider_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Log provider-reported input, output, total, and cached token counts."""

    client = _FakeClient(_response_with_usage('{"ok":true}'))
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    monkeypatch.setattr(
        vlm,
        "emit_provider_event",
        lambda event, **fields: events.append((event, fields)),
    )
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="annotation-model",
    )

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return JSON")],
        config=config,
        vlm_role="annotation",
    )

    assert payload == {"ok": True}
    completed = next(
        fields for event, fields in events if event == "provider_transport_completed"
    )
    assert completed["vlm_role"] == "annotation"
    assert completed["input_tokens"] == 123
    assert completed["output_tokens"] == 17
    assert completed["cached_input_tokens"] == 96
    assert completed["cached_input_tokens_reported"] is True
    assert completed["cache_write_tokens"] == 27
    assert completed["cache_write_tokens_reported"] is True
    assert completed["total_tokens"] == 140
    assert completed["usage_reported"] is True


def test_vlm_completed_event_marks_missing_usage_without_fabricating_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Make unsupported usage accounting explicit rather than logging zeros."""

    client = _FakeClient(_response('{"ok":true}'))
    events: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    monkeypatch.setattr(
        vlm,
        "emit_provider_event",
        lambda event, **fields: events.append((event, fields)),
    )
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="planner-model",
    )

    vlm.invoke_vlm_json(
        [vlm.text_message("user", "return JSON")],
        config=config,
        vlm_role="planner",
    )

    completed = next(
        fields for event, fields in events if event == "provider_transport_completed"
    )
    assert completed["vlm_role"] == "planner"
    assert completed["usage_reported"] is False
    assert completed["cached_input_tokens_reported"] is False
    assert completed["cache_write_tokens_reported"] is False
    assert "input_tokens" not in completed
    assert "output_tokens" not in completed
    assert "cached_input_tokens" not in completed
    assert "cache_write_tokens" not in completed


def test_vlm_config_excludes_api_key_from_build_metadata() -> None:
    """Build metadata must not leak provider credentials."""

    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
    )

    assert config.to_dict() == {
        "provider": "openai_compatible",
        "base_url": "https://vlm.example/v1",
        "model": "vlm-test",
        "max_concurrency": 8,
        "transport": vlm.VLMTransportConfig().to_dict(),
    }
    assert config.to_dict(redact_api_key=False)["api_key"] == "secret"


def test_explicit_async_vlm_config_reuses_transport_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep one connection pool per event loop and credential endpoint."""

    created: list[object] = []

    def client_factory(**kwargs: object) -> object:
        """Return a distinct lightweight client and capture its configuration."""

        client = SimpleNamespace(config=kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(vlm, "AsyncOpenAI", client_factory)
    first_config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="first-model",
    )
    second_config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="second-model",
    )

    async def resolve_clients() -> tuple[object, object]:
        return (
            vlm._async_client_for_config(first_config),  # noqa: SLF001
            vlm._async_client_for_config(second_config),  # noqa: SLF001
        )

    first, second = asyncio.run(resolve_clients())

    assert first is second
    assert len(created) == 1


def test_async_vlm_requests_respect_configured_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound transport calls without changing request or response payloads."""

    active = 0
    peak = 0

    class Completions:
        """Count concurrent fake transport calls."""

        async def create(self, **request: object) -> object:
            """Return valid JSON after exposing transport overlap."""

            nonlocal active, peak
            del request
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return _response('{"ok":true}')

    client = type(
        "Client",
        (),
        {"chat": type("Chat", (), {"completions": Completions()})()},
    )()

    async def immediate_to_thread(
        function: Callable[..., object],
        *args: object,
        **kwargs: object,
    ) -> object:
        """Avoid the sandbox thread executor in this transport-only test."""

        return function(*args, **kwargs)

    monkeypatch.setattr(vlm, "_async_client_for_config", lambda config: client)
    monkeypatch.setattr(vlm.asyncio, "to_thread", immediate_to_thread)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
        max_concurrency=2,
    )

    async def invoke_all() -> None:
        await asyncio.gather(
            *(
                vlm.invoke_vlm_json_async(
                    [vlm.text_message("user", f"request {index}")],
                    config=config,
                )
                for index in range(5)
            )
        )

    asyncio.run(invoke_all())

    assert peak == 2


def test_vlm_transport_retries_connection_failure_without_using_json_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry one transient HTTP failure inside one JSON-generation attempt."""

    request = httpx.Request("POST", "https://vlm.example/v1/chat/completions")
    client = _SequenceClient(
        [
            APIConnectionError(request=request),
            _response('{"ok":true}'),
        ]
    )
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
        transport=vlm.VLMTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            )
        ),
    )

    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "return JSON")],
        config=config,
        retry_policy=vlm.VLMJsonRetryPolicy(max_attempts=1),
    )

    assert payload == {"ok": True}
    assert len(client.chat.completions.calls) == 2


def test_vlm_transport_raises_typed_error_after_retry_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose retry exhaustion without leaking request content."""

    request = httpx.Request("POST", "https://vlm.example/v1/chat/completions")
    client = _SequenceClient(
        [APIConnectionError(request=request), APIConnectionError(request=request)]
    )
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
        transport=vlm.VLMTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            )
        ),
    )

    with pytest.raises(ProviderTransportExhaustedError) as captured:
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "return JSON")],
            config=config,
        )

    assert captured.value.to_dict() == {
        "error_type": "ProviderTransportExhaustedError",
        "provider": "openai_compatible",
        "operation": "chat.completions.create",
        "attempts": 2,
    }
    assert len(client.chat.completions.calls) == 2


def test_vlm_circuit_recovers_second_exhausted_logical_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cool down and probe the same VLM endpoint before the run-level guard."""

    request = httpx.Request("POST", "https://vlm.example/v1/chat/completions")
    client = _SequenceClient(
        [
            APIConnectionError(request=request),
            APIConnectionError(request=request),
            _response('{"ok":true}'),
        ]
    )
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
        transport=vlm.VLMTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=1,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            ),
            circuit_breaker=CircuitBreakerPolicy(
                failure_threshold=2,
                cooldown_seconds=0.0,
                max_recovery_attempts=2,
            ),
        ),
    )

    with pytest.raises(ProviderTransportExhaustedError):
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "first call")],
            config=config,
        )
    payload = vlm.invoke_vlm_json(
        [vlm.text_message("user", "second call")],
        config=config,
    )

    assert payload == {"ok": True}
    assert len(client.chat.completions.calls) == 3


def test_vlm_circuit_outage_streak_is_isolated_by_role_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep planner success from masking repeated writer transport failures."""

    request = httpx.Request("POST", "https://vlm.example/v1/chat/completions")
    client = _SequenceClient(
        [
            APIConnectionError(request=request),
            _response('{"planner":true}'),
            APIConnectionError(request=request),
            _response('{"writer":true}'),
        ]
    )
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="shared-model",
        transport=vlm.VLMTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=1,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            ),
            circuit_breaker=CircuitBreakerPolicy(
                failure_threshold=2,
                cooldown_seconds=0.0,
                max_recovery_attempts=1,
            ),
        ),
    )

    with pytest.raises(ProviderTransportExhaustedError):
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "first writer call")],
            config=config,
            vlm_role="write",
        )
    planner = vlm.invoke_vlm_json(
        [vlm.text_message("user", "planner call")],
        config=config,
        vlm_role="planner",
    )
    writer = vlm.invoke_vlm_json(
        [vlm.text_message("user", "second writer call")],
        config=config,
        vlm_role="write",
    )

    assert planner == {"planner": True}
    assert writer == {"writer": True}
    assert len(client.chat.completions.calls) == 4


def test_vlm_maps_explicit_data_inspection_failure_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate a record-specific provider rejection from transport outages."""

    client = _SequenceClient(
        [
            _bad_request(
                "<400> InternalError.Algo.DataInspectionFailed: request rejected"
            )
        ]
    )
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
    )

    with pytest.raises(ProviderContentRejectedError) as captured:
        vlm.invoke_vlm_json(
            [vlm.text_message("user", "return JSON")],
            config=config,
        )

    assert captured.value.to_dict() == {
        "error_type": "ProviderContentRejectedError",
        "provider": "openai_compatible",
        "operation": "chat.completions.create",
        "attempts": 1,
        "http_status": 400,
        "reason_code": "data_inspection_failed",
    }
    assert len(client.chat.completions.calls) == 1


def test_vlm_request_budget_fails_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject oversized image lists locally without opening a request."""

    client = _FakeClient(_response('{"ok":true}'))
    monkeypatch.setattr(vlm, "_client_for_config", lambda config: client)
    config = vlm.VLMConfig(
        api_key="secret",
        base_url="https://vlm.example/v1",
        model="vlm-test",
        transport=vlm.VLMTransportConfig(max_images=1),
    )
    messages = [
        vlm.multimodal_message(
            "user",
            text="inspect",
            image_urls=[
                "https://example.invalid/1.png",
                "https://example.invalid/2.png",
            ],
        )
    ]

    with pytest.raises(vlm.VLMRequestBudgetError, match="image count"):
        vlm.invoke_vlm_json(messages, config=config)

    assert client.chat.completions.calls == []


def test_role_vlm_configs_load_independent_endpoints_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep planner, annotation, and writer configurations independent."""

    monkeypatch.setattr(vlm, "load_dotenv", lambda: None)
    role_values = {
        "PLANNER_VLM_API_KEY": "planner-secret",
        "PLANNER_VLM_BASE_URL": "https://planner.example/v1",
        "PLANNER_VLM_MODEL": "planner-model",
        "HARD_CASE_PLANNER_VLM_API_KEY": "hard-planner-secret",
        "HARD_CASE_PLANNER_VLM_BASE_URL": "https://hard-planner.example/v1",
        "HARD_CASE_PLANNER_VLM_MODEL": "hard-planner-model",
        "ANNOTATION_VLM_API_KEY": "annotation-secret",
        "ANNOTATION_VLM_BASE_URL": "https://annotation.example/v1",
        "ANNOTATION_VLM_MODEL": "annotation-model",
        "WRITE_VLM_API_KEY": "write-secret",
        "WRITE_VLM_BASE_URL": "https://write.example/v1",
    }
    for name, value in role_values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("WRITE_VLM_MODEL", raising=False)

    planner = vlm.load_planner_vlm_config()
    hard_case_planner = vlm.load_hard_case_planner_vlm_config()
    annotation = vlm.load_annotation_vlm_config()
    writer = vlm.load_write_vlm_config()

    assert planner == vlm.VLMConfig(
        api_key="planner-secret",
        base_url="https://planner.example/v1",
        model="planner-model",
    )
    assert annotation == vlm.VLMConfig(
        api_key="annotation-secret",
        base_url="https://annotation.example/v1",
        model="annotation-model",
    )
    assert hard_case_planner == vlm.VLMConfig(
        api_key="hard-planner-secret",
        base_url="https://hard-planner.example/v1",
        model="hard-planner-model",
    )
    assert writer == vlm.VLMConfig(
        api_key="write-secret",
        base_url="https://write.example/v1",
        model="qwen3.8-max",
    )


def test_role_vlm_config_falls_back_only_when_role_group_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve legacy VLM variables without mixing partial role settings."""

    monkeypatch.setattr(vlm, "load_dotenv", lambda: None)
    for name in (
        "PLANNER_VLM_API_KEY",
        "PLANNER_VLM_BASE_URL",
        "PLANNER_VLM_MODEL",
        "HARD_CASE_PLANNER_VLM_API_KEY",
        "HARD_CASE_PLANNER_VLM_BASE_URL",
        "HARD_CASE_PLANNER_VLM_MODEL",
        "WRITE_VLM_API_KEY",
        "WRITE_VLM_BASE_URL",
        "WRITE_VLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLM_API_KEY", "legacy-secret")
    monkeypatch.setenv("VLM_BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("VLM_MODEL", "legacy-model")

    assert vlm.load_planner_vlm_config() == vlm.VLMConfig(
        api_key="legacy-secret",
        base_url="https://legacy.example/v1",
        model="legacy-model",
    )
    assert vlm.load_hard_case_planner_vlm_config() == vlm.VLMConfig(
        api_key="legacy-secret",
        base_url="https://legacy.example/v1",
        model="gpt-6-sol",
    )
    assert vlm.load_write_vlm_config() == vlm.VLMConfig(
        api_key="legacy-secret",
        base_url="https://legacy.example/v1",
        model="legacy-model",
    )

    monkeypatch.setenv("PLANNER_VLM_API_KEY", "planner-secret")
    with pytest.raises(RuntimeError, match="incomplete PLANNER_VLM configuration"):
        vlm.load_planner_vlm_config()


def test_write_vlm_requires_a_complete_independent_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a partially configured write role instead of mixing credentials."""

    monkeypatch.setattr(vlm, "load_dotenv", lambda: None)
    monkeypatch.setenv("WRITE_VLM_MODEL", "writer-model")
    monkeypatch.delenv("WRITE_VLM_API_KEY", raising=False)
    monkeypatch.delenv("WRITE_VLM_BASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="WRITE_VLM_API_KEY and WRITE_VLM_BASE_URL"):
        vlm.load_write_vlm_config()


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "bad role"}],
        [{"role": "user"}],
    ],
)
def test_invoke_vlm_json_rejects_invalid_messages(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
) -> None:
    monkeypatch.setattr(vlm, "_client", lambda: _FakeClient(_response("{}")))

    with pytest.raises(ValueError):
        vlm.invoke_vlm_json(messages)


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))]),
        _response("not json"),
        _response("[1,2]"),
    ],
)
def test_invoke_vlm_json_rejects_bad_responses(
    monkeypatch: pytest.MonkeyPatch,
    response: object,
) -> None:
    monkeypatch.setattr(vlm, "_client", lambda: _FakeClient(response))

    with pytest.raises(RuntimeError):
        vlm.invoke_vlm_json([vlm.text_message("user", "return JSON")], model="vlm-test")


def test_message_builders_validate_required_fields() -> None:
    with pytest.raises(ValueError):
        vlm.text_message("user", "")
    with pytest.raises(ValueError):
        vlm.multimodal_message("user", text="")
    with pytest.raises(ValueError):
        vlm.multimodal_message("user", text="x", image_urls=[""])
