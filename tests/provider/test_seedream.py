"""Tests for the Seedream reference-image provider."""

from __future__ import annotations

import asyncio
import base64
import json
import urllib.error
from collections.abc import Callable
from io import BytesIO

import pytest
from PIL import Image

from provider import seedream
from provider.retry import (
    CircuitBreakerPolicy,
    ProviderTransportExhaustedError,
    TransportRetryPolicy,
)


class _FakeHTTPResponse:
    """Minimal context-managed urllib response."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


def _png_bytes() -> bytes:
    """Return a small RGB PNG payload."""

    output = BytesIO()
    Image.new("RGB", (3, 2), color=(12, 34, 56)).save(output, format="PNG")
    return output.getvalue()


def _b64_response() -> bytes:
    """Return one Seedream b64_json response payload."""

    return json.dumps(
        {
            "data": [
                {
                    "b64_json": base64.b64encode(_png_bytes()).decode("ascii"),
                }
            ]
        }
    ).encode("utf-8")


def test_invoke_seedream_posts_prompt_and_reference_images(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Send ordered reference images through the Seedream image field."""

    image_path = tmp_path / "reference.png"
    image_path.write_bytes(_png_bytes())
    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(_b64_response())

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)

    image = seedream.invoke_seedream(
        "render the requested viewpoint",
        image_sources=[image_path, "https://example.invalid/guide.png"],
        config=seedream.SeedreamConfig(
            api_key="test-key",
            base_url="https://ark.example/api/v3",
            model="seedream-test",
            extra_body={"watermark": False},
        ),
        timeout=12,
    )

    assert image.size == (3, 2)
    assert captured["url"] == "https://ark.example/api/v3/images/generations"
    assert captured["timeout"] == 12
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    payload = captured["payload"]
    assert payload["model"] == "seedream-test"
    assert payload["prompt"] == "render the requested viewpoint"
    assert payload["image"][0].startswith("data:image/png;base64,")
    assert payload["image"][1] == "https://example.invalid/guide.png"
    assert payload["watermark"] is False


def test_invoke_seedream_async_delegates_to_sync_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the async facade behavior equivalent to the sync path."""

    monkeypatch.setattr(
        seedream.urllib.request,
        "urlopen",
        lambda request, timeout: _FakeHTTPResponse(_b64_response()),
    )

    image = asyncio.run(
        seedream.invoke_seedream_async(
            "render",
            config=seedream.SeedreamConfig(api_key="test-key"),
        )
    )

    assert image.size == (3, 2)


def test_invoke_seedream_async_respects_configured_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound concurrent image calls independently from pipeline batch size."""

    active = 0
    peak = 0

    def fake_execute(prepared, *, timeout):
        del prepared, timeout
        return json.loads(_b64_response()), None

    monkeypatch.setattr(seedream, "_execute_seedream_request", fake_execute)

    async def counted_to_thread(
        function: Callable[..., object],
        *args: object,
        **kwargs: object,
    ) -> object:
        """Expose overlap without relying on the sandbox thread executor."""

        nonlocal active, peak
        if function is not fake_execute:
            return function(*args, **kwargs)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        result = function(*args, **kwargs)
        active -= 1
        return result

    monkeypatch.setattr(seedream.asyncio, "to_thread", counted_to_thread)
    config = seedream.SeedreamConfig(
        api_key="test-key",
        max_concurrency=2,
    )

    async def invoke_all() -> None:
        await asyncio.gather(
            *(
                seedream.invoke_seedream_async(f"render {index}", config=config)
                for index in range(5)
            )
        )

    asyncio.run(invoke_all())

    assert peak == 2


def test_seedream_retries_transient_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry 5xx responses but keep one logical generation call."""

    outcomes: list[object] = [
        urllib.error.HTTPError(
            "https://ark.example/images/generations",
            502,
            "Bad Gateway",
            {},
            BytesIO(b'{"error":"temporary"}'),
        ),
        _FakeHTTPResponse(_b64_response()),
    ]

    def fake_urlopen(request, timeout):
        del request, timeout
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    config = seedream.SeedreamConfig(
        api_key="test-key",
        transport=seedream.SeedreamTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            )
        ),
    )

    image = seedream.invoke_seedream("render", config=config)

    assert image.size == (3, 2)
    assert outcomes == []


def test_seedream_does_not_retry_deterministic_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface invalid requests immediately instead of replaying generation."""

    calls = 0

    def fake_urlopen(request, timeout):
        nonlocal calls
        del request, timeout
        calls += 1
        raise urllib.error.HTTPError(
            "https://ark.example/images/generations",
            400,
            "Bad Request",
            {},
            BytesIO(b'{"error":"invalid"}'),
        )

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(seedream.SeedreamTransportError, match="HTTP 400"):
        seedream.invoke_seedream(
            "render",
            config=seedream.SeedreamConfig(api_key="test-key"),
        )

    assert calls == 1


def test_seedream_raises_typed_error_after_transport_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return a typed terminal failure after all transient retries fail."""

    calls = 0

    def fake_urlopen(request, timeout):
        nonlocal calls
        del request, timeout
        calls += 1
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    config = seedream.SeedreamConfig(
        api_key="test-key",
        transport=seedream.SeedreamTransportConfig(
            retry=TransportRetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
                jitter_ratio=0.0,
            )
        ),
    )

    with pytest.raises(ProviderTransportExhaustedError) as captured:
        seedream.invoke_seedream("render", config=config)

    assert captured.value.provider == "seedream"
    assert captured.value.attempts == 2
    assert calls == 2


def test_seedream_circuit_recovers_second_exhausted_logical_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry the triggering generation after one endpoint-local cooldown."""

    outcomes: list[object] = [
        urllib.error.URLError("first outage"),
        urllib.error.URLError("second outage"),
        _FakeHTTPResponse(_b64_response()),
    ]

    def fake_urlopen(request, timeout):
        del request, timeout
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    config = seedream.SeedreamConfig(
        api_key="test-key",
        transport=seedream.SeedreamTransportConfig(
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
        seedream.invoke_seedream("first", config=config)
    image = seedream.invoke_seedream("second", config=config)

    assert image.size == (3, 2)
    assert outcomes == []


def test_seedream_reference_budget_fails_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject excessive references before opening the Seedream endpoint."""

    called = False

    def fake_urlopen(request, timeout):
        nonlocal called
        del request, timeout
        called = True
        return _FakeHTTPResponse(_b64_response())

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    config = seedream.SeedreamConfig(
        api_key="test-key",
        transport=seedream.SeedreamTransportConfig(max_reference_images=1),
    )

    with pytest.raises(seedream.SeedreamRequestBudgetError, match="image count"):
        seedream.invoke_seedream(
            "render",
            image_sources=[
                "https://example.invalid/1.png",
                "https://example.invalid/2.png",
            ],
            config=config,
        )

    assert called is False


def test_invoke_seedream_decodes_url_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Download URL response images when response_format returns URLs."""

    calls: list[str] = []

    def fake_urlopen(request_or_url, timeout):
        if isinstance(request_or_url, str):
            calls.append(request_or_url)
            return _FakeHTTPResponse(_png_bytes())
        return _FakeHTTPResponse(
            json.dumps({"data": [{"url": "https://example.invalid/out.png"}]}).encode(
                "utf-8"
            )
        )

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)

    image = seedream.invoke_seedream(
        "render",
        config=seedream.SeedreamConfig(api_key="test-key"),
    )

    assert image.size == (3, 2)
    assert calls == ["https://example.invalid/out.png"]


def test_seedream_result_image_download_retries_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry the result URL without repeating the image-generation request."""

    calls = 0

    def fake_urlopen(request_or_url: str, timeout: int) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.URLError("temporary disconnect")
        return _FakeHTTPResponse(_png_bytes())

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    image = seedream._image_from_result(
        {"data": [{"url": "https://example.invalid/out.png"}]},
        timeout=1,
        retry_policy=TransportRetryPolicy(
            max_attempts=2,
            initial_delay_seconds=0.0,
        ),
    )

    assert image.size == (3, 2)
    assert calls == 2


def test_seedream_result_image_network_exhaustion_is_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep result URL network outages under the run-level provider guard."""

    def fake_urlopen(request_or_url: str, timeout: int) -> _FakeHTTPResponse:
        raise urllib.error.URLError("temporary disconnect")

    monkeypatch.setattr(seedream.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ProviderTransportExhaustedError) as captured:
        seedream._image_from_result(
            {"data": [{"url": "https://example.invalid/out.png"}]},
            timeout=1,
            retry_policy=TransportRetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.0,
            ),
        )

    assert captured.value.operation == "images.generations.download"
    assert captured.value.attempts == 2


def test_invoke_seedream_rejects_empty_prompt() -> None:
    """Fail before sending an invalid provider request."""

    with pytest.raises(ValueError, match="prompt must not be empty"):
        seedream.invoke_seedream(
            "",
            config=seedream.SeedreamConfig(api_key="test-key"),
        )


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"data": []},
        {"data": [{}]},
    ],
)
def test_seedream_response_requires_image_payload(result: dict[str, object]) -> None:
    """Reject successful-looking responses that contain no image payload."""

    with pytest.raises(RuntimeError):
        seedream._image_from_result(result, timeout=1)


def test_normalize_image_source_rejects_missing_local_file() -> None:
    """Do not silently pass bad local paths into remote requests."""

    with pytest.raises(FileNotFoundError):
        seedream.normalize_image_source("/missing/reference.png")
