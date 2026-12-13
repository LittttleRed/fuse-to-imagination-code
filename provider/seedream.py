"""Seedream image-generation client with reference-image support."""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import mimetypes
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image

from data.utils.provider_telemetry import emit_provider_event
from provider.circuit_breaker import (
    run_with_provider_circuit_breaker,
    run_with_provider_circuit_breaker_async,
)
from provider.retry import (
    CircuitBreakerPolicy,
    ProviderTransportExhaustedError,
    TransportRetryPolicy,
)


DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_MODEL = "doubao-seedream-5.0-pro"
DEFAULT_SIZE = "1280x960"
DEFAULT_RESPONSE_FORMAT = "b64_json"
DEFAULT_N = 1
DEFAULT_TIMEOUT_SECONDS = 300


class SeedreamRequestBudgetError(ValueError):
    """Report a request that exceeds deterministic local payload limits."""


class SeedreamTransportError(RuntimeError):
    """Preserve retry classification for one failed HTTP attempt."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        """Attach transport diagnostics without retaining request content."""

        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.request_id = request_id


@dataclass(frozen=True)
class SeedreamTransportConfig:
    """Retry and payload policy for Seedream generation requests."""

    retry: TransportRetryPolicy = field(default_factory=TransportRetryPolicy)
    circuit_breaker: CircuitBreakerPolicy = field(default_factory=CircuitBreakerPolicy)
    max_request_bytes: int = 96 * 1024 * 1024
    max_reference_images: int = 16

    def __post_init__(self) -> None:
        """Validate bounded transport settings."""

        if not isinstance(self.retry, TransportRetryPolicy):
            raise TypeError("retry must be TransportRetryPolicy")
        if not isinstance(self.circuit_breaker, CircuitBreakerPolicy):
            raise TypeError("circuit_breaker must be CircuitBreakerPolicy")
        for field_name in ("max_request_bytes", "max_reference_images"):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        """Return credential-free transport identity."""

        return {
            "retry": self.retry.to_dict(),
            "circuit_breaker": self.circuit_breaker.to_dict(),
            "payload_limits": {
                "max_request_bytes": self.max_request_bytes,
                "max_reference_images": self.max_reference_images,
            },
        }


@dataclass(frozen=True)
class SeedreamConfig:
    """Runtime configuration for one Seedream image-generation request."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    size: str = DEFAULT_SIZE
    response_format: str = DEFAULT_RESPONSE_FORMAT
    n: int = DEFAULT_N
    extra_body: Mapping[str, object] = field(default_factory=dict)
    max_concurrency: int = 8
    transport: SeedreamTransportConfig = field(default_factory=SeedreamTransportConfig)

    def __post_init__(self) -> None:
        """Validate request defaults."""

        if not self.api_key:
            raise ValueError("api_key must not be empty")
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.size:
            raise ValueError("size must not be empty")
        if not self.response_format:
            raise ValueError("response_format must not be empty")
        if self.n <= 0:
            raise ValueError("n must be positive")
        if type(self.max_concurrency) is not int or self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer")
        if not isinstance(self.transport, SeedreamTransportConfig):
            raise TypeError("transport must be SeedreamTransportConfig")

    def to_dict(self, *, redact_api_key: bool = True) -> dict[str, object]:
        """Return public runtime configuration metadata.

        The default form is suitable for build identity and excludes credential
        fields entirely. Non-redacted output is only for local diagnostics.
        """

        payload: dict[str, object] = {
            "base_url": self.base_url,
            "model": self.model,
            "size": self.size,
            "response_format": self.response_format,
            "n": self.n,
            "extra_body": dict(self.extra_body),
            "max_concurrency": self.max_concurrency,
            "transport": self.transport.to_dict(),
        }
        if not redact_api_key:
            payload["api_key"] = self.api_key
        return payload


def load_seedream_config() -> SeedreamConfig:
    """Load Seedream configuration from environment variables."""

    load_dotenv()
    api_key = os.environ.get("SEEDREAM_API_KEY") or os.environ.get("ARK_API_KEY")
    if not api_key:
        raise RuntimeError("missing required environment variable: SEEDREAM_API_KEY")
    return SeedreamConfig(
        api_key=api_key,
        base_url=(
            os.environ.get("SEEDREAM_BASE_URL")
            or os.environ.get("ARK_BASE_URL")
            or DEFAULT_BASE_URL
        ).rstrip("/"),
        model=os.environ.get("SEEDREAM_MODEL") or DEFAULT_MODEL,
        size=os.environ.get("SEEDREAM_SIZE") or DEFAULT_SIZE,
        response_format=(
            os.environ.get("SEEDREAM_RESPONSE_FORMAT") or DEFAULT_RESPONSE_FORMAT
        ),
        n=int(os.environ.get("SEEDREAM_N") or DEFAULT_N),
        max_concurrency=_optional_positive_env_int(
            "SEEDREAM_MAX_CONCURRENCY",
            8,
        ),
        transport=_seedream_transport_from_env(),
    )


def _optional_positive_env_int(name: str, default: int) -> int:
    """Parse one optional positive integer environment setting."""

    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


def _optional_nonnegative_env_float(name: str, default: float) -> float:
    """Parse one optional nonnegative finite environment number."""

    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a nonnegative number") from error
    if not 0.0 <= value < float("inf"):
        raise RuntimeError(f"{name} must be a nonnegative number")
    return value


def _optional_positive_env_float(name: str, default: float) -> float:
    """Parse one optional positive finite environment number."""

    value = _optional_nonnegative_env_float(name, default)
    if value <= 0.0:
        raise RuntimeError(f"{name} must be a positive number")
    return value


def _seedream_transport_from_env() -> SeedreamTransportConfig:
    """Load optional Seedream transport settings."""

    defaults = SeedreamTransportConfig()
    retry_defaults = defaults.retry
    return SeedreamTransportConfig(
        retry=TransportRetryPolicy(
            max_attempts=_optional_positive_env_int(
                "SEEDREAM_TRANSPORT_MAX_ATTEMPTS",
                retry_defaults.max_attempts,
            ),
            initial_delay_seconds=_optional_nonnegative_env_float(
                "SEEDREAM_TRANSPORT_RETRY_DELAY_SECONDS",
                retry_defaults.initial_delay_seconds,
            ),
            backoff_multiplier=_optional_positive_env_float(
                "SEEDREAM_TRANSPORT_BACKOFF_MULTIPLIER",
                retry_defaults.backoff_multiplier,
            ),
            max_delay_seconds=_optional_nonnegative_env_float(
                "SEEDREAM_TRANSPORT_MAX_DELAY_SECONDS",
                retry_defaults.max_delay_seconds,
            ),
            jitter_ratio=_optional_nonnegative_env_float(
                "SEEDREAM_TRANSPORT_JITTER_RATIO",
                retry_defaults.jitter_ratio,
            ),
        ),
        circuit_breaker=CircuitBreakerPolicy(
            failure_threshold=_optional_positive_env_int(
                "SEEDREAM_CIRCUIT_FAILURE_THRESHOLD",
                defaults.circuit_breaker.failure_threshold,
            ),
            cooldown_seconds=_optional_nonnegative_env_float(
                "SEEDREAM_CIRCUIT_COOLDOWN_SECONDS",
                defaults.circuit_breaker.cooldown_seconds,
            ),
            max_recovery_attempts=_optional_positive_env_int(
                "SEEDREAM_CIRCUIT_MAX_RECOVERY_ATTEMPTS",
                defaults.circuit_breaker.max_recovery_attempts,
            ),
        ),
        max_request_bytes=_optional_positive_env_int(
            "SEEDREAM_MAX_REQUEST_BYTES",
            defaults.max_request_bytes,
        ),
        max_reference_images=_optional_positive_env_int(
            "SEEDREAM_MAX_REFERENCE_IMAGES",
            defaults.max_reference_images,
        ),
    )


def build_images_endpoint(base_url: str) -> str:
    """Return the OpenAI-compatible images/generations endpoint."""

    parsed = urllib.parse.urlparse(base_url)
    path = parsed.path.rstrip("/")
    final_path = (
        path if path.endswith("/images/generations") else f"{path}/images/generations"
    )
    return urllib.parse.urlunparse(parsed._replace(path=final_path))


def normalize_image_source(source: str | Path) -> str:
    """Normalize one URL, data URL, or local path image source."""

    if isinstance(source, Path):
        return _local_image_to_data_url(source)
    if _is_remote_source(source):
        return source
    maybe_path = Path(source)
    if maybe_path.exists():
        return _local_image_to_data_url(maybe_path)
    raise FileNotFoundError(
        f"Image source does not exist and is not a URL/data URL: {source}"
    )


def normalize_image_sources(sources: Iterable[str | Path]) -> list[str]:
    """Normalize ordered Seedream reference images."""

    return [normalize_image_source(source) for source in sources]


@dataclass(frozen=True)
class _PreparedSeedreamRequest:
    """One immutable request body reused across transport attempts."""

    request: urllib.request.Request
    model: str
    request_bytes: int
    image_count: int


def invoke_seedream(
    prompt: str,
    *,
    image_sources: Iterable[str | Path] | None = None,
    config: SeedreamConfig | None = None,
    model: str | None = None,
    size: str | None = None,
    response_format: str | None = None,
    n: int | None = None,
    extra_body: Mapping[str, object] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> Image.Image:
    """Generate one Seedream image and return a detached PIL image."""

    final_config = config or load_seedream_config()
    result = invoke_seedream_raw(
        prompt,
        image_sources=image_sources,
        config=final_config,
        model=model,
        size=size,
        response_format=response_format,
        n=n,
        extra_body=extra_body,
        timeout=timeout,
    )
    return _image_from_result(
        result,
        timeout=timeout,
        retry_policy=final_config.transport.retry,
    )


async def invoke_seedream_async(
    prompt: str,
    *,
    image_sources: Iterable[str | Path] | None = None,
    config: SeedreamConfig | None = None,
    model: str | None = None,
    size: str | None = None,
    response_format: str | None = None,
    n: int | None = None,
    extra_body: Mapping[str, object] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> Image.Image:
    """Generate asynchronously while releasing provider capacity during backoff."""

    final_config = config or load_seedream_config()
    prepared = await asyncio.to_thread(
        _prepare_seedream_request,
        prompt,
        image_sources=image_sources,
        config=final_config,
        model=model,
        size=size,
        response_format=response_format,
        n=n,
        extra_body=extra_body,
    )
    logical_call_id = uuid.uuid4().hex
    policy = final_config.transport.retry
    semaphore = _seedream_concurrency_semaphore(final_config, model)
    result = await run_with_provider_circuit_breaker_async(
        partial(
            _invoke_seedream_transport_async,
            prepared,
            logical_call_id=logical_call_id,
            policy=policy,
            semaphore=semaphore,
            timeout=timeout,
        ),
        provider="seedream",
        endpoint=final_config.base_url,
        operation="images.generations.create",
        policy=final_config.transport.circuit_breaker,
    )
    return await asyncio.to_thread(
        _image_from_result,
        result,
        timeout=timeout,
        retry_policy=policy,
    )


async def _invoke_seedream_transport_async(
    prepared: _PreparedSeedreamRequest,
    *,
    logical_call_id: str,
    policy: TransportRetryPolicy,
    semaphore: asyncio.Semaphore,
    timeout: int,
) -> dict[str, Any]:
    """Execute one asynchronous Seedream transport retry cycle."""

    for attempt in range(1, policy.max_attempts + 1):
        started = time.monotonic()
        _emit_seedream_started(prepared, logical_call_id, attempt)
        try:
            async with semaphore:
                result, request_id = await asyncio.to_thread(
                    _execute_seedream_request,
                    prepared,
                    timeout=timeout,
                )
        except SeedreamTransportError as error:
            delay = _seedream_retry_delay(error, attempt, policy)
            _emit_seedream_failure(
                prepared,
                error,
                logical_call_id=logical_call_id,
                attempt=attempt,
                duration_seconds=time.monotonic() - started,
                retry_delay_seconds=delay,
            )
            if delay is None:
                if error.retryable:
                    raise ProviderTransportExhaustedError(
                        "Seedream transport retries exhausted",
                        provider="seedream",
                        operation="images.generations.create",
                        attempts=attempt,
                        http_status=error.status_code,
                        request_id=error.request_id,
                    ) from error
                raise
            await asyncio.sleep(delay)
            continue
        _emit_seedream_completed(
            prepared,
            logical_call_id=logical_call_id,
            attempt=attempt,
            duration_seconds=time.monotonic() - started,
            request_id=request_id,
        )
        return result
    raise AssertionError("Seedream transport retry loop terminated without a result")


def _prepare_seedream_request(
    prompt: str,
    *,
    image_sources: Iterable[str | Path] | None,
    config: SeedreamConfig,
    model: str | None,
    size: str | None,
    response_format: str | None,
    n: int | None,
    extra_body: Mapping[str, object] | None,
) -> _PreparedSeedreamRequest:
    """Normalize references once and enforce payload limits before networking."""

    if not prompt:
        raise ValueError("prompt must not be empty")
    merged_extra_body = dict(config.extra_body)
    if extra_body:
        merged_extra_body.update(dict(extra_body))
    normalized_sources = (
        normalize_image_sources(image_sources) if image_sources is not None else []
    )
    image_count = len(normalized_sources)
    if image_count > config.transport.max_reference_images:
        raise SeedreamRequestBudgetError(
            "Seedream reference image count exceeds configured limit: "
            f"{image_count} > {config.transport.max_reference_images}"
        )
    request_model = model or config.model
    payload: dict[str, object] = {
        "model": request_model,
        "prompt": prompt,
        "size": size or config.size,
        "response_format": response_format or config.response_format,
        "n": n if n is not None else config.n,
    }
    if normalized_sources:
        payload["image"] = normalized_sources
    payload.update(merged_extra_body)
    try:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise TypeError("Seedream request must be JSON serializable") from error
    if len(body) > config.transport.max_request_bytes:
        raise SeedreamRequestBudgetError(
            "Seedream request bytes exceed configured limit: "
            f"{len(body)} > {config.transport.max_request_bytes}"
        )
    request = urllib.request.Request(
        build_images_endpoint(config.base_url),
        data=body,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    return _PreparedSeedreamRequest(
        request=request,
        model=request_model,
        request_bytes=len(body),
        image_count=image_count,
    )


_SEEDREAM_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[tuple[str, str, int], asyncio.Semaphore],
] = weakref.WeakKeyDictionary()


def _seedream_concurrency_semaphore(
    config: SeedreamConfig,
    model: str | None,
) -> asyncio.Semaphore:
    """Return one event-loop-local gate for an effective image endpoint."""

    loop = asyncio.get_running_loop()
    gates = _SEEDREAM_SEMAPHORES.setdefault(loop, {})
    key = (config.base_url, model or config.model, config.max_concurrency)
    gate = gates.get(key)
    if gate is None:
        gate = asyncio.Semaphore(config.max_concurrency)
        gates[key] = gate
    return gate


def invoke_seedream_raw(
    prompt: str,
    *,
    image_sources: Iterable[str | Path] | None = None,
    config: SeedreamConfig | None = None,
    model: str | None = None,
    size: str | None = None,
    response_format: str | None = None,
    n: int | None = None,
    extra_body: Mapping[str, object] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Generate one Seedream response payload without decoding image bytes."""

    final_config = config or load_seedream_config()
    prepared = _prepare_seedream_request(
        prompt,
        image_sources=image_sources,
        config=final_config,
        model=model,
        size=size,
        response_format=response_format,
        n=n,
        extra_body=extra_body,
    )
    logical_call_id = uuid.uuid4().hex
    policy = final_config.transport.retry
    return run_with_provider_circuit_breaker(
        partial(
            _invoke_seedream_transport,
            prepared,
            logical_call_id=logical_call_id,
            policy=policy,
            timeout=timeout,
        ),
        provider="seedream",
        endpoint=final_config.base_url,
        operation="images.generations.create",
        policy=final_config.transport.circuit_breaker,
    )


def _invoke_seedream_transport(
    prepared: _PreparedSeedreamRequest,
    *,
    logical_call_id: str,
    policy: TransportRetryPolicy,
    timeout: int,
) -> dict[str, Any]:
    """Execute one synchronous Seedream transport retry cycle."""

    for attempt in range(1, policy.max_attempts + 1):
        started = time.monotonic()
        _emit_seedream_started(prepared, logical_call_id, attempt)
        try:
            result, request_id = _execute_seedream_request(
                prepared,
                timeout=timeout,
            )
        except SeedreamTransportError as error:
            delay = _seedream_retry_delay(error, attempt, policy)
            _emit_seedream_failure(
                prepared,
                error,
                logical_call_id=logical_call_id,
                attempt=attempt,
                duration_seconds=time.monotonic() - started,
                retry_delay_seconds=delay,
            )
            if delay is None:
                if error.retryable:
                    raise ProviderTransportExhaustedError(
                        "Seedream transport retries exhausted",
                        provider="seedream",
                        operation="images.generations.create",
                        attempts=attempt,
                        http_status=error.status_code,
                        request_id=error.request_id,
                    ) from error
                raise
            time.sleep(delay)
            continue
        _emit_seedream_completed(
            prepared,
            logical_call_id=logical_call_id,
            attempt=attempt,
            duration_seconds=time.monotonic() - started,
            request_id=request_id,
        )
        return result
    raise AssertionError("Seedream transport retry loop terminated without a result")


def _execute_seedream_request(
    prepared: _PreparedSeedreamRequest,
    *,
    timeout: int,
) -> tuple[dict[str, Any], str | None]:
    """Execute exactly one HTTP attempt and retain retry classification."""

    if type(timeout) is not int or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    try:
        with urllib.request.urlopen(prepared.request, timeout=timeout) as response:
            response_bytes = response.read()
            request_id = _response_request_id(response)
    except urllib.error.HTTPError as error:
        error_body = error.read().decode("utf-8", errors="replace")
        request_id = _response_request_id(error)
        raise SeedreamTransportError(
            f"HTTP {error.code}: {error_body}",
            retryable=error.code in {408, 409, 429} or error.code >= 500,
            status_code=error.code,
            request_id=request_id,
        ) from error
    except (
        urllib.error.URLError,
        TimeoutError,
        socket.timeout,
        ConnectionError,
        BrokenPipeError,
        http.client.IncompleteRead,
        http.client.RemoteDisconnected,
    ) as error:
        raise SeedreamTransportError(
            f"Network error: {error}",
            retryable=True,
        ) from error
    try:
        payload = json.loads(response_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SeedreamTransportError(
            "Seedream returned an incomplete or invalid JSON response",
            retryable=True,
            request_id=request_id,
        ) from error
    if not isinstance(payload, dict):
        raise SeedreamTransportError(
            "Seedream response JSON must be an object",
            retryable=True,
            request_id=request_id,
        )
    return payload, request_id


def _seedream_retry_delay(
    error: SeedreamTransportError,
    attempt: int,
    policy: TransportRetryPolicy,
) -> float | None:
    """Return the next delay only for a retryable non-exhausted failure."""

    if not error.retryable or attempt >= policy.max_attempts:
        return None
    return policy.delay_after(attempt)


def _emit_seedream_started(
    prepared: _PreparedSeedreamRequest,
    logical_call_id: str,
    attempt: int,
) -> None:
    """Record one generation transport attempt without prompt content."""

    emit_provider_event(
        "provider_transport_started",
        provider="seedream",
        operation="images.generations.create",
        model=prepared.model,
        logical_call_id=logical_call_id,
        transport_attempt=attempt,
        request_bytes=prepared.request_bytes,
        image_count=prepared.image_count,
    )


def _emit_seedream_failure(
    prepared: _PreparedSeedreamRequest,
    error: SeedreamTransportError,
    *,
    logical_call_id: str,
    attempt: int,
    duration_seconds: float,
    retry_delay_seconds: float | None,
) -> None:
    """Record a failed transport attempt and its retry decision."""

    emit_provider_event(
        "provider_transport_failed",
        provider="seedream",
        operation="images.generations.create",
        model=prepared.model,
        logical_call_id=logical_call_id,
        transport_attempt=attempt,
        request_bytes=prepared.request_bytes,
        image_count=prepared.image_count,
        duration_seconds=round(duration_seconds, 6),
        error_type=type(error).__name__,
        http_status=error.status_code,
        request_id=error.request_id,
        retry_scheduled=retry_delay_seconds is not None,
        retry_delay_seconds=(
            round(retry_delay_seconds, 6) if retry_delay_seconds is not None else None
        ),
    )


def _emit_seedream_completed(
    prepared: _PreparedSeedreamRequest,
    *,
    logical_call_id: str,
    attempt: int,
    duration_seconds: float,
    request_id: str | None,
) -> None:
    """Record one successful generation transport response."""

    emit_provider_event(
        "provider_transport_completed",
        provider="seedream",
        operation="images.generations.create",
        model=prepared.model,
        logical_call_id=logical_call_id,
        transport_attempt=attempt,
        request_bytes=prepared.request_bytes,
        image_count=prepared.image_count,
        duration_seconds=round(duration_seconds, 6),
        request_id=request_id,
    )


def _response_request_id(response: object) -> str | None:
    """Read one request identifier from common HTTP response headers."""

    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    for name in ("x-request-id", "request-id", "x-tt-logid"):
        value = headers.get(name)
        if isinstance(value, str) and value:
            return value
    return None


def _image_from_result(
    result: Mapping[str, object],
    *,
    timeout: int,
    retry_policy: TransportRetryPolicy | None = None,
) -> Image.Image:
    """Decode the first image from a Seedream response payload."""

    data = result.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("Seedream response did not contain image data")
    first = data[0]
    if not isinstance(first, Mapping):
        raise RuntimeError("Seedream response image entry was malformed")

    b64_json = first.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        return _decode_image_bytes(base64.b64decode(b64_json))

    url = first.get("url")
    if isinstance(url, str) and url:
        policy = retry_policy or TransportRetryPolicy()
        for attempt in range(1, policy.max_attempts + 1):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    return _decode_image_bytes(response.read())
            except urllib.error.HTTPError as error:
                retryable = error.code in {408, 409, 429} or error.code >= 500
                if not retryable:
                    raise
                status_code = error.code
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
            ):
                status_code = None
            if attempt >= policy.max_attempts:
                raise ProviderTransportExhaustedError(
                    "Seedream result image download retries exhausted",
                    provider="seedream",
                    operation="images.generations.download",
                    attempts=attempt,
                    http_status=status_code,
                )
            time.sleep(policy.delay_after(attempt))

    raise RuntimeError("Seedream response did not contain a supported image payload")


def _decode_image_bytes(payload: bytes) -> Image.Image:
    """Decode image bytes into detached memory."""

    with Image.open(BytesIO(payload)) as image:
        return image.copy()


def _local_image_to_data_url(path: Path) -> str:
    """Encode one local image path as a data URL."""

    mime_type, _ = mimetypes.guess_type(path.name)
    mime_type = mime_type or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _is_remote_source(value: str) -> bool:
    """Return whether a string is already a remote or data URL image source."""

    lowered = value.lower()
    return (
        lowered.startswith("http://")
        or lowered.startswith("https://")
        or lowered.startswith("data:")
    )
