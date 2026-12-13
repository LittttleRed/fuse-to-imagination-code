"""OpenAI-compatible JSON VLM chat facades."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import time
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock
from typing import Literal, TypeAlias

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    OpenAI,
)

from data.utils.provider_telemetry import emit_provider_event
from provider.circuit_breaker import (
    run_with_provider_circuit_breaker,
    run_with_provider_circuit_breaker_async,
)
from provider.retry import (
    CircuitBreakerPolicy,
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
    TransportRetryPolicy,
)


ChatRole: TypeAlias = Literal["system", "user", "assistant"]
ChatMessage: TypeAlias = Mapping[str, object]
VLMRole: TypeAlias = Literal[
    "planner",
    "hard_case_planner",
    "annotation",
    "write",
    "unspecified",
]
_LOGGER = logging.getLogger(__name__)
DEFAULT_HARD_CASE_PLANNER_VLM_MODEL = "gpt-6-sol"
DEFAULT_WRITE_VLM_MODEL = "qwen3.8-max"
_DEFAULT_IMAGE_DATA_URL_CACHE_BYTES = 256 * 1024 * 1024
_IMAGE_DATA_URL_CACHE_LIMIT_BYTES = int(
    os.environ.get(
        "VLM_IMAGE_DATA_URL_CACHE_BYTES",
        _DEFAULT_IMAGE_DATA_URL_CACHE_BYTES,
    )
)
if _IMAGE_DATA_URL_CACHE_LIMIT_BYTES < 0:
    raise ValueError("VLM_IMAGE_DATA_URL_CACHE_BYTES must not be negative")
_ImageCacheKey: TypeAlias = tuple[int, int, int, int, str]
_IMAGE_DATA_URL_CACHE: OrderedDict[_ImageCacheKey, str] = OrderedDict()
_IMAGE_DATA_URL_CACHE_BYTES = 0
_IMAGE_DATA_URL_CACHE_LOCK = Lock()
_PROMPT_CACHE_UNSUPPORTED: set[tuple[str, str]] = set()
_PROMPT_CACHE_CAPABILITY_LOCK = Lock()


class _InvalidVLMJSONResponse(RuntimeError):
    """Report a successful provider response that is not one JSON object."""


class VLMRequestBudgetError(ValueError):
    """Report a request that exceeds deterministic local payload limits."""


@dataclass(frozen=True)
class VLMJsonRetryPolicy:
    """Retry provider-side failures while generating JSON-mode responses."""

    max_attempts: int = 3
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0

    def __post_init__(self) -> None:
        """Validate bounded retry and backoff values."""

        if isinstance(self.max_attempts, bool) or not isinstance(
            self.max_attempts, int
        ):
            raise TypeError("max_attempts must be an integer")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        for field_name, value in (
            ("initial_delay_seconds", self.initial_delay_seconds),
            ("backoff_multiplier", self.backoff_multiplier),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
        if self.initial_delay_seconds < 0.0:
            raise ValueError("initial_delay_seconds must not be negative")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be at least 1")

    def to_dict(self) -> dict[str, object]:
        """Return the complete retry policy for build metadata."""

        return {
            "max_attempts": self.max_attempts,
            "initial_delay_seconds": float(self.initial_delay_seconds),
            "backoff_multiplier": float(self.backoff_multiplier),
            "retryable_errors": [
                "response_format_generation_aborted",
                "invalid_json_response",
            ],
        }


DEFAULT_VLM_JSON_RETRY_POLICY = VLMJsonRetryPolicy()


@dataclass(frozen=True)
class VLMTransportConfig:
    """HTTP retry, timeout, and payload policy for one VLM endpoint."""

    retry: TransportRetryPolicy = field(default_factory=TransportRetryPolicy)
    circuit_breaker: CircuitBreakerPolicy = field(default_factory=CircuitBreakerPolicy)
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 600.0
    write_timeout_seconds: float = 120.0
    pool_timeout_seconds: float = 30.0
    max_request_bytes: int = 96 * 1024 * 1024
    max_images: int = 32

    def __post_init__(self) -> None:
        """Validate explicit transport and payload bounds."""

        if not isinstance(self.retry, TransportRetryPolicy):
            raise TypeError("retry must be TransportRetryPolicy")
        if not isinstance(self.circuit_breaker, CircuitBreakerPolicy):
            raise TypeError("circuit_breaker must be CircuitBreakerPolicy")
        for field_name in (
            "connect_timeout_seconds",
            "read_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{field_name} must be finite and positive")
        for field_name in ("max_request_bytes", "max_images"):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        """Return complete transport identity for build metadata."""

        return {
            "retry": self.retry.to_dict(),
            "circuit_breaker": self.circuit_breaker.to_dict(),
            "timeouts_seconds": {
                "connect": float(self.connect_timeout_seconds),
                "read": float(self.read_timeout_seconds),
                "write": float(self.write_timeout_seconds),
                "pool": float(self.pool_timeout_seconds),
            },
            "payload_limits": {
                "max_request_bytes": self.max_request_bytes,
                "max_images": self.max_images,
            },
        }

    def httpx_timeout(self) -> httpx.Timeout:
        """Build the explicit OpenAI SDK timeout object."""

        return httpx.Timeout(
            connect=float(self.connect_timeout_seconds),
            read=float(self.read_timeout_seconds),
            write=float(self.write_timeout_seconds),
            pool=float(self.pool_timeout_seconds),
        )


@dataclass(frozen=True)
class VLMConfig:
    """Runtime configuration for one OpenAI-compatible JSON VLM provider."""

    api_key: str
    base_url: str
    model: str
    provider: str = "openai_compatible"
    max_concurrency: int = 8
    transport: VLMTransportConfig = field(default_factory=VLMTransportConfig)

    def __post_init__(self) -> None:
        """Validate provider configuration before request construction."""

        if not self.api_key:
            raise ValueError("api_key must not be empty")
        if not self.base_url:
            raise ValueError("base_url must not be empty")
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.provider:
            raise ValueError("provider must not be empty")
        if type(self.max_concurrency) is not int or self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer")
        if not isinstance(self.transport, VLMTransportConfig):
            raise TypeError("transport must be VLMTransportConfig")

    def to_dict(self, *, redact_api_key: bool = True) -> dict[str, object]:
        """Return portable provider metadata for build identity.

        The default build metadata excludes credential fields entirely. The
        opt-in non-redacted form is reserved for local diagnostics and must not
        be used by transform ``build_config()`` implementations.
        """

        payload: dict[str, object] = {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "max_concurrency": self.max_concurrency,
            "transport": self.transport.to_dict(),
        }
        if not redact_api_key:
            payload["api_key"] = self.api_key
        return payload


def _required_env(name: str) -> str:
    """Return one required environment value or fail with a clear error."""

    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"missing required environment variable: {name}")
    return value


def load_vlm_config() -> VLMConfig:
    """Load one OpenAI-compatible VLM configuration from environment variables."""

    load_dotenv()
    return _vlm_config_from_env("VLM")


def load_planner_vlm_config() -> VLMConfig:
    """Load the planner VLM, with an all-or-nothing legacy fallback."""

    return _load_role_vlm_config("PLANNER_VLM")


def load_hard_case_planner_vlm_config() -> VLMConfig:
    """Load the hard-case planner with planner credentials as fallback.

    The endpoint credentials may be independently configured for expensive
    four-plus-image planning. When omitted, the ordinary planner endpoint and
    credentials are reused while the model still defaults to ``gpt-6-sol``.
    """

    load_dotenv()
    api_key = os.environ.get("HARD_CASE_PLANNER_VLM_API_KEY")
    base_url = os.environ.get("HARD_CASE_PLANNER_VLM_BASE_URL")
    if bool(api_key) != bool(base_url):
        missing = (
            "HARD_CASE_PLANNER_VLM_API_KEY"
            if not api_key
            else "HARD_CASE_PLANNER_VLM_BASE_URL"
        )
        raise RuntimeError(
            "incomplete HARD_CASE_PLANNER_VLM configuration; missing required "
            f"environment variable: {missing}"
        )
    planner = load_planner_vlm_config()
    return VLMConfig(
        api_key=api_key or planner.api_key,
        base_url=base_url or planner.base_url,
        model=(
            os.environ.get("HARD_CASE_PLANNER_VLM_MODEL")
            or DEFAULT_HARD_CASE_PLANNER_VLM_MODEL
        ),
        max_concurrency=_optional_positive_env_int(
            "HARD_CASE_PLANNER_VLM_MAX_CONCURRENCY",
            planner.max_concurrency,
        ),
        transport=_vlm_transport_from_env("HARD_CASE_PLANNER_VLM"),
    )


def load_annotation_vlm_config() -> VLMConfig:
    """Load the data-annotation VLM used by semantic verifiers."""

    return _load_role_vlm_config("ANNOTATION_VLM")


def load_write_vlm_config() -> VLMConfig:
    """Load the dedicated reasoning writer with a complete legacy fallback."""

    load_dotenv()
    api_key = os.environ.get("WRITE_VLM_API_KEY")
    base_url = os.environ.get("WRITE_VLM_BASE_URL")
    configured = any(
        os.environ.get(name)
        for name in (
            "WRITE_VLM_API_KEY",
            "WRITE_VLM_BASE_URL",
            "WRITE_VLM_MODEL",
        )
    )
    if not configured:
        return _vlm_config_from_env("VLM")
    if bool(api_key) != bool(base_url):
        missing = "WRITE_VLM_API_KEY" if not api_key else "WRITE_VLM_BASE_URL"
        raise RuntimeError(
            "incomplete WRITE_VLM configuration; missing required environment "
            f"variable: {missing}"
        )
    if api_key is None or base_url is None:
        raise RuntimeError(
            "incomplete WRITE_VLM configuration; WRITE_VLM_API_KEY and "
            "WRITE_VLM_BASE_URL are required when the role is enabled"
        )
    return VLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=os.environ.get("WRITE_VLM_MODEL") or DEFAULT_WRITE_VLM_MODEL,
        max_concurrency=_optional_positive_env_int(
            "WRITE_VLM_MAX_CONCURRENCY",
            8,
        ),
        transport=_vlm_transport_from_env("WRITE_VLM"),
    )


def _load_role_vlm_config(prefix: str) -> VLMConfig:
    """Load one complete role config or fall back to the complete legacy config."""

    load_dotenv()
    variable_names = _vlm_env_names(prefix)
    configured_names = tuple(name for name in variable_names if os.environ.get(name))
    if not configured_names:
        return _vlm_config_from_env("VLM")
    if len(configured_names) != len(variable_names):
        missing = ", ".join(name for name in variable_names if not os.environ.get(name))
        raise RuntimeError(
            f"incomplete {prefix} configuration; missing required environment "
            f"variables: {missing}"
        )
    return _vlm_config_from_env(prefix)


def _vlm_config_from_env(prefix: str) -> VLMConfig:
    """Build one VLM config from a complete prefixed environment group."""

    api_key_name, base_url_name, model_name = _vlm_env_names(prefix)
    return VLMConfig(
        api_key=_required_env(api_key_name),
        base_url=_required_env(base_url_name),
        model=_required_env(model_name),
        max_concurrency=_optional_positive_env_int(
            f"{prefix}_MAX_CONCURRENCY",
            8,
        ),
        transport=_vlm_transport_from_env(prefix),
    )


def _vlm_env_names(prefix: str) -> tuple[str, str, str]:
    """Return the credential, endpoint, and model variable names for one role."""

    return (
        f"{prefix}_API_KEY",
        f"{prefix}_BASE_URL",
        f"{prefix}_MODEL",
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
    """Parse one optional finite nonnegative number."""

    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a nonnegative number") from error
    if not math.isfinite(value) or value < 0.0:
        raise RuntimeError(f"{name} must be a nonnegative number")
    return value


def _optional_positive_env_float(name: str, default: float) -> float:
    """Parse one optional finite positive number."""

    value = _optional_nonnegative_env_float(name, default)
    if value <= 0.0:
        raise RuntimeError(f"{name} must be a positive number")
    return value


def _vlm_transport_from_env(prefix: str) -> VLMTransportConfig:
    """Load optional role-local transport settings without mixing credentials."""

    defaults = VLMTransportConfig()
    retry_defaults = defaults.retry
    return VLMTransportConfig(
        retry=TransportRetryPolicy(
            max_attempts=_optional_positive_env_int(
                f"{prefix}_TRANSPORT_MAX_ATTEMPTS",
                retry_defaults.max_attempts,
            ),
            initial_delay_seconds=_optional_nonnegative_env_float(
                f"{prefix}_TRANSPORT_RETRY_DELAY_SECONDS",
                retry_defaults.initial_delay_seconds,
            ),
            backoff_multiplier=_optional_positive_env_float(
                f"{prefix}_TRANSPORT_BACKOFF_MULTIPLIER",
                retry_defaults.backoff_multiplier,
            ),
            max_delay_seconds=_optional_nonnegative_env_float(
                f"{prefix}_TRANSPORT_MAX_DELAY_SECONDS",
                retry_defaults.max_delay_seconds,
            ),
            jitter_ratio=_optional_nonnegative_env_float(
                f"{prefix}_TRANSPORT_JITTER_RATIO",
                retry_defaults.jitter_ratio,
            ),
        ),
        circuit_breaker=CircuitBreakerPolicy(
            failure_threshold=_optional_positive_env_int(
                f"{prefix}_CIRCUIT_FAILURE_THRESHOLD",
                defaults.circuit_breaker.failure_threshold,
            ),
            cooldown_seconds=_optional_nonnegative_env_float(
                f"{prefix}_CIRCUIT_COOLDOWN_SECONDS",
                defaults.circuit_breaker.cooldown_seconds,
            ),
            max_recovery_attempts=_optional_positive_env_int(
                f"{prefix}_CIRCUIT_MAX_RECOVERY_ATTEMPTS",
                defaults.circuit_breaker.max_recovery_attempts,
            ),
        ),
        connect_timeout_seconds=_optional_positive_env_float(
            f"{prefix}_CONNECT_TIMEOUT_SECONDS",
            defaults.connect_timeout_seconds,
        ),
        read_timeout_seconds=_optional_positive_env_float(
            f"{prefix}_READ_TIMEOUT_SECONDS",
            defaults.read_timeout_seconds,
        ),
        write_timeout_seconds=_optional_positive_env_float(
            f"{prefix}_WRITE_TIMEOUT_SECONDS",
            defaults.write_timeout_seconds,
        ),
        pool_timeout_seconds=_optional_positive_env_float(
            f"{prefix}_POOL_TIMEOUT_SECONDS",
            defaults.pool_timeout_seconds,
        ),
        max_request_bytes=_optional_positive_env_int(
            f"{prefix}_MAX_REQUEST_BYTES",
            defaults.max_request_bytes,
        ),
        max_images=_optional_positive_env_int(
            f"{prefix}_MAX_IMAGES",
            defaults.max_images,
        ),
    )


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    """Construct and reuse the OpenAI-compatible VLM client."""

    return _new_sync_client(load_vlm_config())


@lru_cache(maxsize=1)
def _async_client() -> AsyncOpenAI:
    """Construct and reuse the asynchronous OpenAI-compatible VLM client."""

    return _new_async_client(load_vlm_config())


@lru_cache(maxsize=8)
def _client_for_config(config: VLMConfig) -> OpenAI:
    """Construct a sync client from an explicit provider configuration."""

    return _new_sync_client(config)


def _async_client_for_config(config: VLMConfig) -> AsyncOpenAI:
    """Reuse one async client per loop and effective transport endpoint."""

    loop = asyncio.get_running_loop()
    clients = _ASYNC_CLIENTS.setdefault(loop, {})
    key = (config.api_key, config.base_url, config.transport)
    client = clients.get(key)
    if client is None:
        client = _new_async_client(config)
        clients[key] = client
    return client


_ASYNC_CLIENTS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[tuple[str, str, VLMTransportConfig], AsyncOpenAI],
] = weakref.WeakKeyDictionary()


def _new_sync_client(config: VLMConfig) -> OpenAI:
    """Create one SDK client with no hidden transport retries."""

    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=0,
        timeout=config.transport.httpx_timeout(),
    )


def _new_async_client(config: VLMConfig) -> AsyncOpenAI:
    """Create one asynchronous SDK client with explicit transport policy."""

    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=0,
        timeout=config.transport.httpx_timeout(),
    )


def text_message(
    role: ChatRole,
    text: str,
    *,
    prompt_cache_breakpoint: bool = False,
) -> dict[str, object]:
    """Build one plain-text chat message with optional OpenAI cache metadata."""

    if not text:
        raise ValueError("text must not be empty")
    if type(prompt_cache_breakpoint) is not bool:
        raise TypeError("prompt_cache_breakpoint must be a boolean")
    if prompt_cache_breakpoint:
        return {
            "role": role,
            "content": [
                {
                    "type": "text",
                    "text": text,
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        }
    return {"role": role, "content": text}


def multimodal_message(
    role: ChatRole,
    *,
    text: str,
    image_urls: Sequence[str] = (),
    prompt_cache_breakpoint: bool = False,
) -> dict[str, object]:
    """Build one chat message with images and an optional ending breakpoint."""

    if not text:
        raise ValueError("text must not be empty")
    if type(prompt_cache_breakpoint) is not bool:
        raise TypeError("prompt_cache_breakpoint must be a boolean")
    content: list[dict[str, object]] = [{"type": "text", "text": text}]
    for image_url in image_urls:
        if not image_url:
            raise ValueError("image_urls must not contain empty values")
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    if prompt_cache_breakpoint:
        content[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
    return {"role": role, "content": content}


def with_prompt_cache_breakpoint(message: ChatMessage) -> dict[str, object]:
    """Clone one chat message and mark the end of its content as cacheable."""

    role = message.get("role")
    if role not in {"system", "user", "assistant"}:
        raise ValueError(f"unsupported chat role: {role!r}")
    content = message.get("content")
    if isinstance(content, str):
        return text_message(
            role,
            content,
            prompt_cache_breakpoint=True,
        )
    if not isinstance(content, Sequence) or isinstance(
        content,
        bytes | bytearray,
    ):
        raise TypeError("chat message content must be text or content parts")
    if not content:
        raise ValueError("chat message content parts must not be empty")
    parts: list[dict[str, object]] = []
    for part in content:
        if not isinstance(part, Mapping):
            raise TypeError("chat message content parts must be objects")
        parts.append(dict(part))
    parts[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}
    updated = dict(message)
    updated["content"] = parts
    return updated


def image_data_url(payload: Path | bytes, mime_type: str) -> str:
    """Encode an image payload as a data URL for VLM requests."""

    if not mime_type:
        raise ValueError("mime_type must not be empty")
    if isinstance(payload, Path):
        return _path_image_data_url(payload, mime_type)
    elif isinstance(payload, bytes):
        data = payload
    else:
        raise TypeError("payload must be a pathlib.Path or bytes")
    if not data:
        raise ValueError("image payload must not be empty")
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _path_image_data_url(path: Path, mime_type: str) -> str:
    """Encode one immutable path with a bounded metadata-invalidated cache."""

    before = path.stat()
    key = _image_cache_key(before, mime_type)
    with _IMAGE_DATA_URL_CACHE_LOCK:
        cached = _IMAGE_DATA_URL_CACHE.pop(key, None)
        if cached is not None:
            _IMAGE_DATA_URL_CACHE[key] = cached
            return cached

    data = path.read_bytes()
    if not data:
        raise ValueError("image payload must not be empty")
    encoded = f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
    after = path.stat()
    if _image_cache_key(after, mime_type) != key:
        return encoded
    _cache_image_data_url(key, encoded)
    return encoded


def _image_cache_key(stat: os.stat_result, mime_type: str) -> _ImageCacheKey:
    """Identify immutable file contents without retaining filesystem paths."""

    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        mime_type,
    )


def _cache_image_data_url(key: _ImageCacheKey, encoded: str) -> None:
    """Insert one encoded image while enforcing the process memory budget."""

    global _IMAGE_DATA_URL_CACHE_BYTES

    if (
        _IMAGE_DATA_URL_CACHE_LIMIT_BYTES == 0
        or len(encoded) > _IMAGE_DATA_URL_CACHE_LIMIT_BYTES
    ):
        return
    with _IMAGE_DATA_URL_CACHE_LOCK:
        existing = _IMAGE_DATA_URL_CACHE.pop(key, None)
        if existing is not None:
            _IMAGE_DATA_URL_CACHE_BYTES -= len(existing)
        _IMAGE_DATA_URL_CACHE[key] = encoded
        _IMAGE_DATA_URL_CACHE_BYTES += len(encoded)
        while _IMAGE_DATA_URL_CACHE_BYTES > _IMAGE_DATA_URL_CACHE_LIMIT_BYTES:
            _, evicted = _IMAGE_DATA_URL_CACHE.popitem(last=False)
            _IMAGE_DATA_URL_CACHE_BYTES -= len(evicted)


def _clear_image_data_url_cache() -> None:
    """Clear process-local encoded images for deterministic test isolation."""

    global _IMAGE_DATA_URL_CACHE_BYTES

    with _IMAGE_DATA_URL_CACHE_LOCK:
        _IMAGE_DATA_URL_CACHE.clear()
        _IMAGE_DATA_URL_CACHE_BYTES = 0


def invoke_vlm_json(
    messages: Sequence[ChatMessage],
    *,
    config: VLMConfig | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    retry_policy: VLMJsonRetryPolicy = DEFAULT_VLM_JSON_RETRY_POLICY,
    vlm_role: VLMRole = "unspecified",
    request_timeout_seconds: float | None = None,
    prompt_cache: bool = False,
    prompt_cache_key: str | None = None,
) -> dict[str, object]:
    """Request one JSON object from an OpenAI-compatible VLM."""

    _validate_messages(messages)
    _validate_vlm_role(vlm_role)
    client = _client_for_config(config) if config is not None else _client()
    request_model = _effective_model(config=config, model=model)
    prompt_cache_capability_key = (_effective_endpoint(config), request_model)
    request = {
        "model": request_model,
        "messages": list(messages),
        "temperature": temperature,
        **vlm_json_request_options(
            request_model,
            prompt_cache=prompt_cache,
            prompt_cache_key=prompt_cache_key,
        ),
    }
    if prompt_cache and _prompt_cache_is_unsupported(prompt_cache_capability_key):
        request = _without_explicit_prompt_cache(request)
    if request_timeout_seconds is not None:
        request["timeout"] = _validated_request_timeout(request_timeout_seconds)
    transport = _effective_transport(config)
    request_bytes, image_count = _validate_request_budget(request, transport)
    logical_call_id = uuid.uuid4().hex
    for attempt in range(1, retry_policy.max_attempts + 1):
        while True:
            try:
                provider = (
                    config.provider if config is not None else "openai_compatible"
                )
                response = run_with_provider_circuit_breaker(
                    partial(
                        _invoke_vlm_transport,
                        client,
                        request,
                        provider=provider,
                        model=request_model,
                        transport=transport,
                        logical_call_id=logical_call_id,
                        json_attempt=attempt,
                        request_bytes=request_bytes,
                        image_count=image_count,
                        vlm_role=vlm_role,
                    ),
                    provider=provider,
                    endpoint=_effective_endpoint(config),
                    operation="chat.completions.create",
                    scope=_vlm_circuit_scope(vlm_role, request_model),
                    policy=transport.circuit_breaker,
                )
                return _json_object_from_response(response)
            except BadRequestError as error:
                if "prompt_cache_options" in request and _is_prompt_cache_unsupported(
                    error
                ):
                    _remember_prompt_cache_unsupported(prompt_cache_capability_key)
                    request = _without_explicit_prompt_cache(request)
                    request_bytes, image_count = _validate_request_budget(
                        request,
                        transport,
                    )
                    _emit_prompt_cache_fallback(
                        provider=provider,
                        model=request_model,
                        logical_call_id=logical_call_id,
                        vlm_role=vlm_role,
                    )
                    continue
                if not _should_retry_json_generation(error, attempt, retry_policy):
                    if _is_json_generation_abort(error):
                        raise _json_generation_abort_content_rejection(
                            config=config,
                            attempts=attempt,
                        ) from error
                    raise
                delay_seconds = _retry_delay_seconds(retry_policy, attempt)
                _log_json_generation_retry(attempt, retry_policy, delay_seconds)
                time.sleep(delay_seconds)
                break
            except _InvalidVLMJSONResponse as error:
                if attempt >= retry_policy.max_attempts:
                    raise _invalid_json_content_rejection(
                        config=config,
                        attempts=attempt,
                    ) from error
                delay_seconds = _retry_delay_seconds(retry_policy, attempt)
                _log_invalid_json_response_retry(attempt, retry_policy, delay_seconds)
                time.sleep(delay_seconds)
                break
    raise AssertionError("VLM JSON retry loop terminated without a result")


async def invoke_vlm_json_async(
    messages: Sequence[ChatMessage],
    *,
    config: VLMConfig | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    retry_policy: VLMJsonRetryPolicy = DEFAULT_VLM_JSON_RETRY_POLICY,
    vlm_role: VLMRole = "unspecified",
    request_timeout_seconds: float | None = None,
    prompt_cache: bool = False,
    prompt_cache_key: str | None = None,
) -> dict[str, object]:
    """Asynchronously request one JSON object from an OpenAI-compatible VLM."""

    _validate_messages(messages)
    _validate_vlm_role(vlm_role)
    client = _async_client_for_config(config) if config is not None else _async_client()
    request_model = _effective_model(config=config, model=model)
    prompt_cache_capability_key = (_effective_endpoint(config), request_model)
    request = {
        "model": request_model,
        "messages": list(messages),
        "temperature": temperature,
        **vlm_json_request_options(
            request_model,
            prompt_cache=prompt_cache,
            prompt_cache_key=prompt_cache_key,
        ),
    }
    if prompt_cache and _prompt_cache_is_unsupported(prompt_cache_capability_key):
        request = _without_explicit_prompt_cache(request)
    if request_timeout_seconds is not None:
        request["timeout"] = _validated_request_timeout(request_timeout_seconds)
    transport = _effective_transport(config)
    request_bytes, image_count = await asyncio.to_thread(
        _validate_request_budget,
        request,
        transport,
    )
    logical_call_id = uuid.uuid4().hex
    for attempt in range(1, retry_policy.max_attempts + 1):
        while True:
            try:
                provider = (
                    config.provider if config is not None else "openai_compatible"
                )
                response = await run_with_provider_circuit_breaker_async(
                    partial(
                        _invoke_vlm_transport_async,
                        client,
                        request,
                        semaphore=_vlm_concurrency_semaphore(config, request_model),
                        provider=provider,
                        model=request_model,
                        transport=transport,
                        logical_call_id=logical_call_id,
                        json_attempt=attempt,
                        request_bytes=request_bytes,
                        image_count=image_count,
                        vlm_role=vlm_role,
                    ),
                    provider=provider,
                    endpoint=_effective_endpoint(config),
                    operation="chat.completions.create",
                    scope=_vlm_circuit_scope(vlm_role, request_model),
                    policy=transport.circuit_breaker,
                )
                return await asyncio.to_thread(_json_object_from_response, response)
            except BadRequestError as error:
                if "prompt_cache_options" in request and _is_prompt_cache_unsupported(
                    error
                ):
                    _remember_prompt_cache_unsupported(prompt_cache_capability_key)
                    request = _without_explicit_prompt_cache(request)
                    request_bytes, image_count = await asyncio.to_thread(
                        _validate_request_budget,
                        request,
                        transport,
                    )
                    _emit_prompt_cache_fallback(
                        provider=provider,
                        model=request_model,
                        logical_call_id=logical_call_id,
                        vlm_role=vlm_role,
                    )
                    continue
                if not _should_retry_json_generation(error, attempt, retry_policy):
                    if _is_json_generation_abort(error):
                        raise _json_generation_abort_content_rejection(
                            config=config,
                            attempts=attempt,
                        ) from error
                    raise
                delay_seconds = _retry_delay_seconds(retry_policy, attempt)
                _log_json_generation_retry(attempt, retry_policy, delay_seconds)
                await asyncio.sleep(delay_seconds)
                break
            except _InvalidVLMJSONResponse as error:
                if attempt >= retry_policy.max_attempts:
                    raise _invalid_json_content_rejection(
                        config=config,
                        attempts=attempt,
                    ) from error
                delay_seconds = _retry_delay_seconds(retry_policy, attempt)
                _log_invalid_json_response_retry(attempt, retry_policy, delay_seconds)
                await asyncio.sleep(delay_seconds)
                break
    raise AssertionError("VLM JSON retry loop terminated without a result")


def _vlm_circuit_scope(vlm_role: VLMRole, model: str) -> str:
    """Isolate outages for one semantic VLM role and effective model."""

    _validate_vlm_role(vlm_role)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    return f"{vlm_role}\0{model}"


def _validated_request_timeout(value: float) -> float:
    """Validate one per-request SDK timeout without bypassing provider retries."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("request_timeout_seconds must be a number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("request_timeout_seconds must be finite and positive")
    return timeout


_VLM_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[tuple[str, str, int], asyncio.Semaphore],
] = weakref.WeakKeyDictionary()


def _invoke_vlm_transport(
    client: object,
    request: Mapping[str, object],
    *,
    provider: str,
    model: str,
    transport: VLMTransportConfig,
    logical_call_id: str,
    json_attempt: int,
    request_bytes: int,
    image_count: int,
    vlm_role: VLMRole,
) -> object:
    """Execute one synchronous logical request with bounded transport retries."""

    for attempt in range(1, transport.retry.max_attempts + 1):
        started = time.monotonic()
        _emit_vlm_transport_started(
            provider=provider,
            model=model,
            logical_call_id=logical_call_id,
            json_attempt=json_attempt,
            attempt=attempt,
            request_bytes=request_bytes,
            image_count=image_count,
            vlm_role=vlm_role,
        )
        try:
            completions = getattr(getattr(client, "chat"), "completions")
            response = completions.create(**request)
        except (APIConnectionError, APIStatusError, APITimeoutError) as error:
            delay = _vlm_transport_retry_delay(error, attempt, transport)
            _emit_vlm_transport_failure(
                error,
                provider=provider,
                model=model,
                logical_call_id=logical_call_id,
                json_attempt=json_attempt,
                attempt=attempt,
                request_bytes=request_bytes,
                image_count=image_count,
                vlm_role=vlm_role,
                duration_seconds=time.monotonic() - started,
                retry_delay_seconds=delay,
            )
            if delay is None:
                content_rejection = _vlm_content_rejection_reason_code(error)
                if content_rejection is not None:
                    raise ProviderContentRejectedError(
                        "VLM provider rejected request content during inspection",
                        provider=provider,
                        operation="chat.completions.create",
                        attempts=attempt,
                        reason_code=content_rejection,
                        http_status=getattr(error, "status_code", None),
                        request_id=_provider_request_id(error),
                    ) from error
                if _is_retryable_vlm_transport_error(error):
                    raise ProviderTransportExhaustedError(
                        "VLM transport retries exhausted",
                        provider=provider,
                        operation="chat.completions.create",
                        attempts=attempt,
                        http_status=getattr(error, "status_code", None),
                        request_id=_provider_request_id(error),
                    ) from error
                raise
            time.sleep(delay)
            continue
        _emit_vlm_transport_completed(
            response,
            provider=provider,
            model=model,
            logical_call_id=logical_call_id,
            json_attempt=json_attempt,
            attempt=attempt,
            request_bytes=request_bytes,
            image_count=image_count,
            vlm_role=vlm_role,
            duration_seconds=time.monotonic() - started,
        )
        return response
    raise AssertionError("VLM transport retry loop terminated without a result")


async def _invoke_vlm_transport_async(
    client: object,
    request: Mapping[str, object],
    *,
    semaphore: asyncio.Semaphore,
    provider: str,
    model: str,
    transport: VLMTransportConfig,
    logical_call_id: str,
    json_attempt: int,
    request_bytes: int,
    image_count: int,
    vlm_role: VLMRole,
) -> object:
    """Execute one async logical request and release capacity during backoff."""

    for attempt in range(1, transport.retry.max_attempts + 1):
        queued_at = time.monotonic()
        emit_provider_event(
            "provider_transport_queued",
            provider=provider,
            operation="chat.completions.create",
            model=model,
            logical_call_id=logical_call_id,
            json_attempt=json_attempt,
            transport_attempt=attempt,
            request_bytes=request_bytes,
            image_count=image_count,
            vlm_role=vlm_role,
        )
        try:
            async with semaphore:
                started = time.monotonic()
                queue_wait_seconds = started - queued_at
                _emit_vlm_transport_started(
                    provider=provider,
                    model=model,
                    logical_call_id=logical_call_id,
                    json_attempt=json_attempt,
                    attempt=attempt,
                    request_bytes=request_bytes,
                    image_count=image_count,
                    vlm_role=vlm_role,
                    queue_wait_seconds=queue_wait_seconds,
                )
                completions = getattr(getattr(client, "chat"), "completions")
                response = await completions.create(**request)
        except (APIConnectionError, APIStatusError, APITimeoutError) as error:
            delay = _vlm_transport_retry_delay(error, attempt, transport)
            _emit_vlm_transport_failure(
                error,
                provider=provider,
                model=model,
                logical_call_id=logical_call_id,
                json_attempt=json_attempt,
                attempt=attempt,
                request_bytes=request_bytes,
                image_count=image_count,
                vlm_role=vlm_role,
                duration_seconds=time.monotonic() - started,
                retry_delay_seconds=delay,
            )
            if delay is None:
                content_rejection = _vlm_content_rejection_reason_code(error)
                if content_rejection is not None:
                    raise ProviderContentRejectedError(
                        "VLM provider rejected request content during inspection",
                        provider=provider,
                        operation="chat.completions.create",
                        attempts=attempt,
                        reason_code=content_rejection,
                        http_status=getattr(error, "status_code", None),
                        request_id=_provider_request_id(error),
                    ) from error
                if _is_retryable_vlm_transport_error(error):
                    raise ProviderTransportExhaustedError(
                        "VLM transport retries exhausted",
                        provider=provider,
                        operation="chat.completions.create",
                        attempts=attempt,
                        http_status=getattr(error, "status_code", None),
                        request_id=_provider_request_id(error),
                    ) from error
                raise
            await asyncio.sleep(delay)
            continue
        _emit_vlm_transport_completed(
            response,
            provider=provider,
            model=model,
            logical_call_id=logical_call_id,
            json_attempt=json_attempt,
            attempt=attempt,
            request_bytes=request_bytes,
            image_count=image_count,
            vlm_role=vlm_role,
            duration_seconds=time.monotonic() - started,
        )
        return response
    raise AssertionError("VLM transport retry loop terminated without a result")


def _vlm_concurrency_semaphore(
    config: VLMConfig | None,
    request_model: str,
) -> asyncio.Semaphore:
    """Return one event-loop-local gate for an effective VLM endpoint."""

    loop = asyncio.get_running_loop()
    if config is None:
        base_url = os.environ.get("VLM_BASE_URL") or "legacy-environment"
        max_concurrency = _optional_positive_env_int("VLM_MAX_CONCURRENCY", 8)
    else:
        base_url = config.base_url
        max_concurrency = config.max_concurrency
    gates = _VLM_SEMAPHORES.setdefault(loop, {})
    key = (base_url, request_model, max_concurrency)
    gate = gates.get(key)
    if gate is None:
        gate = asyncio.Semaphore(max_concurrency)
        gates[key] = gate
    return gate


def _effective_transport(config: VLMConfig | None) -> VLMTransportConfig:
    """Return explicit config policy or the legacy environment policy."""

    return config.transport if config is not None else _vlm_transport_from_env("VLM")


def _effective_endpoint(config: VLMConfig | None) -> str:
    """Return the endpoint identity shared by circuit-breaker participants."""

    if config is not None:
        return config.base_url
    return os.environ.get("VLM_BASE_URL") or "legacy-environment"


def _validate_request_budget(
    request: Mapping[str, object],
    transport: VLMTransportConfig,
) -> tuple[int, int]:
    """Reject oversized requests locally before opening a provider connection."""

    try:
        request_bytes = len(
            json.dumps(
                request,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    except (TypeError, ValueError) as error:
        raise TypeError("VLM request must be JSON serializable") from error
    image_count = _request_image_count(request)
    if image_count > transport.max_images:
        raise VLMRequestBudgetError(
            "VLM request image count exceeds configured limit: "
            f"{image_count} > {transport.max_images}"
        )
    if request_bytes > transport.max_request_bytes:
        raise VLMRequestBudgetError(
            "VLM request bytes exceed configured limit: "
            f"{request_bytes} > {transport.max_request_bytes}"
        )
    return request_bytes, image_count


def _request_image_count(request: Mapping[str, object]) -> int:
    """Count OpenAI-compatible image parts without inspecting their contents."""

    messages = request.get("messages")
    if not isinstance(messages, Sequence) or isinstance(
        messages, str | bytes | bytearray
    ):
        return 0
    image_count = 0
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, Sequence) or isinstance(
            content, str | bytes | bytearray
        ):
            continue
        image_count += sum(
            1
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "image_url"
        )
    return image_count


def _is_retryable_vlm_transport_error(error: BaseException) -> bool:
    """Classify only transient connection, timeout, throttle, and server errors."""

    if isinstance(error, APIConnectionError | APITimeoutError):
        return True
    if not isinstance(error, APIStatusError):
        return False
    return error.status_code in {408, 409, 429} or error.status_code >= 500


def _vlm_content_rejection_reason_code(error: BaseException) -> str | None:
    """Recognize only the provider's explicit data-inspection rejection."""

    if not isinstance(error, BadRequestError) or error.status_code != 400:
        return None
    body = error.body
    if isinstance(body, Mapping):
        payloads: list[Mapping[str, object]] = [body]
        nested = body.get("error")
        if isinstance(nested, Mapping):
            payloads.append(nested)
        for payload in payloads:
            for field_name in ("code", "type"):
                value = payload.get(field_name)
                if (
                    isinstance(value, str)
                    and value.casefold().replace("-", "_") == "data_inspection_failed"
                ):
                    return "data_inspection_failed"
    message = _bad_request_message(error).casefold()
    if (
        "internalerror.algo.datainspectionfailed" in message
        or "data_inspection_failed" in message
    ):
        return "data_inspection_failed"
    return None


def _vlm_transport_retry_delay(
    error: BaseException,
    attempt: int,
    transport: VLMTransportConfig,
) -> float | None:
    """Return the next delay only for retryable non-exhausted failures."""

    if attempt >= transport.retry.max_attempts:
        return None
    if not _is_retryable_vlm_transport_error(error):
        return None
    return transport.retry.delay_after(attempt)


def _emit_vlm_transport_started(
    *,
    provider: str,
    model: str,
    logical_call_id: str,
    json_attempt: int,
    attempt: int,
    request_bytes: int,
    image_count: int,
    vlm_role: VLMRole,
    queue_wait_seconds: float | None = None,
) -> None:
    """Record one transport attempt without request content or credentials."""

    emit_provider_event(
        "provider_transport_started",
        provider=provider,
        operation="chat.completions.create",
        model=model,
        logical_call_id=logical_call_id,
        json_attempt=json_attempt,
        transport_attempt=attempt,
        request_bytes=request_bytes,
        image_count=image_count,
        vlm_role=vlm_role,
        queue_wait_seconds=(
            round(queue_wait_seconds, 6) if queue_wait_seconds is not None else None
        ),
    )


def _emit_vlm_transport_failure(
    error: BaseException,
    *,
    provider: str,
    model: str,
    logical_call_id: str,
    json_attempt: int,
    attempt: int,
    request_bytes: int,
    image_count: int,
    vlm_role: VLMRole,
    duration_seconds: float,
    retry_delay_seconds: float | None,
) -> None:
    """Record one failed attempt and whether another transport attempt follows."""

    content_rejection = _vlm_content_rejection_reason_code(error)
    if content_rejection is not None:
        failure_classification = "content_rejected"
    elif _is_retryable_vlm_transport_error(error):
        failure_classification = "transient_transport"
    else:
        failure_classification = "non_retryable_request"
    emit_provider_event(
        "provider_transport_failed",
        provider=provider,
        operation="chat.completions.create",
        model=model,
        logical_call_id=logical_call_id,
        json_attempt=json_attempt,
        transport_attempt=attempt,
        request_bytes=request_bytes,
        image_count=image_count,
        vlm_role=vlm_role,
        duration_seconds=round(duration_seconds, 6),
        error_type=type(error).__name__,
        failure_classification=failure_classification,
        provider_reason_code=content_rejection,
        http_status=getattr(error, "status_code", None),
        request_id=_provider_request_id(error),
        retry_scheduled=retry_delay_seconds is not None,
        retry_delay_seconds=(
            round(retry_delay_seconds, 6) if retry_delay_seconds is not None else None
        ),
    )


def _emit_vlm_transport_completed(
    response: object,
    *,
    provider: str,
    model: str,
    logical_call_id: str,
    json_attempt: int,
    attempt: int,
    request_bytes: int,
    image_count: int,
    vlm_role: VLMRole,
    duration_seconds: float,
) -> None:
    """Record one successful transport response before JSON validation."""

    usage = _vlm_usage_metrics(response)
    emit_provider_event(
        "provider_transport_completed",
        provider=provider,
        operation="chat.completions.create",
        model=model,
        logical_call_id=logical_call_id,
        json_attempt=json_attempt,
        transport_attempt=attempt,
        request_bytes=request_bytes,
        image_count=image_count,
        vlm_role=vlm_role,
        duration_seconds=round(duration_seconds, 6),
        request_id=_provider_request_id(response),
        **usage,
    )


def _vlm_usage_metrics(response: object) -> dict[str, object]:
    """Extract provider-reported token usage without estimating missing values."""

    usage = _value_field(response, "usage")
    if usage is None:
        return {
            "usage_reported": False,
            "cached_input_tokens_reported": False,
            "cache_write_tokens_reported": False,
        }
    input_tokens = _first_nonnegative_int(
        usage,
        "prompt_tokens",
        "input_tokens",
    )
    output_tokens = _first_nonnegative_int(
        usage,
        "completion_tokens",
        "output_tokens",
    )
    total_tokens = _first_nonnegative_int(usage, "total_tokens")
    details = _value_field(usage, "prompt_tokens_details")
    if details is None:
        details = _value_field(usage, "input_tokens_details")
    cached_input_tokens = _first_nonnegative_int(
        details,
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
    )
    if cached_input_tokens is None:
        cached_input_tokens = _first_nonnegative_int(
            usage,
            "cached_tokens",
            "cached_input_tokens",
            "cache_read_input_tokens",
        )
    cache_write_tokens = _first_nonnegative_int(
        details,
        "cache_write_tokens",
    )
    if cache_write_tokens is None:
        cache_write_tokens = _first_nonnegative_int(
            usage,
            "cache_write_tokens",
        )
    return {
        "usage_reported": True,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cached_input_tokens_reported": cached_input_tokens is not None,
        "cache_write_tokens": cache_write_tokens,
        "cache_write_tokens_reported": cache_write_tokens is not None,
        "total_tokens": total_tokens,
    }


def _value_field(value: object, field_name: str) -> object | None:
    """Read one public response field from mapping- or object-style SDK values."""

    if isinstance(value, Mapping):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _first_nonnegative_int(
    value: object,
    *field_names: str,
) -> int | None:
    """Return the first provider-reported nonnegative integer field."""

    if value is None:
        return None
    for field_name in field_names:
        candidate = _value_field(value, field_name)
        if type(candidate) is int and candidate >= 0:
            return candidate
    return None


def _provider_request_id(value: object) -> str | None:
    """Read an SDK request identifier without depending on private response types."""

    for field_name in ("request_id", "_request_id"):
        request_id = getattr(value, field_name, None)
        if isinstance(request_id, str) and request_id:
            return request_id
    body = getattr(value, "body", None)
    if isinstance(body, Mapping):
        for field_name in ("request_id", "id"):
            request_id = body.get(field_name)
            if isinstance(request_id, str) and request_id:
                return request_id
    return None


def vlm_json_request_options(
    model: str,
    *,
    prompt_cache: bool = False,
    prompt_cache_key: str | None = None,
) -> dict[str, object]:
    """Return model-specific JSON and optional OpenAI prompt-cache options."""

    if not model:
        raise ValueError("model must not be empty")
    if type(prompt_cache) is not bool:
        raise TypeError("prompt_cache must be a boolean")
    if prompt_cache_key is not None and (
        not isinstance(prompt_cache_key, str) or not prompt_cache_key.strip()
    ):
        raise ValueError("prompt_cache_key must be a non-empty string")
    if prompt_cache and not supports_openai_explicit_prompt_cache(model):
        raise ValueError(
            "explicit prompt caching requires an OpenAI GPT-5.6 or GPT-6 model"
        )
    options: dict[str, object] = {"response_format": {"type": "json_object"}}
    if _is_qwen_3_8(model):
        options["extra_body"] = {"enable_thinking": False}
    if prompt_cache_key is not None:
        options["prompt_cache_key"] = prompt_cache_key
    if prompt_cache:
        options["prompt_cache_options"] = {
            "mode": "explicit",
            "ttl": "30m",
        }
    return options


def build_prompt_cache_key(scope: str, stable_id: str) -> str:
    """Build one opaque record-scoped cache-routing identity."""

    for field_name, value in (("scope", scope), ("stable_id", stable_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
    digest = hashlib.sha256(
        f"unified-spatial-reasoning\0{scope}\0{stable_id}".encode("utf-8")
    ).hexdigest()
    return f"usr_{digest[:48]}"


def supports_openai_explicit_prompt_cache(model: str) -> bool:
    """Return whether one model supports OpenAI explicit cache breakpoints."""

    if not model:
        raise ValueError("model must not be empty")
    normalized = model.casefold().replace("_", "-").rsplit("/", maxsplit=1)[-1]
    return (
        normalized == "gpt-5.6"
        or normalized.startswith("gpt-5.6-")
        or normalized == "gpt-6"
        or normalized.startswith("gpt-6-")
        or normalized.startswith("gpt-6.")
    )


def _without_explicit_prompt_cache(
    request: Mapping[str, object],
) -> dict[str, object]:
    """Clone one request without unsupported explicit-cache extensions."""

    updated = dict(request)
    updated.pop("prompt_cache_options", None)
    messages = updated.get("messages")
    if not isinstance(messages, Sequence) or isinstance(
        messages,
        str | bytes | bytearray,
    ):
        return updated
    cleaned_messages: list[object] = []
    for message in messages:
        if not isinstance(message, Mapping):
            cleaned_messages.append(message)
            continue
        cleaned_message = dict(message)
        content = cleaned_message.get("content")
        if isinstance(content, Sequence) and not isinstance(
            content,
            str | bytes | bytearray,
        ):
            cleaned_parts: list[object] = []
            for part in content:
                if not isinstance(part, Mapping):
                    cleaned_parts.append(part)
                    continue
                cleaned_part = dict(part)
                cleaned_part.pop("prompt_cache_breakpoint", None)
                cleaned_parts.append(cleaned_part)
            cleaned_message["content"] = cleaned_parts
        cleaned_messages.append(cleaned_message)
    updated["messages"] = cleaned_messages
    return updated


def _is_prompt_cache_unsupported(error: BadRequestError) -> bool:
    """Recognize an endpoint rejecting the explicit prompt-cache protocol."""

    message = _bad_request_message(error).casefold()
    rejected_field = any(
        field in message
        for field in ("prompt_cache_options", "prompt_cache_breakpoint")
    )
    return rejected_field and any(
        marker in message
        for marker in (
            "not supported",
            "unsupported",
            "unknown parameter",
            "unrecognized",
        )
    )


def _prompt_cache_is_unsupported(key: tuple[str, str]) -> bool:
    """Read the process-local negative capability cache."""

    with _PROMPT_CACHE_CAPABILITY_LOCK:
        return key in _PROMPT_CACHE_UNSUPPORTED


def _remember_prompt_cache_unsupported(key: tuple[str, str]) -> None:
    """Avoid repeating one failed explicit-cache probe in this process."""

    with _PROMPT_CACHE_CAPABILITY_LOCK:
        _PROMPT_CACHE_UNSUPPORTED.add(key)


def _clear_prompt_cache_capability_cache() -> None:
    """Clear learned endpoint capabilities for deterministic test isolation."""

    with _PROMPT_CACHE_CAPABILITY_LOCK:
        _PROMPT_CACHE_UNSUPPORTED.clear()


def _emit_prompt_cache_fallback(
    *,
    provider: str,
    model: str,
    logical_call_id: str,
    vlm_role: VLMRole,
) -> None:
    """Record a permanent process-local downgrade to ordinary implicit caching."""

    emit_provider_event(
        "provider_prompt_cache_fallback",
        provider=provider,
        operation="chat.completions.create",
        model=model,
        logical_call_id=logical_call_id,
        vlm_role=vlm_role,
        requested_mode="explicit",
        effective_mode="implicit",
        reason="explicit_prompt_cache_not_supported",
    )


def _effective_model(*, config: VLMConfig | None, model: str | None) -> str:
    """Resolve one request model from an override, explicit config, or environment."""

    return model or (config.model if config is not None else _required_env("VLM_MODEL"))


def _is_qwen_3_8(model: str) -> bool:
    """Recognize direct and namespace-qualified Qwen3.8 model identifiers."""

    normalized = model.casefold().replace("_", "-").rsplit("/", maxsplit=1)[-1]
    return normalized == "qwen3.8" or normalized.startswith("qwen3.8-")


def _should_retry_json_generation(
    error: BadRequestError,
    attempt: int,
    policy: VLMJsonRetryPolicy,
) -> bool:
    """Recognize a transient provider abort without retrying arbitrary bad input."""

    if attempt >= policy.max_attempts:
        return False
    return _is_json_generation_abort(error)


def _is_json_generation_abort(error: BadRequestError) -> bool:
    """Identify the provider's transient JSON generation abort."""

    message = _bad_request_message(error).casefold()
    if "response_format" not in message:
        return False
    return any(
        marker in message
        for marker in (
            "output became abnormal",
            "generation was aborted",
            "incomplete or invalid json",
        )
    )


def _json_generation_abort_content_rejection(
    *,
    config: VLMConfig | None,
    attempts: int,
) -> ProviderContentRejectedError:
    """Keep exhausted provider-side JSON aborts scoped to one record."""

    return ProviderContentRejectedError(
        "VLM aborted JSON generation after all response retries",
        provider=config.provider if config is not None else "openai_compatible",
        operation="chat.completions.create",
        attempts=attempts,
        reason_code="response_format_generation_aborted",
        http_status=400,
    )


def _bad_request_message(error: BadRequestError) -> str:
    """Extract provider detail from either OpenAI-compatible error-body shape."""

    messages = [str(error)]
    body = error.body
    if isinstance(body, Mapping):
        payloads: list[Mapping[str, object]] = [body]
        nested = body.get("error")
        if isinstance(nested, Mapping):
            payloads.append(nested)
        messages.extend(
            message
            for payload in payloads
            if isinstance((message := payload.get("message")), str)
        )
    return " ".join(messages)


def _retry_delay_seconds(policy: VLMJsonRetryPolicy, failed_attempt: int) -> float:
    """Return exponential delay after one failed attempt."""

    return float(policy.initial_delay_seconds) * float(policy.backoff_multiplier) ** (
        failed_attempt - 1
    )


def _log_json_generation_retry(
    attempt: int,
    policy: VLMJsonRetryPolicy,
    delay_seconds: float,
) -> None:
    """Log retry progress without exposing request content or credentials."""

    _LOGGER.warning(
        "VLM aborted response_format JSON generation; retrying after %.1fs "
        "(attempt %d/%d)",
        delay_seconds,
        attempt + 1,
        policy.max_attempts,
    )


def _log_invalid_json_response_retry(
    attempt: int,
    policy: VLMJsonRetryPolicy,
    delay_seconds: float,
) -> None:
    """Log malformed-response retries without exposing generated content."""

    _LOGGER.warning(
        "VLM returned an invalid JSON object; retrying after %.1fs (attempt %d/%d)",
        delay_seconds,
        attempt + 1,
        policy.max_attempts,
    )


def _invalid_json_content_rejection(
    *,
    config: VLMConfig | None,
    attempts: int,
) -> ProviderContentRejectedError:
    """Map exhausted malformed responses to a record-scoped typed failure."""

    return ProviderContentRejectedError(
        "VLM returned invalid JSON after all response retries",
        provider=config.provider if config is not None else "openai_compatible",
        operation="chat.completions.create",
        attempts=attempts,
        reason_code="invalid_json_response",
    )


def _validate_messages(messages: Sequence[ChatMessage]) -> None:
    """Reject empty or malformed chat message lists before provider calls."""

    if not messages:
        raise ValueError("messages must not be empty")
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported chat role: {role!r}")
        if "content" not in message:
            raise ValueError("chat messages require content")


def _validate_vlm_role(vlm_role: str) -> None:
    """Reject ambiguous telemetry labels before opening a provider request."""

    if vlm_role not in {
        "planner",
        "hard_case_planner",
        "annotation",
        "write",
        "unspecified",
    }:
        raise ValueError(f"unsupported VLM role: {vlm_role!r}")


def _json_object_from_response(response: object) -> dict[str, object]:
    """Extract and parse one JSON object from a chat-completion response."""

    choices = getattr(response, "choices", None)
    if not choices:
        raise _InvalidVLMJSONResponse("VLM response did not contain choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise _InvalidVLMJSONResponse("VLM response did not contain text content")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise _InvalidVLMJSONResponse("VLM response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise _InvalidVLMJSONResponse("VLM response JSON must be an object")
    return payload
