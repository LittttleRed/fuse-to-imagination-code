"""Provider adapters for spatial interleave data transforms."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.spatial_interleave.prompts.builders import (
    build_static_scene_compatibility_system_prompt,
)
from data.spatial_interleave.transforms import (
    STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
    StaticSceneDecision,
)
from data.utils.json import canonical_json_text
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    invoke_vlm_json_async,
    text_message,
    vlm_json_request_options,
)


VLMJsonInvoker: TypeAlias = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]

_TASK_METADATA_FIELDS: tuple[str, ...] = (
    "category",
    "entity_family",
    "question_type",
    "raw_question_type",
    "relation_type",
    "source_question_type",
    "task_type",
)


@dataclass(frozen=True)
class OpenAIJsonStaticSceneCompatibilityProvider:
    """Classify static-scene compatibility with an OpenAI-compatible VLM."""

    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    temperature: float = 0.0
    request_timeout_seconds: float = 120.0
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    system_prompt: str = field(
        default_factory=build_static_scene_compatibility_system_prompt,
        repr=False,
    )
    name: str = "openai_json_static_scene_compatibility"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate explicit provider configuration and decoding values."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        if not self.system_prompt:
            raise ValueError("system_prompt must not be empty")
        if self.model is not None and not self.model:
            raise ValueError("model override must not be empty")
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, int | float
        ):
            raise TypeError("temperature must be a number")
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be finite and between 0 and 2")
        if isinstance(self.request_timeout_seconds, bool) or not isinstance(
            self.request_timeout_seconds, int | float
        ):
            raise TypeError("request_timeout_seconds must be a number")
        if (
            not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0.0
        ):
            raise ValueError("request_timeout_seconds must be finite and positive")

    async def classify(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
    ) -> StaticSceneDecision:
        """Classify one task without exposing its answer to the VLM."""

        del record
        messages = list(_classification_messages(manifest, self.system_prompt))
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            response = await self._invoke(messages)
            try:
                return _parse_decision(response)
            except (TypeError, ValueError) as error:
                if attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="static_scene.classify",
                        attempts=attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            canonical_json_text(
                                {
                                    "event": "static_scene_response_rejected",
                                    "validation_error": str(error),
                                    "instruction": (
                                        "Return only a JSON object containing exactly "
                                        "decision with value pass or reject."
                                    ),
                                }
                            ),
                        ),
                    )
                )
        raise AssertionError("static-scene validation retry loop ended unexpectedly")

    def build_config(self) -> Mapping[str, object]:
        """Return credential-free effective provider configuration."""

        return {
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": self.temperature,
            "request_timeout_seconds": self.request_timeout_seconds,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "custom_vlm_invoker": self.invoke_json is not None,
            "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
            "prompt_sha256": hashlib.sha256(
                self.system_prompt.encode("utf-8")
            ).hexdigest(),
            "response_schema": {"decision": ["pass", "reject"]},
        }

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Apply an outer timeout only to injected invokers used by tests."""

        if self.invoke_json is not None:
            return await asyncio.wait_for(
                self._invoke_once(messages),
                timeout=self.request_timeout_seconds,
            )
        return await self._invoke_once(messages)

    async def _invoke_once(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Call the injected test invoker or the shared VLM facade once."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=float(self.temperature),
            retry_policy=self.retry_policy,
            vlm_role="planner",
            request_timeout_seconds=self.request_timeout_seconds,
        )


def _classification_messages(
    manifest: SpatialInterleaveManifest,
    system_prompt: str,
) -> tuple[dict[str, object], ...]:
    """Build the answer-free strict binary classification request."""

    task_metadata = {
        field: manifest.metadata[field]
        for field in _TASK_METADATA_FIELDS
        if field in manifest.metadata
    }
    task = {
        "question": manifest.question,
        "options": dict(manifest.options),
        "task_metadata": task_metadata,
    }
    return (
        text_message("system", system_prompt),
        text_message("user", canonical_json_text(task)),
    )


def _parse_decision(payload: Mapping[str, object]) -> StaticSceneDecision:
    """Parse one exact binary provider response without silent coercion."""

    if set(payload) != {"decision"}:
        raise ValueError("VLM response must contain exactly the decision field")
    decision = payload.get("decision")
    if decision not in {"pass", "reject"}:
        raise ValueError("VLM decision must be exactly 'pass' or 'reject'")
    return decision
