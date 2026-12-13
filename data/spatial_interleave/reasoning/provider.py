"""VLM-backed writer for verified text-image interleave trajectories."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeAlias

from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.spatial_interleave.prompts.builders import (
    INTERLEAVE_REASONING_PROMPT_VERSION,
    build_interleave_reasoning_system_prompt,
)
from data.spatial_interleave.reasoning.contracts import ReasoningVisualStep
from data.spatial_interleave.reasoning.replay import (
    IncompleteActionLineage,
    build_verified_action_replay,
)
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.digest import file_sha256
from data.utils.json import canonical_json_text, normalize_json
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    build_prompt_cache_key,
    image_data_url,
    invoke_vlm_json_async,
    multimodal_message,
    supports_openai_explicit_prompt_cache,
    text_message,
    vlm_json_request_options,
    with_prompt_cache_breakpoint,
)


INTERLEAVE_REASONING_SCHEMA = "spatial_interleave/reasoning/v5"
ReasoningVLMInvoker = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]
ReasoningImageSource: TypeAlias = tuple[Path | bytes, str, str]

_RESPONSE_FIELDS = ("visual_plan",)


@dataclass(frozen=True)
class OpenAIJsonInterleaveReasoningProvider:
    """Replay verified actions and ask one VLM for prefix-valid text states."""

    artifact_store: LocalArtifactStore
    invoke_json: ReasoningVLMInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    temperature: float = 0.0
    request_timeout_seconds: float = 180.0
    max_response_validation_attempts: int = 3
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    system_prompt: str = field(
        default_factory=build_interleave_reasoning_system_prompt,
        repr=False,
    )
    name: str = "openai_json_interleave_reasoning"
    version: str = "v5"

    def __post_init__(self) -> None:
        """Validate explicit provider, timeout, prompt, and artifact ownership."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        if self.model is not None and not self.model:
            raise ValueError("model override must not be empty")
        if not self.system_prompt:
            raise ValueError("system_prompt must not be empty")
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature,
            int | float,
        ):
            raise TypeError("temperature must be a number")
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be finite and between 0 and 2")
        if isinstance(self.request_timeout_seconds, bool) or not isinstance(
            self.request_timeout_seconds,
            int | float,
        ):
            raise TypeError("request_timeout_seconds must be a number")
        if (
            not math.isfinite(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0.0
        ):
            raise ValueError("request_timeout_seconds must be finite and positive")
        if (
            type(self.max_response_validation_attempts) is not int
            or self.max_response_validation_attempts <= 0
        ):
            raise ValueError("max_response_validation_attempts must be positive")

    def build_config(self) -> dict[str, object]:
        """Return complete credential-free replay and VLM request identity."""

        prompt_cache_enabled = self._prompt_cache_enabled()
        return {
            "schema_version": INTERLEAVE_REASONING_SCHEMA,
            "vlm_role": "write",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": float(self.temperature),
            "request_timeout_seconds": float(self.request_timeout_seconds),
            "request_options": (
                vlm_json_request_options(
                    self.model or self.vlm_config.model,
                    prompt_cache=prompt_cache_enabled,
                )
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "prompt_cache": {
                "enabled": prompt_cache_enabled,
                "mode": "explicit" if prompt_cache_enabled else None,
                "ttl": "30m" if prompt_cache_enabled else None,
                "breakpoints": (
                    "system_previous_and_current_user_round"
                    if prompt_cache_enabled
                    else None
                ),
            },
            "json_retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "response_validation": {
                "max_attempts": self.max_response_validation_attempts,
                "answer_validation": "canonical_manifest",
            },
            "answer_policy": {
                "ground_truth_visible_to_vlm": True,
                "final_answer_source": "canonical_manifest",
                "model_answer_verification": False,
            },
            "prompt": {
                "version": INTERLEAVE_REASONING_PROMPT_VERSION,
                "sha256": hashlib.sha256(
                    self.system_prompt.encode("utf-8")
                ).hexdigest(),
            },
            "action_replay": {
                "bev": "accepted_final_lineage_closure",
                "target_view_model_visible_fields": ["camera_intent"],
                "camera_pose_visible_to_vlm": False,
                "future_helper_pixels_visible": False,
                "visual_actions_answer_conditioned": True,
                "text_turn_policy": "model_visual_plan_verbatim_each_round",
            },
            "execution": {
                "record_concurrency": "reader_batch_size",
                "within_record": "append_only_sequential_n_plus_one_requests",
                "image_encoding": "one_data_url_per_visible_media_per_record",
                "helper_image_source": (
                    "materialized_record_media_with_artifact_digest_validation"
                ),
            },
            "artifact_store": self.artifact_store.to_dict(),
            "custom_vlm_invoker": self.invoke_json is not None,
        }

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_evidence: Mapping[str, object],
        bev_trajectory: Mapping[str, object],
        target_view: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Build one GT-conditioned trajectory from verified visual actions."""

        del bev_evidence
        provider_identity = component_identity(self)
        try:
            steps = build_verified_action_replay(
                record,
                manifest,
                bev_trajectory,
                target_view,
            )
        except IncompleteActionLineage as error:
            return _terminal_payload(
                status="abstained",
                reason="abstained_incomplete_action_lineage",
                record=record,
                manifest=manifest,
                steps=(),
                rounds=(),
                items=(),
                additional_media=(),
                provider_identity=provider_identity,
                diagnostics={"lineage_error": str(error)},
            )
        if not steps:
            return _terminal_payload(
                status="abstained",
                reason="abstained_no_helper",
                record=record,
                manifest=manifest,
                steps=(),
                rounds=(),
                items=(),
                additional_media=(),
                provider_identity=provider_identity,
            )

        source_media_ids = tuple(image.media_id for image in manifest.images)
        image_sources = await run_io_bound(
            _reasoning_image_sources,
            record,
            source_media_ids,
            steps,
            self.artifact_store,
            task_name="interleave_reasoning.resolve_image_sources",
        )
        visible_media_ids = list(source_media_ids)
        image_data_url_cache: dict[str, str] = {}
        prompt_cache_key = build_prompt_cache_key(
            "write_interleave_reasoning",
            record.record_id,
        )
        message_history: list[ChatMessage] = [
            text_message(
                "system",
                self.system_prompt,
                prompt_cache_breakpoint=self._prompt_cache_enabled(),
            )
        ]
        prior_text: list[str] = []
        rounds: list[dict[str, object]] = []
        items: list[dict[str, object]] = [
            {
                "type": "text",
                "role": "user",
                "text": _task_text(manifest),
            },
            *(
                {
                    "type": "image",
                    "role": "user",
                    "media_id": media_id,
                    "media_role": "understanding",
                }
                for media_id in source_media_ids
            ),
        ]

        first = steps[0]
        initial_response, initial_request = await self._request_round(
            manifest=manifest,
            visible_media_ids=tuple(visible_media_ids),
            image_sources=image_sources,
            newly_visible_media_ids=source_media_ids,
            image_data_url_cache=image_data_url_cache,
            message_history=message_history,
            completed_step=None,
            next_step=first,
            expected_fields=_RESPONSE_FIELDS,
            prompt_cache_key=prompt_cache_key,
        )
        first_intent = initial_response["visual_plan"]
        prior_text.append(first_intent)
        items.append({"type": "text", "role": "assistant", "text": first_intent})
        rounds.append(
            _round_payload(
                round_index=1,
                phase="initial_action",
                request=initial_request,
                response=initial_response,
                visible_media_ids=tuple(visible_media_ids),
                image_sources=image_sources,
                prior_reasoning_count=0,
            )
        )

        final_answer = manifest.answer
        for index, completed in enumerate(steps):
            visible_media_ids.append(completed.helper_media_id)
            items.append(
                {
                    "type": "image",
                    "role": "assistant",
                    "media_id": completed.helper_media_id,
                    "media_role": "generation",
                }
            )
            next_step = steps[index + 1] if index + 1 < len(steps) else None
            response, request = await self._request_round(
                manifest=manifest,
                visible_media_ids=tuple(visible_media_ids),
                image_sources=image_sources,
                newly_visible_media_ids=(completed.helper_media_id,),
                image_data_url_cache=image_data_url_cache,
                message_history=message_history,
                completed_step=completed,
                next_step=next_step,
                expected_fields=_RESPONSE_FIELDS,
                prompt_cache_key=prompt_cache_key,
            )
            if next_step is not None:
                bridge = response["visual_plan"]
                prior_text.append(bridge)
                items.append({"type": "text", "role": "assistant", "text": bridge})
                phase = "readback_and_next_action"
            else:
                final_reasoning = response["visual_plan"]
                prior_text.append(final_reasoning)
                items.extend(
                    (
                        {
                            "type": "text",
                            "role": "assistant",
                            "text": final_reasoning,
                        },
                        {
                            "type": "text",
                            "role": "assistant",
                            "text": final_answer,
                        },
                    )
                )
                phase = "final_readback_and_answer"
            rounds.append(
                _round_payload(
                    round_index=len(rounds) + 1,
                    phase=phase,
                    request=request,
                    response=response,
                    visible_media_ids=tuple(visible_media_ids),
                    image_sources=image_sources,
                    prior_reasoning_count=len(prior_text) - 1,
                )
            )

        additional_media = _additional_media(record, steps)
        return _terminal_payload(
            status="accepted",
            reason="accepted_ground_truth_conditioned",
            record=record,
            manifest=manifest,
            steps=steps,
            rounds=tuple(rounds),
            items=tuple(items),
            additional_media=additional_media,
            provider_identity=provider_identity,
            verification={
                "method": "ground_truth_conditioned_canonical_answer",
                "ground_truth_visible_to_vlm": True,
                "final_answer_source": "canonical_manifest",
                "model_answer_verification": False,
            },
        )

    def materialize_record(
        self,
        record: ProcessedRecord,
        reasoning: Mapping[str, object],
    ) -> ProcessedRecord:
        """Attach accepted lineage-only helper media before item materialization."""

        if reasoning.get("status") != "accepted":
            return record
        if reasoning.get("record_id") != record.record_id:
            raise ValueError("reasoning payload must match the canonical record")
        additions = _mapping_sequence(
            reasoning.get("additional_media", ()),
            "reasoning.additional_media",
        )
        existing = {media.media_id for media in record.media}
        media = list(record.media)
        for addition in additions:
            media_id = _required_string(addition, "media_id")
            if media_id in existing:
                raise ValueError(
                    f"reasoning additional media already exists: {media_id}"
                )
            artifact = _artifact(addition, "artifact")
            path = _verified_image_artifact(self.artifact_store, artifact)
            width, height = _image_dimensions(path)
            media.append(
                MediaInput(
                    media_id=media_id,
                    extension=_image_extension(artifact),
                    mime_type=artifact.artifact_type,
                    payload=path,
                    width=width,
                    height=height,
                )
            )
            existing.add(media_id)
        return replace(record, media=tuple(media))

    async def _request_round(
        self,
        *,
        manifest: SpatialInterleaveManifest,
        visible_media_ids: tuple[str, ...],
        image_sources: Mapping[str, ReasoningImageSource],
        newly_visible_media_ids: tuple[str, ...],
        image_data_url_cache: dict[str, str],
        message_history: list[ChatMessage],
        completed_step: ReasoningVisualStep | None,
        next_step: ReasoningVisualStep | None,
        expected_fields: tuple[str, ...],
        prompt_cache_key: str,
    ) -> tuple[dict[str, str], dict[str, object]]:
        """Invoke and validate one prefix-bounded reasoning round."""

        request = _request_payload(
            manifest=manifest,
            visible_media_ids=visible_media_ids,
            image_sources=image_sources,
            completed_step=completed_step,
            next_step=next_step,
            expected_fields=expected_fields,
        )
        if not newly_visible_media_ids:
            raise ValueError("newly_visible_media_ids must not be empty")
        if any(
            media_id not in visible_media_ids for media_id in newly_visible_media_ids
        ):
            raise ValueError("newly visible media must belong to the visible prefix")
        image_urls = await run_io_bound(
            _new_image_data_urls,
            newly_visible_media_ids,
            image_sources,
            image_data_url_cache,
            task_name="interleave_reasoning.encode_new_images",
        )
        request_message = multimodal_message(
            "user",
            text=canonical_json_text(request),
            image_urls=image_urls,
        )
        prompt_cache_enabled = self._prompt_cache_enabled()
        messages: list[ChatMessage] = [*message_history]
        if prompt_cache_enabled:
            for index in range(len(messages) - 1, 0, -1):
                if messages[index].get("role") == "user":
                    messages[index] = with_prompt_cache_breakpoint(messages[index])
                    break
            messages.append(with_prompt_cache_breakpoint(request_message))
        else:
            messages.append(request_message)
        for attempt in range(1, self.max_response_validation_attempts + 1):
            response = await self._invoke(
                tuple(messages),
                prompt_cache_key=prompt_cache_key,
            )
            try:
                parsed = _parse_response(response, expected_fields)
            except (TypeError, ValueError) as error:
                if attempt >= self.max_response_validation_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="interleave_reasoning.construct_round",
                        attempts=attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            (
                                "The previous response did not satisfy response_schema: "
                                f"{error}. Return only a new JSON object with exactly "
                                "the required fields."
                            ),
                        ),
                    )
                )
                continue
            message_history.extend(
                (
                    request_message,
                    text_message("assistant", canonical_json_text(parsed)),
                )
            )
            return parsed, request
        raise AssertionError("response validation loop terminated unexpectedly")

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        prompt_cache_key: str,
    ) -> Mapping[str, object]:
        """Apply an outer timeout only to injected invokers used by tests."""

        if self.invoke_json is not None:
            return await asyncio.wait_for(
                self._invoke_once(
                    messages,
                    prompt_cache_key=prompt_cache_key,
                ),
                timeout=float(self.request_timeout_seconds),
            )
        return await self._invoke_once(
            messages,
            prompt_cache_key=prompt_cache_key,
        )

    async def _invoke_once(
        self,
        messages: Sequence[ChatMessage],
        *,
        prompt_cache_key: str,
    ) -> Mapping[str, object]:
        """Call the fake invoker or shared VLM JSON facade."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=float(self.temperature),
            retry_policy=self.retry_policy,
            vlm_role="write",
            request_timeout_seconds=float(self.request_timeout_seconds),
            prompt_cache=self._prompt_cache_enabled(),
            prompt_cache_key=(
                prompt_cache_key if self._prompt_cache_enabled() else None
            ),
        )

    def _prompt_cache_enabled(self) -> bool:
        """Enable explicit caching only on supported production OpenAI models."""

        if self.invoke_json is not None or self.vlm_config is None:
            return False
        return supports_openai_explicit_prompt_cache(
            self.model or self.vlm_config.model
        )


def _request_payload(
    *,
    manifest: SpatialInterleaveManifest,
    visible_media_ids: tuple[str, ...],
    image_sources: Mapping[str, ReasoningImageSource],
    completed_step: ReasoningVisualStep | None,
    next_step: ReasoningVisualStep | None,
    expected_fields: tuple[str, ...],
) -> dict[str, object]:
    """Build one GT-conditioned request with exact visible-prefix accounting."""

    index_by_media = {
        media_id: index for index, media_id in enumerate(visible_media_ids, start=1)
    }
    payload: dict[str, object] = {
        "event": (
            "final_readback_and_answer"
            if next_step is None and completed_step is not None
            else (
                "readback_and_next_action"
                if completed_step is not None
                else "initial_action"
            )
        ),
        "response_schema": {field: "non_empty_string" for field in expected_fields},
    }
    if completed_step is None:
        payload["task"] = {
            "question": manifest.question,
            "options": dict(manifest.options),
            "ground_truth_answer": manifest.answer,
        }
        payload["image_inputs"] = [
            {
                "input_index": index,
                "role": image_sources[media_id][2],
            }
            for index, media_id in enumerate(visible_media_ids, start=1)
        ]
    if completed_step is not None:
        payload["completed_helper"] = {
            "input_index": index_by_media[completed_step.helper_media_id],
            "action_kind": completed_step.action_kind,
        }
    if next_step is not None:
        payload["next_action"] = _model_visible_action(next_step, index_by_media)
    return payload


def _model_visible_action(
    step: ReasoningVisualStep,
    index_by_media: Mapping[str, int],
) -> dict[str, object]:
    """Expose parent selection or semantic camera intent, never camera numbers."""

    if step.action_kind == "combine_bev":
        try:
            selected_indices = [index_by_media[item] for item in step.parent_media_ids]
        except KeyError as error:
            raise IncompleteActionLineage(
                f"BEV action parent is not visible: {error.args[0]}"
            ) from error
        return {
            "action_kind": "combine_bev",
            "selected_image_indices": selected_indices,
        }
    return {
        "action_kind": "target_view",
        "camera_intent": step.camera_intent,
    }


def _reasoning_image_sources(
    record: ProcessedRecord,
    source_media_ids: tuple[str, ...],
    steps: tuple[ReasoningVisualStep, ...],
    artifact_store: LocalArtifactStore,
) -> dict[str, ReasoningImageSource]:
    """Resolve source and accepted-helper images used by VLM requests."""

    media_by_id = {media.media_id: media for media in record.media}
    sources: dict[str, ReasoningImageSource] = {}
    missing_sources = set(source_media_ids) - set(media_by_id)
    if missing_sources:
        raise ValueError(
            f"reasoning source media are missing: {sorted(missing_sources)}"
        )
    for media_id in source_media_ids:
        media = media_by_id[media_id]
        if not media.mime_type.startswith("image/"):
            raise ValueError(f"reasoning source media is not an image: {media_id}")
        sources[media_id] = (media.payload, media.mime_type, "source")
    for step in steps:
        media = media_by_id.get(step.helper_media_id)
        if media is None:
            payload: Path | bytes = _verified_image_artifact(
                artifact_store,
                step.helper_artifact,
            )
            mime_type = step.helper_artifact.artifact_type
        else:
            payload, mime_type = _verified_materialized_helper(
                media,
                step.helper_artifact,
            )
        role = "bev_helper" if step.action_kind == "combine_bev" else "target_view"
        sources[step.helper_media_id] = (
            payload,
            mime_type,
            role,
        )
    return sources


def _verified_materialized_helper(
    media: MediaInput,
    artifact: ArtifactRef,
) -> tuple[Path | bytes, str]:
    """Verify one self-contained helper against its accepted artifact digest."""

    if not media.mime_type.startswith("image/"):
        raise ValueError(f"reasoning helper media is not an image: {media.media_id}")
    digest = (
        hashlib.sha256(media.payload).hexdigest()
        if isinstance(media.payload, bytes)
        else file_sha256(media.payload)
    )
    if digest != artifact.sha256:
        raise ValueError(f"reasoning helper media digest mismatch: {media.media_id}")
    return media.payload, media.mime_type


def _cached_image_data_url(
    media_id: str,
    *,
    image_sources: Mapping[str, ReasoningImageSource],
    cache: dict[str, str],
) -> str:
    """Return one record-local encoded image without repeated file reads/base64."""

    cached = cache.get(media_id)
    if cached is not None:
        return cached
    source = image_sources.get(media_id)
    if source is None:
        raise ValueError(f"reasoning image source is missing: {media_id}")
    encoded = image_data_url(source[0], source[1])
    cache[media_id] = encoded
    return encoded


def _new_image_data_urls(
    media_ids: tuple[str, ...],
    image_sources: Mapping[str, ReasoningImageSource],
    cache: dict[str, str],
) -> tuple[str, ...]:
    """Encode one newly visible image group outside the asyncio event loop."""

    return tuple(
        _cached_image_data_url(
            media_id,
            image_sources=image_sources,
            cache=cache,
        )
        for media_id in media_ids
    )


def _parse_response(
    payload: Mapping[str, object],
    expected_fields: tuple[str, ...],
) -> dict[str, str]:
    """Require one exact non-empty string response schema."""

    if set(payload) != set(expected_fields):
        raise ValueError(f"response fields must be exactly {list(expected_fields)!r}")
    parsed: dict[str, str] = {}
    for field_name in expected_fields:
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"response field {field_name} must be non-empty text")
        parsed[field_name] = value.strip()
    return parsed


def _round_payload(
    *,
    round_index: int,
    phase: str,
    request: Mapping[str, object],
    response: Mapping[str, str],
    visible_media_ids: tuple[str, ...],
    image_sources: Mapping[str, ReasoningImageSource],
    prior_reasoning_count: int,
) -> dict[str, object]:
    """Record replayable visibility and response state without image bytes."""

    if type(prior_reasoning_count) is not int or prior_reasoning_count < 0:
        raise ValueError("prior_reasoning_count must be a non-negative integer")
    visible_images = [
        {
            "input_index": index,
            "display_name": f"Image {index}",
            "role": image_sources[media_id][2],
        }
        for index, media_id in enumerate(visible_media_ids, start=1)
    ]
    return {
        "round_index": round_index,
        "phase": phase,
        "visible_image_count": len(visible_images),
        "visible_images": normalize_json(visible_images),
        "completed_helper": normalize_json(request.get("completed_helper")),
        "next_action": normalize_json(request.get("next_action")),
        "future_helper_pixels_visible": False,
        "prior_reasoning_count": prior_reasoning_count,
        "response": dict(response),
    }


def _terminal_payload(
    *,
    status: str,
    reason: str,
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    steps: tuple[ReasoningVisualStep, ...],
    rounds: tuple[Mapping[str, object], ...],
    items: tuple[Mapping[str, object], ...],
    additional_media: tuple[Mapping[str, object], ...],
    provider_identity: Mapping[str, object],
    verification: Mapping[str, object] | None = None,
    diagnostics: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Assemble one terminal portable reasoning result."""

    return {
        "schema_version": INTERLEAVE_REASONING_SCHEMA,
        "status": status,
        "reason": reason,
        "record_id": record.record_id,
        "question": manifest.question,
        "answer_visible_to_vlm": bool(rounds),
        "visual_actions_answer_conditioned": True,
        "prompt_version": INTERLEAVE_REASONING_PROMPT_VERSION,
        "provider": normalize_json(provider_identity),
        "source_media_ids": [image.media_id for image in manifest.images],
        "helper_media_ids": [step.helper_media_id for step in steps],
        "steps": [step.to_dict() for step in steps],
        "rounds": [normalize_json(round_payload) for round_payload in rounds],
        "verification": normalize_json(verification or {}),
        "diagnostics": normalize_json(diagnostics or {}),
        "additional_media": [normalize_json(item) for item in additional_media],
        "items": [normalize_json(item) for item in items],
    }


def _additional_media(
    record: ProcessedRecord,
    steps: tuple[ReasoningVisualStep, ...],
) -> tuple[Mapping[str, object], ...]:
    """Return accepted lineage ancestors absent from the canonical media tuple."""

    existing = {media.media_id for media in record.media}
    return tuple(
        {
            "media_id": step.helper_media_id,
            "artifact": step.helper_artifact.to_dict(),
            "lineage_role": step.lineage_role,
        }
        for step in steps
        if step.helper_media_id not in existing
    )


def _task_text(manifest: SpatialInterleaveManifest) -> str:
    """Render the model-visible user question and options deterministically."""

    if not manifest.options:
        return manifest.question
    options = "\n".join(f"{label}. {text}" for label, text in manifest.options.items())
    return f"{manifest.question}\n\nOptions:\n{options}"


def _verified_image_artifact(
    store: LocalArtifactStore,
    artifact: ArtifactRef,
) -> Path:
    """Resolve one store-owned image and verify its immutable digest."""

    if not artifact.artifact_type.startswith("image/"):
        raise ValueError("reasoning helper artifact must be an image")
    path = store.path_for(artifact)
    if not path.is_file():
        raise FileNotFoundError(f"reasoning helper artifact is missing: {artifact.uri}")
    if file_sha256(path) != artifact.sha256:
        raise ValueError("reasoning helper artifact digest mismatch")
    return path


def _image_dimensions(path: Path) -> tuple[int, int]:
    """Verify one image and return its positive dimensions."""

    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("reasoning helper dimensions must be positive")
    return int(width), int(height)


def _image_extension(artifact: ArtifactRef) -> str:
    """Return the canonical extension for one supported helper image."""

    if artifact.artifact_type == "image/png":
        return "png"
    if artifact.artifact_type in {"image/jpeg", "image/jpg"}:
        return "jpg"
    raise ValueError(f"unsupported reasoning helper type: {artifact.artifact_type}")


def _mapping_sequence(
    value: object,
    name: str,
) -> tuple[Mapping[str, object], ...]:
    """Read one JSON array of mappings."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{name} must be a JSON array")
    if any(not isinstance(item, Mapping) for item in value):
        raise TypeError(f"{name} must contain JSON objects")
    return tuple(value)  # type: ignore[arg-type]


def _artifact(payload: Mapping[str, object], key: str) -> ArtifactRef:
    """Parse one required artifact mapping."""

    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be an artifact object")
    return ArtifactRef.from_mapping(value)


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value
