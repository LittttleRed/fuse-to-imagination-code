"""Annotation-VLM key-object selection for target-view planning."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

from data.pipeline.record import MediaInput, ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewKeyObjectConfig
from data.target_view.contracts.key_objects import (
    TargetViewKeyObjectSelection,
    parse_target_view_key_objects,
)
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.target_view.prompts.builders import (
    TARGET_VIEW_KEY_OBJECT_PROMPT_VERSION,
    build_target_view_key_object_prompt,
    target_view_key_object_template_text,
)
from data.utils.async_cpu import run_io_bound
from data.utils.json import canonical_json_text
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    image_data_url,
    invoke_vlm_json_async,
    multimodal_message,
    text_message,
    vlm_json_request_options,
)


VLMJsonInvoker: TypeAlias = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]


class TargetViewKeyObjectSelector(Protocol):
    """Select strict scene-image object points for one target-view record."""

    name: str

    async def select(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene_images: tuple[TargetViewSceneImage, ...],
    ) -> TargetViewKeyObjectSelection:
        """Return one validated selection without consuming the answer."""


@dataclass(frozen=True)
class OpenAIJsonTargetViewKeyObjectSelector:
    """Select target-view anchors with the data-annotation VLM role."""

    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    config: TargetViewKeyObjectConfig = field(default_factory=TargetViewKeyObjectConfig)
    name: str = "openai_json_target_view_key_objects"
    version: str = "v3"

    def __post_init__(self) -> None:
        """Require explicit VLM configuration on the production path."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        if self.model is not None and not self.model:
            raise ValueError("model override must not be empty")
        if not isinstance(self.config, TargetViewKeyObjectConfig):
            raise TypeError("config must be TargetViewKeyObjectConfig")

    async def select(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene_images: tuple[TargetViewSceneImage, ...],
    ) -> TargetViewKeyObjectSelection:
        """Select strict objects from all scene images and preserve provenance."""

        prompt = build_target_view_key_object_prompt(
            manifest,
            scene_images,
            max_objects=self.config.max_objects,
        )
        image_urls = await run_io_bound(
            _key_object_image_urls,
            record,
            scene_images,
            task_name="target_view.encode_key_object_context",
        )
        messages = [multimodal_message("user", text=prompt, image_urls=image_urls)]
        image_ids = tuple(image.image_id for image in scene_images)
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            response = await self._invoke(messages)
            try:
                objects = parse_target_view_key_objects(
                    response,
                    image_ids=image_ids,
                    max_objects=self.config.max_objects,
                )
            except (TypeError, ValueError) as error:
                if attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="target_view.select_key_objects",
                        attempts=attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            canonical_json_text(
                                {
                                    "event": "target_view_key_objects_rejected",
                                    "validation_error": str(error),
                                    "instruction": (
                                        "Return only a JSON object matching the exact "
                                        "objects schema in the original prompt."
                                    ),
                                }
                            ),
                        ),
                    )
                )
                continue
            return TargetViewKeyObjectSelection(
                objects=objects,
                image_ids=image_ids,
                prompt_version=TARGET_VIEW_KEY_OBJECT_PROMPT_VERSION,
                prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                response=response,
            )
        raise AssertionError("key-object validation retry loop ended unexpectedly")

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Call an injected fake or the shared OpenAI-compatible JSON facade."""

        if self.invoke_json is not None:
            return await asyncio.wait_for(
                self.invoke_json(messages),
                timeout=self.config.request_timeout_seconds,
            )
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.config.temperature,
            retry_policy=self.retry_policy,
            vlm_role="annotation",
            request_timeout_seconds=self.config.request_timeout_seconds,
        )

    def build_config(self) -> dict[str, object]:
        """Return credential-free selector, prompt, and response identity."""

        template = target_view_key_object_template_text()
        return {
            "vlm_role": "data_annotation",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "config": self.config.to_dict(),
            "custom_vlm_invoker": self.invoke_json is not None,
            "prompt_version": TARGET_VIEW_KEY_OBJECT_PROMPT_VERSION,
            "prompt_template_sha256": hashlib.sha256(
                template.encode("utf-8")
            ).hexdigest(),
            "response_schema": {
                "top_level_fields": ["objects"],
                "object_fields": [
                    "object_name",
                    "image_id",
                    "point_xy",
                ],
            },
        }


def _key_object_image_urls(
    record: ProcessedRecord,
    scene_images: tuple[TargetViewSceneImage, ...],
) -> tuple[str, ...]:
    """Encode scene images outside the event loop in reconstruction order."""

    return tuple(
        image_data_url(image.payload, _scene_image_mime_type(record, image))
        for image in scene_images
    )


def _scene_image_mime_type(
    record: ProcessedRecord,
    image: TargetViewSceneImage,
) -> str:
    """Resolve one scene image MIME type from source or artifact provenance."""

    if image.upstream_artifact is not None:
        return image.upstream_artifact.artifact_type
    return _source_media(record, image.media_id).mime_type


def _source_media(record: ProcessedRecord, media_id: str) -> MediaInput:
    """Return one source media payload by canonical media id."""

    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")
