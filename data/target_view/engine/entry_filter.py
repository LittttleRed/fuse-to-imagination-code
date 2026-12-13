"""Answer-free VLM gate for skipping target view when BEV is sufficient."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewEntryFilterConfig
from data.target_view.contracts.entry_filter import (
    TargetViewEntryDecision,
    TargetViewEntryFilterResult,
    parse_target_view_entry_filter_response,
    target_view_entry_filter_prompt_sha256,
)
from data.target_view.engine.scene_inputs import collect_target_view_scene_images
from data.target_view.engine.vlm_context import target_view_entry_filter_image_urls
from data.target_view.prompts.builders import (
    TARGET_VIEW_ENTRY_FILTER_PROMPT_VERSION,
    build_target_view_entry_filter_prompt,
    target_view_entry_filter_system_prompt,
    target_view_entry_filter_system_template_text,
)
from data.utils.async_cpu import run_io_bound
from data.utils.json import canonical_json_text
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    invoke_vlm_json_async,
    multimodal_message,
    text_message,
    vlm_json_request_options,
)


VLMJsonInvoker: TypeAlias = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]


class TargetViewEntryFilter(Protocol):
    """Decide whether accepted BEV evidence makes target view redundant."""

    name: str

    async def evaluate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewEntryFilterResult:
        """Return one strict answer-free filtering decision."""


@dataclass(frozen=True)
class OpenAIJsonTargetViewEntryFilter:
    """Evaluate BEV sufficiency with the planner VLM role."""

    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    config: TargetViewEntryFilterConfig = field(
        default_factory=TargetViewEntryFilterConfig
    )
    name: str = "openai_json_target_view_entry_filter"
    version: str = "v2"

    def __post_init__(self) -> None:
        """Require explicit production VLM configuration and valid policy."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        if self.model is not None and not self.model:
            raise ValueError("model override must not be empty")
        if not isinstance(self.config, TargetViewEntryFilterConfig):
            raise TypeError("config must be TargetViewEntryFilterConfig")

    async def evaluate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewEntryFilterResult:
        """Validate inputs, invoke the VLM, and preserve decision provenance."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        if not isinstance(manifest, SpatialInterleaveManifest):
            raise TypeError("manifest must be SpatialInterleaveManifest")
        if not isinstance(bev_trajectory, Mapping):
            raise TypeError("bev_trajectory must be a mapping")
        scene_images = collect_target_view_scene_images(
            record,
            manifest,
            bev_trajectory,
        )
        prompt = build_target_view_entry_filter_prompt(manifest, scene_images)
        image_urls = await run_io_bound(
            target_view_entry_filter_image_urls,
            manifest,
            scene_images,
            task_name="target_view.encode_entry_filter_context",
        )
        messages: list[ChatMessage] = [
            text_message("system", target_view_entry_filter_system_prompt()),
            multimodal_message(
                "user",
                text=prompt,
                image_urls=image_urls,
            ),
        ]
        response: Mapping[str, object] | None = None
        decision: TargetViewEntryDecision | None = None
        reason_summary: str | None = None
        for attempt in range(1, self.config.max_response_validation_attempts + 1):
            response = await self._invoke(tuple(messages))
            try:
                decision, reason_summary = parse_target_view_entry_filter_response(
                    response
                )
                break
            except (TypeError, ValueError) as error:
                if attempt >= self.config.max_response_validation_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="target_view.filter_entry",
                        attempts=attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            canonical_json_text(
                                {
                                    "event": "target_view_entry_filter_response_rejected",
                                    "validation_error": str(error),
                                    "instruction": (
                                        "Return only decision and reason_summary using "
                                        "the exact schema from the system prompt."
                                    ),
                                }
                            ),
                        ),
                    )
                )
        if response is None or decision is None or reason_summary is None:
            raise AssertionError("entry-filter validation loop ended unexpectedly")
        source_ids = tuple(image.image_id for image in manifest.images)
        helper_ids = tuple(
            image.image_id
            for image in scene_images[len(source_ids) :]
            if image.kind == "accepted_bev_helper"
        )
        return TargetViewEntryFilterResult(
            decision=decision,
            reason_summary=reason_summary,
            source_image_ids=source_ids,
            accepted_bev_helper_ids=helper_ids,
            prompt_version=TARGET_VIEW_ENTRY_FILTER_PROMPT_VERSION,
            prompt_sha256=target_view_entry_filter_prompt_sha256(prompt),
            response=response,
        )

    def build_config(self) -> dict[str, object]:
        """Return credential-free filtering and prompt identity."""

        template = target_view_entry_filter_system_template_text()
        return {
            "vlm_role": "planner",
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
            "prompt_version": TARGET_VIEW_ENTRY_FILTER_PROMPT_VERSION,
            "system_prompt_sha256": hashlib.sha256(
                template.encode("utf-8")
            ).hexdigest(),
            "answer_visible_to_filter": False,
            "image_context": "latest_accepted_bev_helper_only",
            "response_schema": {
                "top_level_fields": ["decision", "reason_summary"],
                "decision_values": ["bev_sufficient", "target_view_required"],
                "invalid_response_policy": "corrective_retry",
            },
        }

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
            vlm_role="planner",
            request_timeout_seconds=self.config.request_timeout_seconds,
        )
