"""Answer-guided target-view planner backed by the shared JSON VLM facade."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewPlannerConfig
from data.target_view.contracts.planner import (
    MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT,
    StopTargetViewPlanning,
    TargetViewPlannerAction,
    parse_target_view_planner_action,
)
from data.target_view.contracts.planning import TargetViewPlannerContext
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.vlm_context import (
    ArtifactImageUriResolver,
    default_target_view_artifact_image_uri,
    resolve_target_view_artifact_image,
    target_view_context_image_urls,
)
from data.target_view.engine.xz_planner_map import XZPlannerMapScene
from data.target_view.prompts.builders import (
    TARGET_VIEW_PLANNER_PROMPT_VERSION,
    build_target_view_candidate_feedback_event,
    build_target_view_initial_stop_rejected_event,
    build_target_view_orientation_tool_event,
    build_target_view_planner_bootstrap_prompt,
    build_target_view_planner_budget_event,
    build_target_view_planner_validation_error_event,
    target_view_planner_system_prompt,
    target_view_planner_system_template_text,
)
from data.utils.async_cpu import run_io_bound
from data.utils.json import canonical_json_text
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    build_prompt_cache_key,
    invoke_vlm_json_async,
    multimodal_message,
    supports_openai_explicit_prompt_cache,
    text_message,
    vlm_json_request_options,
    with_prompt_cache_breakpoint,
)


VLMJsonInvoker: TypeAlias = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]


class TargetViewPlanner(Protocol):
    """Choose the next Stage7 tool action from frozen scene evidence."""

    name: str

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        context: TargetViewPlannerContext,
    ) -> TargetViewPlannerAction:
        """Return one validated action using planner-only task supervision."""


@dataclass(frozen=True)
class OpenAIJsonTargetViewPlanner:
    """Stateless target-view planner using an OpenAI-compatible JSON VLM."""

    artifact_image_uri_resolver: ArtifactImageUriResolver | None = None
    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    config: TargetViewPlannerConfig = field(default_factory=TargetViewPlannerConfig)
    name: str = "openai_json_target_view_planner"
    version: str = "v4"

    def __post_init__(self) -> None:
        """Require explicit production VLM config and valid request parameters."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        if self.invoke_json is None and self.artifact_image_uri_resolver is None:
            raise ValueError(
                "artifact_image_uri_resolver is required on the production path"
            )
        if self.model is not None and not self.model:
            raise ValueError("model override must not be empty")
        if not isinstance(self.config, TargetViewPlannerConfig):
            raise TypeError("config must be TargetViewPlannerConfig")

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        context: TargetViewPlannerContext,
    ) -> TargetViewPlannerAction:
        """Build complete history, request one JSON action, and validate it."""

        messages = await run_io_bound(
            self._messages,
            record=record,
            manifest=manifest,
            scene=scene,
            context=context,
            task_name="target_view.encode_planner_context",
        )
        request_messages = list(messages)
        prompt_cache_key = build_prompt_cache_key(
            "target_view_planner",
            record.record_id,
        )
        for attempt in range(1, self.config.max_action_validation_attempts + 1):
            response = await self._invoke(
                tuple(request_messages),
                prompt_cache_key=prompt_cache_key,
            )
            try:
                return parse_target_view_planner_action(response, scene.evidence)
            except (TypeError, ValueError) as error:
                if attempt >= self.config.max_action_validation_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="target_view.choose_action",
                        attempts=attempt,
                    ) from error
                request_messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            build_target_view_planner_validation_error_event(
                                error=error,
                                failed_attempt=attempt,
                                max_attempts=(
                                    self.config.max_action_validation_attempts
                                ),
                            ),
                        ),
                    )
                )
        raise AssertionError("planner validation retry loop terminated unexpectedly")

    def build_config(self) -> dict[str, object]:
        """Return credential-free planner, prompt, and tool-schema identity."""

        template = target_view_planner_system_template_text()
        prompt_cache_enabled = self._prompt_cache_enabled()
        return {
            "vlm_role": "planner",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "config": self.config.to_dict(),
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
                    "system_bootstrap_and_two_latest_replayed_turns"
                    if prompt_cache_enabled
                    else None
                ),
            },
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "custom_vlm_invoker": self.invoke_json is not None,
            "custom_artifact_image_uri_resolver": (
                self.artifact_image_uri_resolver is not None
            ),
            "history_mode": "stateless_replay_from_typed_turns",
            "response_validation": {
                "schema": "exact_single_tool_use",
                "invalid_response_policy": "corrective_retry",
                "max_attempts": self.config.max_action_validation_attempts,
                "planner_step_charge_per_attempt": False,
            },
            "camera_pose_validation": {
                "max_abs_normalized_vertical_forward_component": (
                    MAX_ABSOLUTE_VERTICAL_FORWARD_COMPONENT
                ),
                "invalid_pose_policy": "corrective_retry",
            },
            "prompt_version": TARGET_VIEW_PLANNER_PROMPT_VERSION,
            "system_prompt_sha256": hashlib.sha256(
                template.encode("utf-8")
            ).hexdigest(),
            "answer_visible_to_planner": True,
            "image_order": (
                "role_neutral_scene_images_in_packet_input_index_order_then_"
                "source_only_xz_planner_map"
            ),
            "planner_reference_map": {
                "required_scene_type": "XZPlannerMapScene",
                "point_source": "source_images_only",
                "input_camera_policy": (
                    "source_and_accepted_bev_helper_cameras_role_neutral"
                ),
                "helper_camera_occlusion_vote": False,
                "fixed_fov_degrees": 90.0,
            },
            "tool_schemas": {
                "select_camera_pose": {
                    "fields": [
                        "camera_position_xyz",
                        "camera_forward_xyz",
                        "reason_summary",
                    ],
                    "coordinate_frame": "frozen_scene_planner_frame",
                },
                "inspect_object_orientation": {
                    "fields": ["image_id", "object_name", "bbox_xyxy"],
                    "object_name_semantics": "free_form_bbox_instance_name",
                    "bbox_coordinate_system": "integer_normalized_0_1000",
                },
                "stop": {
                    "fields": ["reason_summary"],
                    "requires_verified_target_view": True,
                },
            },
        }

    def _messages(
        self,
        *,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        context: TargetViewPlannerContext,
    ) -> tuple[dict[str, object], ...]:
        """Build deterministic source/guide context plus typed tool history."""

        prompt_cache_enabled = self._prompt_cache_enabled()
        planner_map = (
            scene.planner_reference_map
            if isinstance(scene, XZPlannerMapScene)
            else None
        )
        if self.invoke_json is None and planner_map is None:
            raise TypeError("production planner requires XZPlannerMapScene")
        image_urls = target_view_context_image_urls(
            record,
            manifest,
            scene,
        )
        resolver = (
            self.artifact_image_uri_resolver or default_target_view_artifact_image_uri
        )
        if planner_map is not None:
            image_urls = (
                *image_urls,
                resolve_target_view_artifact_image(
                    planner_map.image_artifact,
                    resolver,
                ),
            )
        messages: list[dict[str, object]] = [
            text_message(
                "system",
                target_view_planner_system_prompt(),
                prompt_cache_breakpoint=prompt_cache_enabled,
            ),
            multimodal_message(
                "user",
                text=build_target_view_planner_bootstrap_prompt(
                    manifest,
                    scene.evidence,
                    planner_map,
                ),
                image_urls=image_urls,
                prompt_cache_breakpoint=prompt_cache_enabled,
            ),
        ]
        latest_precheck_failure_index = max(
            (
                index
                for index, turn in enumerate(context.prior_turns)
                if turn.candidate_feedback is not None
                and turn.candidate_feedback.event == "candidate_precheck_failed"
            ),
            default=None,
        )
        replay_boundary_indexes: list[int] = []
        for turn_index, turn in enumerate(context.prior_turns):
            messages.append(text_message("assistant", _compact_action(turn.action)))
            if isinstance(turn.action, StopTargetViewPlanning):
                messages.append(
                    text_message(
                        "user",
                        build_target_view_initial_stop_rejected_event(),
                    )
                )
            if turn.orientation_result is not None:
                orientation_images = [
                    resolve_target_view_artifact_image(artifact, resolver)
                    for artifact in turn.orientation_result.planner_image_artifacts
                ]
                messages.append(
                    multimodal_message(
                        "user",
                        text=build_target_view_orientation_tool_event(
                            turn.orientation_result
                        ),
                        image_urls=orientation_images,
                    )
                )
            if turn.candidate_feedback is not None:
                include_feedback_image = (
                    turn.candidate_feedback.event != "candidate_precheck_failed"
                    or turn_index == latest_precheck_failure_index
                )
                feedback_text = build_target_view_candidate_feedback_event(
                    turn.candidate_feedback,
                    include_image=include_feedback_image,
                )
                feedback_images = (
                    [
                        resolve_target_view_artifact_image(artifact, resolver)
                        for artifact in (
                            turn.candidate_feedback.planner_image_artifacts
                        )
                    ]
                    if include_feedback_image
                    else []
                )
                if feedback_images:
                    messages.append(
                        multimodal_message(
                            "user",
                            text=feedback_text,
                            image_urls=feedback_images,
                        )
                    )
                else:
                    messages.append(text_message("user", feedback_text))
            replay_boundary_indexes.append(len(messages) - 1)
        if prompt_cache_enabled:
            for index in replay_boundary_indexes[-2:]:
                messages[index] = with_prompt_cache_breakpoint(messages[index])
        messages.append(
            text_message("user", build_target_view_planner_budget_event(context))
        )
        return tuple(messages)

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
        *,
        prompt_cache_key: str,
    ) -> Mapping[str, object]:
        """Call an injected fake or the shared OpenAI-compatible JSON facade."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.config.temperature,
            retry_policy=self.retry_policy,
            vlm_role="planner",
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


def _compact_action(action: TargetViewPlannerAction) -> str:
    """Serialize one canonical action for assistant history replay."""

    return canonical_json_text(action.to_dict())
