"""One-shot camera-aware planner for hard-case Combine-BEV records."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import TypeAlias

from data.combine_bev.contracts.fusion_plan import (
    HardCaseFusionPlan,
    INPUTS_PER_FUSION_STEP,
    parse_hard_case_fusion_plan,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.engine.camera_context import validate_camera_context_payload
from data.pipeline.record import ProcessedRecord
from data.utils.async_cpu import run_cpu_bound
from data.utils.json import canonical_json_text, normalize_json
from data.utils.provider_failure import invalid_provider_response_schema
from data.utils.text_resource import read_text_resource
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
DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "prompts/templates/combine_bev_hard_case_plan_system.txt"
)


@dataclass(frozen=True)
class HardCasePlanResult:
    """Validated complete plan and provider diagnostics for one record."""

    plan: HardCaseFusionPlan
    planner_input: Mapping[str, object]
    raw_responses: tuple[Mapping[str, object], ...]
    semantic_attempts: int

    def to_dict(self) -> dict[str, object]:
        """Return portable planning provenance."""

        return {
            "schema_version": "combine_bev/hard_case_plan_result/v1",
            "planner_input": normalize_json(self.planner_input),
            "raw_responses": [normalize_json(item) for item in self.raw_responses],
            "semantic_attempts": self.semantic_attempts,
            "plan": self.plan.to_dict(),
        }


@dataclass(frozen=True)
class OpenAIJsonHardCaseBevPlanner:
    """Request and validate one complete fusion tree for four-plus-image tasks."""

    max_plan_steps: int = 4
    vlm_config: VLMConfig | None = None
    invoke_json: VLMJsonInvoker | None = None
    model: str | None = None
    temperature: float = 0.0
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    prompt_path: Path = DEFAULT_PROMPT_PATH
    name: str = "openai_json_hard_case_bev_planner"

    def __post_init__(self) -> None:
        """Validate planner configuration and prompt ownership."""

        if type(self.max_plan_steps) is not int or self.max_plan_steps <= 0:
            raise ValueError("max_plan_steps must be a positive integer")
        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")
        prompt_path = Path(self.prompt_path).expanduser().resolve()
        if not prompt_path.is_file():
            raise FileNotFoundError(
                f"hard-case planner prompt is missing: {prompt_path}"
            )
        object.__setattr__(self, "prompt_path", prompt_path)

    def build_config(self) -> dict[str, object]:
        """Return complete planner identity for transform hashing."""

        prompt = self._system_prompt()
        return {
            "planning_mode": "one_shot_complete_fusion_tree",
            "input_schema": "frozen_source_camera_context/v1",
            "inputs_per_step": list(INPUTS_PER_FUSION_STEP),
            "require_all_sources_in_final_lineage": False,
            "max_plan_steps": self.max_plan_steps,
            "overlap_evidence": "omitted",
            "generated_image_feedback": "omitted",
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "vlm_role": "hard_case_planner",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": self.temperature,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "custom_vlm_invoker": self.invoke_json is not None,
        }

    def preflight(self) -> None:
        """Validate the external prompt without issuing provider requests."""

        self._system_prompt()

    async def plan(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> HardCasePlanResult:
        """Request one complete plan and retry only invalid response schemas."""

        source_image_ids = tuple(image.image_id for image in manifest.images)
        if len(source_image_ids) < 4:
            raise ValueError("hard-case planning requires at least four source images")
        planner_input = _planner_payload(
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            max_plan_steps=self.max_plan_steps,
        )
        messages: list[ChatMessage] = [
            text_message("system", self._system_prompt()),
            await run_cpu_bound(
                _source_multimodal_message,
                record,
                manifest,
                planner_input,
                task_name="combine_bev.build_hard_case_planner_message",
            ),
        ]
        responses: list[Mapping[str, object]] = []
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            response = dict(await self._invoke(messages))
            normalized = normalize_json(response)
            if not isinstance(normalized, Mapping):
                raise TypeError("normalized planner response must be a JSON object")
            responses.append(normalized)
            try:
                plan = parse_hard_case_fusion_plan(
                    response,
                    source_image_ids=source_image_ids,
                    max_plan_steps=self.max_plan_steps,
                )
            except (TypeError, ValueError) as error:
                if attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="combine_bev.hard_case_plan",
                        attempts=attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(response)),
                        text_message(
                            "user",
                            (
                                f"The previous fusion plan was invalid: {error}. "
                                "Return one corrected JSON object that follows the "
                                "complete-plan schema and planning_contract exactly."
                            ),
                        ),
                    )
                )
                continue
            return HardCasePlanResult(
                plan=plan,
                planner_input=planner_input,
                raw_responses=tuple(responses),
                semantic_attempts=attempt,
            )
        raise AssertionError("hard-case planner retry loop ended unexpectedly")

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Call the injected invoker or shared OpenAI-compatible facade."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.temperature,
            retry_policy=self.retry_policy,
            vlm_role="hard_case_planner",
        )

    def _system_prompt(self) -> str:
        """Read the production-owned hard-case planner prompt."""

        prompt = read_text_resource(self.prompt_path, strip=True)
        if not prompt:
            raise ValueError("hard-case planner prompt must not be empty")
        return prompt


def _planner_payload(
    *,
    manifest: CombineBevManifest,
    estimated_evidence: Mapping[str, object],
    max_plan_steps: int,
) -> dict[str, object]:
    """Build the camera-only one-shot planner payload."""

    camera_payload = estimated_evidence.get("camera_context")
    if not isinstance(camera_payload, Mapping):
        raise TypeError("estimated_evidence.camera_context must be a JSON object")
    source_ids = tuple(image.image_id for image in manifest.images)
    camera_context = validate_camera_context_payload(
        camera_payload,
        source_image_ids=source_ids,
    )
    source_numbers = tuple(int(value) for value in source_ids)
    generated_start = max(source_numbers) + 1
    return {
        "question": manifest.question,
        "answer": manifest.answer,
        "scene": camera_context["scene"],
        "images": camera_context["images"],
        "planning_contract": {
            "mode": "one_shot_complete_fusion_tree",
            "source_image_ids": list(source_ids),
            "generated_image_ids": [
                str(generated_start + offset) for offset in range(max_plan_steps)
            ],
            "inputs_per_step": list(INPUTS_PER_FUSION_STEP),
            "max_plan_steps": max_plan_steps,
            "require_all_sources_in_final_lineage": False,
        },
    }


def _source_multimodal_message(
    record: ProcessedRecord,
    manifest: CombineBevManifest,
    payload: Mapping[str, object],
) -> ChatMessage:
    """Attach every ordered source image to the compact camera payload."""

    media_by_id = {media.media_id: media for media in record.media}
    image_urls: list[str] = []
    for image in manifest.images:
        media = media_by_id.get(image.media_id)
        if media is None:
            raise ValueError(f"record is missing source media: {image.media_id}")
        image_urls.append(image_data_url(media.payload, media.mime_type))
    return multimodal_message(
        "user",
        text=canonical_json_text(payload),
        image_urls=image_urls,
    )
