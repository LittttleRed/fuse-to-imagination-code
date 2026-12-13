"""Provider-agnostic Combine-BEV visual trajectory loop."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from PIL import Image

from data.combine_bev.contracts.fusion_plan import HardCaseFusionPlan
from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import (
    PlannerKeyObject,
    validate_key_object_coverage,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.planner import (
    PlannerAction,
    parse_planner_action_for_pool,
)
from data.combine_bev.contracts.pool import (
    next_generated_image_id,
    register_generated_image,
    source_image_pool,
)
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    GenerationAttempt,
    ImagePoolEntry,
    VerifierSummary,
    VisualTrajectoryState,
)
from data.combine_bev.engine.generation_policy import requires_content_verification
from data.combine_bev.engine.hard_case_planner import HardCasePlanResult
from data.combine_bev.engine.plan_post_verifier import FusionPlanPostVerification
from data.combine_bev.engine.routing import (
    direct_annotation_image_ids,
    direct_annotation_routing_config,
)
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.target_view.engine.qwen_postprocess import (
    QwenCompletionQualityExhaustedError,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json
from data.utils.provider_failure import (
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
)


VISUAL_TRAJECTORY_SCHEMA = "combine_bev/visual_trajectory/v4"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BevTrajectoryContext:
    """Transient state visible to planner and generation providers."""

    step_index: int
    image_pool: tuple[ImagePoolEntry, ...]
    attempts: tuple[GenerationAttempt, ...]


@dataclass(frozen=True)
class BevTrajectoryLoopConfig:
    """Bounded execution limits for one Combine-BEV trajectory loop."""

    max_planner_steps: int = 8
    max_generation_attempts_per_selection: int = 2
    stop_verifiers_on_first_failure: bool = True

    def __post_init__(self) -> None:
        """Validate loop budgets."""

        if self.max_planner_steps <= 0:
            raise ValueError("max_planner_steps must be positive")
        if self.max_generation_attempts_per_selection <= 0:
            raise ValueError("max_generation_attempts_per_selection must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "max_planner_steps": self.max_planner_steps,
            "max_generation_attempts_per_selection": (
                self.max_generation_attempts_per_selection
            ),
            "stop_verifiers_on_first_failure": self.stop_verifiers_on_first_failure,
        }


class BevPlanner(Protocol):
    """Planner that chooses which current pool images should be fused next."""

    name: str

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
    ) -> PlannerAction:
        """Return the next planner action for the current image pool."""

    def notify_initial_stop_rejected(self, record_id: str) -> None:
        """Tell the planner that a stop before any fusion is not valid."""


class HardCaseBevPlanner(Protocol):
    """Planner that returns one complete fusion tree for a hard record."""

    name: str

    async def plan(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> HardCasePlanResult:
        """Return one validated complete plan."""


class FusionPlanVerifier(Protocol):
    """Verifier that rejects or repairs a complete plan before generation."""

    name: str

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        plan: HardCaseFusionPlan,
    ) -> FusionPlanPostVerification:
        """Return the effective plan and persisted diagnostics."""


class BevKeyObjectAnnotator(Protocol):
    """Annotation model that points objects in a code-fixed image selection."""

    name: str

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Return validated key-object points for every selected image."""


class BevGeometryGuideRenderer(Protocol):
    """Renderer that creates one geometry guide for selected images."""

    name: str

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
    ) -> None:
        """Prepare reconstruction state without rendering a guide artifact."""

    async def render(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
    ) -> GeometryGuideArtifacts:
        """Render a BEV geometry guide for one generation attempt."""


class BevImageGenerator(Protocol):
    """Generator that turns selected images and a geometry guide into a helper."""

    name: str

    def requires_geometry_guide(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        selected_image_ids: tuple[str, ...],
        attempt_index: int,
    ) -> bool:
        """Return whether the prepared selection must render a geometry guide."""

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts | None,
        attempt_index: int,
    ) -> ArtifactRef:
        """Generate one candidate helper from annotated references and its guide."""


class BevVerifier(Protocol):
    """Verifier that decides whether a generated helper is acceptable."""

    name: str

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        geometry_guide: ArtifactRef,
        generated_image: ArtifactRef,
        attempt_index: int,
    ) -> VerifierSummary:
        """Return one verifier summary for a generated helper."""


@dataclass(frozen=True)
class BevTrajectoryLoop:
    """Construct a verified BEV trajectory with injected model providers."""

    planner: BevPlanner
    guide_renderer: BevGeometryGuideRenderer
    image_generator: BevImageGenerator
    verifiers: tuple[BevVerifier, ...]
    key_object_annotator: BevKeyObjectAnnotator | None = None
    hard_case_planner: HardCaseBevPlanner | None = None
    fusion_plan_verifier: FusionPlanVerifier | None = None
    artifact_store: LocalArtifactStore | None = None
    config: BevTrajectoryLoopConfig = field(default_factory=BevTrajectoryLoopConfig)
    name: str = "combine_bev_loop"
    version: str = "v4"

    def __post_init__(self) -> None:
        """Validate provider identities and verifier coverage."""

        _validate_named_provider(self.planner, "planner")
        if self.hard_case_planner is not None:
            _validate_named_provider(self.hard_case_planner, "hard_case_planner")
        if self.fusion_plan_verifier is not None:
            _validate_named_provider(
                self.fusion_plan_verifier,
                "fusion_plan_verifier",
            )
        if self.key_object_annotator is not None:
            _validate_named_provider(self.key_object_annotator, "key_object_annotator")
        _validate_named_provider(self.guide_renderer, "guide_renderer")
        _validate_named_provider(self.image_generator, "image_generator")
        if not self.verifiers:
            raise ValueError("at least one verifier is required")
        for index, verifier in enumerate(self.verifiers):
            _validate_named_provider(verifier, f"verifiers[{index}]")

    def build_config(self) -> dict[str, object]:
        """Return effective loop configuration for build identity."""

        value: dict[str, object] = {
            "config": self.config.to_dict(),
            "direct_annotation_routing": direct_annotation_routing_config(),
            "planner": provider_identity(self.planner),
            "guide_renderer": provider_identity(self.guide_renderer),
            "image_generator": provider_identity(self.image_generator),
            "verifiers": [provider_identity(verifier) for verifier in self.verifiers],
        }
        if self.key_object_annotator is not None:
            value["key_object_annotator"] = provider_identity(self.key_object_annotator)
        if self.hard_case_planner is not None:
            value["hard_case_planner"] = provider_identity(self.hard_case_planner)
        if self.fusion_plan_verifier is not None:
            value["fusion_plan_verifier"] = provider_identity(self.fusion_plan_verifier)
        if self.artifact_store is not None:
            value["artifact_store"] = self.artifact_store.to_dict()
        return value

    def preflight(self) -> None:
        """Validate nested provider runtimes before consuming source records."""

        components: tuple[object, ...] = (
            self.planner,
            self.guide_renderer,
            self.image_generator,
            *self.verifiers,
        )
        if self.key_object_annotator is not None:
            components = (self.key_object_annotator, *components)
        if self.hard_case_planner is not None:
            components = (self.hard_case_planner, *components)
        if self.fusion_plan_verifier is not None:
            components = (self.fusion_plan_verifier, *components)
        for component in components:
            _run_component_preflight(component)

    def materialize_record(
        self,
        record: ProcessedRecord,
        trajectory: Mapping[str, object],
    ) -> ProcessedRecord:
        """Attach accepted helper images as canonical generation media."""

        if self.artifact_store is None:
            if _generated_entries(trajectory):
                raise ValueError("artifact_store is required to materialize helpers")
            return record

        existing_media_ids = {media.media_id for media in record.media}
        media: list[MediaInput] = list(record.media)
        items: list[RecordItem] = list(record.items)
        for entry in _generated_entries(trajectory):
            image_id = _required_string(entry, "image_id")
            artifact_payload = entry.get("artifact")
            if not isinstance(artifact_payload, Mapping):
                raise TypeError("generated image-pool entries require artifact")
            artifact = ArtifactRef.from_mapping(artifact_payload)
            media_id = f"combine_bev_helper_{image_id}"
            if media_id in existing_media_ids:
                continue

            image_path = self.artifact_store.path_for(artifact)
            width, height = _image_dimensions(image_path)
            media.append(
                MediaInput(
                    media_id=media_id,
                    extension=_media_extension(artifact, image_path),
                    mime_type=artifact.artifact_type,
                    payload=image_path,
                    width=width,
                    height=height,
                )
            )
            items.append(
                RecordItem(
                    type="image",
                    role="assistant",
                    media_id=media_id,
                    media_role="generation",
                )
            )
            existing_media_ids.add(media_id)
        return replace(record, media=tuple(media), items=tuple(items))

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Run the BEV loop and release record-scoped provider state."""

        try:
            return await self._construct(record, manifest, estimated_evidence)
        finally:
            try:
                _clear_record_planner_state(self.planner, record.record_id)
            finally:
                try:
                    _clear_record_annotator_state(
                        self.key_object_annotator,
                        record.record_id,
                    )
                finally:
                    try:
                        _clear_record_guide_state(
                            self.guide_renderer,
                            record.record_id,
                        )
                    finally:
                        _clear_record_verifier_state(
                            self.verifiers,
                            record.record_id,
                        )

    async def _construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Run the BEV loop and return a portable visual-trajectory payload."""

        evidence = freeze_json(estimated_evidence)
        if not isinstance(evidence, Mapping):
            raise TypeError("estimated_evidence must be a JSON object")

        image_pool = list(source_image_pool(manifest))
        attempts: list[GenerationAttempt] = []
        try:
            direct_image_ids = self._direct_annotation_image_ids(image_pool)
            if direct_image_ids:
                return await self._run_direct_annotation(
                    record=record,
                    manifest=manifest,
                    estimated_evidence=evidence,
                    image_pool=image_pool,
                    attempts=attempts,
                    selected_image_ids=direct_image_ids,
                )
            if self.hard_case_planner is not None:
                return await self._run_hard_case_plan(
                    record=record,
                    manifest=manifest,
                    estimated_evidence=evidence,
                    image_pool=image_pool,
                    attempts=attempts,
                )
            return await self._run_planner_steps(
                record=record,
                manifest=manifest,
                estimated_evidence=evidence,
                image_pool=image_pool,
                attempts=attempts,
            )
        except ProviderTransportExhaustedError as error:
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason=(
                        f"abstained_provider_transport_exhausted:{error.provider}"
                    ),
                    failure=error.to_dict(),
                ),
            )
        except ProviderContentRejectedError as error:
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason=(
                        f"abstained_provider_content_rejected:{error.reason_code}"
                    ),
                    failure=error.to_dict(),
                ),
            )
        except QwenCompletionQualityExhaustedError as error:
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason="abstained_qwen_completion_quality_exhausted",
                    failure=error.to_dict(),
                ),
            )
        except Exception as error:
            _LOGGER.exception(
                "Abstaining BEV record %s after %s",
                record.record_id,
                type(error).__name__,
            )
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason=f"abstained_transform_exception:{type(error).__name__}",
                    failure={"error_type": type(error).__name__},
                ),
            )

    async def _run_hard_case_plan(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        image_pool: list[ImagePoolEntry],
        attempts: list[GenerationAttempt],
    ) -> Mapping[str, object]:
        """Plan once, verify before generation, then execute the effective tree."""

        planner = self.hard_case_planner
        annotator = self.key_object_annotator
        if planner is None:
            raise RuntimeError("hard-case execution requires hard_case_planner")
        if annotator is None:
            raise RuntimeError("hard-case execution requires key_object_annotator")
        planning = await planner.plan(record, manifest, estimated_evidence)
        if self.fusion_plan_verifier is None:
            post_verification = None
            effective_plan = planning.plan
        else:
            post_verification = await self.fusion_plan_verifier.verify(
                record,
                manifest,
                planning.plan,
            )
            effective_plan = post_verification.effective_plan
        provenance = _hard_case_planning_payload(planning, post_verification)
        if effective_plan is None:
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason="abstained_hard_case_plan_post_verification",
                    failure={"hard_case_planning": provenance},
                ),
                hard_case_planning=provenance,
            )

        for step in effective_plan.steps:
            expected_output = next_generated_image_id(image_pool)
            if step.output_image_id != expected_output:
                raise ValueError(
                    "hard-case plan output does not match active pool allocation: "
                    f"{step.output_image_id} != {expected_output}"
                )
            context = _context(
                step_index=step.step_index,
                image_pool=image_pool,
                attempts=attempts,
            )
            key_objects = tuple(
                await annotator.annotate_key_objects(
                    record,
                    manifest,
                    context,
                    step.input_image_ids,
                )
            )
            validate_key_object_coverage(key_objects, step.input_image_ids)
            accepted = await self._run_generation_attempts(
                record=record,
                manifest=manifest,
                estimated_evidence=estimated_evidence,
                context=context,
                selected_image_ids=step.input_image_ids,
                key_objects=key_objects,
                attempts=attempts,
            )
            if accepted is None:
                return _trajectory_payload(
                    provider=self,
                    config=self.config,
                    state=VisualTrajectoryState(
                        status="abstained",
                        image_pool=tuple(image_pool),
                        attempts=tuple(attempts),
                        stop_reason="abstained_verifier_budget_exhausted",
                        failure={"hard_case_planning": provenance},
                    ),
                    hard_case_planning=provenance,
                )
            generated_image, pool_overlap = accepted
            accepted_attempt = attempts[-1]
            if accepted_attempt.guide_artifacts is None:
                raise RuntimeError("hard-case Seedream output requires guide artifacts")
            await _register_generated_annotation(
                annotator,
                record,
                image_id=step.output_image_id,
                generated_image=generated_image,
                guide_artifacts=accepted_attempt.guide_artifacts,
            )
            image_pool[:] = register_generated_image(
                image_pool,
                selected_image_ids=step.input_image_ids,
                artifact=generated_image,
                image_id=step.output_image_id,
                overlap_with_pool_images=pool_overlap,
            )

        return _trajectory_payload(
            provider=self,
            config=self.config,
            state=VisualTrajectoryState(
                status="stopped",
                image_pool=tuple(image_pool),
                attempts=tuple(attempts),
                stop_reason="hard_case_complete_plan_executed",
            ),
            hard_case_planning=provenance,
        )

    def _direct_annotation_image_ids(
        self,
        image_pool: Sequence[ImagePoolEntry],
    ) -> tuple[str, ...]:
        """Return one code-fixed all-source selection when available."""

        if self.key_object_annotator is None:
            return ()
        source_ids = tuple(
            entry.image_id for entry in image_pool if entry.kind == "source"
        )
        return direct_annotation_image_ids(source_ids)

    async def _run_direct_annotation(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        image_pool: list[ImagePoolEntry],
        attempts: list[GenerationAttempt],
        selected_image_ids: tuple[str, ...],
    ) -> Mapping[str, object]:
        """Generate one fixed all-source fusion without planner calls."""

        candidate = await self._run_direct_annotation_selection(
            record=record,
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            image_pool=image_pool,
            attempts=attempts,
            step_index=1,
            selected_image_ids=selected_image_ids,
        )
        if candidate is None:
            return _trajectory_payload(
                provider=self,
                config=self.config,
                state=VisualTrajectoryState(
                    status="abstained",
                    image_pool=tuple(image_pool),
                    attempts=tuple(attempts),
                    stop_reason="abstained_verifier_budget_exhausted",
                ),
            )

        accepted_entry, pool_overlap = candidate
        image_pool[:] = register_generated_image(
            image_pool,
            selected_image_ids=selected_image_ids,
            artifact=accepted_entry,
            overlap_with_pool_images=pool_overlap,
        )
        route_name = "two_image" if len(selected_image_ids) == 2 else "three_image"
        stop_reason = f"direct_annotation_{route_name}_complete"

        return _trajectory_payload(
            provider=self,
            config=self.config,
            state=VisualTrajectoryState(
                status="stopped",
                image_pool=tuple(image_pool),
                attempts=tuple(attempts),
                stop_reason=stop_reason,
            ),
        )

    async def _run_direct_annotation_selection(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        image_pool: list[ImagePoolEntry],
        attempts: list[GenerationAttempt],
        step_index: int,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[ArtifactRef, FusionPoolOverlapEvidence | None] | None:
        """Annotate and generate one code-fixed fusion selection."""

        annotator = self.key_object_annotator
        if annotator is None:
            raise RuntimeError("direct annotation route requires key_object_annotator")
        context = _context(
            step_index=step_index,
            image_pool=image_pool,
            attempts=attempts,
        )
        key_objects = tuple(
            await annotator.annotate_key_objects(
                record,
                manifest,
                context,
                selected_image_ids,
            )
        )
        if any(not isinstance(item, PlannerKeyObject) for item in key_objects):
            raise TypeError("key_object_annotator must return PlannerKeyObject items")
        validate_key_object_coverage(key_objects, selected_image_ids)
        return await self._run_generation_attempts(
            record=record,
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            context=context,
            selected_image_ids=selected_image_ids,
            key_objects=key_objects,
            attempts=attempts,
        )

    async def _run_planner_steps(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        image_pool: list[ImagePoolEntry],
        attempts: list[GenerationAttempt],
    ) -> Mapping[str, object]:
        """Run bounded planner steps while retaining caller-owned partial state."""

        for step_index in range(1, self.config.max_planner_steps + 1):
            context = _context(
                step_index=step_index,
                image_pool=image_pool,
                attempts=attempts,
            )
            action = await self.planner.choose_action(
                record,
                manifest,
                estimated_evidence,
                context,
            )
            action = parse_planner_action_for_pool(
                action.to_dict(),
                image_pool,
            )

            if action.tool_name == "stop":
                if not attempts:
                    _notify_initial_stop_rejected(self.planner, record.record_id)
                    continue
                return _trajectory_payload(
                    provider=self,
                    config=self.config,
                    state=VisualTrajectoryState(
                        status="stopped",
                        image_pool=tuple(image_pool),
                        attempts=tuple(attempts),
                        stop_reason=action.reason_summary,
                    ),
                )

            accepted_candidate = await self._run_generation_attempts(
                record=record,
                manifest=manifest,
                estimated_evidence=estimated_evidence,
                context=context,
                selected_image_ids=action.selected_image_ids,
                key_objects=action.key_objects,
                attempts=attempts,
            )
            if accepted_candidate is None:
                return _trajectory_payload(
                    provider=self,
                    config=self.config,
                    state=VisualTrajectoryState(
                        status="abstained",
                        image_pool=tuple(image_pool),
                        attempts=tuple(attempts),
                        stop_reason="abstained_verifier_budget_exhausted",
                    ),
                )
            accepted_entry, pool_overlap = accepted_candidate
            image_pool[:] = register_generated_image(
                image_pool,
                selected_image_ids=action.selected_image_ids,
                artifact=accepted_entry,
                overlap_with_pool_images=pool_overlap,
            )

        return _trajectory_payload(
            provider=self,
            config=self.config,
            state=VisualTrajectoryState(
                status="stopped",
                image_pool=tuple(image_pool),
                attempts=tuple(attempts),
                stop_reason="planner_step_budget_exhausted",
            ),
        )

    async def _run_generation_attempts(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempts: list[GenerationAttempt],
    ) -> tuple[ArtifactRef, FusionPoolOverlapEvidence | None] | None:
        """Try generation repeatedly until verifiers pass or budget is exhausted."""

        guide_attempt_index = len(attempts) + 1
        await _prepare_selection_guide_state(
            self.guide_renderer,
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            key_objects,
            guide_attempt_index,
        )
        guide_artifacts: GeometryGuideArtifacts | None = None
        try:
            if _requires_geometry_guide(
                self.image_generator,
                record=record,
                manifest=manifest,
                selected_image_ids=selected_image_ids,
                attempt_index=guide_attempt_index,
            ):
                guide_artifacts = await self.guide_renderer.render(
                    record,
                    manifest,
                    estimated_evidence,
                    context,
                    selected_image_ids,
                    key_objects,
                    guide_attempt_index,
                )
            for _ in range(self.config.max_generation_attempts_per_selection):
                attempt_index = len(attempts) + 1
                if attempt_index != guide_attempt_index:
                    _prepare_retry_guide_state(
                        self.guide_renderer,
                        record_id=record.record_id,
                        guide_attempt_index=guide_attempt_index,
                        attempt_index=attempt_index,
                    )
                generated_image = await self.image_generator.generate(
                    record,
                    manifest,
                    estimated_evidence,
                    context,
                    selected_image_ids,
                    guide_artifacts,
                    attempt_index,
                )
                content_verification_required = requires_content_verification(
                    generated_image
                )
                if content_verification_required:
                    if guide_artifacts is None:
                        raise RuntimeError(
                            "content verification requires a geometry guide artifact"
                        )
                    verifier_summaries = await self._run_verifiers(
                        record=record,
                        manifest=manifest,
                        estimated_evidence=estimated_evidence,
                        context=context,
                        selected_image_ids=selected_image_ids,
                        geometry_guide=guide_artifacts.geometry_guide,
                        generated_image=generated_image,
                        attempt_index=attempt_index,
                    )
                else:
                    verifier_summaries = ()
                verifiers_passed = not content_verification_required or all(
                    summary.passed for summary in verifier_summaries
                )
                if verifiers_passed:
                    pool_overlap = _pool_overlap_from_summaries(verifier_summaries)
                    attempts.append(
                        GenerationAttempt(
                            attempt_id=_attempt_id(attempt_index),
                            selected_image_ids=selected_image_ids,
                            key_objects=key_objects,
                            status="accepted",
                            generated_image=generated_image,
                            guide_artifacts=guide_artifacts,
                            verifier_summaries=verifier_summaries,
                        )
                    )
                    return generated_image, pool_overlap

                attempts.append(
                    GenerationAttempt(
                        attempt_id=_attempt_id(attempt_index),
                        selected_image_ids=selected_image_ids,
                        key_objects=key_objects,
                        status="rejected",
                        generated_image=generated_image,
                        guide_artifacts=guide_artifacts,
                        verifier_summaries=verifier_summaries,
                        reason=_rejection_reason(verifier_summaries),
                    )
                )
                if _terminal_verifier_failed(self.verifiers, verifier_summaries):
                    return None
            return None
        finally:
            _release_selection_guide_state(
                self.guide_renderer,
                record_id=record.record_id,
                guide_attempt_index=guide_attempt_index,
            )

    async def _run_verifiers(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        geometry_guide: ArtifactRef,
        generated_image: ArtifactRef,
        attempt_index: int,
    ) -> tuple[VerifierSummary, ...]:
        """Run all configured verifiers for one generated helper."""

        summaries: list[VerifierSummary] = []
        for verifier in self.verifiers:
            summary = await verifier.verify(
                record,
                manifest,
                estimated_evidence,
                context,
                selected_image_ids,
                geometry_guide,
                generated_image,
                attempt_index,
            )
            summaries.append(summary)
            if not summary.passed and (
                self.config.stop_verifiers_on_first_failure
                or bool(getattr(verifier, "terminal_on_failure", False))
            ):
                break
        return tuple(summaries)


def _context(
    *,
    step_index: int,
    image_pool: Sequence[ImagePoolEntry],
    attempts: Sequence[GenerationAttempt],
) -> BevTrajectoryContext:
    """Build one immutable provider context snapshot."""

    return BevTrajectoryContext(
        step_index=step_index,
        image_pool=tuple(image_pool),
        attempts=tuple(attempts),
    )


def _clear_record_planner_state(planner: BevPlanner, record_id: str) -> None:
    """Release optional planner-local state after one record finishes."""

    clear_record = getattr(planner, "clear_record", None)
    if clear_record is None:
        return
    if not callable(clear_record):
        raise TypeError("planner.clear_record must be callable when present")
    clear_record(record_id)


def _clear_record_annotator_state(
    annotator: BevKeyObjectAnnotator | None,
    record_id: str,
) -> None:
    """Release optional record-scoped annotation lineage."""

    if annotator is None:
        return
    clear_record = getattr(annotator, "clear_record", None)
    if clear_record is None:
        return
    if not callable(clear_record):
        raise TypeError("annotator.clear_record must be callable when present")
    clear_record(record_id)


async def _register_generated_annotation(
    annotator: BevKeyObjectAnnotator,
    record: ProcessedRecord,
    *,
    image_id: str,
    generated_image: ArtifactRef,
    guide_artifacts: GeometryGuideArtifacts,
) -> None:
    """Let a lineage-aware annotator inherit accepted parent markers."""

    register = getattr(annotator, "register_generated_image", None)
    if register is None:
        raise TypeError(
            "hard-case key_object_annotator must support register_generated_image"
        )
    if not callable(register):
        raise TypeError("annotator.register_generated_image must be callable")
    await register(
        record,
        image_id=image_id,
        generated_image=generated_image,
        guide_artifacts=guide_artifacts,
    )


def _notify_initial_stop_rejected(planner: BevPlanner, record_id: str) -> None:
    """Require planner feedback support for the initial-stop hard guard."""

    notify = getattr(planner, "notify_initial_stop_rejected", None)
    if not callable(notify):
        raise TypeError("planner.notify_initial_stop_rejected must be callable")
    notify(record_id)


def _prepare_retry_guide_state(
    guide_renderer: BevGeometryGuideRenderer,
    *,
    record_id: str,
    guide_attempt_index: int,
    attempt_index: int,
) -> None:
    """Prepare optional attempt state while reusing one selection guide."""

    prepare_retry = getattr(guide_renderer, "prepare_retry", None)
    if prepare_retry is None:
        return
    if not callable(prepare_retry):
        raise TypeError("guide_renderer.prepare_retry must be callable when present")
    prepare_retry(record_id, guide_attempt_index, attempt_index)


async def _prepare_selection_guide_state(
    guide_renderer: BevGeometryGuideRenderer,
    record: ProcessedRecord,
    manifest: CombineBevManifest,
    estimated_evidence: Mapping[str, object],
    context: BevTrajectoryContext,
    selected_image_ids: tuple[str, ...],
    key_objects: tuple[PlannerKeyObject, ...],
    attempt_index: int,
) -> None:
    """Prepare route-shared reconstruction state before rendering a guide."""

    prepare = getattr(guide_renderer, "prepare", None)
    if prepare is None:
        return
    if not callable(prepare):
        raise TypeError("guide_renderer.prepare must be callable when present")
    await prepare(
        record,
        manifest,
        estimated_evidence,
        context,
        selected_image_ids,
        key_objects,
        attempt_index,
    )


def _requires_geometry_guide(
    image_generator: BevImageGenerator,
    *,
    record: ProcessedRecord,
    manifest: CombineBevManifest,
    selected_image_ids: tuple[str, ...],
    attempt_index: int,
) -> bool:
    """Ask an optional route-aware generator whether guide rendering is needed."""

    route_decision = getattr(image_generator, "requires_geometry_guide", None)
    if route_decision is None:
        return True
    if not callable(route_decision):
        raise TypeError(
            "image_generator.requires_geometry_guide must be callable when present"
        )
    result = route_decision(
        record,
        manifest,
        selected_image_ids,
        attempt_index,
    )
    if type(result) is not bool:
        raise TypeError("requires_geometry_guide must return bool")
    return result


def _release_selection_guide_state(
    guide_renderer: BevGeometryGuideRenderer,
    *,
    record_id: str,
    guide_attempt_index: int,
) -> None:
    """Release optional selection state after generation retries complete."""

    release_selection = getattr(guide_renderer, "release_selection", None)
    if release_selection is None:
        return
    if not callable(release_selection):
        raise TypeError(
            "guide_renderer.release_selection must be callable when present"
        )
    release_selection(record_id, guide_attempt_index)


def _clear_record_guide_state(
    guide_renderer: BevGeometryGuideRenderer,
    record_id: str,
) -> None:
    """Release optional geometry-renderer state after one record finishes."""

    clear_record = getattr(guide_renderer, "clear_record", None)
    if clear_record is None:
        return
    if not callable(clear_record):
        raise TypeError("guide_renderer.clear_record must be callable when present")
    clear_record(record_id)


def _clear_record_verifier_state(
    verifiers: Sequence[BevVerifier],
    record_id: str,
) -> None:
    """Release optional verifier-local state after one record finishes."""

    for verifier in verifiers:
        clear_record = getattr(verifier, "clear_record", None)
        if clear_record is None:
            continue
        if not callable(clear_record):
            raise TypeError("verifier.clear_record must be callable when present")
        clear_record(record_id)


def _trajectory_payload(
    *,
    provider: BevTrajectoryLoop,
    config: BevTrajectoryLoopConfig,
    state: VisualTrajectoryState,
    hard_case_planning: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """Build the portable payload emitted by the trajectory provider."""

    provider_payload: dict[str, object] = {
        "name": provider.name,
        "version": provider.version,
        "planner": _provider_identity(provider.planner),
        "guide_renderer": _provider_identity(provider.guide_renderer),
        "image_generator": _provider_identity(provider.image_generator),
        "verifiers": [_provider_identity(verifier) for verifier in provider.verifiers],
    }
    if provider.key_object_annotator is not None:
        provider_payload["key_object_annotator"] = _provider_identity(
            provider.key_object_annotator
        )
    if provider.hard_case_planner is not None:
        provider_payload["hard_case_planner"] = _provider_identity(
            provider.hard_case_planner
        )
    if provider.fusion_plan_verifier is not None:
        provider_payload["fusion_plan_verifier"] = _provider_identity(
            provider.fusion_plan_verifier
        )
    payload: dict[str, object] = {
        "schema_version": VISUAL_TRAJECTORY_SCHEMA,
        "provider": provider_payload,
        "config": config.to_dict(),
        "state": state.to_dict(),
    }
    if hard_case_planning is not None:
        payload["hard_case_planning"] = freeze_json(hard_case_planning)
    return payload


def _hard_case_planning_payload(
    planning: HardCasePlanResult,
    post_verification: FusionPlanPostVerification | None,
) -> dict[str, object]:
    """Build complete original/effective hard-plan provenance."""

    payload: dict[str, object] = {
        "schema_version": "combine_bev/hard_case_planning/v1",
        "original": planning.to_dict(),
        "effective_plan": planning.plan.to_dict(),
        "post_verification": None,
    }
    if post_verification is not None:
        payload["effective_plan"] = (
            post_verification.effective_plan.to_dict()
            if post_verification.effective_plan is not None
            else None
        )
        payload["post_verification"] = {
            "diagnostics": dict(post_verification.diagnostics),
            "artifact": post_verification.artifact.to_dict(),
        }
    return payload


def _terminal_verifier_failed(
    verifiers: Sequence[BevVerifier],
    summaries: Sequence[VerifierSummary],
) -> bool:
    """Return whether one failed summary belongs to a no-retry verifier."""

    verifier_by_name = {verifier.name: verifier for verifier in verifiers}
    return any(
        not summary.passed
        and bool(
            getattr(
                verifier_by_name.get(summary.verifier_name),
                "terminal_on_failure",
                False,
            )
        )
        for summary in summaries
    )


def _provider_identity(provider: object) -> dict[str, object]:
    """Return stable provider identity metadata."""

    return provider_identity(provider)


def _run_component_preflight(component: object) -> None:
    """Invoke one optional synchronous component preflight contract."""

    preflight = getattr(component, "preflight", None)
    if preflight is None:
        return
    if not callable(preflight):
        raise TypeError("component.preflight must be callable")
    result = preflight()
    if result is not None:
        raise TypeError("component.preflight must return None")


def _validate_named_provider(provider: object, field_name: str) -> None:
    """Require provider objects to expose stable names."""

    name = getattr(provider, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{field_name}.name must be a non-empty string")


def _attempt_id(attempt_index: int) -> str:
    """Return a stable attempt id for one record-local generation attempt."""

    return f"attempt-{attempt_index:04d}"


def _rejection_reason(verifier_summaries: Sequence[VerifierSummary]) -> str:
    """Summarize failed verifier names for one rejected helper."""

    failed = [
        summary.verifier_name for summary in verifier_summaries if not summary.passed
    ]
    if not failed:
        return "rejected_without_failed_verifier"
    return "verifier_failed:" + ",".join(failed)


def _pool_overlap_from_summaries(
    verifier_summaries: Sequence[VerifierSummary],
) -> FusionPoolOverlapEvidence | None:
    """Return the unique planning-only overlap emitted by passed verifiers."""

    overlaps = [
        summary.pool_overlap
        for summary in verifier_summaries
        if summary.pool_overlap is not None
    ]
    if len(overlaps) > 1:
        raise RuntimeError("multiple verifiers emitted fusion pool overlap")
    return overlaps[0] if overlaps else None


def _generated_entries(
    trajectory: Mapping[str, object],
) -> tuple[Mapping[str, object], ...]:
    """Return generated image-pool entries from one trajectory payload."""

    state = trajectory.get("state")
    if not isinstance(state, Mapping):
        raise TypeError("trajectory requires state object")
    raw_pool = state.get("image_pool", ())
    if not isinstance(raw_pool, Sequence) or isinstance(
        raw_pool,
        str | bytes | bytearray,
    ):
        raise TypeError("trajectory.state.image_pool must be an array")

    entries: list[Mapping[str, object]] = []
    for item in raw_pool:
        if not isinstance(item, Mapping):
            raise TypeError("trajectory image_pool entries must be JSON objects")
        if item.get("kind") == "generated":
            entries.append(item)
    return tuple(entries)


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string field."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"trajectory payload requires non-empty {key}")
    return value


def _image_dimensions(path: Path) -> tuple[int, int]:
    """Read image dimensions from one generated helper file."""

    with Image.open(path) as image:
        return int(image.width), int(image.height)


def _media_extension(artifact: ArtifactRef, path: Path) -> str:
    """Choose a canonical extension for one generated media artifact."""

    if artifact.artifact_type == "image/png":
        return "png"
    if artifact.artifact_type in {"image/jpeg", "image/jpg"}:
        return "jpg"
    suffix = path.suffix.lower().lstrip(".")
    if suffix:
        return suffix
    raise ValueError(f"cannot infer media extension for artifact: {artifact.uri}")
