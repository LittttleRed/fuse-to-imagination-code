"""Finite record-local state machine for Stage7 target-view synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Protocol

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewConfig
from data.target_view.contracts.entry_filter import TargetViewEntryFilterResult
from data.target_view.contracts.generation import TargetViewGenerationResult
from data.target_view.contracts.planning import (
    TargetViewPlannerFeedback,
    TargetViewPlannerTurn,
    TargetViewPlanningOutcome,
)
from data.target_view.contracts.planner import SelectTargetViewCameraPose
from data.target_view.contracts.result import TargetViewResult, TargetViewStatus
from data.target_view.contracts.verification import TargetViewVerificationResult
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.entry_filter import TargetViewEntryFilter
from data.target_view.engine.qwen_postprocess import (
    QwenCompletionQualityExhaustedError,
)
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.xz_planner_map import XZPlannerMapScene
from data.target_view.materialization import materialize_target_view_record
from data.target_view.materialization import (
    target_view_source_mask_media_id,
    target_view_source_support_media_id,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.async_cpu import run_cpu_bound
from data.utils.component import component_identity


class TargetViewScenePreparer(Protocol):
    """Build immutable scene evidence once for one source record."""

    name: str

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> FrozenTargetViewScene:
        """Return one frozen scene shared by all target-view attempts."""


class TargetViewPlanningLoop(Protocol):
    """Choose one target-view pose, stop, or abstain under planner budget."""

    name: str

    async def plan(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        *,
        prior_turns: tuple[TargetViewPlannerTurn, ...] = (),
    ) -> TargetViewPlanningOutcome:
        """Continue planning from an immutable typed history."""


class TargetViewCandidateBuilder(Protocol):
    """Resolve and render one target-camera candidate."""

    name: str

    def prepare(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        action: SelectTargetViewCameraPose,
        *,
        candidate_id: str,
    ) -> PreparedTargetViewCandidate:
        """Return one persisted candidate and its semantic precheck."""


class TargetViewImageGenerator(Protocol):
    """Generate one image from a prechecked target-view candidate."""

    name: str

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        *,
        attempt_index: int,
    ) -> TargetViewGenerationResult:
        """Return one complete generated image with request provenance."""


class TargetViewCandidateVerifier(Protocol):
    """Apply the target-view camera gate to one generated attempt."""

    name: str

    async def verify(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        generation: TargetViewGenerationResult,
    ) -> TargetViewVerificationResult:
        """Return accepted, rejected, or unsupported verification."""


@dataclass(frozen=True)
class TargetViewConstructionEngine:
    """Plan, generate, and verify target views for one frozen scene."""

    entry_filter: TargetViewEntryFilter
    scene_preparer: TargetViewScenePreparer
    planner_loop: TargetViewPlanningLoop
    candidate_preparer: TargetViewCandidateBuilder
    generator: TargetViewImageGenerator
    verifier: TargetViewCandidateVerifier
    config: TargetViewConfig = field(default_factory=TargetViewConfig)
    name: str = "target_view_construction_engine"
    version: str = "v3"
    preflight_components: tuple[object, ...] = ()

    def __post_init__(self) -> None:
        """Validate component identities, stores, and shared algorithm config."""

        for component, label in (
            (self.entry_filter, "entry_filter"),
            (self.scene_preparer, "scene_preparer"),
            (self.planner_loop, "planner_loop"),
            (self.candidate_preparer, "candidate_preparer"),
            (self.generator, "generator"),
            (self.verifier, "verifier"),
        ):
            component_identity(component, label=label)
        if not isinstance(self.config, TargetViewConfig):
            raise TypeError("config must be TargetViewConfig")
        components = tuple(self.preflight_components)
        for component in components:
            preflight = getattr(component, "preflight", None)
            if not callable(preflight):
                raise TypeError(
                    "preflight_components must expose callable preflight methods"
                )
        object.__setattr__(self, "preflight_components", components)
        _validate_component_configs(self)
        _validate_shared_artifact_store(self)

    def build_config(self) -> dict[str, object]:
        """Return complete state-machine and nested component identity."""

        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "components": {
                "entry_filter": component_identity(self.entry_filter),
                "scene_preparer": component_identity(self.scene_preparer),
                "planner_loop": component_identity(self.planner_loop),
                "candidate_preparer": component_identity(self.candidate_preparer),
                "generator": component_identity(self.generator),
                "verifier": component_identity(self.verifier),
            },
            "scene_reconstruction_count": 1,
            "entry_filter_policy": "skip_only_when_bev_sufficient",
            "camera_selection_policy": "direct_planner_pose",
            "planner_budget_scope": "target_view_record",
            "generation_attempt_budget_scope": "target_view_camera_candidate",
            "unsupported_camera_policy": "retry_same_pose_when_budget_remains",
            "camera_rejection_policy": "return_typed_feedback_to_planner",
            "acceptance_policy": "planner_stop_or_configured_verified_view_cap",
        }

    def materialize_record(
        self,
        record: ProcessedRecord,
        result: TargetViewResult,
    ) -> ProcessedRecord:
        """Attach the accepted image using the shared local artifact store."""

        return materialize_target_view_record(
            record,
            result,
            _shared_artifact_store(self),
        )

    @property
    def artifact_store(self) -> LocalArtifactStore:
        """Return the shared runtime store for lifecycle coordination."""

        return _shared_artifact_store(self)

    def preflight(self) -> None:
        """Validate each unique local runtime without loading model weights."""

        visited: set[int] = set()
        for component in self.preflight_components:
            identity = id(component)
            if identity in visited:
                continue
            visited.add(identity)
            result = component.preflight()
            if result is not None:
                raise TypeError("component.preflight must return None")

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_evidence: Mapping[str, object],
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewResult:
        """Plan candidates until stop, accepted-view cap, or finite exhaustion."""

        _validate_construct_inputs(record, manifest, bev_evidence, bev_trajectory)
        entry_filter = await self.entry_filter.evaluate(
            record,
            manifest,
            bev_trajectory,
        )
        if not isinstance(entry_filter, TargetViewEntryFilterResult):
            raise TypeError("entry_filter must return TargetViewEntryFilterResult")
        if entry_filter.should_skip_target_view:
            return TargetViewResult(
                status="skipped",
                reason="target_view_skipped_bev_sufficient",
                record_id=record.record_id,
                question=manifest.question,
                method="stage7_direct_planner_target_view",
                dependencies={
                    "combine_bev_evidence_status": _payload_status(bev_evidence),
                    "combine_bev_trajectory_status": _trajectory_status(bev_trajectory),
                    "source_image_ids": list(entry_filter.source_image_ids),
                    "accepted_bev_helper_ids": list(
                        entry_filter.accepted_bev_helper_ids
                    ),
                },
                entry_filter=entry_filter.to_dict(),
            )
        scene = await self.scene_preparer.prepare(record, manifest, bev_trajectory)
        if not isinstance(scene, FrozenTargetViewScene):
            raise TypeError("scene_preparer must return FrozenTargetViewScene")

        turns: tuple[TargetViewPlannerTurn, ...] = ()
        candidate_payloads: list[Mapping[str, object]] = []
        generation_attempts = 0
        accepted: list[
            tuple[SelectTargetViewCameraPose, TargetViewVerificationResult]
        ] = []
        while True:
            prior_turns = turns
            planning = await self.planner_loop.plan(
                record,
                manifest,
                scene,
                prior_turns=turns,
            )
            if not isinstance(planning, TargetViewPlanningOutcome):
                raise TypeError("planner_loop must return TargetViewPlanningOutcome")
            _validate_planning_continuation(planning, prior_turns, scene)
            turns = planning.turns
            if planning.status == "abstained":
                if accepted:
                    return _build_result(
                        record=record,
                        manifest=manifest,
                        scene=scene,
                        bev_evidence=bev_evidence,
                        bev_trajectory=bev_trajectory,
                        status="accepted",
                        reason=(
                            "target_view_planner_budget_exhausted_with_verified_views"
                        ),
                        turns=turns,
                        candidate_payloads=candidate_payloads,
                        generation_attempts=generation_attempts,
                        config=self.config,
                        entry_filter=entry_filter,
                        accepted=tuple(accepted),
                    )
                return _build_result(
                    record=record,
                    manifest=manifest,
                    scene=scene,
                    bev_evidence=bev_evidence,
                    bev_trajectory=bev_trajectory,
                    status="abstained",
                    reason=planning.reason,
                    turns=turns,
                    candidate_payloads=candidate_payloads,
                    generation_attempts=generation_attempts,
                    config=self.config,
                    entry_filter=entry_filter,
                )
            if planning.status == "stopped":
                if not accepted:
                    raise RuntimeError(
                        "planner stopped before any verified target view existed"
                    )
                return _build_result(
                    record=record,
                    manifest=manifest,
                    scene=scene,
                    bev_evidence=bev_evidence,
                    bev_trajectory=bev_trajectory,
                    status="accepted",
                    reason=planning.reason,
                    turns=turns,
                    candidate_payloads=candidate_payloads,
                    generation_attempts=generation_attempts,
                    config=self.config,
                    entry_filter=entry_filter,
                    accepted=tuple(accepted),
                )

            selected_camera = planning.selected_camera
            if selected_camera is None:
                raise RuntimeError("planned outcome is missing its selected camera")
            candidate_id = f"target-view-candidate-{len(candidate_payloads) + 1:04d}"
            candidate = await run_cpu_bound(
                self.candidate_preparer.prepare,
                record,
                scene,
                selected_camera,
                candidate_id=candidate_id,
                task_name="target_view.prepare_candidate",
            )
            if not isinstance(candidate, PreparedTargetViewCandidate):
                raise TypeError(
                    "candidate_preparer must return PreparedTargetViewCandidate"
                )
            if candidate.candidate_id != candidate_id:
                raise ValueError("candidate_preparer returned another candidate ID")
            if candidate.precheck.status == "failed":
                turns = _attach_feedback(
                    turns,
                    TargetViewPlannerFeedback(
                        event="candidate_precheck_failed",
                        candidate_id=candidate.candidate_id,
                        details={
                            "blank_region_ratio": (
                                candidate.precheck.blank_region_ratio
                            ),
                            "blank_region_threshold": (
                                candidate.precheck.blank_region_threshold
                            ),
                        },
                        planner_image_artifacts=(
                            candidate.artifacts["point_guide_cleaned"],
                        ),
                    ),
                )
                candidate_payloads.append(_candidate_payload(candidate, ()))
                continue

            verifications: list[TargetViewVerificationResult] = []
            candidate_accepted = False
            candidate_generation_failed = False
            for candidate_attempt in range(
                1,
                self.config.generation.max_attempts + 1,
            ):
                generation_attempts += 1
                try:
                    generation = await self.generator.generate(
                        record,
                        manifest,
                        scene,
                        candidate,
                        attempt_index=candidate_attempt,
                    )
                except QwenCompletionQualityExhaustedError as error:
                    failure = error.to_dict()
                    turns = _attach_feedback(
                        turns,
                        TargetViewPlannerFeedback(
                            event="candidate_generation_failed",
                            candidate_id=candidate.candidate_id,
                            details=failure,
                        ),
                    )
                    candidate_payloads.append(
                        _candidate_payload(
                            candidate,
                            tuple(verifications),
                            generation_failure=failure,
                        )
                    )
                    candidate_generation_failed = True
                    break
                if not isinstance(generation, TargetViewGenerationResult):
                    raise TypeError("generator must return TargetViewGenerationResult")
                if (
                    generation.candidate_id != candidate.candidate_id
                    or generation.attempt_index != candidate_attempt
                ):
                    raise ValueError(
                        "generator result must match the current candidate attempt"
                    )
                verification = await self.verifier.verify(
                    record,
                    scene,
                    candidate,
                    generation,
                )
                if not isinstance(verification, TargetViewVerificationResult):
                    raise TypeError("verifier must return TargetViewVerificationResult")
                if verification.generation != generation:
                    raise ValueError(
                        "verifier result must match the current generation"
                    )
                verifications.append(verification)

                if verification.status == "accepted":
                    candidate_payloads.append(
                        _candidate_payload(candidate, tuple(verifications))
                    )
                    accepted.append((selected_camera, verification))
                    turns = _attach_feedback(
                        turns,
                        _camera_acceptance_feedback(verification),
                    )
                    if len(accepted) >= self.config.generation.max_accepted_views:
                        return _build_result(
                            record=record,
                            manifest=manifest,
                            scene=scene,
                            bev_evidence=bev_evidence,
                            bev_trajectory=bev_trajectory,
                            status="accepted",
                            reason="target_view_accepted_view_budget_reached",
                            turns=turns,
                            candidate_payloads=candidate_payloads,
                            generation_attempts=generation_attempts,
                            config=self.config,
                            entry_filter=entry_filter,
                            accepted=tuple(accepted),
                        )
                    candidate_accepted = True
                    break
                if verification.status == "unsupported":
                    if candidate_attempt < self.config.generation.max_attempts:
                        continue
                    candidate_payloads.append(
                        _candidate_payload(candidate, tuple(verifications))
                    )
                    if accepted:
                        return _build_result(
                            record=record,
                            manifest=manifest,
                            scene=scene,
                            bev_evidence=bev_evidence,
                            bev_trajectory=bev_trajectory,
                            status="accepted",
                            reason=(
                                "target_view_verifier_coverage_exhausted_with_"
                                "verified_views"
                            ),
                            turns=turns,
                            candidate_payloads=candidate_payloads,
                            generation_attempts=generation_attempts,
                            config=self.config,
                            entry_filter=entry_filter,
                            accepted=tuple(accepted),
                            unsupported_components=("viewpoint_adherence",),
                        )
                    return _build_result(
                        record=record,
                        manifest=manifest,
                        scene=scene,
                        bev_evidence=bev_evidence,
                        bev_trajectory=bev_trajectory,
                        status="abstained",
                        reason="abstained_target_view_verifier_coverage",
                        turns=turns,
                        candidate_payloads=candidate_payloads,
                        generation_attempts=generation_attempts,
                        config=self.config,
                        entry_filter=entry_filter,
                        unsupported_components=("viewpoint_adherence",),
                    )
                turns = _attach_feedback(
                    turns,
                    _camera_rejection_feedback(verification),
                )
                break

            if candidate_accepted:
                continue
            if candidate_generation_failed:
                continue
            candidate_payloads.append(
                _candidate_payload(candidate, tuple(verifications))
            )


def _validate_construct_inputs(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    bev_evidence: Mapping[str, object],
    bev_trajectory: Mapping[str, object],
) -> None:
    """Validate the canonical record and immutable upstream payloads."""

    if not isinstance(record, ProcessedRecord):
        raise TypeError("record must be ProcessedRecord")
    if not isinstance(manifest, SpatialInterleaveManifest):
        raise TypeError("manifest must be SpatialInterleaveManifest")
    if not isinstance(bev_evidence, Mapping):
        raise TypeError("bev_evidence must be a mapping")
    if not isinstance(bev_trajectory, Mapping):
        raise TypeError("bev_trajectory must be a mapping")


def _validate_planning_continuation(
    planning: TargetViewPlanningOutcome,
    prior_turns: tuple[TargetViewPlannerTurn, ...],
    scene: FrozenTargetViewScene,
) -> None:
    """Require exact prior history and frozen-scene identity preservation."""

    if planning.turns[: len(prior_turns)] != prior_turns:
        raise ValueError("planner_loop changed or discarded prior turns")
    if planning.reconstruction_id != scene.evidence.reconstruction_id:
        raise ValueError("planner outcome uses another reconstruction")
    if planning.coordinate_frame_id != scene.evidence.coordinate_frame.frame_id:
        raise ValueError("planner outcome uses another coordinate frame")


def _attach_feedback(
    turns: tuple[TargetViewPlannerTurn, ...],
    feedback: TargetViewPlannerFeedback,
) -> tuple[TargetViewPlannerTurn, ...]:
    """Attach one candidate result to the most recent camera-pose turn."""

    if not turns:
        raise RuntimeError("cannot attach candidate feedback without a planner turn")
    last_turn = turns[-1]
    if last_turn.candidate_feedback is not None:
        raise RuntimeError("planner camera turn already contains candidate feedback")
    return (*turns[:-1], replace(last_turn, candidate_feedback=feedback))


def _camera_rejection_feedback(
    verification: TargetViewVerificationResult,
) -> TargetViewPlannerFeedback:
    """Expose camera diagnostics needed to revise the next planner pose."""

    return TargetViewPlannerFeedback(
        event="candidate_camera_rejected",
        candidate_id=verification.candidate_id,
        details=_planner_camera_verification_summary(verification),
    )


def _camera_acceptance_feedback(
    verification: TargetViewVerificationResult,
) -> TargetViewPlannerFeedback:
    """Return one verified generated view to the planner for stop decisions."""

    return TargetViewPlannerFeedback(
        event="candidate_camera_accepted",
        candidate_id=verification.candidate_id,
        details=_planner_camera_verification_summary(verification),
        planner_image_artifacts=(verification.generation.generated_image,),
    )


def _planner_camera_verification_summary(
    verification: TargetViewVerificationResult,
) -> dict[str, object]:
    """Return only camera metrics that can change the planner's next action."""

    camera = verification.camera
    summary: dict[str, object] = {
        "status": camera.status,
        "passed": camera.passed,
        "rotation_error_degrees": camera.rotation_error_degrees,
        "forward_error_degrees": camera.forward_error_degrees,
        "up_error_degrees": camera.up_error_degrees,
        "threshold_degrees": camera.threshold_degrees,
        "position_error_scene_ratio": camera.position_error_scene_ratio,
        "position_threshold_scene_ratio": camera.position_threshold_scene_ratio,
    }
    estimated_forward = camera.diagnostics.get("estimated_helper_forward_aligned")
    if not camera.passed and estimated_forward is not None:
        summary["estimated_helper_forward_aligned"] = estimated_forward
    return summary


def _candidate_payload(
    candidate: PreparedTargetViewCandidate,
    verifications: tuple[TargetViewVerificationResult, ...],
    *,
    generation_failure: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """Return one candidate with all same-pose generation attempts."""

    if generation_failure is not None:
        status = "generation_failed"
    elif candidate.precheck.status == "failed":
        status = "precheck_failed"
    elif verifications:
        status = verifications[-1].status
    else:
        status = "precheck_passed"
    payload: dict[str, object] = {
        **candidate.to_dict(),
        "status": status,
        "generation_attempts": [
            {
                "generation": verification.generation.to_dict(),
                "verification": verification.to_dict(),
            }
            for verification in verifications
        ],
    }
    if generation_failure is not None:
        payload["generation_failure"] = dict(generation_failure)
    return payload


def _build_result(
    *,
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    scene: FrozenTargetViewScene,
    bev_evidence: Mapping[str, object],
    bev_trajectory: Mapping[str, object],
    status: TargetViewStatus,
    reason: str,
    turns: tuple[TargetViewPlannerTurn, ...],
    candidate_payloads: list[Mapping[str, object]],
    generation_attempts: int,
    config: TargetViewConfig,
    entry_filter: TargetViewEntryFilterResult,
    accepted: tuple[
        tuple[SelectTargetViewCameraPose, TargetViewVerificationResult], ...
    ] = (),
    unsupported_components: tuple[str, ...] = (),
) -> TargetViewResult:
    """Assemble one terminal result without mutating the canonical record."""

    used_orientation_queries = sum(turn.orientation_budget_charged for turn in turns)
    accepted_views: tuple[Mapping[str, object], ...] = ()
    if status == "accepted":
        if not accepted:
            raise ValueError("accepted result requires camera verifications")
        accepted_views = tuple(
            {
                "candidate_id": verification.candidate_id,
                "media_id": f"target_view_{index:03d}",
                "planner_reason_summary": accepted_camera.reason_summary,
                "artifact": verification.generation.generated_image.to_dict(),
                "source_support": {
                    "schema_version": "target_view/source_support/v1",
                    "observable_mask_media_id": (
                        target_view_source_mask_media_id(index)
                    ),
                    "support_field_media_id": (
                        target_view_source_support_media_id(index)
                    ),
                    "observable_mask_artifact": (
                        verification.generation.source_observable_mask_artifact.to_dict()
                    ),
                    "support_field_artifact": (
                        verification.generation.source_support_field_artifact.to_dict()
                    ),
                },
                "requested_camera": verification.generation.requested_camera.to_dict(),
                "generation_artifact": verification.generation.manifest_artifact.to_dict(),
                "verification_artifact": verification.verification_artifact.to_dict(),
                "acceptance_class": "relation_preserving_imagination",
            }
            for index, (accepted_camera, verification) in enumerate(
                accepted,
                start=1,
            )
        )
    elif accepted:
        raise ValueError("non-accepted result cannot contain accepted views")
    scene_evidence_payload: dict[str, object] = {
        "reconstruction_artifact": scene.evidence.reconstruction_artifact.to_dict(),
        "coordinate_frame_artifact": (
            scene.evidence.coordinate_frame_artifact.to_dict()
        ),
        "key_objects_artifact": scene.evidence.key_objects_artifact.to_dict(),
        "object_anchors_artifact": scene.evidence.object_anchors_artifact.to_dict(),
        "camera_packet_artifact": scene.evidence.camera_packet_artifact.to_dict(),
        "global_view_artifacts": [
            view.artifact.to_dict() for view in scene.evidence.global_views
        ],
    }
    if isinstance(scene, XZPlannerMapScene):
        planner_map = scene.planner_reference_map
        if planner_map is None:
            raise RuntimeError("XZ planner scene is missing its reference map")
        scene_evidence_payload["xz_planner_map"] = planner_map.to_dict()
    return TargetViewResult(
        status=status,
        reason=reason,
        record_id=record.record_id,
        question=manifest.question,
        method="stage7_direct_planner_target_view",
        dependencies={
            "combine_bev_evidence_status": _payload_status(bev_evidence),
            "combine_bev_trajectory_status": _trajectory_status(bev_trajectory),
            "source_image_ids": list(scene.evidence.source_image_ids),
            "accepted_bev_helper_ids": list(scene.evidence.accepted_bev_helper_ids),
        },
        entry_filter=entry_filter.to_dict(),
        scene_evidence=scene_evidence_payload,
        budget={
            "max_planner_steps": config.planner.max_planner_steps,
            "used_planner_steps": len(turns),
            "max_orientation_queries": config.planner.max_orientation_queries,
            "used_orientation_queries": used_orientation_queries,
            "max_generation_attempts_per_camera": config.generation.max_attempts,
            "used_generation_attempts": generation_attempts,
            "max_accepted_views": config.generation.max_accepted_views,
            "accepted_views": len(accepted_views),
        },
        planner_trace=tuple(turn.to_dict() for turn in turns),
        candidates=tuple(candidate_payloads),
        accepted_views=accepted_views,
        unsupported_components=unsupported_components,
    )


def _payload_status(payload: Mapping[str, object]) -> object:
    """Return one compact upstream payload identity without copying it."""

    return payload.get("status") or payload.get("schema_version")


def _trajectory_status(payload: Mapping[str, object]) -> object:
    """Return the nested Combine-BEV state status when available."""

    state = payload.get("state")
    if isinstance(state, Mapping):
        return state.get("status")
    return _payload_status(payload)


def _validate_component_configs(engine: TargetViewConstructionEngine) -> None:
    """Require every configured production component to share engine policy."""

    _match_config(engine.entry_filter, "config", engine.config.entry_filter)
    _match_config(engine.scene_preparer, "config", engine.config.scene_evidence)
    key_selector = getattr(engine.scene_preparer, "key_object_selector", None)
    if key_selector is not None:
        _match_config(key_selector, "config", engine.config.key_objects)
    _match_config(engine.planner_loop, "config", engine.config.planner)
    inspector = getattr(engine.planner_loop, "orientation_inspector", None)
    if inspector is not None:
        _match_config(inspector, "config", engine.config.orientation)
    _match_config(
        engine.candidate_preparer,
        "candidate_config",
        engine.config.candidate,
    )
    _match_config(engine.generator, "config", engine.config.generation)
    _match_config(engine.verifier, "config", engine.config.verification)


def _match_config(component: object, attribute: str, expected: object) -> None:
    """Reject an exposed component config that differs from engine config."""

    actual = getattr(component, attribute, None)
    if actual is not None and actual != expected:
        raise ValueError(
            f"{getattr(component, 'name', type(component).__name__)}.{attribute} "
            "must match the target-view engine config"
        )


def _validate_shared_artifact_store(engine: TargetViewConstructionEngine) -> None:
    """Require store-using components to share one resolvable artifact namespace."""

    components: list[object] = [
        engine.scene_preparer,
        engine.candidate_preparer,
        engine.generator,
        engine.verifier,
    ]
    inspector = getattr(engine.planner_loop, "orientation_inspector", None)
    if inspector is not None:
        components.append(inspector)
    stores = [
        store
        for component in components
        if (store := getattr(component, "artifact_store", None)) is not None
    ]
    if stores and any(store is not stores[0] for store in stores[1:]):
        raise ValueError("target-view components must share one artifact_store")


def _shared_artifact_store(
    engine: TargetViewConstructionEngine,
) -> LocalArtifactStore:
    """Return the production store shared by all artifact-using components."""

    store = getattr(engine.generator, "artifact_store", None)
    if not isinstance(store, LocalArtifactStore):
        raise TypeError("target-view generator must expose LocalArtifactStore")
    return store
