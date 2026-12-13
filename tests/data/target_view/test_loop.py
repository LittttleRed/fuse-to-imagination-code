"""Tests for the finite target-view construction state machine."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from data.pipeline.record import ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.candidate import (
    TargetViewCandidatePrecheck,
    TargetViewResolvedCamera,
)
from data.target_view.contracts.config import TargetViewConfig, TargetViewPlannerConfig
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewGlobalView,
    TargetViewPlannerBounds,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.entry_filter import (
    TargetViewEntryDecision,
    TargetViewEntryFilterResult,
)
from data.target_view.contracts.generation import TargetViewGenerationResult
from data.target_view.contracts.key_objects import TargetViewKeyObjectSelection
from data.target_view.contracts.planner import (
    SelectTargetViewCameraPose,
    StopTargetViewPlanning,
    TargetViewCameraPose,
    TargetViewPlannerAction,
)
from data.target_view.contracts.planning import TargetViewPlannerContext
from data.target_view.contracts.result import TargetViewResult
from data.target_view.contracts.verification import (
    TargetViewCameraVerification,
    TargetViewReconstructabilityDiagnostic,
    TargetViewVerificationResult,
)
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.loop import TargetViewConstructionEngine
from data.target_view.engine.planning_loop import TargetViewPlannerLoop
from data.target_view.engine.qwen_postprocess import (
    QwenCompletionQualityExhaustedError,
)
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifacts import ArtifactRef


@dataclass(frozen=True)
class _Reconstruction:
    """Opaque reconstruction retained by the frozen test scene."""

    world_points: object = None
    world_points_conf: object = None
    extrinsic: object = None
    intrinsic: object = None
    image_tensor: object = None
    depth: object = None
    depth_conf: object = None
    transform_info: object = None


@dataclass
class _EntryFilter:
    """Return one scripted BEV-sufficiency decision before scene preparation."""

    decision: TargetViewEntryDecision = "target_view_required"
    name: str = "fake_target_view_entry_filter"
    calls: int = 0

    def build_config(self) -> dict[str, object]:
        """Return stable fake filtering identity."""

        return {"decision": self.decision}

    async def evaluate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewEntryFilterResult:
        """Return the configured decision without inspecting answer data."""

        del record, bev_trajectory
        self.calls += 1
        reason = (
            "The accepted BEV evidence is sufficient."
            if self.decision == "bev_sufficient"
            else "A target view remains useful."
        )
        return TargetViewEntryFilterResult(
            decision=self.decision,
            reason_summary=reason,
            source_image_ids=tuple(image.image_id for image in manifest.images),
            accepted_bev_helper_ids=(),
            prompt_version="test-v1",
            prompt_sha256="3" * 64,
            response={"decision": self.decision, "reason_summary": reason},
        )


@dataclass
class _ScenePreparer:
    """Return one frozen scene and record preparation cardinality."""

    scene: FrozenTargetViewScene
    name: str = "fake_target_view_scene_preparer"
    calls: int = 0

    def build_config(self) -> dict[str, object]:
        """Return a stable fake component identity."""

        return {"scene": "synthetic"}

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> FrozenTargetViewScene:
        """Return the configured scene exactly once per engine invocation."""

        del record, manifest, bev_trajectory
        self.calls += 1
        return self.scene


@dataclass
class _ScriptedPlanner:
    """Return deterministic camera actions and retain planner contexts."""

    actions: list[TargetViewPlannerAction]
    name: str = "fake_target_view_planner"
    contexts: list[TargetViewPlannerContext] = field(default_factory=list)

    def build_config(self) -> dict[str, object]:
        """Return a stable fake component identity."""

        return {"planner": "scripted"}

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        context: TargetViewPlannerContext,
    ) -> TargetViewPlannerAction:
        """Pop the next action while preserving the received context."""

        del record, manifest, scene
        self.contexts.append(context)
        return self.actions.pop(0)


@dataclass
class _CandidatePreparer:
    """Return candidates with scripted precheck outcomes."""

    statuses: list[Literal["passed", "failed"]]
    name: str = "fake_target_view_candidate_preparer"
    calls: list[str] = field(default_factory=list)

    def build_config(self) -> dict[str, object]:
        """Return a stable fake component identity."""

        return {"precheck": "scripted"}

    def prepare(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        action: SelectTargetViewCameraPose,
        *,
        candidate_id: str,
    ) -> PreparedTargetViewCandidate:
        """Build one valid candidate around the selected planner pose."""

        del record, scene
        self.calls.append(candidate_id)
        status = self.statuses.pop(0)
        camera = _resolved_camera(candidate_id, action.pose)
        blank_ratio = 0.95 if status == "failed" else 0.50
        precheck = TargetViewCandidatePrecheck(
            candidate_id=candidate_id,
            status=status,
            reason=(
                "discarded_blank_pointcloud_preview" if status == "failed" else "ok"
            ),
            blank_region_ratio=blank_ratio,
            blank_region_threshold=0.80,
            white_threshold=250,
        )
        return PreparedTargetViewCandidate(
            camera=camera,
            precheck=precheck,
            object_visibility=(),
            artifacts=_candidate_artifacts(candidate_id),
        )


@dataclass
class _Generator:
    """Return valid generation contracts without invoking an image model."""

    name: str = "fake_target_view_generator"
    calls: list[tuple[str, int]] = field(default_factory=list)
    quality_failures: int = 0

    def build_config(self) -> dict[str, object]:
        """Return a stable fake component identity."""

        return {"generator": "synthetic"}

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        *,
        attempt_index: int,
    ) -> TargetViewGenerationResult:
        """Build a generated candidate with the required guide input order."""

        del record, manifest, scene
        self.calls.append((candidate.candidate_id, attempt_index))
        if self.quality_failures:
            self.quality_failures -= 1
            raise QwenCompletionQualityExhaustedError(
                {
                    "completion_pass_count": 3,
                    "residual_white": {
                        "minimum_rgb_channel_value": 245,
                        "ratio": 0.75,
                        "trigger_ratio": 0.2,
                    },
                    "alpha_metrics": {"opaque_fraction": 1.0},
                }
            )
        suffix = f"{candidate.candidate_id}-attempt-{attempt_index:02d}"
        return TargetViewGenerationResult(
            candidate_id=candidate.candidate_id,
            attempt_index=attempt_index,
            requested_camera=candidate.camera,
            prompt_version="test-v1",
            prompt_sha256="1" * 64,
            provider_identity={"provider": "fake"},
            generated_image=_artifact(f"{suffix}-image", "image/png"),
            worldstereo_video_artifact=_artifact(
                f"{suffix}-video",
                "video/mp4",
            ),
            qwen_generated_raw_artifact=None,
            source_observable_mask_artifact=_artifact(
                f"{suffix}-source-mask",
                "image/png",
            ),
            source_support_field_artifact=_artifact(
                f"{suffix}-source-support",
                (
                    "application/vnd.unified-spatial-reasoning."
                    "target-view-source-support+npz"
                ),
            ),
            manifest_artifact=_artifact(f"{suffix}-manifest"),
        )


@dataclass
class _Verifier:
    """Return scripted camera gate outcomes for generated attempts."""

    statuses: list[Literal["accepted", "rejected", "unsupported"]]
    name: str = "fake_target_view_verifier"
    calls: list[tuple[str, int]] = field(default_factory=list)

    def build_config(self) -> dict[str, object]:
        """Return a stable fake component identity."""

        return {"gate": "camera_full_rotation_only"}

    async def verify(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        generation: TargetViewGenerationResult,
    ) -> TargetViewVerificationResult:
        """Build a valid verification result around the next scripted status."""

        del record, scene
        self.calls.append((candidate.candidate_id, generation.attempt_index))
        status = self.statuses.pop(0)
        if status == "unsupported":
            camera = TargetViewCameraVerification(
                status="unsupported",
                threshold_degrees=30.0,
                passed=None,
                reason="camera_alignment_unavailable: synthetic",
            )
            reason = "target_view_camera_localization_unavailable"
        else:
            passed = status == "accepted"
            camera = TargetViewCameraVerification(
                status="complete",
                threshold_degrees=30.0,
                passed=passed,
                rotation_error_degrees=10.0 if passed else 40.0,
                forward_error_degrees=8.0 if passed else 35.0,
                up_error_degrees=5.0,
                position_error_scene_ratio=0.02,
                diagnostics={
                    "estimated_helper_forward_aligned": [0.0, 0.5, 0.866],
                },
            )
            reason = (
                "target_view_camera_verified"
                if passed
                else "target_view_camera_rotation_exceeded"
            )
        suffix = f"{candidate.candidate_id}-attempt-{generation.attempt_index:02d}"
        return TargetViewVerificationResult(
            status=status,
            reason=reason,
            candidate_id=candidate.candidate_id,
            attempt_index=generation.attempt_index,
            generation=generation,
            camera=camera,
            reconstructability=TargetViewReconstructabilityDiagnostic(
                generated_view_index=2,
                summary={"count": 4},
            ),
            reconstruction_artifact=_artifact(f"{suffix}-reconstruction"),
            verification_artifact=_artifact(f"{suffix}-verification"),
        )


def test_engine_replans_after_precheck_failure_then_accepts() -> None:
    """Feed a blank-guide failure to the planner without charging generation."""

    engine, scene_preparer, planner, candidates, generator, verifier = _engine(
        planner_actions=[
            _camera_action(0.0),
            _camera_action(0.2),
            _stop_action(),
        ],
        precheck_statuses=["failed", "passed"],
        verification_statuses=["accepted"],
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert scene_preparer.calls == 1
    assert len(planner.contexts) == 3
    feedback = planner.contexts[1].prior_turns[0].candidate_feedback
    assert feedback is not None
    assert feedback.event == "candidate_precheck_failed"
    assert feedback.planner_image_artifacts == (
        _candidate_artifacts("target-view-candidate-0001")["point_guide_cleaned"],
    )
    assert generator.calls == [("target-view-candidate-0002", 1)]
    assert verifier.calls == [("target-view-candidate-0002", 1)]
    assert [item["status"] for item in result.candidates] == [
        "precheck_failed",
        "accepted",
    ]
    accepted_feedback = planner.contexts[2].prior_turns[1].candidate_feedback
    assert accepted_feedback is not None
    assert accepted_feedback.event == "candidate_camera_accepted"
    assert accepted_feedback.planner_image_artifacts[0].artifact_id.endswith("-image")
    assert result.budget["used_planner_steps"] == 3
    assert result.budget["used_generation_attempts"] == 1
    assert result.entry_filter["decision"] == "target_view_required"


def test_engine_skips_all_target_view_work_when_bev_is_sufficient() -> None:
    """Persist the filtering decision without preparing or generating a scene."""

    engine, scene_preparer, planner, candidates, generator, verifier = _engine(
        planner_actions=[],
        precheck_statuses=[],
        verification_statuses=[],
        entry_decision="bev_sufficient",
    )

    result = _run(engine)

    assert result.status == "skipped"
    assert result.reason == "target_view_skipped_bev_sufficient"
    assert result.entry_filter["decision"] == "bev_sufficient"
    assert result.scene_evidence == {}
    assert result.budget == {}
    assert scene_preparer.calls == 0
    assert planner.contexts == []
    assert candidates.calls == []
    assert generator.calls == []
    assert verifier.calls == []


def test_engine_replans_after_camera_rejection_then_accepts() -> None:
    """Return camera metrics to the planner and spend the second global attempt."""

    engine, _, planner, _, generator, _ = _engine(
        planner_actions=[
            _camera_action(0.0),
            _camera_action(0.2),
            _stop_action(),
        ],
        precheck_statuses=["passed", "passed"],
        verification_statuses=["rejected", "accepted"],
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert generator.calls == [
        ("target-view-candidate-0001", 1),
        ("target-view-candidate-0002", 1),
    ]
    feedback = planner.contexts[1].prior_turns[0].candidate_feedback
    assert feedback is not None
    assert feedback.event == "candidate_camera_rejected"
    assert feedback.details["rotation_error_degrees"] == 40.0
    assert feedback.details["threshold_degrees"] == 30.0
    assert "requested_camera" not in feedback.details
    assert result.accepted_views[0]["media_id"] == "target_view_001"


def test_engine_replans_after_qwen_completion_quality_exhaustion() -> None:
    """Return failed completion quality to the planner and change viewpoints."""

    engine, _, planner, _, generator, verifier = _engine(
        planner_actions=[
            _camera_action(0.0),
            _camera_action(0.2),
            _stop_action(),
        ],
        precheck_statuses=["passed", "passed"],
        verification_statuses=["accepted"],
        generation_quality_failures=1,
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert generator.calls == [
        ("target-view-candidate-0001", 1),
        ("target-view-candidate-0002", 1),
    ]
    assert verifier.calls == [("target-view-candidate-0002", 1)]
    feedback = planner.contexts[1].prior_turns[0].candidate_feedback
    assert feedback is not None
    assert feedback.event == "candidate_generation_failed"
    assert feedback.details["reason_code"] == "qwen_completion_quality_exhausted"
    assert feedback.planner_image_artifacts == ()
    assert result.candidates[0]["status"] == "generation_failed"
    assert result.candidates[1]["status"] == "accepted"


def test_engine_retries_unlocalized_generation_at_same_pose() -> None:
    """Regenerate once after unsupported localization without another planner call."""

    engine, _, planner, candidates, generator, _ = _engine(
        planner_actions=[_camera_action(0.0), _stop_action()],
        precheck_statuses=["passed"],
        verification_statuses=["unsupported", "accepted"],
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert len(planner.contexts) == 2
    assert candidates.calls == ["target-view-candidate-0001"]
    assert generator.calls == [
        ("target-view-candidate-0001", 1),
        ("target-view-candidate-0001", 2),
    ]
    attempts = result.candidates[0]["generation_attempts"]
    assert isinstance(attempts, tuple)
    assert [item["verification"]["status"] for item in attempts] == [
        "unsupported",
        "accepted",
    ]


def test_engine_accepts_multiple_views_until_view_budget_is_reached() -> None:
    """Stop immediately once the configured accepted-view budget is reached."""

    engine, _, planner, candidates, generator, verifier = _engine(
        planner_actions=[
            _camera_action(0.0),
            _camera_action(0.3),
        ],
        precheck_statuses=["passed", "passed"],
        verification_statuses=["accepted", "accepted"],
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert result.reason == "target_view_accepted_view_budget_reached"
    assert candidates.calls == [
        "target-view-candidate-0001",
        "target-view-candidate-0002",
    ]
    assert generator.calls == [
        ("target-view-candidate-0001", 1),
        ("target-view-candidate-0002", 1),
    ]
    assert verifier.calls == generator.calls
    assert [view["media_id"] for view in result.accepted_views] == [
        "target_view_001",
        "target_view_002",
    ]
    assert planner.contexts[1].accepted_view_count == 1
    assert len(planner.contexts) == 2


def test_engine_keeps_verified_view_when_planner_budget_expires() -> None:
    """Treat planner exhaustion as a successful terminal after verification."""

    engine, _, _, _, _, _ = _engine(
        planner_actions=[_camera_action(0.0)],
        precheck_statuses=["passed"],
        verification_statuses=["accepted"],
    )
    engine = TargetViewConstructionEngine(
        entry_filter=engine.entry_filter,
        scene_preparer=engine.scene_preparer,
        planner_loop=TargetViewPlannerLoop(
            planner=engine.planner_loop.planner,
            config=TargetViewPlannerConfig(max_planner_steps=1),
        ),
        candidate_preparer=engine.candidate_preparer,
        generator=engine.generator,
        verifier=engine.verifier,
        config=TargetViewConfig(
            planner=TargetViewPlannerConfig(max_planner_steps=1),
        ),
    )

    result = _run(engine)

    assert result.status == "accepted"
    assert result.reason == ("target_view_planner_budget_exhausted_with_verified_views")
    assert len(result.accepted_views) == 1


def test_engine_abstains_when_camera_localization_remains_unsupported() -> None:
    """Report verifier coverage after both same-pose attempts are unlocalizable."""

    engine, _, planner, _, _, _ = _engine(
        planner_actions=[_camera_action(0.0)],
        precheck_statuses=["passed"],
        verification_statuses=["unsupported", "unsupported"],
    )

    result = _run(engine)

    assert result.status == "abstained"
    assert result.reason == "abstained_target_view_verifier_coverage"
    assert result.unsupported_components == ("viewpoint_adherence",)
    assert len(planner.contexts) == 1
    assert result.budget["used_generation_attempts"] == 2


def test_engine_stops_precheck_replanning_at_planner_budget() -> None:
    """Preserve an abstained record when every planned guide is too blank."""

    engine, _, planner, candidates, generator, verifier = _engine(
        planner_actions=[_camera_action(index / 10.0) for index in range(4)],
        precheck_statuses=["failed"] * 4,
        verification_statuses=[],
    )

    result = _run(engine)

    assert result.status == "abstained"
    assert result.reason == "abstained_target_view_planner_budget_exhausted"
    assert len(planner.contexts) == 4
    assert len(candidates.calls) == 4
    assert generator.calls == []
    assert verifier.calls == []
    assert result.budget["used_generation_attempts"] == 0


def _engine(
    *,
    planner_actions: list[TargetViewPlannerAction],
    precheck_statuses: list[Literal["passed", "failed"]],
    verification_statuses: list[Literal["accepted", "rejected", "unsupported"]],
    entry_decision: TargetViewEntryDecision = "target_view_required",
    generation_quality_failures: int = 0,
) -> tuple[
    TargetViewConstructionEngine,
    _ScenePreparer,
    _ScriptedPlanner,
    _CandidatePreparer,
    _Generator,
    _Verifier,
]:
    """Assemble the real state machine around deterministic fake components."""

    scene_preparer = _ScenePreparer(_scene())
    planner = _ScriptedPlanner(planner_actions)
    candidates = _CandidatePreparer(precheck_statuses)
    generator = _Generator(quality_failures=generation_quality_failures)
    verifier = _Verifier(verification_statuses)
    engine = TargetViewConstructionEngine(
        entry_filter=_EntryFilter(entry_decision),
        scene_preparer=scene_preparer,
        planner_loop=TargetViewPlannerLoop(planner=planner),
        candidate_preparer=candidates,
        generator=generator,
        verifier=verifier,
    )
    return engine, scene_preparer, planner, candidates, generator, verifier


def _run(engine: TargetViewConstructionEngine) -> TargetViewResult:
    """Run one synthetic record through the async construction engine."""

    return asyncio.run(
        engine.construct(
            _record(),
            _manifest(),
            {"status": "complete"},
            {"state": {"status": "completed"}},
        )
    )


def _camera_action(x_position: float) -> SelectTargetViewCameraPose:
    """Return one planner-frame target camera action."""

    return SelectTargetViewCameraPose(
        pose=TargetViewCameraPose(
            coordinate_frame_id="frame-001",
            position=(x_position, 0.0, 0.0),
            forward=(0.0, 0.0, 1.0),
        ),
        reason_summary="Inspect the scene from another static view.",
    )


def _stop_action() -> StopTargetViewPlanning:
    """Return one explicit successful planner termination."""

    return StopTargetViewPlanning(
        reason_summary="The verified views now cover the required relation."
    )


def _resolved_camera(
    candidate_id: str,
    pose: TargetViewCameraPose,
) -> TargetViewResolvedCamera:
    """Resolve one identity-frame camera around a planner pose."""

    width, height, fov = 20, 10, 90.0
    focal = width / (2.0 * math.tan(math.radians(fov) * 0.5))
    return TargetViewResolvedCamera(
        candidate_id=candidate_id,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        planner_pose=pose,
        position_world=pose.position,
        forward_world=pose.forward,
        up_hint_world=(0.0, -1.0, 0.0),
        intrinsic=(
            (focal, 0.0, (width - 1) * 0.5),
            (0.0, focal, (height - 1) * 0.5),
            (0.0, 0.0, 1.0),
        ),
        image_width=width,
        image_height=height,
        fov_degrees=fov,
    )


def _candidate_artifacts(candidate_id: str) -> Mapping[str, ArtifactRef]:
    """Return every required persisted candidate artifact role."""

    return {
        "resolved_camera": _artifact(f"{candidate_id}-camera"),
        "depth_guide": _artifact(f"{candidate_id}-depth", "image/png"),
        "point_guide_raw": _artifact(f"{candidate_id}-point-raw", "image/png"),
        "point_guide_cleaned": _artifact(
            f"{candidate_id}-point-cleaned",
            "image/png",
        ),
        "point_guide": _artifact(f"{candidate_id}-point", "image/png"),
        "lab_cleanup_mask": _artifact(f"{candidate_id}-lab", "image/png"),
        "object_visibility": _artifact(f"{candidate_id}-objects"),
        "candidate_manifest": _artifact(f"{candidate_id}-manifest"),
    }


def _scene() -> FrozenTargetViewScene:
    """Return one valid two-source frozen scene for orchestration tests."""

    payloads = (b"left", b"right")
    images = tuple(
        TargetViewSceneImage(
            image_id=image_id,
            media_id=media_id,
            kind="source",
            reconstruction_view_index=index,
            payload=payload,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
        )
        for index, (image_id, media_id, payload) in enumerate(
            zip(("left", "right"), ("media-left", "media-right"), payloads, strict=True)
        )
    )
    selection = TargetViewKeyObjectSelection(
        objects=(),
        image_ids=("left", "right"),
        prompt_version="test-v1",
        prompt_sha256="2" * 64,
        response={"objects": []},
    )
    return FrozenTargetViewScene(
        evidence=_scene_evidence(),
        key_object_selection=selection,
        scene_images=images,
        reconstruction=_Reconstruction(),
        scene_points=np.array(((0.0, 0.0, 1.0),), dtype=np.float32),
        scene_colors=np.array(((100, 110, 120),), dtype=np.uint8),
        scene_confidence=np.array((1.0,), dtype=np.float32),
    )


def _scene_evidence() -> TargetViewSceneEvidence:
    """Return frozen evidence matching the synthetic planner frame."""

    frame = TargetViewCoordinateFrame(
        frame_id="frame-001",
        reconstruction_id="reconstruction-001",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=1.0,
    )
    cameras = tuple(
        TargetViewCameraEvidence(
            camera_id=f"camera-{image_id}",
            source_image_id=image_id,
            source_view_index=index,
            reconstruction_id="reconstruction-001",
            coordinate_frame_id="frame-001",
            center_world=(float(index), 0.0, 0.0),
            forward_world=(0.0, 0.0, 1.0),
            x_right_world=(1.0, 0.0, 0.0),
            y_down_world=(0.0, 1.0, 0.0),
            intrinsic=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            planner_position=(float(index), 0.0, 0.0),
            planner_forward=(0.0, 0.0, 1.0),
            planner_y_down=(0.0, 1.0, 0.0),
            world_confidence_mean=1.0,
            world_confidence_p95=1.0,
        )
        for index, image_id in enumerate(("left", "right"))
    )
    artifact = _artifact("scene-evidence")
    return TargetViewSceneEvidence(
        reconstruction_id="reconstruction-001",
        reconstruction_artifact=artifact,
        key_objects_artifact=artifact,
        coordinate_frame_artifact=artifact,
        object_anchors_artifact=artifact,
        camera_packet_artifact=artifact,
        coordinate_frame=frame,
        planner_bounds=TargetViewPlannerBounds(
            coordinate_frame_id="frame-001",
            minimum=(-1.0, -1.0, -1.0),
            maximum=(1.0, 1.0, 1.0),
        ),
        filtered_point_count=1,
        filtered_confidence_summary={"count": 1},
        source_image_ids=("left", "right"),
        accepted_bev_helper_ids=(),
        cameras=cameras,
        object_anchors=(),
        global_views=(
            TargetViewGlobalView(
                view_id="global-view-001",
                source_image_ids=("left", "right"),
                reconstruction_id="reconstruction-001",
                center_world=(0.0, 0.0, -1.0),
                forward_world=(0.0, 0.0, 1.0),
                y_down_world=(0.0, 1.0, 0.0),
                artifact=_artifact("global-view-001", "image/png"),
                rendering={},
            ),
        ),
    )


def _record() -> ProcessedRecord:
    """Return the canonical record identity consumed by the engine."""

    return ProcessedRecord(
        subset="mmsi",
        split="test",
        id="sample-001",
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest() -> SpatialInterleaveManifest:
    """Return an answer-bearing manifest that fake providers do not inspect."""

    return SpatialInterleaveManifest(
        question="Which side should be inspected?",
        answer="secret",
        images=(
            SpatialInterleaveImage(image_id="left", media_id="media-left"),
            SpatialInterleaveImage(image_id="right", media_id="media-right"),
        ),
    )


def _artifact(
    artifact_id: str,
    artifact_type: str = "application/json",
) -> ArtifactRef:
    """Return one portable synthetic artifact reference."""

    suffix = "png" if artifact_type == "image/png" else "json"
    if artifact_type == "text/plain":
        suffix = "txt"
    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        uri=f"artifacts/{artifact_id}.{suffix}",
        sha256="0" * 64,
    )
