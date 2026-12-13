"""Integration tests for complete hard-case Combine-BEV plan execution."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from data.combine_bev.contracts.fusion_plan import (
    HardCaseFusionPlan,
    parse_hard_case_fusion_plan,
)
from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.planner import PlannerAction
from data.combine_bev.contracts.state import VerifierSummary
from data.combine_bev.engine.hard_case_planner import HardCasePlanResult
from data.combine_bev.engine.loop import BevTrajectoryContext, BevTrajectoryLoop
from data.combine_bev.engine.plan_post_verifier import FusionPlanPostVerification
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


def _artifact(artifact_id: str, artifact_type: str = "image/png") -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        uri=f"artifacts/{artifact_id}",
        sha256=_DIGEST,
    )


class _UnexpectedLegacyPlanner:
    """Fail if a four-image record enters the old iterative planner."""

    name = "unexpected_legacy_planner"

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
    ) -> PlannerAction:
        """Reject any legacy planner call."""

        del record, manifest, estimated_evidence, context
        raise AssertionError("hard-case record entered the legacy planner")

    def notify_initial_stop_rejected(self, record_id: str) -> None:
        """Reject any legacy planner feedback."""

        raise AssertionError(f"unexpected legacy planner feedback: {record_id}")


class _HardPlanner:
    """Return one deterministic complete two-step fusion tree."""

    name = "hard_case_planner"

    def __init__(self) -> None:
        self.calls = 0

    async def plan(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> HardCasePlanResult:
        """Return the complete tree without invoking a model."""

        del record, estimated_evidence
        self.calls += 1
        plan = parse_hard_case_fusion_plan(
            {
                "fusion_plan": [
                    {
                        "step_index": 1,
                        "input_image_ids": ["1", "2"],
                        "output_image_id": "5",
                        "reason_summary": "Fuse the first nearby pair.",
                    },
                    {
                        "step_index": 2,
                        "input_image_ids": ["5", "3", "4"],
                        "output_image_id": "6",
                        "reason_summary": "Add the remaining useful views.",
                    },
                ],
                "final_image_id": "6",
                "plan_summary": "Use two progressive fusions.",
            },
            source_image_ids=tuple(image.image_id for image in manifest.images),
            max_plan_steps=4,
        )
        return HardCasePlanResult(
            plan=plan,
            planner_input={"mode": "test"},
            raw_responses=({},),
            semantic_attempts=1,
        )


class _PlanVerifier:
    """Accept the complete tree unchanged."""

    name = "fusion_plan_post_verifier"

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        plan: HardCaseFusionPlan,
    ) -> FusionPlanPostVerification:
        """Return one persisted acceptance decision."""

        del record, manifest
        return FusionPlanPostVerification(
            effective_plan=plan,
            diagnostics={"passed": True, "decision": "accept_original_plan"},
            artifact=_artifact("plan-verification", "application/json"),
        )


class _LineageAnnotator:
    """Cover direct sources and inherited fusion images without VLM calls."""

    name = "lineage_annotator"

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.registered: list[str] = []

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Return one valid point for every selected pool image."""

        del record, manifest, context
        self.calls.append(selected_image_ids)
        return tuple(
            PlannerKeyObject(image_id, f"object_{image_id}", (500, 500))
            for image_id in selected_image_ids
        )

    async def register_generated_image(
        self,
        record: ProcessedRecord,
        *,
        image_id: str,
        generated_image: ArtifactRef,
        guide_artifacts: GeometryGuideArtifacts,
    ) -> None:
        """Record accepted generated-image lineage registration."""

        del record, generated_image, guide_artifacts
        self.registered.append(image_id)


class _GuideRenderer:
    """Return deterministic guide artifacts for each fusion step."""

    name = "guide_renderer"

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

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
        """Return one complete guide bundle."""

        del record, manifest, estimated_evidence, context, key_objects
        self.calls.append(selected_image_ids)
        return GeometryGuideArtifacts(
            geometry_guide=_artifact(f"guide-{attempt_index}"),
            unannotated_geometry_guide=_artifact(
                f"clean-guide-{attempt_index}"
            ),
            annotated_selected_images=tuple(
                _artifact(f"annotated-{attempt_index}-{image_id}")
                for image_id in selected_image_ids
            ),
            key_object_markers=_artifact(
                f"markers-{attempt_index}",
                "application/json",
            ),
        )


class _Generator:
    """Generate one deterministic helper for each complete-plan step."""

    name = "image_generator"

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
        """Return one candidate requiring normal verifier execution."""

        del record, manifest, estimated_evidence, context, selected_image_ids
        assert guide_artifacts is not None
        return _artifact(f"helper-{attempt_index}")


class _Verifier:
    """Accept every generated hard-case helper."""

    name = "verifier"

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
        """Return one passing summary."""

        del (
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            geometry_guide,
            generated_image,
        )
        return VerifierSummary(
            verifier_name=self.name,
            passed=True,
            metrics={"attempt_index": attempt_index},
        )


def test_four_image_record_executes_verified_complete_plan() -> None:
    """Bypass the old planner and execute every node in the effective tree."""

    hard_planner = _HardPlanner()
    annotator = _LineageAnnotator()
    guide = _GuideRenderer()
    loop = BevTrajectoryLoop(
        planner=_UnexpectedLegacyPlanner(),
        hard_case_planner=hard_planner,
        fusion_plan_verifier=_PlanVerifier(),
        key_object_annotator=annotator,
        guide_renderer=guide,
        image_generator=_Generator(),
        verifiers=(_Verifier(),),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {}))

    state = payload["state"]
    assert hard_planner.calls == 1
    assert annotator.calls == [("1", "2"), ("5", "3", "4")]
    assert annotator.registered == ["5", "6"]
    assert guide.calls == [("1", "2"), ("5", "3", "4")]
    assert state["status"] == "stopped"
    assert state["stop_reason"] == "hard_case_complete_plan_executed"
    assert [entry["image_id"] for entry in state["image_pool"]] == [
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
    ]
    assert [attempt["selected_image_ids"] for attempt in state["attempts"]] == [
        ["1", "2"],
        ["5", "3", "4"],
    ]
    assert payload["hard_case_planning"]["effective_plan"]["compact_order"] == (
        "1,2->5",
        "5,3,4->6",
    )


def _manifest() -> CombineBevManifest:
    """Create one four-image hard-case manifest."""

    return CombineBevManifest(
        question="Where is the chair?",
        answer="B",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, 5)
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record matching the hard-case manifest."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id="hard-case-loop",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="png",
                mime_type="image/png",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, 5)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )
