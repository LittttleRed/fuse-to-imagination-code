"""Tests for the provider-agnostic Combine-BEV trajectory loop."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest
from PIL import Image

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.planner import PlannerAction
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    FusionPoolOverlapItem,
    VerifierSummary,
)
from data.combine_bev.engine.loop import (
    BevKeyObjectAnnotator,
    BevPlanner,
    BevTrajectoryContext,
    BevTrajectoryLoop,
    BevTrajectoryLoopConfig,
    BevVerifier,
)
from data.combine_bev.engine.generation_policy import (
    DIRECT_ACCEPT,
    WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE,
    attach_generation_acceptance_policy,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.target_view.engine.qwen_postprocess import (
    QwenCompletionQualityExhaustedError,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from provider.retry import (
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
)


_DIGEST = "0" * 64


def _artifact(artifact_id: str, artifact_type: str = "image/png") -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _select_action(reason_summary: str) -> PlannerAction:
    """Create a valid two-image planner selection."""

    return PlannerAction(
        tool_name="select_images",
        selected_image_ids=("1", "2"),
        key_objects=(
            PlannerKeyObject("1", "sofa", (500, 500)),
            PlannerKeyObject("2", "sofa", (400, 500)),
        ),
        reason_summary=reason_summary,
    )


def _manifest(image_count: int = 2) -> CombineBevManifest:
    """Create a minimal source manifest."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, image_count + 1)
        ),
    )


def _record(image_count: int = 2) -> ProcessedRecord:
    """Create one canonical test record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="jpg",
                mime_type="image/jpeg",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, image_count + 1)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


class _ScriptedPlanner:
    """Planner that returns predefined actions."""

    name = "scripted_planner"

    def __init__(self, actions: list[PlannerAction]) -> None:
        """Store actions in order."""

        self._actions = actions
        self.initial_stop_rejected_record_ids: list[str] = []

    def notify_initial_stop_rejected(self, record_id: str) -> None:
        """Record loop feedback for an invalid initial stop."""

        self.initial_stop_rejected_record_ids.append(record_id)

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
    ) -> PlannerAction:
        """Return the next scripted action."""

        if not self._actions:
            raise RuntimeError("planner script exhausted")
        return self._actions.pop(0)


class _CleanupTrackingPlanner(_ScriptedPlanner):
    """Scripted planner that records loop cleanup calls."""

    def __init__(self, actions: list[PlannerAction]) -> None:
        super().__init__(actions)
        self.cleared_record_ids: list[str] = []

    def clear_record(self, record_id: str) -> None:
        """Record cleanup calls from the trajectory loop."""

        self.cleared_record_ids.append(record_id)


class _KeyObjectAnnotator:
    """Return one deterministic key-object point for every fixed image."""

    name = "key_object_annotator"

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Record fixed ids and cover each image with one point."""

        self.calls.append(selected_image_ids)
        return tuple(
            PlannerKeyObject(image_id, f"object_{image_id}", (500, 500))
            for image_id in selected_image_ids
        )


class _GuideRenderer:
    """Guide renderer that emits deterministic guide artifacts."""

    name = "guide_renderer"

    def __init__(self) -> None:
        """Track selection render and retry lifecycle calls."""

        self.render_attempt_indexes: list[int] = []
        self.retry_preparations: list[tuple[str, int, int]] = []
        self.released_selections: list[tuple[str, int]] = []

    def prepare_retry(
        self,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Record attempt preparation while the rendered guide is reused."""

        self.retry_preparations.append((record_id, guide_attempt_index, attempt_index))

    def release_selection(
        self,
        record_id: str,
        guide_attempt_index: int,
    ) -> None:
        """Record release of selection-scoped guide state."""

        self.released_selections.append((record_id, guide_attempt_index))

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
        """Return one geometry guide artifact bundle."""

        self.render_attempt_indexes.append(attempt_index)
        return GeometryGuideArtifacts(
            geometry_guide=_artifact(
                f"guide-{attempt_index}",
                "image/pointcloud-guide",
            ),
            unannotated_geometry_guide=_artifact(
                f"clean-guide-{attempt_index}",
                "image/pointcloud-guide",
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


class _ImageGenerator:
    """Image generator that emits deterministic helper artifacts."""

    name = "image_generator"

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts,
        attempt_index: int,
    ) -> ArtifactRef:
        """Return one generated helper artifact."""

        return _artifact(f"helper-{attempt_index}")


class _DirectAcceptedWorldStereoGenerator(_ImageGenerator):
    """Emit one artifact carrying the routed WorldStereo acceptance contract."""

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts,
        attempt_index: int,
    ) -> ArtifactRef:
        """Return one direct-accept WorldStereo helper artifact."""

        artifact = await super().generate(
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            guide_artifacts,
            attempt_index,
        )
        return attach_generation_acceptance_policy(
            artifact,
            route=WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE,
            policy=DIRECT_ACCEPT,
        )


class _QualityFailingImageGenerator(_ImageGenerator):
    """Reject a generated helper after exhausting Qwen quality retries."""

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts,
        attempt_index: int,
    ) -> ArtifactRef:
        """Raise the typed fixed-condition completion failure."""

        del (
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            guide_artifacts,
            attempt_index,
        )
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


class _StoredImageGenerator:
    """Image generator that persists real helper artifacts for materialization tests."""

    name = "stored_image_generator"

    def __init__(self, store: LocalArtifactStore) -> None:
        """Use the loop artifact store for generated helper files."""

        self.store = store

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts,
        attempt_index: int,
    ) -> ArtifactRef:
        """Return one generated helper artifact backed by an on-disk PNG."""

        return self.store.put_pil_image(
            f"helper-{attempt_index}",
            Image.new("RGB", (2, 3), (1, 2, 3)),
        )


class _ScriptedVerifier:
    """Verifier that returns predefined pass/fail outcomes."""

    name = "scripted_verifier"

    def __init__(self, outcomes: list[bool]) -> None:
        """Store verifier outcomes in order."""

        self._outcomes = outcomes
        self.calls = 0
        self.cleared_record_ids: list[str] = []

    def clear_record(self, record_id: str) -> None:
        """Record verifier cleanup calls from the trajectory loop."""

        self.cleared_record_ids.append(record_id)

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
        """Return the next verifier summary."""

        self.calls += 1
        if not self._outcomes:
            raise RuntimeError("verifier script exhausted")
        passed = self._outcomes.pop(0)
        return VerifierSummary(
            verifier_name=self.name,
            passed=passed,
            metrics={"attempt_index": attempt_index},
        )


class _PoolOverlapVerifier(_ScriptedVerifier):
    """Passing verifier that emits Stage4 planning-only overlap evidence."""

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
        """Return one passing summary with both parent overlap items."""

        self.calls += 1
        return VerifierSummary(
            verifier_name="vggt_confidence",
            passed=True,
            metrics={"attempt_index": attempt_index},
            pool_overlap=FusionPoolOverlapEvidence(
                distance_threshold_ratio=0.02,
                items=(
                    FusionPoolOverlapItem("1", "original", ("parent",), 0.8),
                    FusionPoolOverlapItem("2", "original", ("parent",), 0.7),
                ),
            ),
        )


def _loop(
    *,
    planner: BevPlanner,
    verifier: BevVerifier,
    key_object_annotator: BevKeyObjectAnnotator | None = None,
    config: BevTrajectoryLoopConfig | None = None,
) -> BevTrajectoryLoop:
    """Create one test trajectory loop."""

    return BevTrajectoryLoop(
        planner=planner,
        guide_renderer=_GuideRenderer(),
        image_generator=_ImageGenerator(),
        verifiers=(verifier,),
        key_object_annotator=key_object_annotator,
        config=config or BevTrajectoryLoopConfig(),
    )


def test_two_image_record_uses_annotation_route_without_planner() -> None:
    """Use fixed source ids and annotation points for every two-image record."""

    annotator = _KeyObjectAnnotator()
    loop = _loop(
        planner=_ScriptedPlanner([]),
        verifier=_ScriptedVerifier([True]),
        key_object_annotator=annotator,
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {}))

    state = payload["state"]
    assert annotator.calls == [("1", "2")]
    assert state["status"] == "stopped"
    assert state["stop_reason"] == "direct_annotation_two_image_complete"
    assert state["attempts"][0]["selected_image_ids"] == ["1", "2"]
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]


def test_three_image_record_uses_annotation_route_without_overlap_evidence() -> None:
    """Fuse all three sources directly without consulting pairwise overlap."""

    annotator = _KeyObjectAnnotator()
    loop = _loop(
        planner=_ScriptedPlanner([]),
        verifier=_ScriptedVerifier([True]),
        key_object_annotator=annotator,
    )

    payload = asyncio.run(
        loop.construct(
            _record(3),
            _manifest(3),
            {},
        )
    )

    state = payload["state"]
    assert annotator.calls == [("1", "2", "3")]
    assert state["stop_reason"] == "direct_annotation_three_image_complete"
    assert state["attempts"][0]["selected_image_ids"] == ["1", "2", "3"]


def test_three_low_overlap_images_fuse_all_sources_once() -> None:
    """Ignore pairwise overlap and produce one all-source fusion."""

    annotator = _KeyObjectAnnotator()
    loop = _loop(
        planner=_ScriptedPlanner([]),
        verifier=_ScriptedVerifier([True]),
        key_object_annotator=annotator,
    )

    payload = asyncio.run(
        loop.construct(
            _record(3),
            _manifest(3),
            {
                "overlap_pairs": [
                    {"image_ids": ["1", "2"], "score": 0.1},
                    {"image_ids": ["1", "3"], "score": 0.4},
                    {"image_ids": ["2", "3"], "score": 0.2},
                ]
            },
        )
    )

    state = payload["state"]
    assert annotator.calls == [("1", "2", "3")]
    assert state["stop_reason"] == "direct_annotation_three_image_complete"
    assert [attempt["selected_image_ids"] for attempt in state["attempts"]] == [
        ["1", "2", "3"]
    ]
    assert [entry["image_id"] for entry in state["image_pool"]] == [
        "1",
        "2",
        "3",
        "4",
    ]


def test_three_images_fuse_once_when_one_vggt_pair_exceeds_half() -> None:
    """Keep one all-source fusion when VGGT reports sufficient pair overlap."""

    annotator = _KeyObjectAnnotator()
    loop = _loop(
        planner=_ScriptedPlanner([]),
        verifier=_ScriptedVerifier([True]),
        key_object_annotator=annotator,
    )

    payload = asyncio.run(
        loop.construct(
            _record(3),
            _manifest(3),
            {
                "overlap_pairs": [
                    {"image_ids": ["1", "2"], "score": 0.1},
                    {"image_ids": ["1", "3"], "score": 0.500001},
                    {"image_ids": ["2", "3"], "score": 0.2},
                ]
            },
        )
    )

    state = payload["state"]
    assert annotator.calls == [("1", "2", "3")]
    assert state["stop_reason"] == "direct_annotation_three_image_complete"
    assert state["attempts"][0]["selected_image_ids"] == ["1", "2", "3"]


def test_three_image_failed_single_fusion_does_not_keep_a_partial_helper() -> None:
    """Reject the sole all-source fusion without materializing a helper."""

    annotator = _KeyObjectAnnotator()
    loop = _loop(
        planner=_ScriptedPlanner([]),
        verifier=_ScriptedVerifier([False]),
        key_object_annotator=annotator,
        config=BevTrajectoryLoopConfig(max_generation_attempts_per_selection=1),
    )

    payload = asyncio.run(
        loop.construct(
            _record(3),
            _manifest(3),
            {},
        )
    )

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == "abstained_verifier_budget_exhausted"
    assert annotator.calls == [("1", "2", "3")]
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert [attempt["status"] for attempt in state["attempts"]] == ["rejected"]


def test_loop_accepts_verified_helper_then_stops() -> None:
    """Register helpers only after verifiers pass."""

    loop = _loop(
        planner=_ScriptedPlanner(
            [
                _select_action("need fusion"),
                PlannerAction(
                    tool_name="stop",
                    reason_summary="enough context",
                ),
            ]
        ),
        verifier=_ScriptedVerifier([True]),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert payload["schema_version"] == "combine_bev/visual_trajectory/v4"
    assert payload["provider"]["version"] == "v4"
    assert state["status"] == "stopped"
    assert state["stop_reason"] == "enough context"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert state["attempts"][0]["status"] == "accepted"
    assert state["attempts"][0]["key_objects"][0]["object_name"] == "sofa"
    assert state["attempts"][0]["geometry_guide"]["artifact_id"] == "guide-1"
    assert [
        artifact["artifact_id"]
        for artifact in state["attempts"][0]["annotated_selected_images"]
    ] == ["annotated-1-1", "annotated-1-2"]


def test_loop_attaches_stage4_pool_overlap_only_to_accepted_fusion() -> None:
    """Expose Stage4 planning evidence through the next fusion pool entry."""

    loop = _loop(
        planner=_ScriptedPlanner(
            [
                _select_action("need overlap-aware fusion"),
                PlannerAction(
                    tool_name="stop",
                    reason_summary="accepted helper is enough",
                ),
            ]
        ),
        verifier=_PoolOverlapVerifier([True]),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    generated = payload["state"]["image_pool"][-1]
    assert generated["overlap_with_pool_images"]["items"] == [
        {
            "image_id": "1",
            "kind": "original",
            "roles": ["parent"],
            "overlap_score": 0.8,
        },
        {
            "image_id": "2",
            "kind": "original",
            "roles": ["parent"],
            "overlap_score": 0.7,
        },
    ]


def test_loop_does_not_attach_overlap_when_downstream_verifier_rejects() -> None:
    """Keep Stage4 planning evidence off rejected helper pool entries."""

    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner([_select_action("candidate will be rejected")]),
        guide_renderer=_GuideRenderer(),
        image_generator=_ImageGenerator(),
        verifiers=(
            _PoolOverlapVerifier([True]),
            _ScriptedVerifier([False]),
        ),
        config=BevTrajectoryLoopConfig(max_generation_attempts_per_selection=1),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2"]
    assert state["attempts"][0]["status"] == "rejected"
    assert "pool_overlap" in state["attempts"][0]["verifier_summaries"][0]


def test_loop_clears_record_scoped_planner_state_after_construct() -> None:
    """Release planner-local record state when a trajectory finishes."""

    planner = _CleanupTrackingPlanner(
        [
            _select_action("create one required helper"),
            PlannerAction(
                tool_name="stop",
                reason_summary="helper is enough",
            ),
        ]
    )
    verifier = _ScriptedVerifier([True])
    loop = _loop(
        planner=planner,
        verifier=verifier,
    )
    record = _record()

    asyncio.run(loop.construct(record, _manifest(), {"status": "ready"}))

    assert planner.cleared_record_ids == [record.record_id]
    assert verifier.cleared_record_ids == [record.record_id]


def test_loop_reprompts_planner_after_initial_stop() -> None:
    """Reject an initial stop and require one fusion before stopping."""

    planner = _ScriptedPlanner(
        [
            PlannerAction(
                tool_name="stop",
                reason_summary="sources look sufficient",
            ),
            _select_action("create required helper"),
            PlannerAction(
                tool_name="stop",
                reason_summary="helper is enough",
            ),
        ]
    )
    loop = _loop(
        planner=planner,
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(max_planner_steps=3),
    )
    record = _record()

    payload = asyncio.run(loop.construct(record, _manifest(), {"status": "ready"}))

    assert payload["state"]["status"] == "stopped"
    assert payload["state"]["stop_reason"] == "helper is enough"
    assert len(payload["state"]["attempts"]) == 1
    assert planner.initial_stop_rejected_record_ids == [record.record_id]


def test_loop_stops_after_rejected_initial_stops_exhaust_planner_budget() -> None:
    """Treat planner-budget exhaustion as a normal bounded-loop stop."""

    planner = _ScriptedPlanner(
        [
            PlannerAction(tool_name="stop", reason_summary="stop one"),
            PlannerAction(tool_name="stop", reason_summary="stop two"),
        ]
    )
    loop = _loop(
        planner=planner,
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(
            max_planner_steps=2,
            max_generation_attempts_per_selection=3,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    assert payload["state"]["status"] == "stopped"
    assert payload["state"]["stop_reason"] == "planner_step_budget_exhausted"
    assert payload["state"]["attempts"] == []
    assert payload["config"] == {
        "max_planner_steps": 2,
        "max_generation_attempts_per_selection": 3,
        "stop_verifiers_on_first_failure": True,
    }
    assert len(planner.initial_stop_rejected_record_ids) == 2


def test_loop_stops_with_accepted_helper_after_planner_budget_exhaustion() -> None:
    """Preserve verified helpers when the bounded planner loop reaches its limit."""

    loop = _loop(
        planner=_ScriptedPlanner([_select_action("build one helper")]),
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(max_planner_steps=1),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "stopped"
    assert state["stop_reason"] == "planner_step_budget_exhausted"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert state["attempts"][0]["status"] == "accepted"


def test_loop_preserves_accepted_helpers_when_later_transport_retries_exhaust() -> None:
    """Retain verified partial work while making the BEV terminal state unusable."""

    class Planner:
        """Select once and fail the next remote planning call."""

        name = "transport_failing_planner"

        def __init__(self) -> None:
            self.calls = 0

        def notify_initial_stop_rejected(self, record_id: str) -> None:
            del record_id

        async def choose_action(self, *args: object) -> PlannerAction:
            self.calls += 1
            if self.calls == 1:
                return _select_action("build one helper")
            raise ProviderTransportExhaustedError(
                "planner unavailable",
                provider="planner-vlm",
                operation="chat.completions.create",
                attempts=3,
                http_status=502,
            )

    loop = _loop(
        planner=Planner(),
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(max_planner_steps=2),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == (
        "abstained_provider_transport_exhausted:planner-vlm"
    )
    assert state["failure"] == {
        "error_type": "ProviderTransportExhaustedError",
        "provider": "planner-vlm",
        "operation": "chat.completions.create",
        "attempts": 3,
        "http_status": 502,
    }
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert state["attempts"][0]["status"] == "accepted"


def test_loop_preserves_accepted_helpers_after_provider_content_rejection() -> None:
    """Abstain one record when provider data inspection rejects a later call."""

    class Planner:
        """Select once and reject the next remote planning call."""

        name = "content_rejecting_planner"

        def __init__(self) -> None:
            self.calls = 0

        def notify_initial_stop_rejected(self, record_id: str) -> None:
            del record_id

        async def choose_action(self, *args: object) -> PlannerAction:
            self.calls += 1
            if self.calls == 1:
                return _select_action("build one helper")
            raise ProviderContentRejectedError(
                "provider inspection rejected input",
                provider="annotation-vlm",
                operation="chat.completions.create",
                attempts=1,
                http_status=400,
                reason_code="data_inspection_failed",
            )

    loop = _loop(
        planner=Planner(),
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(max_planner_steps=2),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == (
        "abstained_provider_content_rejected:data_inspection_failed"
    )
    assert state["failure"]["error_type"] == "ProviderContentRejectedError"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]


def test_loop_preserves_accepted_helpers_after_local_failure() -> None:
    """Retain verified helpers when a later planning step fails locally."""

    class Planner:
        """Select one helper before failing on the next step."""

        name = "locally_failing_planner"

        def __init__(self) -> None:
            self.calls = 0

        async def choose_action(self, *args: object) -> PlannerAction:
            self.calls += 1
            if self.calls == 1:
                return _select_action("build one helper")
            raise ValueError("invalid camera geometry")

    loop = _loop(
        planner=Planner(),
        verifier=_ScriptedVerifier([True]),
        config=BevTrajectoryLoopConfig(max_planner_steps=2),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == "abstained_transform_exception:ValueError"
    assert state["failure"] == {"error_type": "ValueError"}
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert state["attempts"][0]["status"] == "accepted"


def test_loop_abandons_record_after_qwen_completion_quality_exhaustion() -> None:
    """Do not retry fusion generation after all fixed conditions remain white."""

    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner([]),
        key_object_annotator=_KeyObjectAnnotator(),
        guide_renderer=_GuideRenderer(),
        image_generator=_QualityFailingImageGenerator(),
        verifiers=(_ScriptedVerifier([True]),),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == ("abstained_qwen_completion_quality_exhausted")
    assert state["failure"]["reason_code"] == ("qwen_completion_quality_exhausted")
    assert state["attempts"] == []


def test_loop_abstains_after_three_failed_verified_attempts() -> None:
    """Reject failed helpers without adding them to the planner image pool."""

    loop = _loop(
        planner=_ScriptedPlanner(
            [
                _select_action("try fusion"),
            ]
        ),
        verifier=_ScriptedVerifier([False, False, False]),
        config=BevTrajectoryLoopConfig(
            max_planner_steps=2,
            max_generation_attempts_per_selection=3,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "abstained"
    assert state["stop_reason"] == "abstained_verifier_budget_exhausted"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2"]
    assert [attempt["status"] for attempt in state["attempts"]] == [
        "rejected",
        "rejected",
        "rejected",
    ]


def test_loop_accepts_only_after_all_verifiers_pass() -> None:
    """Retry generation when any verifier rejects the helper candidate."""

    guide_renderer = _GuideRenderer()
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner(
            [
                _select_action("try fusion"),
                PlannerAction(
                    tool_name="stop",
                    reason_summary="accepted helper is enough",
                ),
            ]
        ),
        guide_renderer=guide_renderer,
        image_generator=_ImageGenerator(),
        verifiers=(
            _ScriptedVerifier([True, True]),
            _NamedScriptedVerifier("object_geometry", [False, True]),
        ),
        config=BevTrajectoryLoopConfig(
            max_planner_steps=2,
            max_generation_attempts_per_selection=3,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "stopped"
    assert [entry["image_id"] for entry in state["image_pool"]] == ["1", "2", "3"]
    assert [attempt["status"] for attempt in state["attempts"]] == [
        "rejected",
        "accepted",
    ]
    assert state["attempts"][0]["reason"] == "verifier_failed:object_geometry"
    assert state["attempts"][1]["generated_image"]["artifact_id"] == "helper-2"
    assert [
        attempt["geometry_guide"]["artifact_id"] for attempt in state["attempts"]
    ] == ["guide-1", "guide-1"]
    assert guide_renderer.render_attempt_indexes == [1]
    assert guide_renderer.retry_preparations == [
        (_record().record_id, 1, 2),
    ]
    assert guide_renderer.released_selections == [(_record().record_id, 1)]


def test_worldstereo_direct_accept_skips_all_content_verifiers() -> None:
    """Accept one routed two-view WorldStereo result without verifier retries."""

    verifier = _ScriptedVerifier([False])
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner([]),
        key_object_annotator=_KeyObjectAnnotator(),
        guide_renderer=_GuideRenderer(),
        image_generator=_DirectAcceptedWorldStereoGenerator(),
        verifiers=(verifier,),
        config=BevTrajectoryLoopConfig(
            max_planner_steps=1,
            max_generation_attempts_per_selection=3,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    state = payload["state"]
    assert state["status"] == "stopped"
    assert state["stop_reason"] == "direct_annotation_two_image_complete"
    assert len(state["attempts"]) == 1
    assert state["attempts"][0]["status"] == "accepted"
    assert state["attempts"][0]["verifier_summaries"] == []
    assert verifier.calls == 0


def test_loop_skips_later_verifiers_after_first_failure_by_default() -> None:
    """Avoid spending expensive downstream verifier work after an early rejection."""

    early = _NamedScriptedVerifier("vggt_confidence", [False, True])
    late = _NamedScriptedVerifier("object_geometry", [True])
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner(
            [
                _select_action("try fusion"),
                PlannerAction(
                    tool_name="stop",
                    reason_summary="accepted helper is enough",
                ),
            ]
        ),
        guide_renderer=_GuideRenderer(),
        image_generator=_ImageGenerator(),
        verifiers=(early, late),
        config=BevTrajectoryLoopConfig(
            max_planner_steps=2,
            max_generation_attempts_per_selection=2,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {"status": "ready"}))

    assert payload["state"]["attempts"][0]["reason"] == (
        "verifier_failed:vggt_confidence"
    )
    assert early.calls == 2
    assert late.calls == 1


def test_terminal_verifier_stops_later_checks_and_generation_retries() -> None:
    """Honor a no-retry verifier independently of the generic early-stop flag."""

    terminal = _NamedScriptedVerifier("seedream_fusion_copy_verifier", [False])
    terminal.terminal_on_failure = True
    late = _NamedScriptedVerifier("object_geometry", [True])
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner([]),
        key_object_annotator=_KeyObjectAnnotator(),
        guide_renderer=_GuideRenderer(),
        image_generator=_ImageGenerator(),
        verifiers=(terminal, late),
        config=BevTrajectoryLoopConfig(
            max_generation_attempts_per_selection=3,
            stop_verifiers_on_first_failure=False,
        ),
    )

    payload = asyncio.run(loop.construct(_record(), _manifest(), {}))

    assert payload["state"]["status"] == "abstained"
    assert [attempt["status"] for attempt in payload["state"]["attempts"]] == [
        "rejected"
    ]
    assert terminal.calls == 1
    assert late.calls == 0


def test_loop_materializes_accepted_helpers_into_record_media(tmp_path) -> None:
    """Accepted helper images enter canonical media/items for WDS output."""

    store = LocalArtifactStore(tmp_path)
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner(
            [
                _select_action("create helper"),
                PlannerAction(
                    tool_name="stop",
                    reason_summary="accepted helper is enough",
                ),
            ]
        ),
        guide_renderer=_GuideRenderer(),
        image_generator=_StoredImageGenerator(store),
        verifiers=(_ScriptedVerifier([True]),),
        artifact_store=store,
    )

    record = _record()
    payload = asyncio.run(loop.construct(record, _manifest(), {"status": "ready"}))
    materialized = loop.materialize_record(record, payload)

    assert [media.media_id for media in materialized.media] == [
        "m1",
        "m2",
        "combine_bev_helper_3",
    ]
    helper_media = materialized.media[-1]
    assert helper_media.extension == "png"
    assert helper_media.mime_type == "image/png"
    assert helper_media.payload == tmp_path / "helper-1.png"
    assert helper_media.width == 2
    assert helper_media.height == 3
    assert materialized.items[-1] == RecordItem(
        type="image",
        role="assistant",
        media_id="combine_bev_helper_3",
        media_role="generation",
    )


def test_loop_keeps_rejected_helper_artifacts_out_of_record_media(tmp_path) -> None:
    """Rejected helper traces stay in the local artifact store only."""

    store = LocalArtifactStore(tmp_path)
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner(
            [
                _select_action("create helper"),
            ]
        ),
        guide_renderer=_GuideRenderer(),
        image_generator=_StoredImageGenerator(store),
        verifiers=(_ScriptedVerifier([False, False, False]),),
        artifact_store=store,
        config=BevTrajectoryLoopConfig(max_generation_attempts_per_selection=3),
    )

    record = _record()
    payload = asyncio.run(loop.construct(record, _manifest(), {"status": "ready"}))
    materialized = loop.materialize_record(record, payload)

    assert [media.media_id for media in materialized.media] == ["m1", "m2"]
    assert [item.to_dict() for item in materialized.items] == [
        item.to_dict() for item in record.items
    ]
    assert (tmp_path / "helper-1.png").exists()
    assert (tmp_path / "helper-2.png").exists()
    assert (tmp_path / "helper-3.png").exists()


def test_loop_materializes_prior_helpers_when_a_later_selection_fails(
    tmp_path,
) -> None:
    """Retain verified helpers even when a subsequent fusion exhausts retries."""

    store = LocalArtifactStore(tmp_path)
    loop = BevTrajectoryLoop(
        planner=_ScriptedPlanner(
            [
                _select_action("create first helper"),
                _select_action("create second helper"),
                _select_action("try a third helper"),
            ]
        ),
        guide_renderer=_GuideRenderer(),
        image_generator=_StoredImageGenerator(store),
        verifiers=(_ScriptedVerifier([True, True, False, False, False]),),
        artifact_store=store,
        config=BevTrajectoryLoopConfig(max_generation_attempts_per_selection=3),
    )

    record = _record()
    payload = asyncio.run(loop.construct(record, _manifest(), {"status": "ready"}))
    materialized = loop.materialize_record(record, payload)

    assert payload["state"]["status"] == "abstained"
    assert payload["state"]["stop_reason"] == "abstained_verifier_budget_exhausted"
    assert [attempt["status"] for attempt in payload["state"]["attempts"]] == [
        "accepted",
        "accepted",
        "rejected",
        "rejected",
        "rejected",
    ]
    assert [media.media_id for media in materialized.media] == [
        "m1",
        "m2",
        "combine_bev_helper_3",
        "combine_bev_helper_4",
    ]


def test_loop_requires_at_least_one_verifier() -> None:
    """Prevent unverified helpers from being accepted by construction."""

    with pytest.raises(ValueError, match="at least one verifier"):
        BevTrajectoryLoop(
            planner=_ScriptedPlanner([]),
            guide_renderer=_GuideRenderer(),
            image_generator=_ImageGenerator(),
            verifiers=(),
        )


class _NamedScriptedVerifier(_ScriptedVerifier):
    """Scripted verifier with a configurable public name."""

    def __init__(self, name: str, outcomes: list[bool]) -> None:
        super().__init__(outcomes)
        self.name = name
