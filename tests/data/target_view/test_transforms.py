"""Tests for the target-view finite-batch transform."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.combine_bev.transforms import (
    DERIVED_METADATA_KEY as COMBINE_BEV_DERIVED_METADATA_KEY,
    ESTIMATED_EVIDENCE_KEY,
    VISUAL_TRAJECTORY_KEY,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.provider_failure import record_provider_transport_failure
from data.pipeline.rejection import record_is_rejected
from data.spatial_interleave.contracts import (
    DERIVED_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    TARGET_VIEW_KEY,
)
from data.target_view.contracts.result import (
    TARGET_VIEW_RESULT_SCHEMA,
    TargetViewResult,
)
from data.target_view.engine.scaffold import TargetViewScaffoldEngine
from data.target_view.transforms import TargetViewSynthesisTransform
from provider.retry import ProviderTransportExhaustedError


def _record(record_id: str = "sample") -> ProcessedRecord:
    """Build one canonical record with completed fake BEV metadata."""

    manifest = {
        "schema_version": SOURCE_MANIFEST_SCHEMA,
        "question": "Question?",
        "answer": "A",
        "images": [
            {"image_id": "1", "media_id": "m0"},
            {"image_id": "2", "media_id": "m1"},
        ],
    }
    combine_bev_manifest = {
        **manifest,
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        COMBINE_BEV_DERIVED_METADATA_KEY: {
            ESTIMATED_EVIDENCE_KEY: {"status": "prepared"},
            VISUAL_TRAJECTORY_KEY: {"state": {"status": "accepted"}},
        },
    }
    return ProcessedRecord(
        subset="default",
        split="test",
        id=record_id,
        media=(
            MediaInput("m0", "jpg", "image/jpeg", b"left"),
            MediaInput("m1", "jpg", "image/jpeg", b"right"),
        ),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest,
            COMBINE_BEV_METADATA_KEY: combine_bev_manifest,
        },
    )


def _with_bev_trajectory_status(
    record: ProcessedRecord,
    status: str,
    *,
    stop_reason: str | None = None,
    accepted_helper_ids: tuple[str, ...] = (),
) -> ProcessedRecord:
    """Replace the fake Combine-BEV terminal status on one test record."""

    metadata = dict(record.metadata)
    combine_bev = dict(metadata[COMBINE_BEV_METADATA_KEY])
    derived = dict(combine_bev[COMBINE_BEV_DERIVED_METADATA_KEY])
    state = {
        "status": status,
        "image_pool": [
            {
                "image_id": image_id,
                "kind": "generated",
            }
            for image_id in accepted_helper_ids
        ],
    }
    if stop_reason is not None:
        state["stop_reason"] = stop_reason
    derived[VISUAL_TRAJECTORY_KEY] = {"state": state}
    combine_bev[COMBINE_BEV_DERIVED_METADATA_KEY] = derived
    metadata[COMBINE_BEV_METADATA_KEY] = combine_bev
    return ProcessedRecord(
        subset=record.subset,
        split=record.split,
        id=record.id,
        media=record.media,
        items=record.items,
        metadata=metadata,
    )


def test_scaffold_attaches_v2_abstention_and_complete_build_config() -> None:
    """Attach v2 metadata and bind all effective algorithm defaults."""

    transform = TargetViewSynthesisTransform(
        engine=TargetViewScaffoldEngine(reason="later")
    )

    output = asyncio.run(transform.apply((_record(),)))

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial[DERIVED_METADATA_KEY]
    assert isinstance(derived, Mapping)
    payload = derived[TARGET_VIEW_KEY]
    assert payload["schema_version"] == TARGET_VIEW_RESULT_SCHEMA
    assert payload["status"] == "abstained"
    assert payload["reason"] == "later"
    assert not record_is_rejected(output[0])
    build_config = transform.build_config()
    assert build_config["engine"]["effective_config"]["reason"] == "later"
    assert build_config["config"]["execution"] == "concurrent_per_reader_batch"
    assert build_config["config"]["candidate"]["image_width"] == 1280


def test_transform_accepts_an_empty_batch() -> None:
    """Preserve the finite-batch contract when no active records remain."""

    transform = TargetViewSynthesisTransform(engine=TargetViewScaffoldEngine())

    assert asyncio.run(transform.apply(())) == ()


def test_transform_runs_records_concurrently_and_preserves_order() -> None:
    """Start the full active batch before returning results in source order."""

    class ConcurrentEngine:
        """Block each request until both records have entered the engine."""

        name = "concurrent_fake"

        def __init__(self) -> None:
            """Create synchronization state for two expected records."""

            self.started = 0
            self.all_started = asyncio.Event()

        async def construct(
            self,
            record: ProcessedRecord,
            *args: object,
        ) -> TargetViewResult:
            """Return only after both records are executing concurrently."""

            self.started += 1
            if self.started == 2:
                self.all_started.set()
            await asyncio.wait_for(self.all_started.wait(), timeout=0.5)
            return TargetViewResult(
                status="abstained",
                reason="test",
                record_id=record.record_id,
                question="Question?",
                method="fake",
                dependencies={},
            )

    engine = ConcurrentEngine()
    transform = TargetViewSynthesisTransform(engine=engine)

    output = asyncio.run(transform.apply((_record("first"), _record("second"))))

    assert [record.id for record in output] == ["first", "second"]
    assert engine.started == 2


def test_transform_requires_bev_payloads() -> None:
    """Fail closed when target-view synthesis runs before BEV transforms."""

    record = _record()
    metadata = dict(record.metadata)
    metadata.pop(COMBINE_BEV_METADATA_KEY)
    record = ProcessedRecord(
        subset=record.subset,
        split=record.split,
        id=record.id,
        media=record.media,
        items=record.items,
        metadata=metadata,
    )

    with pytest.raises(ValueError, match=COMBINE_BEV_METADATA_KEY):
        asyncio.run(
            TargetViewSynthesisTransform(engine=TargetViewScaffoldEngine()).apply(
                (record,)
            )
        )


def test_transform_skips_engine_but_keeps_partial_bev_for_reasoning() -> None:
    """Skip target view while preserving an accepted BEV prefix for CoT."""

    class UnexpectedEngine:
        """Fail if target-view construction is invoked."""

        name = "unexpected_fake"

        async def construct(self, *args: object) -> TargetViewResult:
            """Reject an unexpected construction call."""

            raise AssertionError("target-view engine must not be called")

    record = _with_bev_trajectory_status(
        _record(),
        "abstained",
        accepted_helper_ids=("3", "4"),
        stop_reason="abstained_verifier_budget_exhausted",
    )

    output = asyncio.run(
        TargetViewSynthesisTransform(engine=UnexpectedEngine()).apply((record,))
    )

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial[DERIVED_METADATA_KEY]
    assert isinstance(derived, Mapping)
    payload = derived[TARGET_VIEW_KEY]
    assert payload["status"] == "skipped"
    assert payload["reason"] == "skipped_target_view_partial_bev_prefix"
    assert payload["dependencies"]["combine_bev_trajectory_status"] == "abstained"
    assert payload["dependencies"]["accepted_bev_helper_ids"] == ["3", "4"]
    assert payload["dependencies"]["reasoning_prefix_usable"] is True
    assert not record_is_rejected(output[0])
    assert "pipeline_rejection" not in output[0].metadata


def test_transform_accepts_stopped_combine_bev_as_success() -> None:
    """Treat the loop's normal planner-stop terminal state as successful BEV."""

    transform = TargetViewSynthesisTransform(engine=TargetViewScaffoldEngine())
    record = _with_bev_trajectory_status(_record(), "stopped")

    output = asyncio.run(transform.apply((record,)))

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial[DERIVED_METADATA_KEY]
    assert isinstance(derived, Mapping)
    assert derived[TARGET_VIEW_KEY]["reason"] == "target_view_provider_not_configured"
    assert not record_is_rejected(output[0])


def test_transform_accepts_legacy_planner_budget_exhaustion() -> None:
    """Continue old WDS records whose bounded BEV loop ended normally."""

    transform = TargetViewSynthesisTransform(engine=TargetViewScaffoldEngine())
    record = _with_bev_trajectory_status(
        _record(),
        "abstained",
        stop_reason="abstained_planner_step_budget_exhausted",
    )

    output = asyncio.run(transform.apply((record,)))

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial[DERIVED_METADATA_KEY]
    assert isinstance(derived, Mapping)
    assert derived[TARGET_VIEW_KEY]["reason"] == "target_view_provider_not_configured"


def test_transform_preserves_bev_when_target_view_transport_retries_exhaust() -> None:
    """Abstain only target view so later reasoning can still consume BEV helpers."""

    class FailingEngine:
        """Expose one exhausted planner endpoint."""

        name = "transport_failing_engine"

        async def construct(self, *args: object) -> TargetViewResult:
            raise ProviderTransportExhaustedError(
                "planner unavailable",
                provider="planner-vlm",
                operation="chat.completions.create",
                attempts=3,
                http_status=502,
                request_id="request-1",
            )

    record = _with_bev_trajectory_status(
        _record(),
        "stopped",
        accepted_helper_ids=("3",),
    )

    output = asyncio.run(
        TargetViewSynthesisTransform(engine=FailingEngine()).apply((record,))
    )

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    payload = spatial[DERIVED_METADATA_KEY][TARGET_VIEW_KEY]
    assert payload["status"] == "abstained"
    assert payload["reason"] == "abstained_target_view_provider_transport_exhausted"
    assert payload["dependencies"]["accepted_bev_helper_ids"] == ["3"]
    assert payload["dependencies"]["provider_failure"] == {
        "error_type": "ProviderTransportExhaustedError",
        "provider": "planner-vlm",
        "operation": "chat.completions.create",
        "attempts": 3,
        "http_status": 502,
        "request_id": "request-1",
    }
    assert not record_is_rejected(output[0])
    assert record_provider_transport_failure(output[0]) == {
        "transform": "generate_target_view",
        "error_type": "ProviderTransportExhaustedError",
        "provider": "planner-vlm",
        "operation": "chat.completions.create",
        "attempts": 3,
        "http_status": 502,
        "request_id": "request-1",
    }


def test_transform_rejects_unknown_combine_bev_terminal_status() -> None:
    """Fail closed instead of guessing whether a new upstream state succeeded."""

    record = _with_bev_trajectory_status(_record(), "complete")

    with pytest.raises(ValueError, match="unsupported Combine-BEV trajectory status"):
        asyncio.run(
            TargetViewSynthesisTransform(engine=TargetViewScaffoldEngine()).apply(
                (record,)
            )
        )


def test_transform_rejects_untyped_engine_results() -> None:
    """Require the engine to honor the strong result boundary."""

    class InvalidEngine:
        """Return legacy unvalidated mapping output."""

        name = "invalid_fake"

        async def construct(self, *args: object) -> object:
            """Return a mapping instead of TargetViewResult."""

            return {"status": "abstained"}

    with pytest.raises(TypeError, match="must return TargetViewResult"):
        asyncio.run(
            TargetViewSynthesisTransform(engine=InvalidEngine()).apply((_record(),))
        )


def test_transform_requires_materializer_for_accepted_result() -> None:
    """Reject accepted metadata that cannot attach its generated image."""

    class UnmaterializedAcceptedEngine:
        """Return an accepted result without a materialization boundary."""

        name = "unmaterialized_accepted_fake"

        async def construct(
            self,
            record: ProcessedRecord,
            *args: object,
        ) -> TargetViewResult:
            """Return one structurally accepted target-view result."""

            return TargetViewResult(
                status="accepted",
                reason="target_view_candidate_verified",
                record_id=record.record_id,
                question="Question?",
                method="fake",
                dependencies={},
                accepted_views=(
                    {
                        "candidate_id": "candidate-0001",
                        "media_id": "target_view_001",
                        "artifact": {},
                    },
                ),
            )

    with pytest.raises(ValueError, match="requires engine materialization"):
        asyncio.run(
            TargetViewSynthesisTransform(engine=UnmaterializedAcceptedEngine()).apply(
                (_record(),)
            )
        )
