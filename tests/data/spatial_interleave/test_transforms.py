"""Tests for spatial interleave record-preserving transforms."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace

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
from data.pipeline.rejection import record_is_rejected
from data.spatial_interleave import (
    DERIVED_METADATA_KEY,
    INTERLEAVE_REASONING_KEY,
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    TARGET_VIEW_KEY,
)
from data.spatial_interleave.transforms import (
    InterleaveReasoningTransform,
)
from provider.retry import ProviderContentRejectedError


def _record() -> ProcessedRecord:
    """Build one record that has completed fake BEV metadata."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m0", "jpg", "image/jpeg", b"left"),
            MediaInput("m1", "jpg", "image/jpeg", b"right"),
        ),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Question?",
                "answer": "A",
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "m1"},
                ],
                DERIVED_METADATA_KEY: {
                    TARGET_VIEW_KEY: {
                        "schema_version": "spatial_interleave/target_view/v2",
                        "status": "abstained",
                    }
                },
            },
            COMBINE_BEV_METADATA_KEY: {
                "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
                "question": "Question?",
                "answer": "A",
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "m1"},
                ],
                COMBINE_BEV_DERIVED_METADATA_KEY: {
                    ESTIMATED_EVIDENCE_KEY: {"status": "prepared"},
                    VISUAL_TRAJECTORY_KEY: {"state": {"status": "accepted"}},
                },
            },
        },
    )


def _with_bev_status(
    record: ProcessedRecord,
    status: str,
    *,
    accepted_helper_ids: tuple[str, ...] = (),
) -> ProcessedRecord:
    """Replace the fake Combine-BEV terminal status."""

    metadata = dict(record.metadata)
    combine_bev = dict(metadata[COMBINE_BEV_METADATA_KEY])
    derived = dict(combine_bev[COMBINE_BEV_DERIVED_METADATA_KEY])
    derived[VISUAL_TRAJECTORY_KEY] = {
        "state": {
            "status": status,
            "stop_reason": "abstained_verifier_budget_exhausted",
            "image_pool": [
                {"image_id": image_id, "kind": "generated"}
                for image_id in accepted_helper_ids
            ],
        }
    }
    combine_bev[COMBINE_BEV_DERIVED_METADATA_KEY] = derived
    metadata[COMBINE_BEV_METADATA_KEY] = combine_bev
    return replace(record, metadata=metadata)


def test_reasoning_attaches_abstained_payload_after_target_view() -> None:
    """Attach reasoning metadata after target-view metadata is present."""

    class Provider:
        """Return a deliberate abstention for the generic transform test."""

        name = "abstained_reasoning"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Return one schema-stable abstention."""

            return {
                "schema_version": "spatial_interleave/reasoning/v2",
                "status": "abstained",
                "reason": "no_helper",
                "items": [],
            }

    reasoning = InterleaveReasoningTransform(provider=Provider())

    output = asyncio.run(reasoning.apply((_record(),)))

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial[DERIVED_METADATA_KEY]
    assert isinstance(derived, Mapping)
    assert derived[INTERLEAVE_REASONING_KEY]["status"] == "abstained"


def test_reasoning_rewrite_mode_skips_records_without_accepted_cot() -> None:
    """Preserve non-CoT records without spending a rewrite provider call."""

    class UnexpectedProvider:
        """Fail if rewrite-only mode invokes the provider."""

        name = "unexpected_reasoning_rewrite"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Reject an unexpected provider call."""

            raise AssertionError("record without accepted CoT must be preserved")

    record = _record()
    output = asyncio.run(
        InterleaveReasoningTransform(
            provider=UnexpectedProvider(),
            rewrite_existing_accepted_only=True,
        ).apply((record,))
    )

    assert output == (record,)


def test_reasoning_records_invalid_json_exhaustion_without_failing_batch() -> None:
    """Convert exhausted writer JSON failures into one record-level abstention."""

    class Provider:
        """Raise the typed error emitted after malformed JSON retries."""

        name = "invalid_json_reasoning"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Simulate three exhausted JSON response attempts."""

            raise ProviderContentRejectedError(
                "invalid JSON",
                provider="openai_compatible",
                operation="chat.completions.create",
                attempts=3,
                reason_code="invalid_json_response",
            )

    output = asyncio.run(
        InterleaveReasoningTransform(provider=Provider()).apply((_record(),))
    )

    spatial = output[0].metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
    reasoning = spatial[DERIVED_METADATA_KEY][INTERLEAVE_REASONING_KEY]
    assert reasoning["status"] == "abstained"
    assert reasoning["reason"] == "abstained_reasoning_provider_content_rejected"
    assert reasoning["diagnostics"]["provider_failure"]["attempts"] == 3
    assert output[0].items == _record().items


def test_reasoning_rejects_failed_combine_bev_before_provider() -> None:
    """Discard a failed BEV record without spending a reasoning VLM call."""

    class UnexpectedProvider:
        """Fail if reasoning construction is invoked."""

        name = "unexpected_reasoning"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Reject an unexpected provider call."""

            raise AssertionError("reasoning provider must not be called")

    record = _with_bev_status(_record(), "abstained")
    output = asyncio.run(
        InterleaveReasoningTransform(provider=UnexpectedProvider()).apply((record,))
    )

    assert record_is_rejected(output[0])
    assert output[0].metadata["pipeline_rejection"]["reason"] == (
        "combine_bev_not_successful"
    )


def test_reasoning_consumes_verified_prefix_after_later_bev_failure() -> None:
    """Allow CoT construction when at least one accepted helper survives."""

    class Provider:
        """Record whether the partial-prefix trajectory reached reasoning."""

        name = "partial_prefix_reasoning"

        def __init__(self) -> None:
            self.calls = 0

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Return one deliberate terminal payload."""

            self.calls += 1
            return {"status": "abstained", "items": []}

    provider = Provider()
    record = _with_bev_status(
        _record(),
        "abstained",
        accepted_helper_ids=("3",),
    )
    output = asyncio.run(
        InterleaveReasoningTransform(provider=provider).apply((record,))
    )

    assert provider.calls == 1
    assert not record_is_rejected(output[0])


def test_reasoning_can_materialize_accepted_items() -> None:
    """Replace canonical items when a provider returns accepted reasoning steps."""

    class Provider:
        """Tiny accepted reasoning provider."""

        name = "accepted_reasoning"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Return a complete text-image interleave item sequence."""

            return {
                "status": "accepted",
                "items": [
                    {"type": "text", "role": "assistant", "text": "Look at image 1."},
                    {
                        "type": "image",
                        "role": "assistant",
                        "media_id": "m0",
                        "media_role": "understanding",
                    },
                ],
            }

    output = asyncio.run(
        InterleaveReasoningTransform(provider=Provider()).apply((_record(),))
    )

    assert [item.type for item in output[0].items] == ["text", "image"]
    assert output[0].items[1].media_id == "m0"


def test_reasoning_materializes_provider_media_before_items() -> None:
    """Let a provider add lineage media before generic item validation."""

    class Provider:
        """Provider with one accepted lineage-only helper."""

        name = "lineage_reasoning"

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Return one item that references provider-materialized media."""

            return {
                "status": "accepted",
                "items": [
                    {
                        "type": "image",
                        "role": "assistant",
                        "media_id": "lineage-helper",
                        "media_role": "generation",
                    }
                ],
            }

        def materialize_record(
            self,
            record: ProcessedRecord,
            reasoning: Mapping[str, object],
        ) -> ProcessedRecord:
            """Attach the accepted helper media before items are parsed."""

            assert reasoning["status"] == "accepted"
            return replace(
                record,
                media=(
                    *record.media,
                    MediaInput(
                        "lineage-helper",
                        "png",
                        "image/png",
                        b"helper",
                    ),
                ),
            )

    output = asyncio.run(
        InterleaveReasoningTransform(provider=Provider()).apply((_record(),))
    )

    assert output[0].items[0].media_id == "lineage-helper"
    assert output[0].media[-1].media_id == "lineage-helper"


def test_reasoning_processes_reader_batch_records_concurrently() -> None:
    """Use reader batch size as the cross-record API concurrency bound."""

    class Provider:
        """Track overlapping provider calls."""

        name = "concurrent_reasoning"

        def __init__(self) -> None:
            self.active = 0
            self.maximum_active = 0

        async def construct(self, *args: object) -> Mapping[str, object]:
            """Yield while this record remains active."""

            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            return {"status": "abstained", "items": []}

    provider = Provider()
    records = (_record(), replace(_record(), id="sample-2"))

    output = asyncio.run(InterleaveReasoningTransform(provider=provider).apply(records))

    assert [record.id for record in output] == ["sample", "sample-2"]
    assert provider.maximum_active == 2
