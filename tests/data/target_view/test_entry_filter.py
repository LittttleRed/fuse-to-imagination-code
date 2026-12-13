"""Tests for the target-view BEV-sufficiency VLM gate."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence

import pytest

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.config import TargetViewEntryFilterConfig
from data.target_view.contracts.entry_filter import (
    parse_target_view_entry_filter_response,
)
from data.target_view.engine.entry_filter import OpenAIJsonTargetViewEntryFilter
from data.utils.artifacts import ArtifactRef
from data.utils.json import canonical_json_text
from data.utils.provider_failure import ProviderContentRejectedError
from provider.vlm import ChatMessage


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {
                "decision": "bev_sufficient",
                "reason_summary": "The BEV is enough.",
                "extra": True,
            },
            "exactly",
        ),
        (
            {"decision": "skip", "reason_summary": "The BEV is enough."},
            "unsupported",
        ),
        (
            {"decision": "target_view_required", "reason_summary": " "},
            "non-empty",
        ),
    ],
)
def test_entry_filter_parser_rejects_noncanonical_payloads(
    payload: Mapping[str, object],
    message: str,
) -> None:
    """Reject extra fields, unsupported decisions, and empty explanations."""

    with pytest.raises((TypeError, ValueError), match=message):
        parse_target_view_entry_filter_response(payload)


def test_entry_filter_uses_latest_helper_without_exposing_answer() -> None:
    """Send only the latest BEV helper and repair one malformed response."""

    captured: list[Sequence[ChatMessage]] = []
    responses: list[Mapping[str, object]] = [
        {
            "decision": "bev_sufficient",
            "reason_summary": "The BEV is enough.",
            "extra": "not allowed",
        },
        {
            "decision": "target_view_required",
            "reason_summary": "The first-person relation remains ambiguous.",
        },
    ]

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        """Capture each request and return the next scripted response."""

        captured.append(messages)
        return responses.pop(0)

    record, trajectory = _record_and_trajectory()
    manifest = SpatialInterleaveManifest.from_record(record)
    entry_filter = OpenAIJsonTargetViewEntryFilter(
        invoke_json=invoke,
        config=TargetViewEntryFilterConfig(
            max_response_validation_attempts=2,
            request_timeout_seconds=1.0,
        ),
    )

    result = asyncio.run(entry_filter.evaluate(record, manifest, trajectory))

    assert result.decision == "target_view_required"
    assert result.source_image_ids == ("left", "right")
    assert result.accepted_bev_helper_ids == ("fusion-0001",)
    assert len(captured) == 2
    first_user_message = captured[0][1]
    content = first_user_message["content"]
    assert isinstance(content, list)
    assert [part["type"] for part in content].count("image_url") == 1
    request_text = canonical_json_text(captured)
    assert "DO_NOT_LEAK_THIS_ANSWER" not in request_text
    prompt_text = content[0]["text"]
    assert isinstance(prompt_text, str)
    assert '"image_id":"left"' not in prompt_text
    assert '"image_id":"right"' not in prompt_text
    assert '"image_id":"fusion-0001"' in prompt_text
    assert "target_view_entry_filter_response_rejected" in request_text
    build_config = entry_filter.build_config()
    assert build_config["vlm_role"] == "planner"
    assert build_config["answer_visible_to_filter"] is False
    assert build_config["image_context"] == "latest_accepted_bev_helper_only"


def test_entry_filter_maps_exhausted_schema_retries_to_content_failure() -> None:
    """Keep malformed semantic output record-scoped after bounded correction."""

    calls = 0

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        nonlocal calls
        assert messages
        calls += 1
        return {"decision": "target_view_required", "reason_summary": ""}

    record, trajectory = _record_and_trajectory()
    entry_filter = OpenAIJsonTargetViewEntryFilter(
        invoke_json=invoke,
        config=TargetViewEntryFilterConfig(
            max_response_validation_attempts=2,
            request_timeout_seconds=1.0,
        ),
    )

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            entry_filter.evaluate(
                record,
                SpatialInterleaveManifest.from_record(record),
                trajectory,
            )
        )

    assert calls == 2
    assert captured.value.reason_code == "invalid_response_schema"


def _record_and_trajectory() -> tuple[ProcessedRecord, Mapping[str, object]]:
    """Build one record with two sources and one accepted materialized helper."""

    source_left = b"left-source-image"
    source_right = b"right-source-image"
    helper = b"accepted-bev-helper"
    helper_artifact = ArtifactRef(
        artifact_id="combine-bev-fusion-0001",
        artifact_type="image/png",
        uri="artifacts/combine-bev-fusion-0001.png",
        sha256=hashlib.sha256(helper).hexdigest(),
    )
    record = ProcessedRecord(
        subset="mmsi",
        split="test",
        id="entry-filter-sample",
        media=(
            MediaInput("media-left", "png", "image/png", source_left),
            MediaInput("media-right", "png", "image/png", source_right),
            MediaInput(
                "combine_bev_helper_fusion-0001",
                "png",
                "image/png",
                helper,
            ),
        ),
        items=(RecordItem(type="text", role="user", text="Where should I look?"),),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where should I look?",
                "answer": "DO_NOT_LEAK_THIS_ANSWER",
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "left", "media_id": "media-left"},
                    {"image_id": "right", "media_id": "media-right"},
                ],
            }
        },
    )
    trajectory: Mapping[str, object] = {
        "state": {
            "image_pool": [
                {
                    "kind": "source",
                    "image_id": "left",
                    "source_image_ids": ["left"],
                    "media_id": "media-left",
                },
                {
                    "kind": "source",
                    "image_id": "right",
                    "source_image_ids": ["right"],
                    "media_id": "media-right",
                },
                {
                    "kind": "generated",
                    "image_id": "fusion-0001",
                    "source_image_ids": ["left", "right"],
                    "parent_image_ids": ["left", "right"],
                    "artifact": helper_artifact.to_dict(),
                },
            ]
        }
    }
    return record, trajectory
