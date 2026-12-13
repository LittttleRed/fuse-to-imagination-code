"""Tests for strict target-view key-object selection."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from io import BytesIO

import pytest
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.config import TargetViewKeyObjectConfig
from data.target_view.contracts.key_objects import parse_target_view_key_objects
from data.target_view.engine.key_objects import OpenAIJsonTargetViewKeyObjectSelector
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifacts import ArtifactRef
from data.utils.json import canonical_json_text
from provider.vlm import ChatMessage


def test_parser_assigns_stable_ids_without_dropping_duplicate_names() -> None:
    """Keep distinct instances and assign deterministic occurrence ids."""

    objects = parse_target_view_key_objects(
        {
            "objects": [
                {
                    "object_name": "wooden_chair",
                    "image_id": "left",
                    "point_xy": [200, 500],
                },
                {
                    "object_name": "wooden_chair",
                    "image_id": "right",
                    "point_xy": [700, 500],
                },
            ]
        },
        image_ids=("left", "right"),
        max_objects=8,
    )

    assert [item.object_id for item in objects] == [
        "wooden_chair-01",
        "wooden_chair-02",
    ]
    assert objects[1].point_xy == (700, 500)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"objects": [], "extra": True}, "exactly the objects field"),
        (
            {
                "objects": [
                    {
                        "object_name": "Chair",
                        "image_id": "left",
                        "point_xy": [100, 100],
                    }
                ]
            },
            "snake_case",
        ),
        (
            {
                "objects": [
                    {
                        "object_name": "chair",
                        "image_id": "missing",
                        "point_xy": [100, 100],
                    }
                ]
            },
            "unknown scene image",
        ),
        (
            {
                "objects": [
                    {
                        "object_name": "chair",
                        "image_id": "left",
                        "point_xy": [100.5, 100],
                    }
                ]
            },
            "coordinates must be integers",
        ),
    ],
)
def test_parser_rejects_malformed_items_instead_of_silently_dropping_them(
    payload: Mapping[str, object],
    message: str,
) -> None:
    """Fail the response boundary when any semantic item is malformed."""

    with pytest.raises((TypeError, ValueError), match=message):
        parse_target_view_key_objects(
            payload,
            image_ids=("left", "right"),
            max_objects=8,
        )


def test_selector_uses_answer_free_source_and_helper_images() -> None:
    """Expose all scene images without exposing the ground-truth answer."""

    captured: list[Sequence[ChatMessage]] = []

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        """Capture one request and return a valid strict response."""

        captured.append(messages)
        return {
            "objects": [
                {
                    "object_name": "red_chair",
                    "image_id": "fusion-0001",
                    "point_xy": [500, 500],
                }
            ]
        }

    record = _record()
    scene_images = _scene_images(record)
    selector = OpenAIJsonTargetViewKeyObjectSelector(
        invoke_json=invoke,
        config=TargetViewKeyObjectConfig(request_timeout_seconds=1.0),
    )

    selection = asyncio.run(
        selector.select(
            record,
            SpatialInterleaveManifest.from_record(record),
            scene_images,
        )
    )

    assert [item.object_id for item in selection.objects] == ["red_chair-01"]
    assert selection.objects[0].image_id == "fusion-0001"
    assert selection.to_dict()["schema_version"] == "target_view/key_objects/v3"
    assert len(captured) == 1
    request = captured[0][0]
    content = request["content"]
    assert isinstance(content, list)
    assert [part["type"] for part in content].count("image_url") == 3
    request_text = canonical_json_text(captured)
    assert "DO_NOT_SEND_THIS_ANSWER" not in request_text
    assert "fusion-0001" in request_text
    build_config = selector.build_config()
    assert build_config["vlm_role"] == "data_annotation"
    assert build_config["prompt_version"] == "v4"
    assert build_config["response_schema"]["object_fields"] == [
        "object_name",
        "image_id",
        "point_xy",
    ]


def test_selector_retries_semantically_invalid_object_response() -> None:
    """Ask the annotation model to repair valid JSON with malformed objects."""

    responses: list[Mapping[str, object]] = [
        {"objects": ["chair"]},
        {
            "objects": [
                {
                    "object_name": "red_chair",
                    "image_id": "left",
                    "point_xy": [500, 500],
                }
            ]
        },
    ]
    captured: list[Sequence[ChatMessage]] = []

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        captured.append(messages)
        return responses.pop(0)

    record = _record()
    scene_images = _scene_images(record)
    selector = OpenAIJsonTargetViewKeyObjectSelector(invoke_json=invoke)

    selection = asyncio.run(
        selector.select(
            record,
            SpatialInterleaveManifest.from_record(record),
            scene_images,
        )
    )

    assert [item.object_id for item in selection.objects] == ["red_chair-01"]
    assert len(captured) == 2
    assert "target_view_key_objects_rejected" in str(captured[1][-1])


def _record() -> ProcessedRecord:
    """Build one record with two sources and one generated helper media item."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m0", "png", "image/png", _image_bytes((255, 0, 0))),
            MediaInput("m1", "png", "image/png", _image_bytes((0, 255, 0))),
            MediaInput(
                "combine_bev_helper_fusion-0001",
                "png",
                "image/png",
                _image_bytes((0, 0, 255)),
            ),
        ),
        items=(RecordItem(type="text", role="user", text="Where is the chair?"),),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "DO_NOT_SEND_THIS_ANSWER",
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "left", "media_id": "m0"},
                    {"image_id": "right", "media_id": "m1"},
                ],
            }
        },
    )


def _scene_images(record: ProcessedRecord) -> tuple[TargetViewSceneImage, ...]:
    """Build ordered source and accepted-helper scene inputs."""

    media = {item.media_id: item for item in record.media}
    helper = media["combine_bev_helper_fusion-0001"]
    helper_sha256 = hashlib.sha256(helper.payload).hexdigest()
    return (
        *(
            TargetViewSceneImage(
                image_id=image_id,
                media_id=media_id,
                kind="source",
                reconstruction_view_index=index,
                payload=media[media_id].payload,
                payload_sha256=hashlib.sha256(media[media_id].payload).hexdigest(),
            )
            for index, (image_id, media_id) in enumerate(
                (("left", "m0"), ("right", "m1"))
            )
        ),
        TargetViewSceneImage(
            image_id="fusion-0001",
            media_id=helper.media_id,
            kind="accepted_bev_helper",
            reconstruction_view_index=2,
            payload=helper.payload,
            payload_sha256=helper_sha256,
            covered_source_image_ids=("left", "right"),
            upstream_artifact=ArtifactRef(
                artifact_id="fusion-0001",
                artifact_type="image/png",
                uri="artifacts/fusion-0001.png",
                sha256=helper_sha256,
            ),
        ),
    )


def _image_bytes(color: tuple[int, int, int]) -> bytes:
    """Encode one tiny deterministic PNG image."""

    output = BytesIO()
    Image.new("RGB", (4, 3), color).save(output, format="PNG")
    return output.getvalue()
