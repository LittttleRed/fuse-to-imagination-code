"""Tests for Combine-BEV planner tool contracts."""

from __future__ import annotations

import pytest

from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.planner import (
    PlannerAction,
    parse_planner_action,
    parse_planner_action_for_pool,
)
from data.combine_bev.contracts.state import ImagePoolEntry
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _key_object_payload(image_id: str, object_name: str) -> dict[str, object]:
    """Create one planner key-object JSON item."""

    return {
        "image_id": image_id,
        "object_name": object_name,
        "point_xy": [100.4, 899.6],
    }


def _image_pool() -> tuple[ImagePoolEntry, ...]:
    """Build a source-plus-generated image pool."""

    return (
        ImagePoolEntry(
            image_id="1",
            kind="source",
            source_image_ids=("1",),
            media_id="m1",
        ),
        ImagePoolEntry(
            image_id="2",
            kind="source",
            source_image_ids=("2",),
            media_id="m2",
        ),
        ImagePoolEntry(
            image_id="3",
            kind="generated",
            source_image_ids=("1", "2"),
            parent_image_ids=("1", "2"),
            artifact=_artifact("helper-3"),
        ),
    )


def test_parse_select_images_accepts_two_or_more_ids() -> None:
    """Validate the new 2-n image selection action."""

    action = parse_planner_action_for_pool(
        {
            "tool_use": {
                "name": "select_images",
                "arguments": {
                    "image_ids": ["1", "2", "3"],
                    "key_objects": [
                        _key_object_payload("1", "Black Sofa"),
                        _key_object_payload("2", "red-backpack"),
                        _key_object_payload("3", "table"),
                        _key_object_payload("3", "table"),
                    ],
                    "reason_summary": "merge all useful views",
                },
            }
        },
        _image_pool(),
    )

    assert action == PlannerAction(
        tool_name="select_images",
        selected_image_ids=("1", "2", "3"),
        key_objects=(
            PlannerKeyObject("1", "black_sofa", (100, 900)),
            PlannerKeyObject("2", "red_backpack", (100, 900)),
            PlannerKeyObject("3", "table", (100, 900)),
        ),
        reason_summary="merge all useful views",
    )
    assert action.to_dict()["tool_use"]["arguments"]["image_ids"] == ["1", "2", "3"]
    assert action.to_dict()["tool_use"]["arguments"]["key_objects"] == [
        {
            "image_id": "1",
            "object_name": "black_sofa",
            "point_xy": [100, 900],
        },
        {
            "image_id": "2",
            "object_name": "red_backpack",
            "point_xy": [100, 900],
        },
        {"image_id": "3", "object_name": "table", "point_xy": [100, 900]},
    ]


@pytest.mark.parametrize(
    ("key_objects", "message"),
    [
        ([], "non-empty"),
        ([_key_object_payload("1", "sofa")], "do not cover"),
        (
            [
                _key_object_payload("1", "sofa"),
                _key_object_payload("9", "table"),
            ],
            "unselected",
        ),
        (
            [
                _key_object_payload("1", "sofa"),
                {
                    "image_id": "2",
                    "object_name": "table",
                    "point_xy": [1001, 500],
                },
            ],
            r"\[0, 1000\]",
        ),
    ],
)
def test_parse_select_images_rejects_invalid_key_objects(
    key_objects: list[dict[str, object]],
    message: str,
) -> None:
    """Reject missing coverage, unknown images, and invalid coordinates."""

    with pytest.raises(ValueError, match=message):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": key_objects,
                        "reason_summary": "invalid annotations",
                    },
                }
            },
            active_image_ids={"1", "2"},
        )


def test_parse_select_images_caps_raw_key_object_count() -> None:
    """Apply the Stage6 32-annotation cap before duplicate removal."""

    with pytest.raises(ValueError, match="at most 32"):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": [
                            _key_object_payload(
                                "1" if index % 2 == 0 else "2",
                                "sofa",
                            )
                            for index in range(33)
                        ],
                        "reason_summary": "too many annotations",
                    },
                }
            },
            active_image_ids={"1", "2"},
        )


def test_parse_stop_action() -> None:
    """Accept a planner stop decision with a compact reason."""

    action = parse_planner_action(
        {
            "tool_use": {
                "name": "stop",
                "arguments": {"reason_summary": "pool is sufficient"},
            }
        },
        active_image_ids={"1", "2"},
    )

    assert action.tool_name == "stop"
    assert action.to_dict()["tool_use"]["name"] == "stop"


def test_parse_select_images_rejects_inactive_or_duplicate_ids() -> None:
    """Reject invalid selections before model actions reach providers."""

    with pytest.raises(ValueError, match="unique"):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "1"],
                        "reason_summary": "duplicate",
                    },
                }
            },
            active_image_ids={"1", "2"},
        )

    with pytest.raises(ValueError, match="inactive"):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "9"],
                        "reason_summary": "missing",
                    },
                }
            },
            active_image_ids={"1", "2"},
        )


def test_parse_action_rejects_legacy_or_malformed_payloads() -> None:
    """Keep the migrated contract strict instead of accepting stale pair names."""

    with pytest.raises(ValueError, match="unsupported planner tool"):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "select_pair",
                    "arguments": {
                        "left_id": "1",
                        "right_id": "2",
                        "reason_summary": "legacy",
                    },
                }
            },
            active_image_ids={"1", "2"},
        )

    with pytest.raises(ValueError, match="reason_summary"):
        parse_planner_action(
            {
                "tool_use": {
                    "name": "stop",
                    "arguments": {},
                }
            },
            active_image_ids={"1", "2"},
        )
