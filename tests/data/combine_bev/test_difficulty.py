"""Tests for canonical spatial-reasoning difficulty metadata."""

from __future__ import annotations

import pytest

from data.combine_bev.difficulty import classify_spatial_difficulty


def _camera_context(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> dict[str, object]:
    """Build the minimal persisted camera context accepted by the classifier."""

    return {
        "images": [
            {
                "image_id": "1",
                "forward_xyz": {"x": left[0], "y": left[1], "z": left[2]},
            },
            {
                "image_id": "2",
                "forward_xyz": {"x": right[0], "y": right[1], "z": right[2]},
            },
        ]
    }


@pytest.mark.parametrize(
    ("right", "expected"),
    [
        ((0.8660254038, 0.0, 0.5), "two_view_easy"),
        ((0.0, 0.0, 1.0), "two_view_medium"),
        ((-0.5, 0.0, 0.8660254038), "two_view_hard"),
    ],
)
def test_two_view_difficulty_uses_frozen_3d_forward_angle(
    right: tuple[float, float, float],
    expected: str,
) -> None:
    """Classify policy strata from normalized camera directions."""

    difficulty = classify_spatial_difficulty(
        source_image_count=2,
        camera_context=_camera_context((1.0, 0.0, 0.0), right),
    )

    assert difficulty.label == expected


def test_multi_view_difficulty_does_not_require_one_pairwise_angle() -> None:
    """Collapse every source count of three or more into one multi-view class."""

    difficulty = classify_spatial_difficulty(
        source_image_count=6,
        camera_context=None,
    )

    assert difficulty.to_dict() == {
        "schema_version": "spatial_interleave/difficulty/v1",
        "label": "multi_view",
        "source_image_count": 6,
        "camera_forward_angle_degrees": None,
        "policy": "source_image_count_gte_3/v1",
    }


def test_two_view_difficulty_requires_camera_context() -> None:
    """Fail closed when a two-view record lacks its frozen camera evidence."""

    with pytest.raises(TypeError, match="camera_context"):
        classify_spatial_difficulty(source_image_count=2, camera_context=None)
