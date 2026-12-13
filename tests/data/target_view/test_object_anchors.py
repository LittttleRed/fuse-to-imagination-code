"""Tests for target-view key-object point backprojection."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from data.target_view.contracts.evidence import TargetViewCoordinateFrame
from data.target_view.contracts.key_objects import (
    TargetViewKeyObject,
    TargetViewKeyObjectSelection,
)
from data.target_view.engine.object_anchors import (
    original_to_processed_point,
    resolve_target_view_object_anchors,
    sample_target_view_object_world_point,
)


@dataclass(frozen=True)
class _Reconstruction:
    world_points: object
    world_points_conf: object
    transform_info: object


def _png_bytes(width: int = 4, height: int = 4) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), (80, 100, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


def _transform_info() -> tuple[dict[str, object], ...]:
    return (
        {
            "original_shape": (4, 4),
            "preprocessed_shape": (4, 4),
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        },
    )


def _frame() -> TargetViewCoordinateFrame:
    return TargetViewCoordinateFrame(
        frame_id="target-frame-0123456789abcdef",
        reconstruction_id="target-reconstruction-0123456789abcdef",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=2.0,
    )


def _selection(*objects: TargetViewKeyObject) -> TargetViewKeyObjectSelection:
    return TargetViewKeyObjectSelection(
        objects=objects,
        image_ids=("source-01",),
        prompt_version="test-v1",
        prompt_sha256="0" * 64,
        response={"objects": []},
    )


def _object(object_id: str, point_xy: tuple[int, int]) -> TargetViewKeyObject:
    return TargetViewKeyObject(
        object_id=object_id,
        object_name=object_id.rsplit("-", 1)[0],
        image_id="source-01",
        point_xy=point_xy,
    )


def test_original_to_processed_point_applies_all_stage7_transforms() -> None:
    point = original_to_processed_point(
        (20.0, 10.0),
        image_size=(100, 50),
        transform_info={
            "original_shape": (100, 50),
            "preprocessed_shape": (200, 100),
            "crop_box": (10, 5, 190, 95),
            "pad_box": (3, 4, 7, 8),
            "multi_image_padding": (11, 12, 13, 14),
        },
    )

    assert point == (44.0, 35.0)


def test_sample_object_point_prefers_distance_then_confidence() -> None:
    points = np.zeros((1, 4, 4, 3), dtype=np.float32)
    confidence = np.zeros((1, 4, 4), dtype=np.float32)
    points[0, 2, 1] = (1.0, 2.0, 3.0)
    points[0, 2, 3] = (4.0, 5.0, 6.0)
    confidence[0, 2, 1] = 2.0
    confidence[0, 2, 3] = 4.0

    sampled = sample_target_view_object_world_point(
        reconstruction=_Reconstruction(points, confidence, _transform_info()),
        source_view_index=0,
        normalized_xy=(667, 667),
        image_source=_png_bytes(),
        fallback_radius=1,
    )

    assert sampled["world_point"] == (4.0, 5.0, 6.0)
    assert sampled["processed_pixel_xy"] == [3, 2]
    assert sampled["sampling_mode"] == "local_fallback"
    assert sampled["world_confidence"] == 4.0


def test_resolve_anchors_isolates_individual_sampling_failure() -> None:
    points = np.full((1, 4, 4, 3), np.nan, dtype=np.float32)
    confidence = np.zeros((1, 4, 4), dtype=np.float32)
    points[0, 0, 0] = (2.0, 4.0, 6.0)
    confidence[0, 0, 0] = 2.5
    selection = _selection(
        _object("chair-01", (0, 0)),
        _object("table-01", (1000, 1000)),
    )

    anchors = resolve_target_view_object_anchors(
        reconstruction=_Reconstruction(points, confidence, _transform_info()),
        selection=selection,
        images={"source-01": _png_bytes()},
        view_indices={"source-01": 0},
        coordinate_frame=_frame(),
        fallback_radius=0,
    )

    assert [anchor.status for anchor in anchors] == ["complete", "failed"]
    assert anchors[0].world_point == (2.0, 4.0, 6.0)
    assert anchors[0].planner_position == (1.0, 2.0, 3.0)
    assert anchors[1].reason is not None
    assert "no valid reconstruction world point" in anchors[1].reason
    assert anchors[0].marker_color_rgb != anchors[1].marker_color_rgb
    assert "centroid" not in anchors[0].to_dict()


def test_direct_sampling_records_direct_mode() -> None:
    points = np.zeros((1, 4, 4, 3), dtype=np.float32)
    confidence = np.zeros((1, 4, 4), dtype=np.float32)
    points[0, 0, 0] = (1.0, 1.0, 1.0)
    confidence[0, 0, 0] = 1.0

    sampled = sample_target_view_object_world_point(
        reconstruction=_Reconstruction(points, confidence, _transform_info()),
        source_view_index=0,
        normalized_xy=(0, 0),
        image_source=_png_bytes(),
        fallback_radius=0,
    )

    assert sampled["processed_pixel_xy"] == [0, 0]
    assert sampled["sampling_mode"] == "direct"
