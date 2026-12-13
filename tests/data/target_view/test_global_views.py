"""Tests for Stage7-compatible target-view global guides."""

from __future__ import annotations

import numpy as np

from data.target_view.contracts.evidence import TargetViewCoordinateFrame
from data.target_view.engine.coordinate_frame import SourceCameraGeometry
from data.target_view.engine.global_views import (
    TargetViewGlobalViewRenderConfig,
    render_target_view_global_views,
)


def _camera(
    image_id: str,
    index: int,
    forward: tuple[float, float, float],
) -> SourceCameraGeometry:
    return SourceCameraGeometry(
        source_image_id=image_id,
        source_view_index=index,
        center=(float(index), 1.0, -1.0),
        forward=forward,
        x_right=(1.0, 0.0, 0.0),
        y_down=(0.0, 1.0, 0.0),
        intrinsic=((100.0, 0.0, 2.0), (0.0, 100.0, 2.0), (0.0, 0.0, 1.0)),
        world_confidence_mean=2.0,
        world_confidence_p95=3.0,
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


def test_global_views_merge_source_cameras_to_configured_bound() -> None:
    points = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 2.0],
            [0.0, -1.0, -2.0],
        ],
        dtype=np.float32,
    )
    colors = np.full((4, 3), (80, 120, 160), dtype=np.uint8)
    cameras = (
        _camera("source-01", 0, (0.0, 0.0, 1.0)),
        _camera("source-02", 1, (0.1, 0.0, 0.995)),
        _camera("source-03", 2, (1.0, 0.0, 0.0)),
        _camera("source-04", 3, (-1.0, 0.0, 0.0)),
    )

    views = render_target_view_global_views(
        scene_points=points,
        scene_colors=colors,
        source_cameras=cameras,
        object_anchors=(),
        coordinate_frame=_frame(),
        config=TargetViewGlobalViewRenderConfig(max_views=3, figure_size=2.0, dpi=32),
    )

    assert len(views) == 3
    grouped_ids = [image_id for view in views for image_id in view.source_image_ids]
    assert sorted(grouped_ids) == [
        "source-01",
        "source-02",
        "source-03",
        "source-04",
    ]
    assert any(view.source_image_ids == ("source-01", "source-02") for view in views)
    assert all(view.y_down_world == (0.0, 1.0, 0.0) for view in views)
    assert all(view.payload.startswith(b"\x89PNG\r\n\x1a\n") for view in views)


def test_global_view_build_config_records_stage7_numeric_policy() -> None:
    payload = TargetViewGlobalViewRenderConfig().to_dict()

    assert payload["max_views"] == 3
    assert payload["range_scale"] == 1.08
    assert payload["elev_degrees"] == -70.0
    assert payload["azim_degrees"] == -90.0
    assert payload["axis_zoom"] == 1.45
    assert payload["dpi"] == 128
    assert payload["show_title"] is False
    assert payload["matplotlib_builtin_axes"] == "hidden"
    assert payload["merge_horizontal_definition"] == (
        "set raw reconstruction world vector component index 1 to zero"
    )
