"""Tests for Stage6-compatible global geometry reference rendering."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from data.combine_bev.engine.global_geometry import (
    GlobalGeometryViewConfig,
    render_global_geometry_views,
)


def test_global_geometry_views_merge_closest_camera_directions_to_three() -> None:
    """Reproduce Stage6 greedy virtual-camera merge and PNG rendering."""

    forwards = (
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.1, 0.0, 0.995], dtype=np.float32),
        np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
    )
    reconstruction = SimpleNamespace(
        world_points=np.asarray(
            [
                [[[0.0, 0.0, 0.0]]],
                [[[1.0, 0.0, 0.0]]],
                [[[2.0, 0.0, 0.0]]],
                [[[3.0, 0.0, 0.0]]],
            ],
            dtype=np.float32,
        ),
        world_points_conf=np.ones((4, 1, 1), dtype=np.float32),
        image_tensor=np.full((4, 3, 1, 1), 0.5, dtype=np.float32),
        extrinsic=np.stack(
            [
                _world_to_camera(forward, center=float(index))
                for index, forward in enumerate(forwards)
            ],
            axis=0,
        ),
    )

    rendered = render_global_geometry_views(
        reconstruction,
        image_ids=("1", "2", "3", "4"),
        config=GlobalGeometryViewConfig(),
    )

    assert len(rendered) == 3
    assert [view.view_id for view in rendered] == [
        "global_geometry_view_01",
        "global_geometry_view_02",
        "global_geometry_view_03",
    ]
    assert [view.source_image_ids for view in rendered] == [
        ("3",),
        ("4",),
        ("1", "2"),
    ]
    assert rendered[2].center == pytest.approx((0.5, 0.0, 0.0))
    assert all(view.payload.startswith(b"\x89PNG\r\n\x1a\n") for view in rendered)


def test_global_geometry_config_fixes_stage6_maximum_at_three() -> None:
    """Reject a view-count override that would break Stage6 parity."""

    with pytest.raises(ValueError, match="must remain 3"):
        GlobalGeometryViewConfig(max_views=2)


def _world_to_camera(forward: np.ndarray, *, center: float) -> np.ndarray:
    """Build one world-to-camera matrix from a horizontal forward vector."""

    normalized_forward = forward / np.linalg.norm(forward)
    y_down = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    x_axis = np.cross(y_down, normalized_forward)
    x_axis = x_axis / np.linalg.norm(x_axis)
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, 0] = x_axis
    camera_to_world[:3, 1] = y_down
    camera_to_world[:3, 2] = normalized_forward
    camera_to_world[:3, 3] = np.array([center, 0.0, 0.0], dtype=np.float32)
    return np.linalg.inv(camera_to_world).astype(np.float32, copy=False)
