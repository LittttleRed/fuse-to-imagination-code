"""Tests for the frozen target-view planner coordinate frame."""

from __future__ import annotations

import numpy as np
import pytest

from data.target_view.engine.coordinate_frame import (
    SourceCameraGeometry,
    build_target_view_coordinate_frame,
    planner_bounds,
    planner_to_world_direction,
    planner_to_world_position,
    world_to_planner_direction,
    world_to_planner_position,
)


def _camera(
    source_image_id: str,
    source_view_index: int,
    *,
    center: tuple[float, float, float],
    forward: tuple[float, float, float] = (0.0, 0.0, 1.0),
    x_right: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> SourceCameraGeometry:
    return SourceCameraGeometry(
        source_image_id=source_image_id,
        source_view_index=source_view_index,
        center=center,
        forward=forward,
        x_right=x_right,
        y_down=(0.0, 1.0, 0.0),
        intrinsic=((100.0, 0.0, 32.0), (0.0, 100.0, 24.0), (0.0, 0.0, 1.0)),
        world_confidence_mean=2.0,
        world_confidence_p95=3.0,
    )


def _scene_points() -> np.ndarray:
    z_values = np.linspace(-8.0, 12.0, 101)
    return np.stack(
        (
            0.15 * np.sin(z_values),
            0.3 + 0.1 * np.cos(z_values),
            z_values,
        ),
        axis=1,
    ).astype(np.float32)


def _frame():
    return build_target_view_coordinate_frame(
        scene_points=_scene_points(),
        source_cameras=(
            _camera("source-01", 0, center=(-1.0, 1.0, -2.0)),
            _camera(
                "source-02",
                1,
                center=(1.0, 1.2, -1.0),
                forward=(0.5, 0.0, 0.8660254038),
                x_right=(0.8660254038, 0.0, -0.5),
            ),
        ),
        scene_scale=10.0,
        reconstruction_id="target-reconstruction-0123456789abcdef",
    )


def test_coordinate_frame_is_orthonormal_right_handed_and_explicitly_y_down() -> None:
    frame = _frame()
    basis = np.asarray(frame.basis_columns_world)

    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(
        np.cross(frame.x_axis_world, frame.y_down_axis_world),
        frame.z_axis_world,
        atol=1e-6,
    )
    assert frame.y_down_axis_world == pytest.approx((0.0, 1.0, 0.0))
    payload = frame.to_dict()
    assert payload["axis_definition"]["-Y"] == (
        "world-up, the negation of the estimated world y-down axis"
    )
    assert payload["gravity_estimation"]["fallback_used"] is False


def test_position_and_direction_round_trips_use_different_scale_semantics() -> None:
    frame = _frame()
    world_position = (2.5, -0.25, 6.0)
    world_direction = (0.2, -0.1, 0.9746794345)

    planner_position = world_to_planner_position(world_position, frame)
    planner_direction = world_to_planner_direction(world_direction, frame)

    np.testing.assert_allclose(
        planner_to_world_position(planner_position, frame),
        world_position,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        planner_to_world_direction(planner_direction, frame),
        np.asarray(world_direction) / np.linalg.norm(world_direction),
        atol=1e-6,
    )
    assert np.linalg.norm(planner_direction) == pytest.approx(1.0)
    assert np.linalg.norm(planner_position) < np.linalg.norm(world_position)


def test_planner_bounds_are_p1_p99_in_the_bound_frame() -> None:
    frame = _frame()
    points = _scene_points()
    bounds = planner_bounds(points, frame)
    local = np.asarray(
        [world_to_planner_position(point, frame) for point in points],
    )

    assert bounds.coordinate_frame_id == frame.frame_id
    np.testing.assert_allclose(bounds.minimum, np.percentile(local, 1.0, axis=0))
    np.testing.assert_allclose(bounds.maximum, np.percentile(local, 99.0, axis=0))


def test_single_camera_records_gravity_fallback() -> None:
    frame = build_target_view_coordinate_frame(
        scene_points=_scene_points(),
        source_cameras=(_camera("source-01", 0, center=(0.0, 1.0, -2.0)),),
        scene_scale=10.0,
        reconstruction_id="target-reconstruction-0123456789abcdef",
    )

    assert frame.gravity_estimation["fallback_used"] is True
    assert frame.gravity_estimation["method"] == (
        "sign_aligned_average_camera_y_down_fallback"
    )


def test_coordinate_frame_rejects_missing_source_cameras() -> None:
    with pytest.raises(ValueError, match="requires source cameras"):
        build_target_view_coordinate_frame(
            scene_points=_scene_points(),
            source_cameras=(),
            scene_scale=10.0,
            reconstruction_id="target-reconstruction-0123456789abcdef",
        )
