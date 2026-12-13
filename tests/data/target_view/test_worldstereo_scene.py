"""Tests for VGGT-to-WorldStereo scene adaptation."""

from __future__ import annotations

import numpy as np

from data.target_view.engine.worldstereo_scene import (
    MINIMUM_POINT_CONFIDENCE,
    _filter_points,
    _interpolate_camera_trajectory,
    _limit_reference_indices,
    _prepare_reference_views,
    _render_point_cloud_trajectory,
    _resolve_reference_indices,
    _resolve_pointcloud_view_indices,
    _resolved_target_camera,
    _select_start_reference,
)


def test_resolved_camera_preserves_position_and_forward() -> None:
    """Convert the requested target pose while scaling its intrinsic."""

    payload = {
        "world_pose": {
            "position_xyz": [1.0, 2.0, 3.0],
            "forward_xyz": [1.0, 0.0, 0.0],
            "up_hint_xyz": [0.0, -1.0, 0.0],
        },
        "intrinsic": [
            [100.0, 0.0, 50.0],
            [0.0, 120.0, 40.0],
            [0.0, 0.0, 1.0],
        ],
        "render_image_size": [100, 80],
    }

    world_to_camera, intrinsic = _resolved_target_camera(
        payload,
        output_size=(200, 160),
    )
    camera_to_world = np.linalg.inv(world_to_camera)

    np.testing.assert_allclose(camera_to_world[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(camera_to_world[:3, 2], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(intrinsic[0], [200.0, 0.0, 100.0])
    np.testing.assert_allclose(intrinsic[1], [0.0, 240.0, 80.0])


def test_reference_preparation_removes_padding_and_updates_intrinsic() -> None:
    """Remove VGGT white bars before fitting each reference to 4:3."""

    images = np.full((1, 8, 8, 3), 255, dtype=np.uint8)
    images[0, 1:7] = [10, 20, 30]
    intrinsics = np.array(
        [[[4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]]],
        dtype=np.float64,
    )
    transform_info = [
        {
            "preprocessed_shape": [8, 6],
            "crop_box": None,
            "pad_box": [0, 0, 1, 1],
            "multi_image_padding": None,
        }
    ]

    prepared, adjusted_intrinsics, content_boxes = _prepare_reference_views(
        images,
        intrinsics,
        transform_info,
        output_size=(8, 6),
    )

    assert prepared.shape == (1, 6, 8, 3)
    np.testing.assert_array_equal(prepared[0], np.full((6, 8, 3), [10, 20, 30]))
    np.testing.assert_allclose(
        adjusted_intrinsics[0],
        [[4.0, 0.0, 4.0], [0.0, 4.0, 3.0], [0.0, 0.0, 1.0]],
    )
    assert content_boxes == [(0, 1, 8, 7)]


def test_trajectory_has_exact_endpoints_and_rigid_rotations() -> None:
    """Interpolate a smooth 21-frame camera path with exact endpoint poses."""

    start_camera_to_world = np.eye(4)
    target_camera_to_world = np.eye(4)
    target_camera_to_world[:3, :3] = np.array(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    target_camera_to_world[:3, 3] = [1.0, 2.0, 3.0]
    start_intrinsic = np.diag([100.0, 100.0, 1.0])
    target_intrinsic = np.diag([200.0, 200.0, 1.0])

    world_to_cameras, intrinsics = _interpolate_camera_trajectory(
        np.linalg.inv(start_camera_to_world),
        np.linalg.inv(target_camera_to_world),
        start_intrinsic,
        target_intrinsic,
        frame_count=21,
    )

    np.testing.assert_allclose(
        world_to_cameras[0],
        np.linalg.inv(start_camera_to_world),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        world_to_cameras[-1],
        np.linalg.inv(target_camera_to_world),
        atol=1e-12,
    )
    np.testing.assert_allclose(intrinsics[0], start_intrinsic)
    np.testing.assert_allclose(intrinsics[-1], target_intrinsic)
    for camera_to_world in np.linalg.inv(world_to_cameras):
        rotation = camera_to_world[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)


def test_reference_policy_and_limit_preserve_required_sources() -> None:
    """Include optional helpers while respecting WorldStereo's eight-view limit."""

    manifest = {
        "inputs": [
            {"kind": "source"},
            {"kind": "source"},
            {"kind": "accepted_bev_helper"},
        ]
    }
    assert _resolve_reference_indices(
        manifest,
        view_count=3,
        explicit_indices=None,
        include_bev_helpers=False,
    ) == [0, 1]
    assert _resolve_reference_indices(
        manifest,
        view_count=3,
        explicit_indices=None,
        include_bev_helpers=True,
    ) == [0, 1, 2]

    reference_indices = list(range(10))
    scores = {
        index: {
            "score": float(index),
            "angular_error_degrees": float(index),
            "translation_distance": 0.0,
        }
        for index in reference_indices
    }
    assert _limit_reference_indices(
        reference_indices,
        scores,
        max_references=8,
        required_indices=[9],
    ) == list(range(7)) + [9]


def test_pointcloud_policy_uses_helpers_plus_uncovered_sources() -> None:
    """Filter point-cloud views without changing the RGB reference policy."""

    manifest = {
        "pointcloud_view_indices": [3, 2],
        "inputs": [
            {"image_id": "source-01", "kind": "source"},
            {"image_id": "source-02", "kind": "source"},
            {"image_id": "source-03", "kind": "source"},
            {"image_id": "fusion-0001", "kind": "accepted_bev_helper"},
        ],
    }

    assert _resolve_pointcloud_view_indices(manifest, view_count=4) == [3, 2]
    assert _resolve_reference_indices(
        manifest,
        view_count=4,
        explicit_indices=None,
        include_bev_helpers=True,
    ) == [0, 1, 2, 3]

    points = np.zeros((4, 1, 1, 3), dtype=np.float32)
    points[:, 0, 0, 0] = np.arange(4, dtype=np.float32)
    confidence = np.ones((4, 1, 1), dtype=np.float32)
    images = np.full((4, 1, 1, 3), 100, dtype=np.uint8)
    selected_points, _, _, _ = _filter_points(
        points,
        confidence,
        images,
        confidence_percentile=0.0,
        view_indices=[3, 2],
    )

    np.testing.assert_array_equal(selected_points[:, 0], [3.0, 2.0])


def test_point_filter_uses_strict_one_e_minus_six_confidence_floor() -> None:
    """Retain newly allowed low-confidence points without accepting the floor."""

    points = np.zeros((1, 1, 3, 3), dtype=np.float32)
    points[0, 0, :, 0] = [1.0, 2.0, 3.0]
    confidence = np.asarray(
        [
            [
                [
                    MINIMUM_POINT_CONFIDENCE,
                    MINIMUM_POINT_CONFIDENCE * 1.01,
                    MINIMUM_POINT_CONFIDENCE * 0.99,
                ]
            ]
        ],
        dtype=np.float32,
    )
    images = np.full((1, 1, 3, 3), 100, dtype=np.uint8)

    selected_points, _, selected_confidence, threshold = _filter_points(
        points,
        confidence,
        images,
        confidence_percentile=0.0,
    )

    assert threshold == 0.0
    np.testing.assert_array_equal(selected_points[:, 0], [2.0])
    assert selected_confidence[0] > MINIMUM_POINT_CONFIDENCE


def test_start_reference_is_restricted_to_bev_helpers() -> None:
    """Prefer the camera-nearest helper even when a source is closer."""

    target_camera_to_world = np.eye(4, dtype=np.float64)
    closest_source = np.eye(4, dtype=np.float64)
    helper = np.eye(4, dtype=np.float64)
    helper[:3, 3] = [5.0, 0.0, 0.0]
    source_world_to_cameras = np.linalg.inv(np.stack((closest_source, helper)))
    points = np.asarray([[0.0, 0.0, 2.0]], dtype=np.float32)
    intrinsics = np.repeat(
        np.asarray(
            [[[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]]],
            dtype=np.float64,
        ),
        2,
        axis=0,
    )

    selected, metrics = _select_start_reference(
        source_world_to_cameras,
        np.linalg.inv(target_camera_to_world),
        [0, 1],
        points=points,
        source_intrinsics=intrinsics,
        target_intrinsic=intrinsics[0],
        image_size=(4, 4),
        scene_scale=10.0,
        preferred_indices=[1],
    )

    assert metrics[0]["score"] < metrics[1]["score"]
    assert selected == 1


def test_start_reference_prefers_target_geometry_coverage_over_nearer_pose() -> None:
    """Start from the image that geometrically supports more of the target view."""

    target_world_to_camera = np.eye(4, dtype=np.float64)
    supporting_camera_to_world = np.eye(4, dtype=np.float64)
    supporting_camera_to_world[0, 3] = 0.2
    nearer_camera_to_world = np.eye(4, dtype=np.float64)
    source_world_to_cameras = np.linalg.inv(
        np.stack((supporting_camera_to_world, nearer_camera_to_world))
    )
    points = np.asarray([[0.0, 0.0, 2.0]], dtype=np.float32)
    target_intrinsic = np.asarray(
        [[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    source_intrinsics = np.stack(
        (
            target_intrinsic,
            np.asarray(
                [[1.0, 0.0, 20.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            ),
        )
    )

    selected, metrics = _select_start_reference(
        source_world_to_cameras,
        target_world_to_camera,
        [0, 1],
        points=points,
        source_intrinsics=source_intrinsics,
        target_intrinsic=target_intrinsic,
        image_size=(4, 4),
        scene_scale=2.0,
    )

    assert metrics[0]["target_grid_coverage_ratio"] == 1.0
    assert metrics[1]["target_grid_coverage_ratio"] == 0.0
    assert metrics[0]["translation_distance"] > metrics[1]["translation_distance"]
    assert selected == 0


def test_renderer_uses_white_mask_for_unobserved_pixels() -> None:
    """Expose unobserved regions to WorldStereo through a white fill mask."""

    points = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    colors = np.array([[10, 20, 30]], dtype=np.uint8)
    world_to_cameras = np.eye(4, dtype=np.float64)[None]
    intrinsics = np.array([[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]])

    frames, masks = _render_point_cloud_trajectory(
        points,
        colors,
        world_to_cameras,
        intrinsics,
        render_size=(3, 3),
        point_radius=0,
    )

    np.testing.assert_array_equal(frames[0][1, 1], [10, 20, 30])
    np.testing.assert_array_equal(masks[0][1, 1], [0, 0, 0])
    np.testing.assert_array_equal(masks[0][0, 0], [255, 255, 255])
