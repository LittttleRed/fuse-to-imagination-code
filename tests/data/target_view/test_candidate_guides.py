"""Tests for target-view camera resolution and Stage7-compatible guides."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
from PIL import Image

from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.contracts.evidence import (
    TargetViewCoordinateFrame,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.planner import (
    SelectTargetViewCameraPose,
    TargetViewCameraPose,
)
from data.target_view.engine.candidate_camera import (
    is_near_duplicate_target_view_pose,
    resolve_target_view_camera,
    target_view_pose_distance,
)
from data.target_view.engine.candidate_guides import (
    precheck_target_view_guide,
    render_target_view_guides,
)
from data.target_view.engine.projection import (
    prepare_target_view_candidate_point_cloud,
    project_world_points_pinhole,
)
from data.target_view.engine.reconstruction import TargetViewSceneReconstruction


class _Reconstruction:
    """Minimal synthetic reconstruction used by candidate-guide tests."""

    def __init__(
        self,
        *,
        world_points: np.ndarray,
        confidence: np.ndarray,
        colors: np.ndarray,
    ) -> None:
        """Store aligned point, confidence, and RGB maps."""

        self.world_points = world_points
        self.world_points_conf = confidence
        self.image_tensor = colors
        self.extrinsic = np.zeros((world_points.shape[0], 3, 4), dtype=np.float32)
        self.intrinsic = np.zeros((world_points.shape[0], 3, 3), dtype=np.float32)
        self.depth = np.zeros(world_points.shape[:3], dtype=np.float32)
        self.depth_conf = np.ones(world_points.shape[:3], dtype=np.float32)
        self.transform_info: tuple[dict[str, object], ...] = tuple(
            {} for _ in range(world_points.shape[0])
        )


def test_resolve_camera_uses_scene_scale_world_up_and_horizontal_fov() -> None:
    """Resolve planner position and direction with the frozen frame contract."""

    config = TargetViewCandidateConfig(image_width=20, image_height=10, fov_degrees=90)
    camera = resolve_target_view_camera(
        _camera_action(position=(0.5, 0.0, 0.0)),
        _scene_evidence(),
        candidate_id="candidate-0001",
        config=config,
    )

    assert camera.position_world == (2.0, 2.0, 3.0)
    assert camera.forward_world == (0.0, 0.0, 1.0)
    assert camera.up_hint_world == (0.0, -1.0, 0.0)
    np.testing.assert_allclose(
        camera.intrinsic,
        ((10.0, 0.0, 9.5), (0.0, 10.0, 4.5), (0.0, 0.0, 1.0)),
        atol=1e-6,
    )


def test_duplicate_pose_requires_both_position_and_forward_to_be_near() -> None:
    """Keep a nearby camera when its viewing direction is materially different."""

    config = TargetViewCandidateConfig(
        image_width=20,
        image_height=10,
        fov_degrees=90,
        duplicate_position_tolerance_scene_ratio=0.01,
        duplicate_forward_tolerance_degrees=3.0,
    )
    scene = _scene_evidence()
    previous = resolve_target_view_camera(
        _camera_action(position=(0.0, 0.0, 0.0)),
        scene,
        candidate_id="candidate-0001",
        config=config,
    )
    duplicate = resolve_target_view_camera(
        _camera_action(position=(0.005, 0.0, 0.0)),
        scene,
        candidate_id="candidate-0002",
        config=config,
    )
    different_direction = resolve_target_view_camera(
        _camera_action(position=(0.005, 0.0, 0.0), forward=(1.0, 0.0, 0.0)),
        scene,
        candidate_id="candidate-0003",
        config=config,
    )

    distance, angle = target_view_pose_distance(
        previous,
        duplicate,
        scene_scale=scene.coordinate_frame.scene_scale,
    )
    assert np.isclose(distance, 0.005)
    assert np.isclose(angle, 0.0)
    assert is_near_duplicate_target_view_pose(
        duplicate,
        (previous,),
        scene_scale=scene.coordinate_frame.scene_scale,
        config=config,
    )
    assert not is_near_duplicate_target_view_pose(
        different_direction,
        (previous,),
        scene_scale=scene.coordinate_frame.scene_scale,
        config=config,
    )


def test_candidate_point_filter_rebuilds_raw_p20_mask_without_knn() -> None:
    """Apply Stage7 raw confidence and background rules without density filtering."""

    points = np.array(
        [
            [
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 2.0],
                    [0.0, 0.0, 3.0],
                    [0.0, 0.0, 4.0],
                    [np.nan, 0.0, 5.0],
                    [100.0, 0.0, 6.0],
                ]
            ]
        ],
        dtype=np.float32,
    )
    confidence = np.arange(1, 7, dtype=np.float32).reshape(1, 1, 6)
    colors = np.array(
        [
            [
                [
                    [20, 20, 20],
                    [3, 3, 3],
                    [250, 250, 250],
                    [40, 50, 60],
                    [70, 80, 90],
                    [100, 110, 120],
                ]
            ]
        ],
        dtype=np.uint8,
    )
    reconstruction = _Reconstruction(
        world_points=points,
        confidence=confidence,
        colors=colors,
    )

    cloud = prepare_target_view_candidate_point_cloud(
        cast(TargetViewSceneReconstruction, reconstruction),
        config=TargetViewCandidateConfig(confidence_percentile=20.0),
    )

    assert np.isclose(cloud.confidence_threshold, 1.8)
    assert cloud.keep_mask.tolist() == [False, False, False, True, False, True]
    assert cloud.keep_mask[-1]


def test_projection_and_guides_use_nearest_surface_and_near_cone() -> None:
    """Remove near-cone points and paint the nearest remaining target surface."""

    config = TargetViewCandidateConfig(
        image_width=20,
        image_height=10,
        fov_degrees=90,
        point_radius=0,
        confidence_percentile=0.0,
        near_camera_cone_half_angle_degrees=65.0,
        near_camera_cone_depth_ratio=0.2,
    )
    scene = _scene_evidence(scene_scale=1.0, origin=(0.0, 0.0, 0.0))
    camera = resolve_target_view_camera(
        _camera_action(position=(0.0, 0.0, 0.0)),
        scene,
        candidate_id="candidate-0001",
        config=config,
    )
    points = np.array(
        [[[[0.0, 0.0, 0.1], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]]],
        dtype=np.float32,
    )
    confidence = np.ones((1, 1, 3), dtype=np.float32)
    colors = np.array([[[[0, 255, 0], [255, 0, 0], [0, 0, 255]]]], dtype=np.uint8)
    cloud = prepare_target_view_candidate_point_cloud(
        cast(
            TargetViewSceneReconstruction,
            _Reconstruction(
                world_points=points,
                confidence=confidence,
                colors=colors,
            ),
        ),
        config=config,
    )

    projection = project_world_points_pinhole(points.reshape(-1, 3), camera)
    np.testing.assert_allclose(projection.pixels_xy[:, 0], 9.5)
    np.testing.assert_allclose(projection.pixels_xy[:, 1], 4.5)
    guides = render_target_view_guides(
        cloud,
        camera,
        scene_scale=scene.coordinate_frame.scene_scale,
        config=config,
    )

    assert guides.near_camera_excluded_mask.tolist() == [True, False, False]
    assert guides.effective_keep_mask.tolist() == [False, True, True]
    rgb = np.asarray(guides.rgb_image)
    depth = np.asarray(guides.depth_image)
    assert rgb[4, 10].tolist() == [255, 0, 0]
    assert depth[4, 10, 0] == 255
    assert guides.depth_rendering["near_percentile"] == 2.0
    assert guides.depth_rendering["far_percentile"] == 98.0


def test_precheck_fails_only_when_blank_ratio_is_strictly_above_threshold() -> None:
    """Preserve the strict greater-than boundary at exactly 90 percent."""

    config = TargetViewCandidateConfig(
        image_width=20,
        image_height=20,
    )
    camera = resolve_target_view_camera(
        _camera_action(),
        _scene_evidence(scene_scale=1.0, origin=(0.0, 0.0, 0.0)),
        candidate_id="candidate-0001",
        config=config,
    )
    exactly_threshold = np.full((20, 20, 3), 255, dtype=np.uint8)
    exactly_threshold[:2] = 0
    above_threshold = exactly_threshold.copy()
    above_threshold[1, 0] = 255

    passed = precheck_target_view_guide(
        Image.fromarray(exactly_threshold),
        camera,
        config=config,
    )
    failed = precheck_target_view_guide(
        Image.fromarray(above_threshold),
        camera,
        config=config,
    )

    assert passed.status == "passed"
    assert np.isclose(passed.blank_region_ratio, 0.90)
    assert failed.status == "failed"
    assert np.isclose(failed.blank_region_ratio, 0.9025)
    assert failed.to_planner_event(camera)["failed_camera_pose"] == (
        camera.planner_pose.to_dict()
    )


def _camera_action(
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    forward: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> SelectTargetViewCameraPose:
    """Return one canonical select-camera action in the test planner frame."""

    return SelectTargetViewCameraPose(
        pose=TargetViewCameraPose(
            coordinate_frame_id="frame-001",
            position=position,
            forward=forward,
        ),
        reason_summary="synthetic camera",
    )


def _scene_evidence(
    *,
    scene_scale: float = 2.0,
    origin: tuple[float, float, float] = (1.0, 2.0, 3.0),
) -> TargetViewSceneEvidence:
    """Return the narrow frozen-scene surface required by camera resolution."""

    frame = TargetViewCoordinateFrame(
        frame_id="frame-001",
        reconstruction_id="reconstruction-001",
        origin_world=origin,
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=scene_scale,
    )
    return cast(
        TargetViewSceneEvidence,
        SimpleNamespace(
            reconstruction_id="reconstruction-001",
            coordinate_frame=frame,
        ),
    )
