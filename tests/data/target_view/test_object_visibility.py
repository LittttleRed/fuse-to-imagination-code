"""Tests for target-view object-anchor visibility and marker rendering."""

from __future__ import annotations

import numpy as np
from PIL import Image

from data.target_view.contracts.candidate import TargetViewResolvedCamera
from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewGlobalView,
    TargetViewObjectAnchor,
    TargetViewPlannerBounds,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.key_objects import TargetViewKeyObject
from data.target_view.contracts.planner import TargetViewCameraPose
from data.target_view.engine.candidate_guides import RenderedTargetViewGuides
from data.target_view.engine.object_visibility import (
    build_target_view_object_visibility,
    render_target_view_object_markers,
)
from data.utils.artifacts import ArtifactRef


def test_visibility_uses_exact_depth_then_projected_object_proxy() -> None:
    """Separate exact visibility, proxy recovery, and true occlusion."""

    camera = _camera()
    depth = np.full((10, 20), np.inf, dtype=np.float32)
    depth[4, 4] = 1.0
    depth[4, 10] = 0.5
    depth[4, 11] = 1.05
    depth[4, 14] = 0.5
    guides = _guides(camera, depth)

    objects = build_target_view_object_visibility(
        _scene_evidence(),
        guides,
        config=TargetViewCandidateConfig(
            image_width=20,
            image_height=10,
            fov_degrees=90,
            object_depth_tolerance_scene_ratio=0.01,
            object_proxy_radius_scene_ratio=0.08,
        ),
    )

    assert [item.status for item in objects] == [
        "visible",
        "visible_via_object_proxy",
        "occluded_by_scene",
    ]
    assert objects[0].pixel_xy == (4.5, 4.5)
    assert objects[1].pixel_xy == (11.0, 4.0)
    assert objects[1].proxy_support_pixel_count == 1
    assert objects[2].pixel_xy is None
    assert not objects[2].display_marker
    assert objects[2].to_dict()["visibility"]["claim"] == (
        "anchor_neighborhood_visibility_only"
    )


def test_marker_renderer_does_not_draw_hidden_objects() -> None:
    """Render visible correspondence markers while leaving hidden ones absent."""

    camera = _camera()
    depth = np.full((10, 20), np.inf, dtype=np.float32)
    depth[4, 4] = 1.0
    depth[4, 10] = 0.5
    depth[4, 11] = 1.05
    depth[4, 14] = 0.5
    objects = build_target_view_object_visibility(
        _scene_evidence(),
        _guides(camera, depth),
        config=TargetViewCandidateConfig(
            image_width=20,
            image_height=10,
            fov_degrees=90,
        ),
    )
    blank = Image.new("RGB", camera.image_size, (255, 255, 255))

    visible_render = render_target_view_object_markers(blank, objects[:1])
    hidden_render = render_target_view_object_markers(blank, objects[2:])

    assert np.any(np.asarray(visible_render) != 255)
    assert not np.any(np.asarray(hidden_render) != 255)


def _camera() -> TargetViewResolvedCamera:
    """Return a compact target camera looking along world +Z."""

    return TargetViewResolvedCamera(
        candidate_id="candidate-0001",
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        planner_pose=TargetViewCameraPose(
            coordinate_frame_id="frame-001",
            position=(0.0, 0.0, 0.0),
            forward=(0.0, 0.0, 1.0),
        ),
        position_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        up_hint_world=(0.0, -1.0, 0.0),
        intrinsic=((10.0, 0.0, 9.5), (0.0, 10.0, 4.5), (0.0, 0.0, 1.0)),
        image_width=20,
        image_height=10,
        fov_degrees=90.0,
    )


def _guides(
    camera: TargetViewResolvedCamera,
    depth: np.ndarray,
) -> RenderedTargetViewGuides:
    """Return target guides carrying a controlled scene depth buffer."""

    return RenderedTargetViewGuides(
        camera=camera,
        rgb_image=Image.new("RGB", camera.image_size, (255, 255, 255)),
        depth_image=Image.new("RGB", camera.image_size, (0, 0, 0)),
        depth_buffer=depth,
        effective_keep_mask=np.ones(1, dtype=bool),
        near_camera_excluded_mask=np.zeros(1, dtype=bool),
        rendering={},
        depth_rendering={},
    )


def _scene_evidence() -> TargetViewSceneEvidence:
    """Build a valid frozen scene with three complete object anchors."""

    frame = TargetViewCoordinateFrame(
        frame_id="frame-001",
        reconstruction_id="reconstruction-001",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=1.0,
    )
    artifact = _artifact("evidence", "application/json")
    camera = TargetViewCameraEvidence(
        camera_id="camera-001",
        source_image_id="source-001",
        source_view_index=0,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        x_right_world=(1.0, 0.0, 0.0),
        y_down_world=(0.0, 1.0, 0.0),
        intrinsic=((10.0, 0.0, 9.5), (0.0, 10.0, 4.5), (0.0, 0.0, 1.0)),
        planner_position=(0.0, 0.0, 0.0),
        planner_forward=(0.0, 0.0, 1.0),
        planner_y_down=(0.0, 1.0, 0.0),
        world_confidence_mean=1.0,
        world_confidence_p95=1.0,
    )
    anchors = tuple(
        _anchor(index, world_x, color)
        for index, (world_x, color) in enumerate(
            (
                (-0.5, (230, 25, 75)),
                (0.0, (0, 130, 200)),
                (0.5, (60, 180, 75)),
            ),
            start=1,
        )
    )
    global_view = TargetViewGlobalView(
        view_id="global-view-001",
        source_image_ids=("source-001",),
        reconstruction_id="reconstruction-001",
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        y_down_world=(0.0, 1.0, 0.0),
        artifact=_artifact("global-view", "image/png"),
        rendering={},
    )
    return TargetViewSceneEvidence(
        reconstruction_id="reconstruction-001",
        reconstruction_artifact=artifact,
        key_objects_artifact=artifact,
        coordinate_frame_artifact=artifact,
        object_anchors_artifact=artifact,
        camera_packet_artifact=artifact,
        coordinate_frame=frame,
        planner_bounds=TargetViewPlannerBounds(
            coordinate_frame_id="frame-001",
            minimum=(-1.0, -1.0, -1.0),
            maximum=(1.0, 1.0, 1.0),
        ),
        filtered_point_count=4,
        filtered_confidence_summary={},
        source_image_ids=("source-001",),
        accepted_bev_helper_ids=(),
        cameras=(camera,),
        object_anchors=anchors,
        global_views=(global_view,),
    )


def _anchor(
    index: int,
    world_x: float,
    color: tuple[int, int, int],
) -> TargetViewObjectAnchor:
    """Return one complete synthetic object anchor."""

    key_object = TargetViewKeyObject(
        object_id=f"object-{index:03d}",
        object_name=f"object_{index}",
        image_id="source-001",
        point_xy=(500, 500),
    )
    return TargetViewObjectAnchor(
        key_object=key_object,
        status="complete",
        source_view_index=0,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        marker_color_rgb=color,
        world_point=(world_x, 0.0, 1.0),
        planner_position=(world_x, 0.0, 1.0),
        world_confidence=1.0,
    )


def _artifact(name: str, artifact_type: str) -> ArtifactRef:
    """Return one portable synthetic artifact reference."""

    return ArtifactRef(
        artifact_id=name,
        artifact_type=artifact_type,
        uri=f"artifacts/{name}",
        sha256="0" * 64,
    )
