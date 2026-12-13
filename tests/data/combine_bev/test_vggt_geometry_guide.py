"""Tests for VGGT-backed Combine-BEV geometry guide rendering."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from PIL import Image

import data.combine_bev.engine.excellent_point_geometry as excellent_geometry_module
import data.combine_bev.engine.vggt_geometry_guide as geometry_module
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.contracts.state import ImagePoolEntry
from data.combine_bev.engine.fusion_camera import (
    average_world_to_camera,
    resolve_recursive_camera_matrices,
)
from data.combine_bev.engine.excellent_point_geometry import (
    ExcellentPointGeometryConfig,
    ExcellentPointGeometryResult,
)
from data.combine_bev.engine.guide import GeometryGuideRequest
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.vggt_geometry_guide import (
    VGGTGeometryGuideBackend,
    VGGTGeometryGuideConfig,
    _farthest_camera_pair,
    _geometry_guide_camera,
    _gravity_aligned_world_to_camera,
    _selected_search_and_dense_geometry,
    _trim_upper_height_band,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifacts import ArtifactRef


class _FakeReconstructor:
    """Return a deterministic three-view VGGT reconstruction."""

    name = "fake_vggt"

    def __init__(self, reconstruction: SimpleNamespace | None = None) -> None:
        self.calls: list[Sequence[Path | bytes]] = []
        self._reconstruction = reconstruction

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> SimpleNamespace:
        self.calls.append(image_sources)
        if self._reconstruction is not None:
            return self._reconstruction
        return SimpleNamespace(
            world_points=_world_points(),
            world_points_conf=np.ones((3, 3, 3), dtype=np.float32),
            image_tensor=_image_tensor(),
            extrinsic=_extrinsic(),
            intrinsic=_intrinsic(),
            transform_info=_transform_info(3),
        )


def test_vggt_geometry_guide_defaults_match_stage6() -> None:
    """Lock the selected-guide parameters separately from global-view defaults."""

    config = VGGTGeometryGuideConfig()

    assert config.confidence_percentile == 0.0
    assert config.axis_zoom == 1.5
    assert config.range_scale == 0.96
    assert config.key_object_sampling_radius == 3
    assert config.vertical_down_threshold_degrees == 15.0
    assert config.vertical_tilt_degrees == 30.0
    assert config.gravity_upright_enabled is True
    assert config.upper_height_trim_ratio == 0.05
    assert config.mask_white_background is True
    assert config.mask_black_background is False
    assert config.priority_point_radius_multiplier == 1.5
    assert config.excellent_point.density_input_cap == 450_000
    assert config.excellent_point.second_stage_min_excellent_ratio == 0.95
    assert config.to_dict()["show_axes"] is False


def test_gravity_alignment_preserves_normal_oblique_camera() -> None:
    """Leave the former guide pose byte-for-byte untouched outside both gates."""

    request = _request(
        image_sources=(_image_bytes(), _image_bytes(), _image_bytes()),
        selected_image_ids=("1", "2"),
        ordered_pool_image_ids=("1", "2", "3"),
        selected_view_indices=(0, 1),
    )
    world_to_camera = np.eye(4, dtype=np.float32)

    adjusted, diagnostics = _gravity_aligned_world_to_camera(
        world_to_camera=world_to_camera,
        selected_camera_matrices=(_camera_at_x(-1.0), _camera_at_x(1.0)),
        reconstruction=SimpleNamespace(
            world_points_conf=np.ones((3, 3, 3), dtype=np.float32),
            extrinsic=_extrinsic(),
        ),
        request=request,
        config=VGGTGeometryGuideConfig(),
    )

    np.testing.assert_array_equal(adjusted, world_to_camera)
    assert diagnostics["status"] == "unchanged"
    assert diagnostics["downward_angle_before_degrees"] == pytest.approx(75.0)


def test_gravity_alignment_tilts_vertical_camera_and_rebuilds_world_up() -> None:
    """Move a downward pole view to 30 degrees without retaining an invalid roll."""

    config = VGGTGeometryGuideConfig()
    local_rotation = _target_rotation(np.eye(4, dtype=np.float32), config)
    vertical_target_rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    average_camera_to_world = np.eye(4, dtype=np.float64)
    average_camera_to_world[:3, :3] = vertical_target_rotation @ local_rotation.T
    world_to_camera = np.linalg.inv(average_camera_to_world)
    request = _request(
        image_sources=(_image_bytes(), _image_bytes(), _image_bytes()),
        selected_image_ids=("1", "2"),
        ordered_pool_image_ids=("1", "2", "3"),
        selected_view_indices=(0, 1),
    )

    adjusted, diagnostics = _gravity_aligned_world_to_camera(
        world_to_camera=world_to_camera,
        selected_camera_matrices=(_camera_at_x(-1.0), _camera_at_x(1.0)),
        reconstruction=SimpleNamespace(
            world_points_conf=np.ones((3, 3, 3), dtype=np.float32),
            extrinsic=_extrinsic(),
        ),
        request=request,
        config=config,
    )
    adjusted_target = _target_rotation(adjusted, config)
    forward = adjusted_target[:, 2]
    camera_up = -adjusted_target[:, 1]
    world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    world_up = -world_down
    projected_up = world_up - float(np.dot(world_up, forward)) * forward
    projected_up /= np.linalg.norm(projected_up)

    assert diagnostics["status"] == "adjusted"
    assert diagnostics["reason"] == "near_vertical_world_down"
    assert diagnostics["selected_camera_pair"] == ["1", "2"]
    assert diagnostics["downward_angle_before_degrees"] == pytest.approx(
        0.0,
        abs=1e-5,
    )
    assert diagnostics["downward_angle_after_degrees"] == pytest.approx(
        30.0,
        abs=1e-5,
    )
    assert float(np.dot(camera_up, projected_up)) == pytest.approx(1.0)


def test_gravity_alignment_uses_farthest_pair_for_three_cameras() -> None:
    """Choose two cameras with the longest baseline from a three-view selection."""

    pair = _farthest_camera_pair(
        (_camera_at_x(-1.0), _camera_at_x(0.0), _camera_at_x(4.0))
    )

    assert pair == (0, 2)


def test_upper_height_filter_removes_band_instead_of_point_percentile() -> None:
    """Remove all points in the upper 5% of height even when they form a roof."""

    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 0.02, 0.0],
            [0.0, 0.051, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    colors = np.arange(vertices.shape[0] * 3, dtype=np.uint8).reshape(-1, 3)

    kept_vertices, kept_colors, stats = _trim_upper_height_band(
        vertices,
        colors,
        world_y_down=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        trim_ratio=0.05,
    )

    assert kept_vertices[:, 1].tolist() == pytest.approx([0.051, 1.0])
    np.testing.assert_array_equal(kept_colors, colors[-2:])
    assert stats["status"] == "applied"
    assert stats["cutoff_height"] == pytest.approx(0.05)
    assert stats["removed_points"] == 5
    assert stats["kept_points"] == 2


def test_excellent_point_geometry_does_not_hard_clip_to_robust_cuboid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the cuboid for camera geometry without deleting original points."""

    point_count = 120
    points = np.arange(point_count * 3, dtype=np.float32).reshape(-1, 3)
    colors = np.full((point_count, 3), 128, dtype=np.uint8)
    view_indices = np.repeat(np.arange(2, dtype=np.int64), point_count // 2)
    poses = (np.eye(4, dtype=np.float64), np.eye(4, dtype=np.float64))

    monkeypatch.setattr(
        excellent_geometry_module,
        "_build_multiview_voxel_control",
        lambda *_args, **_kwargs: (
            points[:20],
            points[:20],
            {"voxel_size_world": 1.0},
        ),
    )
    monkeypatch.setattr(
        excellent_geometry_module,
        "_fit_gravity_aligned_cuboid",
        lambda *_args, **_kwargs: {"sentinel": "camera-geometry-only"},
    )

    def reject_hard_clip(*_args: object, **_kwargs: object) -> np.ndarray:
        raise AssertionError("robust cuboid must not hard-clip render points")

    monkeypatch.setattr(
        excellent_geometry_module,
        "_points_inside_cuboid",
        reject_hard_clip,
    )

    class _ReachedHeightStage(RuntimeError):
        pass

    def stop_at_height_stage(
        received: np.ndarray,
        **_kwargs: object,
    ) -> tuple[np.ndarray, dict[str, object]]:
        assert received.shape[0] == point_count
        raise _ReachedHeightStage

    monkeypatch.setattr(
        excellent_geometry_module,
        "_upper_height_keep_mask",
        stop_at_height_stage,
    )

    with pytest.raises(_ReachedHeightStage):
        excellent_geometry_module.render_excellent_point_geometry(
            points,
            colors,
            view_indices,
            camera_poses=poses,
            world_down=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            config=ExcellentPointGeometryConfig(),
        )


def test_dense_final_render_reuses_selected_camera_filters() -> None:
    """Search on bounded points but restore dense points for the final render."""

    search_points = np.column_stack(
        (
            np.linspace(-0.5, 0.5, 120),
            np.zeros(120),
            np.full(120, 3.0),
        )
    ).astype(np.float32)
    dense_points = np.column_stack(
        (
            np.linspace(-0.5, 0.5, 1_000),
            np.zeros(1_000),
            np.full(1_000, 3.0),
        )
    ).astype(np.float32)
    dense_points[:100, 1] = -2.0
    dense_points[100:200, 2] = 0.5
    search_colors = np.full((120, 3), 96, dtype=np.uint8)
    dense_colors = np.full((1_000, 3), 160, dtype=np.uint8)
    selected = {
        "render_keep_mask": np.ones(120, dtype=bool),
        "camera_position": np.zeros(3),
        "camera_rotation": np.eye(3),
        "horizontal_fov_degrees": 90.0,
        "near_point_filter": {
            "threshold_world": 1.0,
            "fallback_reason": None,
        },
    }

    image, rendered_points, rendered_colors, stats = (
        excellent_geometry_module._render_selected_camera_geometry(
            selected=selected,
            search_vertices=search_points,
            search_colors=search_colors,
            dense_vertices=dense_points,
            dense_colors=dense_colors,
            dense_view_indices=np.concatenate(
                (np.zeros(500, dtype=np.int32), np.ones(500, dtype=np.int32))
            ),
            priority_view_indices=(1,),
            priority_point_radius_multiplier=1.5,
            world_down=np.array([0.0, 1.0, 0.0]),
            upper_height_stats={"cutoff_height": -1.0},
            config=ExcellentPointGeometryConfig(image_size=(64, 64)),
        )
    )

    assert image.size == (64, 64)
    assert rendered_points.shape == (800, 3)
    assert rendered_colors.shape == (800, 3)
    assert stats["source_policy"] == "dense_points_after_camera_search"
    assert stats["camera_search_input_points"] == 120
    assert stats["dense_render_input_points"] == 1_000
    assert stats["dense_upper_height_removed_points"] == 100
    assert stats["dense_near_removed_points"] == 100
    assert stats["final_render_input_points"] == 800
    assert stats["priority_render_points"] == 500
    assert stats["priority_point_radius_multiplier"] == 1.5
    assert stats["radius_multiplier_max"] == 1.5


def test_dense_final_render_does_not_restore_sparse_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filter full per-view clouds before retaining dense render geometry."""

    def fake_extract(
        _reconstruction: object,
        *,
        view_index: int,
        config: VGGTGeometryGuideConfig,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        del config
        cluster = np.array(
            [
                [0.00, 0.0, 0.0],
                [0.01, 0.0, 0.0],
                [0.02, 0.0, 0.0],
                [0.03, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        sparse = np.array(
            [[10.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        vertices = np.concatenate((cluster, sparse), axis=0) + view_index
        colors = np.full((vertices.shape[0], 3), 100 + view_index, dtype=np.uint8)
        return vertices, colors, {"view_index": view_index}

    monkeypatch.setattr(
        geometry_module,
        "_extract_view_vertices_and_colors",
        fake_extract,
    )
    config = VGGTGeometryGuideConfig(
        density_keep_ratio=0.5,
        density_knn_k=2,
    )

    (
        search_vertices,
        _search_colors,
        _search_views,
        dense_vertices,
        _dense_colors,
        _dense_views,
        extraction,
    ) = _selected_search_and_dense_geometry(
        object(),
        selected_indices=(0, 1),
        config=config,
        total_point_cap=4,
    )

    assert search_vertices.shape == (4, 3)
    assert dense_vertices.shape == (6, 3)
    assert float(np.max(dense_vertices[:, 0])) < 10.0
    assert extraction["final_render_geometry"] == {
        "policy": "restore_density_filtered_points_before_search_cap",
        "num_points_after_density_filter": 6,
    }


def test_search_geometry_can_use_exact_equal_point_counts_per_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Balance excellent-point scoring without reducing dense final geometry."""

    def fake_extract(
        _reconstruction: object,
        *,
        view_index: int,
        config: VGGTGeometryGuideConfig,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        del config
        point_count = 9 if view_index == 0 else 5
        vertices = np.column_stack(
            (
                np.arange(point_count, dtype=np.float32),
                np.full(point_count, view_index, dtype=np.float32),
                np.zeros(point_count, dtype=np.float32),
            )
        )
        colors = np.full((point_count, 3), 100 + view_index, dtype=np.uint8)
        return vertices, colors, {"view_index": view_index}

    monkeypatch.setattr(
        geometry_module,
        "_extract_view_vertices_and_colors",
        fake_extract,
    )
    config = VGGTGeometryGuideConfig(
        density_keep_ratio=1.0,
        equalize_search_points_per_view=True,
    )

    (
        search_vertices,
        _search_colors,
        search_views,
        dense_vertices,
        _dense_colors,
        dense_views,
        extraction,
    ) = _selected_search_and_dense_geometry(
        object(),
        selected_indices=(0, 1),
        config=config,
        total_point_cap=100,
    )

    assert search_vertices.shape == (10, 3)
    assert np.bincount(search_views).tolist() == [5, 5]
    assert dense_vertices.shape == (14, 3)
    assert np.bincount(dense_views).tolist() == [9, 5]
    assert extraction["equalized_search_points_per_view"] == 5
    assert extraction["views"][0]["equalized_search_points"] == 5
    assert extraction["views"][1]["equalized_search_points"] == 5


def test_geometry_guide_camera_reproduces_matplotlib_pixel_projection() -> None:
    """Keep the persisted OpenCV camera aligned with the rendered point guide."""

    config = VGGTGeometryGuideConfig()
    figure = plt.figure(
        figsize=(config.figure_size, config.figure_size),
        facecolor="white",
    )
    axes = figure.add_axes(
        [0.0, 0.0, 1.0, 1.0],
        projection="3d",
        facecolor="white",
    )
    plot_center = np.array([0.2, -0.3, 1.1], dtype=np.float64)
    plot_half_extent = 2.4
    axes.view_init(elev=config.elev, azim=config.azim)
    axes.set_axis_off()
    axes.set_xlim(
        plot_center[0] - plot_half_extent,
        plot_center[0] + plot_half_extent,
    )
    axes.set_ylim(
        plot_center[1] - plot_half_extent,
        plot_center[1] + plot_half_extent,
    )
    axes.set_zlim(
        plot_center[2] - plot_half_extent,
        plot_center[2] + plot_half_extent,
    )
    axes.set_box_aspect((1.0, 1.0, 1.0), zoom=config.axis_zoom)
    figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    output = BytesIO()
    figure.savefig(output, format="png", bbox_inches="tight", pad_inches=0.0)
    image_size = Image.open(BytesIO(output.getvalue())).size
    camera = _geometry_guide_camera(
        axes=axes,
        world_to_camera=np.eye(4, dtype=np.float64),
        plot_center=plot_center,
        plot_half_extent=plot_half_extent,
        image_size=image_size,
        config=config,
    )

    world_points = np.array(
        [
            [0.2, -0.3, 1.1],
            [1.0, -0.2, 1.0],
            [-0.7, 0.4, 1.3],
            [0.1, -0.1, 2.0],
        ],
        dtype=np.float64,
    )
    matplotlib_pixels = []
    for point in world_points:
        projected_x, projected_y, _ = proj3d.proj_transform(
            *point,
            axes.get_proj(),
        )
        display_x, display_y = axes.transData.transform((projected_x, projected_y))
        matplotlib_pixels.append((display_x, image_size[1] - display_y))
    plt.close(figure)

    camera_to_world = np.asarray(camera.camera_to_world, dtype=np.float64)
    intrinsic = np.asarray(camera.intrinsic, dtype=np.float64)
    homogeneous_points = np.concatenate(
        [world_points, np.ones((world_points.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    camera_points = (homogeneous_points @ np.linalg.inv(camera_to_world).T)[:, :3]
    opencv_pixels = np.stack(
        [
            intrinsic[0, 0] * camera_points[:, 0] / camera_points[:, 2]
            + intrinsic[0, 2],
            intrinsic[1, 1] * camera_points[:, 1] / camera_points[:, 2]
            + intrinsic[1, 2],
        ],
        axis=1,
    )

    assert opencv_pixels == pytest.approx(
        np.asarray(matplotlib_pixels),
        abs=1e-4,
    )


def test_vggt_geometry_backend_uses_selected_views_from_full_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconstruct all pool images while rendering only selected view subsets."""

    _patch_geometry_render(monkeypatch)
    reconstructor = _FakeReconstructor()
    reconstruction_cache = AttemptReconstructionCache()
    backend = VGGTGeometryGuideBackend(
        reconstructor=reconstructor,
        reconstruction_cache=reconstruction_cache,
        config=VGGTGeometryGuideConfig(
            confidence_percentile=0.0,
            density_keep_ratio=0.5,
            density_knn_k=2,
        ),
    )
    request = _request(
        image_sources=(_image_bytes(), _image_bytes(), _image_bytes()),
        selected_image_ids=("2", "1"),
        ordered_pool_image_ids=("2", "1", "3"),
        selected_view_indices=(0, 1),
        priority_image_ids=("2",),
    )

    result = asyncio.run(backend.render(request))

    assert reconstructor.calls == [request.image_sources]
    assert result.artifact_type == "image/png"
    assert Image.open(BytesIO(result.payload)).format == "PNG"
    assert Image.open(BytesIO(result.unannotated_payload)).format == "PNG"
    assert result.metadata["selected_image_ids"] == ["2", "1"]
    assert result.metadata["ordered_pool_image_ids"] == ["2", "1", "3"]
    assert result.metadata["priority_image_ids"] == ["2"]
    assert result.metadata["priority_view_indices"] == [0]
    assert result.metadata["extraction"]["policy"] == (
        "density filtering before equal per-view search budget"
    )
    assert result.metadata["extraction"]["num_selected_views"] == 2
    assert result.metadata["extraction"]["num_points_after_density_filter"] == 10
    assert result.metadata["render_stats"]["algorithm"] == "fake_excellent_point"
    target_camera = result.metadata["camera_average"]["target_render_camera"]
    assert result.metadata["camera_average"]["mode"] == (
        "excellent_point_perimeter_search"
    )
    assert target_camera["forward"] == pytest.approx([0.0, 0.0, 1.0])
    assert [item.image_id for item in result.annotated_selected_images] == ["2", "1"]
    assert result.key_object_markers[0]["sampling_mode"] == "direct"
    assert result.color_by_object_name == {"sofa": [230, 25, 75]}
    cached = reconstruction_cache.take(
        record_id=request.record.record_id,
        attempt_index=request.attempt_index,
    )
    assert cached.ordered_image_ids == ("2", "1", "3")
    backend.prepare_retry(
        request.record.record_id,
        request.attempt_index,
        2,
    )
    retry_cached = reconstruction_cache.take(
        record_id=request.record.record_id,
        attempt_index=2,
    )
    assert retry_cached.reconstruction is cached.reconstruction
    backend.release_selection(
        request.record.record_id,
        request.attempt_index,
    )
    with pytest.raises(RuntimeError, match="missing reusable"):
        backend.prepare_retry(
            request.record.record_id,
            request.attempt_index,
            3,
        )


def test_vggt_geometry_backend_applies_background_and_confidence_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drop low-confidence and white pixels while retaining black pixels."""

    _patch_geometry_render(monkeypatch)
    reconstruction = SimpleNamespace(
        world_points=_world_points()[:2],
        world_points_conf=np.ones((2, 3, 3), dtype=np.float32),
        image_tensor=_image_tensor()[:2],
        extrinsic=_extrinsic()[:2],
        intrinsic=_intrinsic()[:2],
        transform_info=_transform_info(2),
    )
    reconstruction.world_points_conf[0, 0, 0] = 0.01
    reconstruction.image_tensor[0, :, 0, 1] = 1.0
    reconstruction.image_tensor[1, :, 1, 1] = 0.0
    backend = VGGTGeometryGuideBackend(
        reconstructor=_FakeReconstructor(reconstruction),
        reconstruction_cache=AttemptReconstructionCache(),
        config=VGGTGeometryGuideConfig(
            confidence_percentile=50.0,
            density_keep_ratio=1.0,
        ),
    )

    result = asyncio.run(
        backend.render(
            _request(
                image_sources=(_image_bytes(), _image_bytes()),
                selected_image_ids=("1", "2"),
                ordered_pool_image_ids=("1", "2"),
                selected_view_indices=(0, 1),
            )
        )
    )

    view_stats = result.metadata["extraction"]["views"]
    assert view_stats[0]["extraction"]["kept_points"] == 7
    assert view_stats[1]["extraction"]["kept_points"] == 9


def test_vggt_geometry_backend_uses_local_fallback_for_invalid_direct_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choose the nearest valid point, then higher confidence, within radius three."""

    _patch_geometry_render(monkeypatch)
    reconstruction = SimpleNamespace(
        world_points=_world_points()[:2],
        world_points_conf=np.ones((2, 3, 3), dtype=np.float32),
        image_tensor=_image_tensor()[:2],
        extrinsic=_extrinsic()[:2],
        intrinsic=_intrinsic()[:2],
        transform_info=_transform_info(2),
    )
    reconstruction.world_points_conf[0, 1, 1] = 0.0
    backend = VGGTGeometryGuideBackend(
        reconstructor=_FakeReconstructor(reconstruction),
        reconstruction_cache=AttemptReconstructionCache(),
        config=VGGTGeometryGuideConfig(density_keep_ratio=1.0),
    )

    result = asyncio.run(
        backend.render(
            _request(
                image_sources=(_image_bytes(), _image_bytes()),
                selected_image_ids=("1", "2"),
                ordered_pool_image_ids=("1", "2"),
                selected_view_indices=(0, 1),
            )
        )
    )

    assert result.key_object_markers[0]["sampling_mode"] == "local_fallback"
    assert result.key_object_markers[0]["processed_pixel_xy"] == [0, 1]


def test_recursive_fusion_camera_uses_parent_cameras_not_fusion_extrinsic() -> None:
    """Average average(A, B) with C while ignoring the generated view camera."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact("helper-4"),
    )
    extrinsic = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 4, axis=0)
    extrinsic[0, 0, 3] = -100.0
    extrinsic[1, 0, 3] = -10.0
    extrinsic[2, 0, 3] = 0.0
    extrinsic[3, 0, 3] = -2.0
    reconstruction = SimpleNamespace(extrinsic=extrinsic)

    selected_matrices, trace = resolve_recursive_camera_matrices(
        selected_image_ids=("4", "3"),
        image_pool=pool,
        ordered_pool_image_ids=("4", "3", "1", "2"),
        reconstruction=reconstruction,
    )
    final_camera_to_world = np.linalg.inv(average_world_to_camera(selected_matrices))

    assert np.isclose(np.linalg.inv(selected_matrices[0])[0, 3], 1.0)
    assert np.isclose(final_camera_to_world[0, 3], 5.5)
    assert trace[0]["parent_ids"] == ["1", "2"]


@pytest.mark.parametrize(
    ("parent_ids", "message"),
    [
        (("4", "1"), "cycle detected"),
        (("9", "1"), "unknown image id"),
    ],
)
def test_recursive_fusion_camera_rejects_broken_lineage(
    parent_ids: tuple[str, str],
    message: str,
) -> None:
    """Fail on cyclic or missing direct-parent references."""

    pool = (
        *source_image_pool(_manifest()),
        ImagePoolEntry(
            image_id="4",
            kind="generated",
            source_image_ids=("1", "2"),
            parent_image_ids=parent_ids,
            artifact=_artifact("helper-4"),
        ),
    )
    reconstruction = SimpleNamespace(extrinsic=_extrinsic())

    with pytest.raises(RuntimeError, match=message):
        resolve_recursive_camera_matrices(
            selected_image_ids=("4", "3"),
            image_pool=pool,
            ordered_pool_image_ids=("4", "3", "1", "2"),
            reconstruction=reconstruction,
        )


def test_vggt_geometry_backend_rejects_empty_selected_point_cloud() -> None:
    """Fail instead of rendering the former white-origin fallback."""

    reconstruction = SimpleNamespace(
        world_points=_world_points()[:2],
        world_points_conf=np.ones((2, 3, 3), dtype=np.float32),
        image_tensor=np.ones((2, 3, 3, 3), dtype=np.float32),
        extrinsic=_extrinsic()[:2],
        intrinsic=_intrinsic()[:2],
        transform_info=_transform_info(2),
    )
    backend = VGGTGeometryGuideBackend(
        reconstructor=_FakeReconstructor(reconstruction),
        reconstruction_cache=AttemptReconstructionCache(),
    )

    with pytest.raises(RuntimeError, match="no finite selected point-cloud"):
        asyncio.run(
            backend.render(
                _request(
                    image_sources=(_image_bytes(), _image_bytes()),
                    selected_image_ids=("1", "2"),
                    ordered_pool_image_ids=("1", "2"),
                    selected_view_indices=(0, 1),
                )
            )
        )


def _request(
    *,
    image_sources: tuple[Path | bytes, ...],
    selected_image_ids: tuple[str, ...],
    ordered_pool_image_ids: tuple[str, ...],
    selected_view_indices: tuple[int, ...],
    image_pool=None,
    priority_image_ids: tuple[str, ...] = (),
) -> GeometryGuideRequest:
    """Build one geometry-guide backend request."""

    from data.combine_bev.contracts.reconstruction_plan import BevReconstructionPlan

    context_pool = tuple(
        entry
        for entry in (image_pool or source_image_pool(_manifest()))
        if entry.image_id in ordered_pool_image_ids
    )
    return GeometryGuideRequest(
        record=_record(),
        manifest=_manifest(),
        estimated_evidence={},
        context=BevTrajectoryContext(
            step_index=1,
            image_pool=context_pool,
            attempts=(),
        ),
        reconstruction_plan=BevReconstructionPlan(
            selected_image_ids=selected_image_ids,
            ordered_pool_image_ids=ordered_pool_image_ids,
            selected_view_indices=selected_view_indices,
        ),
        image_sources=image_sources,
        key_objects=tuple(
            PlannerKeyObject(image_id, "sofa", (500, 500))
            for image_id in selected_image_ids
        ),
        attempt_index=1,
        priority_image_ids=priority_image_ids,
    )


def _patch_geometry_render(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace expensive camera search while retaining backend orchestration."""

    def fake_render(
        vertices: np.ndarray,
        colors: np.ndarray,
        view_indices: np.ndarray,
        *,
        camera_poses: Sequence[np.ndarray],
        world_down: np.ndarray,
        config: ExcellentPointGeometryConfig,
        priority_view_indices: Sequence[int],
        priority_history_coverage_floor_ratio: float,
        priority_global_coverage_floor_ratio: float,
        render_vertices: np.ndarray,
        render_colors: np.ndarray,
        render_view_indices: np.ndarray,
        priority_render_view_indices: Sequence[int],
        priority_point_radius_multiplier: float,
    ) -> ExcellentPointGeometryResult:
        del colors, render_colors, world_down
        assert vertices.shape[0] == view_indices.shape[0]
        assert render_vertices.shape[0] == render_view_indices.shape[0]
        assert len(camera_poses) == len(set(view_indices.tolist()))
        assert priority_view_indices == priority_render_view_indices
        assert priority_history_coverage_floor_ratio == 0.0
        assert priority_global_coverage_floor_ratio == 0.0
        assert priority_point_radius_multiplier == 1.5
        width, height = config.image_size
        camera_to_world = np.eye(4, dtype=np.float64)
        intrinsic = np.array(
            (
                (64.0, 0.0, (width - 1.0) / 2.0),
                (0.0, 64.0, (height - 1.0) / 2.0),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        return ExcellentPointGeometryResult(
            image=Image.new("RGB", config.image_size, (255, 255, 255)),
            camera_to_world=camera_to_world,
            intrinsic=intrinsic,
            horizontal_fov_degrees=90.0,
            vertical_fov_degrees=90.0,
            metadata={"algorithm": "fake_excellent_point"},
        )

    monkeypatch.setattr(
        geometry_module,
        "render_excellent_point_geometry",
        fake_render,
    )


def _record() -> ProcessedRecord:
    """Create one source record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m1", "jpg", "image/jpeg", b"image-1"),
            MediaInput("m2", "jpg", "image/jpeg", b"image-2"),
            MediaInput("m3", "jpg", "image/jpeg", b"image-3"),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest() -> CombineBevManifest:
    """Create one manifest with three source images."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
            CombineBevImage(image_id="3", media_id="m3"),
        ),
    )


def _camera_at_x(center_x: float) -> np.ndarray:
    """Return one identity camera translated along world X as world-to-camera."""

    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[0, 3] = center_x
    return np.linalg.inv(camera_to_world).astype(np.float32)


def _target_rotation(
    world_to_camera: np.ndarray,
    config: VGGTGeometryGuideConfig,
) -> np.ndarray:
    """Resolve the Matplotlib target rotation for one synthetic average camera."""

    from data.combine_bev.engine.fusion_camera import (
        matplotlib_target_camera_rotation,
    )

    return np.asarray(
        matplotlib_target_camera_rotation(
            world_to_camera=world_to_camera,
            elev_degrees=config.elev,
            azim_degrees=config.azim,
        ),
        dtype=np.float64,
    )


def _world_points() -> np.ndarray:
    """Create three separated 3x3 per-view point maps."""

    grid_y, grid_x = np.meshgrid(
        np.arange(3, dtype=np.float32),
        np.arange(3, dtype=np.float32),
        indexing="ij",
    )
    base = np.stack([grid_x, grid_y, np.zeros_like(grid_x)], axis=-1)
    return np.stack(
        [
            base,
            base + np.array([10.0, 0.0, 0.0], dtype=np.float32),
            base + np.array([100.0, 0.0, 0.0], dtype=np.float32),
        ],
        axis=0,
    ).astype(np.float32)


def _image_tensor() -> np.ndarray:
    """Create three non-background RGB image tensors in VGGT CHW layout."""

    images = np.zeros((3, 3, 3, 3), dtype=np.float32)
    images[0, 0] = 1.0
    images[1, 1] = 1.0
    images[2, 2] = 1.0
    return images


def _extrinsic() -> np.ndarray:
    """Create three simple world-to-camera matrices."""

    matrices = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 3, axis=0)
    matrices[1, 0, 3] = -2.0
    matrices[2, 0, 3] = -20.0
    return matrices


def _intrinsic() -> np.ndarray:
    """Create three simple pinhole intrinsic matrices."""

    matrices = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], 3, axis=0)
    matrices[:, 0, 0] = 2.0
    matrices[:, 1, 1] = 2.0
    matrices[:, 0, 2] = 1.5
    matrices[:, 1, 2] = 1.5
    return matrices


def _transform_info(num_views: int) -> tuple[dict[str, object], ...]:
    """Create identity image preprocessing metadata for 3x3 fixtures."""

    return tuple(
        {
            "original_shape": (3, 3),
            "preprocessed_shape": (3, 3),
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        }
        for _ in range(num_views)
    )


def _image_bytes() -> bytes:
    """Return one valid 3x3 PNG payload for annotation rendering."""

    output = BytesIO()
    Image.new("RGB", (3, 3), (80, 90, 100)).save(output, format="PNG")
    return output.getvalue()


def _artifact(artifact_id: str) -> ArtifactRef:
    """Return one deterministic generated-image artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256="0" * 64,
    )
