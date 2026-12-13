"""Excellent-point camera search and point-cloud rendering for Combine-BEV."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from data.utils.async_cpu import native_cpu_workers


PROJECTED_PROMINENCE_GRID_SIZE = 48


@dataclass(frozen=True)
class ExcellentPointGeometryConfig:
    """Configuration for the production multi-view camera search."""

    density_input_cap: int = 450_000
    voxel_size_ratio: float = 0.02
    multiview_core_min_ratio: float = 0.01
    multiview_core_min_voxels: int = 256
    single_view_attachment_ratio: float = 0.15
    cuboid_low_percentile: float = 1.0
    cuboid_high_percentile: float = 99.0
    cuboid_padding_ratio: float = 0.03
    upper_height_trim_ratio: float = 0.05
    camera_inset_ratio: float = 0.12
    vertical_flatness_threshold: float = 0.5
    vertical_compensation_cap_ratio: float = 0.5
    near_point_removal_ratio: float = 0.10
    occlusion_sphere_radius_voxels: float = 2.0
    second_stage_min_excellent_ratio: float = 0.95
    second_stage_min_scoreable_fraction: float = 0.50
    fov_coverage_percentile: float = 98.5
    fov_margin_degrees: float = 4.0
    minimum_horizontal_fov_degrees: float = 55.0
    maximum_horizontal_fov_degrees: float = 150.0
    image_size: tuple[int, int] = (768, 768)
    point_radius: int = 1
    render_supersample: int = 2
    adaptive_point_radius_max: float = 2.0

    def __post_init__(self) -> None:
        """Validate all bounded camera-search and rendering parameters."""

        if self.density_input_cap < 2:
            raise ValueError("density_input_cap must be at least two")
        if not 0.0 < self.voxel_size_ratio < 0.25:
            raise ValueError("voxel_size_ratio must be in (0, 0.25)")
        if not 0.0 <= self.multiview_core_min_ratio <= 1.0:
            raise ValueError("multiview_core_min_ratio must be in [0, 1]")
        if self.multiview_core_min_voxels <= 0:
            raise ValueError("multiview_core_min_voxels must be positive")
        if not 0.0 <= self.single_view_attachment_ratio <= 1.0:
            raise ValueError("single_view_attachment_ratio must be in [0, 1]")
        if not (
            0.0 <= self.cuboid_low_percentile < self.cuboid_high_percentile <= 100.0
        ):
            raise ValueError("cuboid percentiles must be ordered within [0, 100]")
        if not 0.0 <= self.cuboid_padding_ratio <= 0.25:
            raise ValueError("cuboid_padding_ratio must be in [0, 0.25]")
        if not 0.0 <= self.upper_height_trim_ratio < 1.0:
            raise ValueError("upper_height_trim_ratio must be in [0, 1)")
        if not 0.0 <= self.camera_inset_ratio <= 0.2:
            raise ValueError("camera_inset_ratio must be in [0, 0.2]")
        if not 0.0 <= self.vertical_flatness_threshold <= 1.0:
            raise ValueError("vertical_flatness_threshold must be in [0, 1]")
        if not 0.0 <= self.vertical_compensation_cap_ratio <= 0.5:
            raise ValueError("vertical_compensation_cap_ratio must be in [0, 0.5]")
        if not 0.0 <= self.near_point_removal_ratio <= 0.5:
            raise ValueError("near_point_removal_ratio must be in [0, 0.5]")
        if self.occlusion_sphere_radius_voxels <= 0.0:
            raise ValueError("occlusion_sphere_radius_voxels must be positive")
        if not 0.0 <= self.second_stage_min_excellent_ratio < 1.0:
            raise ValueError("second_stage_min_excellent_ratio must be in [0, 1)")
        if not 0.0 <= self.second_stage_min_scoreable_fraction <= 1.0:
            raise ValueError("second_stage_min_scoreable_fraction must be in [0, 1]")
        if not 0.0 < self.fov_coverage_percentile <= 100.0:
            raise ValueError("fov_coverage_percentile must be in (0, 100]")
        if self.fov_margin_degrees < 0.0:
            raise ValueError("fov_margin_degrees must be nonnegative")
        if not (
            0.0
            < self.minimum_horizontal_fov_degrees
            <= self.maximum_horizontal_fov_degrees
            < 180.0
        ):
            raise ValueError("horizontal FOV limits must be ordered within (0, 180)")
        if len(self.image_size) != 2 or any(value <= 0 for value in self.image_size):
            raise ValueError("image_size must contain two positive integers")
        if self.point_radius < 0 or self.point_radius > 3:
            raise ValueError("point_radius must be between zero and three")
        if self.render_supersample < 1 or self.render_supersample > 4:
            raise ValueError("render_supersample must be between one and four")
        if not self.point_radius <= self.adaptive_point_radius_max <= 4.0:
            raise ValueError(
                "adaptive_point_radius_max must be at least point_radius and at most 4"
            )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable algorithm configuration."""

        return {
            "algorithm": (
                "sixteen_upper_perimeter_anchors_direct_new_or_global_maximum"
            ),
            "camera_selection_policy": (
                "direct_new_source_excellent_points_only_else_global_maximum"
            ),
            "density_input_cap": self.density_input_cap,
            "voxel_size_ratio": self.voxel_size_ratio,
            "multiview_core_min_ratio": self.multiview_core_min_ratio,
            "multiview_core_min_voxels": self.multiview_core_min_voxels,
            "single_view_attachment_ratio": self.single_view_attachment_ratio,
            "cuboid_low_percentile": self.cuboid_low_percentile,
            "cuboid_high_percentile": self.cuboid_high_percentile,
            "cuboid_padding_ratio": self.cuboid_padding_ratio,
            "upper_height_trim_ratio": self.upper_height_trim_ratio,
            "camera_inset_ratio": self.camera_inset_ratio,
            "vertical_flatness_threshold": self.vertical_flatness_threshold,
            "vertical_compensation_cap_ratio": (self.vertical_compensation_cap_ratio),
            "near_point_removal_ratio": self.near_point_removal_ratio,
            "occlusion_sphere_radius_voxels": (self.occlusion_sphere_radius_voxels),
            "second_stage_min_excellent_ratio_exclusive": (
                self.second_stage_min_excellent_ratio
            ),
            "second_stage_min_scoreable_fraction_exclusive": (
                self.second_stage_min_scoreable_fraction
            ),
            "fov_coverage_percentile": self.fov_coverage_percentile,
            "fov_margin_degrees": self.fov_margin_degrees,
            "minimum_horizontal_fov_degrees": (self.minimum_horizontal_fov_degrees),
            "maximum_horizontal_fov_degrees": (self.maximum_horizontal_fov_degrees),
            "image_size": list(self.image_size),
            "point_radius": self.point_radius,
            "render_supersample": self.render_supersample,
            "adaptive_point_radius_max": self.adaptive_point_radius_max,
        }


@dataclass(frozen=True)
class ExcellentPointGeometryResult:
    """Selected guide image, exact OpenCV camera, and portable diagnostics."""

    image: Image.Image
    camera_to_world: np.ndarray
    intrinsic: np.ndarray
    horizontal_fov_degrees: float
    vertical_fov_degrees: float
    metadata: Mapping[str, object]
    render_world_points: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float32)
    )
    render_colors: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.uint8)
    )


def render_excellent_point_geometry(
    vertices: np.ndarray,
    colors: np.ndarray,
    view_indices: np.ndarray,
    *,
    camera_poses: Sequence[np.ndarray],
    world_down: np.ndarray,
    config: ExcellentPointGeometryConfig,
    priority_view_indices: Sequence[int] = (),
    priority_history_coverage_floor_ratio: float = 0.0,
    priority_global_coverage_floor_ratio: float = 0.0,
    render_vertices: np.ndarray | None = None,
    render_colors: np.ndarray | None = None,
    render_view_indices: np.ndarray | None = None,
    priority_render_view_indices: Sequence[int] = (),
    priority_point_radius_multiplier: float = 1.5,
) -> ExcellentPointGeometryResult:
    """Select one camera on bounded geometry and optionally render dense geometry."""

    points = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    labels = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    poses = tuple(np.asarray(pose, dtype=np.float64) for pose in camera_poses)
    view_count = len(poses)
    if view_count < 2:
        raise ValueError("excellent-point geometry requires at least two views")
    if points.shape[0] != rgb.shape[0] or points.shape[0] != labels.shape[0]:
        raise ValueError("points, colors, and view_indices must align")
    if points.shape[0] < 100 or not np.isfinite(points).all():
        raise RuntimeError("too few finite geometry points survived extraction")
    if any(pose.shape != (4, 4) or not np.isfinite(pose).all() for pose in poses):
        raise ValueError("camera_poses must contain finite 4x4 matrices")
    if np.any((labels < 0) | (labels >= view_count)):
        raise ValueError("view_indices must refer to camera_poses")
    priority_views = _validated_priority_view_indices(
        priority_view_indices,
        view_count=view_count,
    )
    for name, value in (
        (
            "priority_history_coverage_floor_ratio",
            priority_history_coverage_floor_ratio,
        ),
        (
            "priority_global_coverage_floor_ratio",
            priority_global_coverage_floor_ratio,
        ),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")

    axis_points, bounds_points, control_stats = _build_multiview_voxel_control(
        points,
        view_indices=labels,
        voxel_size_ratio=config.voxel_size_ratio,
        multiview_core_min_ratio=config.multiview_core_min_ratio,
        multiview_core_min_voxels=config.multiview_core_min_voxels,
        single_view_attachment_ratio=config.single_view_attachment_ratio,
        view_count=view_count,
    )
    cuboid = _fit_gravity_aligned_cuboid(
        axis_points,
        bounds_points=bounds_points,
        camera_poses=poses,
        world_down=world_down,
        low_percentile=config.cuboid_low_percentile,
        high_percentile=config.cuboid_high_percentile,
        padding_ratio=config.cuboid_padding_ratio,
    )
    # The robust cuboid defines scene axes, scale, and camera anchors only. Using
    # it as a hard point mask can remove coherent geometry visible in one view.
    box_points = points
    box_colors = rgb
    box_labels = labels
    points_before_height_trim = int(box_points.shape[0])
    height_keep, height_stats = _upper_height_keep_mask(
        box_points,
        world_down=world_down,
        trim_ratio=config.upper_height_trim_ratio,
    )
    box_points = box_points[height_keep]
    box_colors = box_colors[height_keep]
    box_labels = box_labels[height_keep]
    if box_points.shape[0] < 100:
        raise RuntimeError("upper-height trim removed the usable point cloud")
    # Candidate evaluation uses float64 camera geometry. Promote once here so
    # the sixteen candidates do not each allocate another full point copy.
    box_points = box_points.astype(np.float64, copy=False)

    control_points, raw_to_control = _voxel_centers_with_inverse(
        box_points,
        voxel_size=float(control_stats["voxel_size_world"]),
    )
    camera_centers = np.asarray([pose[:3, 3] for pose in poses], dtype=np.float64)
    preferred, preferred_valid = _source_point_directions(
        box_points,
        view_indices=box_labels,
        source_camera_centers=camera_centers,
    )
    candidates: list[dict[str, object]] = []
    for candidate_index, anchor in enumerate(_perimeter_camera_anchors(cuboid)):
        candidate = _evaluate_camera_candidate(
            cuboid,
            anchor=anchor,
            world_down=world_down,
            box_vertices=box_points,
            box_view_indices=box_labels,
            source_camera_centers=camera_centers,
            preferred_directions=preferred,
            preferred_direction_valid=preferred_valid,
            fov_control_world=control_points,
            raw_to_control=raw_to_control,
            voxel_size=float(control_stats["voxel_size_world"]),
            config=config,
        )
        candidate["candidate_index"] = candidate_index
        candidates.append(candidate)
    selection = _select_excellent_point_camera_candidate(
        candidates,
        minimum_excellent_ratio=config.second_stage_min_excellent_ratio,
        minimum_scoreable_fraction=config.second_stage_min_scoreable_fraction,
        priority_view_indices=priority_views,
        priority_history_coverage_floor_ratio=(priority_history_coverage_floor_ratio),
        priority_global_coverage_floor_ratio=priority_global_coverage_floor_ratio,
    )
    selected = candidates[int(selection["candidate_index"])]
    (
        image,
        render_world_points,
        render_world_colors,
        render_stats,
    ) = _render_selected_camera_geometry(
        selected=selected,
        search_vertices=box_points,
        search_colors=box_colors,
        dense_vertices=render_vertices,
        dense_colors=render_colors,
        dense_view_indices=render_view_indices,
        priority_view_indices=priority_render_view_indices,
        priority_point_radius_multiplier=priority_point_radius_multiplier,
        world_down=world_down,
        upper_height_stats=height_stats,
        config=config,
    )
    camera_to_world = np.asarray(selected["camera_to_world"], dtype=np.float64)
    horizontal_fov = float(selected["horizontal_fov_degrees"])
    width, height = config.image_size
    focal = width / (2.0 * math.tan(math.radians(horizontal_fov) / 2.0))
    intrinsic = np.asarray(
        (
            (focal, 0.0, (width - 1.0) / 2.0),
            (0.0, focal, (height - 1.0) / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    vertical_fov = math.degrees(2.0 * math.atan(height / (2.0 * focal)))
    return ExcellentPointGeometryResult(
        image=image,
        camera_to_world=camera_to_world,
        intrinsic=intrinsic,
        horizontal_fov_degrees=horizontal_fov,
        vertical_fov_degrees=vertical_fov,
        render_world_points=render_world_points,
        render_colors=render_world_colors,
        metadata={
            "algorithm": (
                "sixteen_upper_perimeter_anchors_direct_new_or_global_maximum"
            ),
            "view_count": view_count,
            "robust_scene_control": control_stats,
            "cuboid": _portable_cuboid(cuboid),
            "robust_cuboid_point_filter": {
                "enabled": False,
                "policy": "camera_search_and_scene_scale_only",
                "input_points": int(points.shape[0]),
                "kept_points": int(points.shape[0]),
                "removed_points": 0,
            },
            "upper_height_filter": height_stats,
            "points_before_upper_height_trim": points_before_height_trim,
            "points_after_upper_height_trim": int(box_points.shape[0]),
            "excellent_point_selection": selection,
            "priority_view_indices": list(priority_views),
            "camera_candidates": [
                _portable_camera_candidate(candidate) for candidate in candidates
            ],
            "selected_camera": _portable_camera_candidate(selected),
            "render": render_stats,
        },
    )


def _render_selected_camera_geometry(
    *,
    selected: Mapping[str, object],
    search_vertices: np.ndarray,
    search_colors: np.ndarray,
    dense_vertices: np.ndarray | None,
    dense_colors: np.ndarray | None,
    dense_view_indices: np.ndarray | None,
    priority_view_indices: Sequence[int],
    priority_point_radius_multiplier: float,
    world_down: np.ndarray,
    upper_height_stats: Mapping[str, object],
    config: ExcellentPointGeometryConfig,
) -> tuple[Image.Image, np.ndarray, np.ndarray, dict[str, object]]:
    """Render once with dense points after camera selection on bounded points."""

    if (dense_vertices is None) != (dense_colors is None):
        raise ValueError("render_vertices and render_colors must be provided together")
    if not math.isfinite(priority_point_radius_multiplier) or not (
        1.0 <= priority_point_radius_multiplier <= 2.0
    ):
        raise ValueError("priority_point_radius_multiplier must be in [1, 2]")
    priority_views = tuple(priority_view_indices)
    if len(priority_views) != len(set(priority_views)) or any(
        type(index) is not int or index < 0 for index in priority_views
    ):
        raise ValueError("priority_view_indices must contain unique nonnegative ints")
    if dense_vertices is None or dense_colors is None:
        if dense_view_indices is not None:
            raise ValueError("render_view_indices require dense render geometry")
        keep = np.asarray(selected["render_keep_mask"], dtype=bool)
        render_points = np.asarray(search_vertices[keep], dtype=np.float32)
        render_rgb = np.asarray(search_colors[keep], dtype=np.uint8)
        render_labels = None
        source_policy = "camera_search_points"
        dense_input_points = int(search_vertices.shape[0])
        upper_removed = 0
        near_removed = int(search_vertices.shape[0] - np.count_nonzero(keep))
    else:
        dense_points = np.asarray(dense_vertices, dtype=np.float32).reshape(-1, 3)
        dense_rgb = np.asarray(dense_colors, dtype=np.uint8).reshape(-1, 3)
        if dense_points.shape != dense_rgb.shape:
            raise ValueError("dense render vertices and colors must align")
        if dense_points.shape[0] < 100 or not np.isfinite(dense_points).all():
            raise ValueError("dense render geometry must contain 100 finite points")
        if dense_view_indices is None:
            dense_labels = None
        else:
            dense_labels = np.asarray(dense_view_indices, dtype=np.int64).reshape(-1)
            if dense_labels.shape[0] != dense_points.shape[0]:
                raise ValueError("dense render view indices must align with points")
            if np.any(dense_labels < 0):
                raise ValueError("dense render view indices must be nonnegative")
        dense_input_points = int(dense_points.shape[0])
        upper_keep = _reuse_upper_height_keep_mask(
            dense_points,
            world_down=world_down,
            upper_height_stats=upper_height_stats,
        )
        upper_removed = int(dense_points.shape[0] - np.count_nonzero(upper_keep))
        dense_points = dense_points[upper_keep]
        dense_rgb = dense_rgb[upper_keep]
        if dense_labels is not None:
            dense_labels = dense_labels[upper_keep]
        position = np.asarray(selected["camera_position"], dtype=np.float64)
        rotation = np.asarray(selected["camera_rotation"], dtype=np.float64)
        camera_points = (dense_points - position) @ rotation
        near_keep = _reuse_near_point_keep_mask(
            camera_points,
            selected=selected,
        )
        near_removed = int(dense_points.shape[0] - np.count_nonzero(near_keep))
        render_points = dense_points[near_keep]
        render_rgb = dense_rgb[near_keep]
        render_labels = dense_labels[near_keep] if dense_labels is not None else None
        source_policy = "dense_points_after_camera_search"
    if render_points.shape[0] < 100:
        raise RuntimeError("final geometry render contains fewer than 100 points")

    position = np.asarray(selected["camera_position"], dtype=np.float64)
    rotation = np.asarray(selected["camera_rotation"], dtype=np.float64)
    camera_points = (render_points - position) @ rotation
    radius_multipliers = None
    priority_render_points = 0
    if render_labels is not None and priority_views:
        priority_mask = np.isin(render_labels, np.asarray(priority_views))
        priority_render_points = int(np.count_nonzero(priority_mask))
        radius_multipliers = np.ones(render_points.shape[0], dtype=np.float32)
        radius_multipliers[priority_mask] = priority_point_radius_multiplier
    image, projection_stats = _render_point_cloud(
        camera_points,
        render_rgb,
        horizontal_fov_degrees=float(selected["horizontal_fov_degrees"]),
        width=config.image_size[0],
        height=config.image_size[1],
        point_radius=config.point_radius,
        supersample=config.render_supersample,
        adaptive_point_radius_max=config.adaptive_point_radius_max,
        radius_multipliers=radius_multipliers,
    )
    return (
        image,
        np.asarray(render_points, dtype=np.float32).copy(),
        np.asarray(render_rgb, dtype=np.uint8).copy(),
        {
            **projection_stats,
            "source_policy": source_policy,
            "camera_search_input_points": int(search_vertices.shape[0]),
            "dense_render_input_points": dense_input_points,
            "dense_upper_height_removed_points": upper_removed,
            "dense_near_removed_points": near_removed,
            "final_render_input_points": int(render_points.shape[0]),
            "priority_render_view_indices": list(priority_views),
            "priority_render_points": priority_render_points,
            "priority_point_radius_multiplier": priority_point_radius_multiplier,
        },
    )


def _reuse_upper_height_keep_mask(
    points: np.ndarray,
    *,
    world_down: np.ndarray,
    upper_height_stats: Mapping[str, object],
) -> np.ndarray:
    """Apply the search cloud's exact ceiling cutoff to dense render points."""

    cutoff = upper_height_stats.get("cutoff_height")
    if not isinstance(cutoff, int | float) or not math.isfinite(float(cutoff)):
        return np.ones(points.shape[0], dtype=bool)
    heights = np.asarray(points, dtype=np.float64) @ _unit(world_down)
    return heights > float(cutoff)


def _reuse_near_point_keep_mask(
    camera_points: np.ndarray,
    *,
    selected: Mapping[str, object],
) -> np.ndarray:
    """Apply the selected candidate's exact near-depth threshold to dense points."""

    near_stats = selected.get("near_point_filter")
    if not isinstance(near_stats, Mapping):
        raise TypeError("selected camera near_point_filter must be a mapping")
    threshold = near_stats.get("threshold_world")
    if (
        near_stats.get("fallback_reason") is not None
        or not isinstance(threshold, int | float)
        or not math.isfinite(float(threshold))
    ):
        return np.ones(camera_points.shape[0], dtype=bool)
    depth = np.asarray(camera_points, dtype=np.float64)[:, 2]
    remove = (depth > 1e-6) & (depth < float(threshold))
    return ~remove


def _build_multiview_voxel_control(
    points: np.ndarray,
    *,
    view_indices: np.ndarray,
    voxel_size_ratio: float,
    multiview_core_min_ratio: float,
    multiview_core_min_voxels: int,
    single_view_attachment_ratio: float,
    view_count: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Build equal-volume controls with generic multi-view support counts."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    if view_count < 2:
        raise ValueError("multiview voxel control requires at least two views")
    if values.shape[0] != labels.shape[0]:
        raise ValueError("view indices must contain one value per point")
    if np.any((labels < 0) | (labels >= view_count)):
        raise ValueError("view indices must match the configured view count")
    scene_scale = _robust_scene_scale(values)
    voxel_size = max(scene_scale * voxel_size_ratio, 1e-6)
    origin = np.median(values, axis=0)
    keys = np.floor((values - origin) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    voxel_count = int(np.max(inverse)) + 1
    counts = np.bincount(inverse, minlength=voxel_count).astype(np.float64)
    sums = np.zeros((voxel_count, 3), dtype=np.float64)
    np.add.at(sums, inverse, values)
    centers = sums / counts[:, None]

    voxel_view_pairs = np.unique(np.stack((inverse, labels), axis=1), axis=0)
    support_counts = np.bincount(
        voxel_view_pairs[:, 0],
        minlength=voxel_count,
    )
    core_mask = support_counts >= 2
    core_count = int(np.count_nonzero(core_mask))
    required_core = max(
        multiview_core_min_voxels,
        int(math.ceil(voxel_count * multiview_core_min_ratio)),
    )
    fallback_used = core_count < required_core
    if fallback_used:
        axis_points = centers
        bounds_points = centers
        attached_count = voxel_count
    else:
        axis_points = centers[core_mask]
        attachment_distance = scene_scale * single_view_attachment_ratio
        distances, _ = cKDTree(axis_points).query(
            centers,
            k=1,
            workers=native_cpu_workers(),
        )
        attached = core_mask | (distances <= attachment_distance)
        bounds_points = centers[attached]
        attached_count = int(np.count_nonzero(attached))
    return (
        axis_points,
        bounds_points,
        {
            "method": "multiview_voxel_core_with_attached_single_view_bounds",
            "support_count_method": "unique_voxel_view_pairs",
            "scene_scale_p5_p95_diagonal": scene_scale,
            "voxel_size_ratio": voxel_size_ratio,
            "voxel_size_world": voxel_size,
            "view_count": view_count,
            "voxel_count": voxel_count,
            "multiview_core_voxels": core_count,
            "multiview_core_ratio": core_count / max(voxel_count, 1),
            "required_multiview_core_voxels": required_core,
            "fallback_to_all_voxels": fallback_used,
            "single_view_attachment_ratio": single_view_attachment_ratio,
            "attached_bounds_voxels": attached_count,
            "axis_fit_voxels": int(axis_points.shape[0]),
        },
    )


def _fit_gravity_aligned_cuboid(
    axis_points: np.ndarray,
    *,
    bounds_points: np.ndarray,
    camera_poses: Sequence[np.ndarray],
    world_down: np.ndarray,
    low_percentile: float,
    high_percentile: float,
    padding_ratio: float,
) -> dict[str, object]:
    """Fit a padded robust cuboid and include cameras in horizontal bounds."""

    axis_values = np.asarray(axis_points, dtype=np.float64).reshape(-1, 3)
    bound_values = np.asarray(bounds_points, dtype=np.float64).reshape(-1, 3)
    if axis_values.shape[0] < 16 or bound_values.shape[0] < 16:
        raise RuntimeError("robust cuboid fitting requires at least 16 controls")
    down = _unit(world_down)
    origin, horizontal_u, eigenvalues, robust_stats = _robust_horizontal_axis(
        axis_values,
        world_down=down,
    )
    camera_radial = np.sum(
        [
            pose[:3, 3] - origin - float(np.dot(pose[:3, 3] - origin, down)) * down
            for pose in camera_poses
        ],
        axis=0,
    )
    if float(np.linalg.norm(camera_radial)) > 1e-8:
        if float(np.dot(horizontal_u, camera_radial)) < 0.0:
            horizontal_u = -horizontal_u
    elif horizontal_u[int(np.argmax(np.abs(horizontal_u)))] < 0.0:
        horizontal_u = -horizontal_u
    horizontal_v = _unit(np.cross(down, horizontal_u))
    axes = np.stack((horizontal_u, horizontal_v, down), axis=1)
    coordinates = (bound_values - origin) @ axes
    camera_centers = np.asarray(
        [pose[:3, 3] for pose in camera_poses], dtype=np.float64
    )
    camera_coordinates = (camera_centers - origin) @ axes
    lower = np.percentile(coordinates, low_percentile, axis=0)
    upper = np.percentile(coordinates, high_percentile, axis=0)
    raw_extents = upper - lower
    padding = raw_extents * padding_ratio
    lower -= padding
    upper += padding
    point_only_lower = lower.copy()
    point_only_upper = upper.copy()
    lower[:2] = np.minimum(lower[:2], np.min(camera_coordinates[:, :2], axis=0))
    upper[:2] = np.maximum(upper[:2], np.max(camera_coordinates[:, :2], axis=0))
    extents = upper - lower
    if not np.isfinite(extents).all() or np.any(extents <= 1e-8):
        raise RuntimeError("fitted cuboid is degenerate")
    center_coordinates = (lower + upper) / 2.0
    return {
        "origin_world": origin,
        "axes_world": axes,
        "lower_coordinates": lower,
        "upper_coordinates": upper,
        "center_world": origin + axes @ center_coordinates,
        "extents": extents,
        "diagonal": float(np.linalg.norm(extents)),
        "low_percentile": low_percentile,
        "high_percentile": high_percentile,
        "padding_ratio": padding_ratio,
        "padding_world_by_axis": padding,
        "point_only_lower_coordinates": point_only_lower,
        "point_only_upper_coordinates": point_only_upper,
        "source_camera_coordinates": camera_coordinates,
        "horizontal_bounds_expanded_by_source_cameras": bool(
            np.any(lower[:2] < point_only_lower[:2])
            or np.any(upper[:2] > point_only_upper[:2])
        ),
        "horizontal_camera_expansion_by_axis": np.stack(
            (
                point_only_lower[:2] - lower[:2],
                upper[:2] - point_only_upper[:2],
            ),
            axis=0,
        ),
        "vertical_bounds_include_source_cameras": False,
        "axis_fit_points": int(axis_values.shape[0]),
        "bounds_fit_points": int(bound_values.shape[0]),
        "robust_horizontal_fit": robust_stats,
        "horizontal_covariance_eigenvalues": eigenvalues,
    }


def _robust_horizontal_axis(
    points: np.ndarray,
    *,
    world_down: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Estimate horizontal PCA with radial trimming and Huber reweighting."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    down = _unit(world_down)
    origin = np.median(values, axis=0)
    initial = values - origin
    horizontal = initial - np.outer(initial @ down, down)
    radial = np.linalg.norm(horizontal, axis=1)
    trim_threshold = float(np.percentile(radial, 98.0))
    trimmed = values[radial <= trim_threshold]
    if trimmed.shape[0] < 16:
        trimmed = values
    weights = np.ones(trimmed.shape[0], dtype=np.float64)
    eigenvalues = np.zeros(3, dtype=np.float64)
    horizontal_u = _orthogonal_axis(down)
    for _ in range(5):
        weight_sum = float(np.sum(weights))
        origin = np.sum(trimmed * weights[:, None], axis=0) / weight_sum
        centered = trimmed - origin
        horizontal = centered - np.outer(centered @ down, down)
        covariance = np.einsum(
            "i,ij,ik->jk", weights / weight_sum, horizontal, horizontal
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        horizontal_u = eigenvectors[:, int(np.argmax(eigenvalues))]
        horizontal_u -= float(np.dot(horizontal_u, down)) * down
        horizontal_u = _unit(horizontal_u, fallback=_orthogonal_axis(down))
        horizontal_v = _unit(np.cross(down, horizontal_u))
        projected = np.stack(
            (horizontal @ horizontal_u, horizontal @ horizontal_v), axis=1
        )
        medians = np.median(projected, axis=0)
        scales = 1.4826 * np.median(np.abs(projected - medians), axis=0)
        scales = np.maximum(scales, 1e-6)
        robust_radius = np.linalg.norm((projected - medians) / scales, axis=1)
        weights = np.minimum(1.0, 2.5 / np.maximum(robust_radius, 1e-8))
    return (
        origin,
        horizontal_u,
        eigenvalues,
        {
            "input_voxels": int(values.shape[0]),
            "radial_trim_percentile": 98.0,
            "radial_trim_threshold_world": trim_threshold,
            "trimmed_voxels": int(trimmed.shape[0]),
            "huber_iterations": 5,
            "huber_cutoff": 2.5,
            "final_weight_mean": float(np.mean(weights)),
            "final_weight_below_one_ratio": float(np.mean(weights < 0.999999)),
        },
    )


def _points_inside_cuboid(
    points: np.ndarray,
    cuboid: Mapping[str, object],
) -> np.ndarray:
    """Return the mask inside the fitted robust cuboid."""

    origin = np.asarray(cuboid["origin_world"], dtype=np.float64)
    axes = np.asarray(cuboid["axes_world"], dtype=np.float64)
    lower = np.asarray(cuboid["lower_coordinates"], dtype=np.float64)
    upper = np.asarray(cuboid["upper_coordinates"], dtype=np.float64)
    coordinates = (np.asarray(points, dtype=np.float64) - origin) @ axes
    return np.all((coordinates >= lower) & (coordinates <= upper), axis=1)


def _upper_height_keep_mask(
    points: np.ndarray,
    *,
    world_down: np.ndarray,
    trim_ratio: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Remove the highest configured fraction of the world-down extent."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    down = _unit(world_down)
    heights = values @ down
    upper_height = float(np.min(heights))
    lower_height = float(np.max(heights))
    span = lower_height - upper_height
    if span <= 1e-8 or trim_ratio <= 0.0:
        keep = np.ones(values.shape[0], dtype=bool)
        return keep, {
            "status": "skipped",
            "trim_ratio": trim_ratio,
            "world_y_down": down.tolist(),
            "upper_height": upper_height,
            "lower_height": lower_height,
            "height_span": span,
            "kept_points": int(values.shape[0]),
        }
    cutoff = upper_height + trim_ratio * span
    keep = heights > cutoff
    return keep, {
        "status": "applied",
        "trim_ratio": trim_ratio,
        "world_y_down": down.tolist(),
        "upper_height": upper_height,
        "lower_height": lower_height,
        "height_span": span,
        "cutoff_height": cutoff,
        "removed_points": int(values.shape[0] - np.count_nonzero(keep)),
        "kept_points": int(np.count_nonzero(keep)),
    }


def _perimeter_camera_anchors(
    cuboid: Mapping[str, object],
) -> list[dict[str, object]]:
    """Return four corners and twelve quarter-edge upper-face anchors."""

    origin = np.asarray(cuboid["origin_world"], dtype=np.float64)
    axes = np.asarray(cuboid["axes_world"], dtype=np.float64)
    lower = np.asarray(cuboid["lower_coordinates"], dtype=np.float64)
    upper = np.asarray(cuboid["upper_coordinates"], dtype=np.float64)
    corners = np.asarray(
        [[u, v, lower[2]] for u in (lower[0], upper[0]) for v in (lower[1], upper[1])],
        dtype=np.float64,
    )
    anchors: list[dict[str, object]] = []
    for index, coordinates in enumerate(corners):
        anchors.append(
            {
                "candidate_role": "upper_corner",
                "corner_index": index,
                "anchor_label": f"corner-{index}",
                "edge_fraction": None,
                "distance_from_corner_world": 0.0,
                "coordinates": coordinates,
                "world": origin + axes @ coordinates,
            }
        )
    for varying_axis in (0, 1):
        fixed_axis = 1 - varying_axis
        for fixed_side, fixed_value in (
            ("lower", lower[fixed_axis]),
            ("upper", upper[fixed_axis]),
        ):
            for fraction in (0.25, 0.5, 0.75):
                coordinates = lower.copy()
                coordinates[2] = lower[2]
                coordinates[fixed_axis] = fixed_value
                coordinates[varying_axis] = lower[varying_axis] + fraction * (
                    upper[varying_axis] - lower[varying_axis]
                )
                anchors.append(
                    {
                        "candidate_role": "upper_edge",
                        "corner_index": None,
                        "anchor_label": (
                            f"edge-axis-{varying_axis}-{fixed_side}-"
                            f"{round(fraction * 100):02d}pct"
                        ),
                        "edge_axis": varying_axis,
                        "edge_fixed_axis": fixed_axis,
                        "edge_fixed_side": fixed_side,
                        "edge_fraction": fraction,
                        "distance_from_corner_world": float(
                            min(fraction, 1.0 - fraction)
                            * (upper[varying_axis] - lower[varying_axis])
                        ),
                        "coordinates": coordinates,
                        "world": origin + axes @ coordinates,
                    }
                )
    if len(anchors) != 16:
        raise RuntimeError("perimeter camera search must contain 16 anchors")
    return anchors


def _evaluate_camera_candidate(
    cuboid: Mapping[str, object],
    *,
    anchor: Mapping[str, object],
    world_down: np.ndarray,
    box_vertices: np.ndarray,
    box_view_indices: np.ndarray,
    source_camera_centers: np.ndarray,
    preferred_directions: np.ndarray,
    preferred_direction_valid: np.ndarray,
    fov_control_world: np.ndarray,
    raw_to_control: np.ndarray,
    voxel_size: float,
    config: ExcellentPointGeometryConfig,
) -> dict[str, object]:
    """Build and score one camera without rendering a candidate image."""

    center = np.asarray(cuboid["center_world"], dtype=np.float64)
    anchor_world = np.asarray(anchor["world"], dtype=np.float64)
    position, inset = _inset_camera_from_anchor(
        anchor_world,
        cuboid_center=center,
        cuboid_diagonal=float(cuboid["diagonal"]),
        inset_ratio=config.camera_inset_ratio,
    )
    target = 2.0 * center - position
    compensation = _vertical_flatness_compensation(
        cuboid,
        camera_position=position,
        target_position=target,
        world_down=world_down,
        threshold=config.vertical_flatness_threshold,
        cap_ratio=config.vertical_compensation_cap_ratio,
    )
    position = position - _unit(world_down) * float(compensation["applied_lift_world"])
    rotation = _upright_camera_rotation(
        forward=_unit(target - position),
        world_down=world_down,
        fallback_right=np.asarray(cuboid["axes_world"], dtype=np.float64)[:, 0],
    )
    control_camera = (fov_control_world - position) @ rotation
    raw_camera = (box_vertices - position) @ rotation
    render_keep, control_keep, near_stats = _near_point_keep_masks(
        raw_camera,
        control_camera=control_camera,
        cuboid_diagonal=float(cuboid["diagonal"]),
        removal_ratio=config.near_point_removal_ratio,
    )
    filtered_controls = control_camera[control_keep]
    occlusion, filtered_occluded = _sphere_behind_occlusion_severity(
        filtered_controls,
        sphere_radius=voxel_size * config.occlusion_sphere_radius_voxels,
    )
    control_occluded = np.zeros(fov_control_world.shape[0], dtype=bool)
    control_occluded[control_keep] = filtered_occluded
    width, height = config.image_size
    horizontal_fov, fov_stats = _resolve_horizontal_fov(
        filtered_controls,
        width=width,
        height=height,
        coverage_percentile=config.fov_coverage_percentile,
        margin_degrees=config.fov_margin_degrees,
        minimum_degrees=config.minimum_horizontal_fov_degrees,
        maximum_degrees=config.maximum_horizontal_fov_degrees,
    )
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = rotation
    camera_to_world[:3, 3] = position
    excellent = _excellent_point_score(
        box_vertices,
        view_indices=box_view_indices,
        source_camera_centers=source_camera_centers,
        preferred_directions=preferred_directions,
        preferred_direction_valid=preferred_direction_valid,
        camera_position=position,
        camera_points=raw_camera,
        near_keep=render_keep,
        raw_to_control=raw_to_control,
        control_keep=control_keep,
        control_occluded=control_occluded,
        horizontal_fov_degrees=horizontal_fov,
        width=width,
        height=height,
    )
    edge_fraction = anchor.get("edge_fraction")
    corner_index = anchor.get("corner_index")
    return {
        "candidate_role": str(anchor["candidate_role"]),
        "anchor_label": str(anchor["anchor_label"]),
        "corner_index": int(corner_index) if corner_index is not None else None,
        "edge_axis": anchor.get("edge_axis"),
        "edge_fixed_axis": anchor.get("edge_fixed_axis"),
        "edge_fixed_side": anchor.get("edge_fixed_side"),
        "edge_fraction": float(edge_fraction) if edge_fraction is not None else None,
        "distance_from_corner_world": float(anchor["distance_from_corner_world"]),
        "anchor_coordinates": np.asarray(anchor["coordinates"], dtype=np.float64),
        "anchor_world": anchor_world,
        "camera_position": position,
        "target_position": target,
        "camera_rotation": rotation,
        "camera_to_world": camera_to_world,
        "camera_inset": inset,
        "target_rule": "central reflection of the inset camera through cuboid center",
        "vertical_compensation": compensation,
        "horizontal_fov_degrees": horizontal_fov,
        "fov_resolution": fov_stats,
        "near_point_filter": near_stats,
        "occlusion_severity": occlusion,
        "excellent_point_occlusion_filter": {
            "excluded_control_voxels_from_scoring": int(
                np.count_nonzero(filtered_occluded)
            ),
            "remaining_control_voxels_for_scoring": int(
                filtered_controls.shape[0] - np.count_nonzero(filtered_occluded)
            ),
            "raw_points_excluded_from_scoring": int(
                np.count_nonzero(render_keep & control_occluded[raw_to_control])
            ),
            "affects_fov": False,
            "affects_rendering": False,
        },
        "excellent_points": excellent,
        "evaluated_points": int(box_vertices.shape[0]),
        "rendered_points": int(np.count_nonzero(render_keep)),
        "render_keep_mask": render_keep,
    }


def _vertical_flatness_compensation(
    cuboid: Mapping[str, object],
    *,
    camera_position: np.ndarray,
    target_position: np.ndarray,
    world_down: np.ndarray,
    threshold: float,
    cap_ratio: float,
) -> dict[str, object]:
    """Lift only the camera when the world-down extent is abnormally flat."""

    extents = np.asarray(cuboid["extents"], dtype=np.float64)
    horizontal_short = float(np.min(extents[:2]))
    vertical = float(extents[2])
    ratio = vertical / max(horizontal_short, 1e-8)
    effective_vertical = float(
        np.dot(target_position - camera_position, _unit(world_down))
    )
    triggered = ratio < threshold
    requested = (
        max(0.0, threshold * horizontal_short - effective_vertical)
        if triggered
        else 0.0
    )
    cap = float(cuboid["diagonal"]) * cap_ratio
    applied = min(requested, cap)
    return {
        "vertical_extent_world": vertical,
        "short_horizontal_extent_world": horizontal_short,
        "vertical_to_short_horizontal_ratio": ratio,
        "effective_camera_target_vertical_before_lift_world": effective_vertical,
        "trigger_threshold": threshold,
        "triggered": triggered,
        "requested_lift_world": requested,
        "cap_ratio_of_cuboid_diagonal": cap_ratio,
        "cap_world": cap,
        "applied_lift_world": applied,
        "mutates_cuboid_or_points": False,
    }


def _source_point_directions(
    points: np.ndarray,
    *,
    view_indices: np.ndarray,
    source_camera_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return each point's normalized source-camera observation ray."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    centers = np.asarray(source_camera_centers, dtype=np.float64).reshape(-1, 3)
    rays = values - centers[labels]
    norms = np.linalg.norm(rays, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-8)
    directions = np.zeros_like(rays)
    directions[valid] = rays[valid] / norms[valid, None]
    return directions, valid


def _excellent_point_score(
    points: np.ndarray,
    *,
    view_indices: np.ndarray,
    source_camera_centers: np.ndarray,
    preferred_directions: np.ndarray,
    preferred_direction_valid: np.ndarray,
    camera_position: np.ndarray,
    camera_points: np.ndarray,
    near_keep: np.ndarray,
    raw_to_control: np.ndarray,
    control_keep: np.ndarray,
    control_occluded: np.ndarray,
    horizontal_fov_degrees: float,
    width: int,
    height: int,
) -> dict[str, object]:
    """Count unoccluded points viewed within 90 degrees of source rays."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    camera_values = np.asarray(camera_points, dtype=np.float64).reshape(-1, 3)
    near_mask = np.asarray(near_keep, dtype=bool).reshape(-1)
    inverse = np.asarray(raw_to_control, dtype=np.int64).reshape(-1)
    keep_controls = np.asarray(control_keep, dtype=bool).reshape(-1)
    occluded_controls = np.asarray(control_occluded, dtype=bool).reshape(-1)
    centers = np.asarray(source_camera_centers, dtype=np.float64).reshape(-1, 3)
    point_count = values.shape[0]
    if any(
        array.shape[0] != point_count
        for array in (labels, camera_values, near_mask, inverse)
    ):
        raise ValueError("excellent-point inputs must align with raw points")
    if keep_controls.shape != occluded_controls.shape:
        raise ValueError("control masks must align")
    preferred = np.asarray(preferred_directions, dtype=np.float64).reshape(-1, 3)
    preferred_valid = np.asarray(preferred_direction_valid, dtype=bool).reshape(-1)
    current_rays = values - np.asarray(camera_position, dtype=np.float64)
    current_norm = np.linalg.norm(current_rays, axis=1)
    finite_direction = (
        preferred_valid & np.isfinite(current_norm) & (current_norm > 1e-8)
    )
    cosine = np.full(point_count, -1.0, dtype=np.float64)
    direction_dot = np.einsum(
        "ij,ij->i",
        preferred,
        current_rays,
    )
    cosine[finite_direction] = (
        direction_dot[finite_direction] / current_norm[finite_direction]
    )
    positive = camera_values[:, 2] > 1e-6
    horizontal_tangent = math.tan(math.radians(horizontal_fov_degrees) / 2.0)
    vertical_tangent = horizontal_tangent * height / width
    inside_fov = (
        positive
        & (np.abs(camera_values[:, 0]) <= horizontal_tangent * camera_values[:, 2])
        & (np.abs(camera_values[:, 1]) <= vertical_tangent * camera_values[:, 2])
    )
    mapped_keep = keep_controls[inverse]
    mapped_occluded = occluded_controls[inverse]
    scoreable = (
        near_mask & mapped_keep & ~mapped_occluded & inside_fov & finite_direction
    )
    excellent = scoreable & (cosine > 0.0)
    scoreable_count = int(np.count_nonzero(scoreable))
    excellent_count = int(np.count_nonzero(excellent))
    angles = np.degrees(np.arccos(np.clip(cosine[scoreable], -1.0, 1.0)))
    scoreable_by_view = np.bincount(
        labels[scoreable],
        minlength=centers.shape[0],
    )
    excellent_by_view = np.bincount(
        labels[excellent],
        minlength=centers.shape[0],
    )
    input_by_view = np.bincount(labels, minlength=centers.shape[0])
    angle_sum_by_view = np.bincount(
        labels[scoreable],
        weights=angles,
        minlength=centers.shape[0],
    )
    per_view: list[dict[str, object]] = []
    for view_index in range(centers.shape[0]):
        source_input = int(input_by_view[view_index])
        source_scoreable = int(scoreable_by_view[view_index])
        source_excellent = int(excellent_by_view[view_index])
        projected_prominence = _projected_point_prominence(
            camera_values,
            mask=excellent & (labels == view_index),
            horizontal_tangent=horizontal_tangent,
            vertical_tangent=vertical_tangent,
            grid_size=PROJECTED_PROMINENCE_GRID_SIZE,
        )
        per_view.append(
            {
                "view_index": view_index,
                "input_points": source_input,
                "scoreable_points": source_scoreable,
                "excellent_points": source_excellent,
                "excellent_ratio": source_excellent / max(source_scoreable, 1),
                "scoreable_input_coverage": (source_scoreable / max(source_input, 1)),
                "excellent_input_coverage": (source_excellent / max(source_input, 1)),
                **projected_prominence,
                "mean_scoreable_direction_angle_degrees": (
                    float(angle_sum_by_view[view_index] / source_scoreable)
                    if source_scoreable
                    else 180.0
                ),
            }
        )
    return {
        "angle_threshold_degrees": 90.0,
        "cosine_comparison": "source_ray_dot_candidate_ray > 0",
        "source_direction_provenance": "raw point source view index",
        "input_raw_points": point_count,
        "near_kept_points": int(np.count_nonzero(near_mask)),
        "mapped_occluded_points": int(np.count_nonzero(mapped_occluded & near_mask)),
        "inside_final_fov_points": int(np.count_nonzero(inside_fov & near_mask)),
        "scoreable_unoccluded_points": scoreable_count,
        "excellent_point_count": excellent_count,
        "excellent_point_ratio": excellent_count / max(scoreable_count, 1),
        "mean_scoreable_direction_angle_degrees": (
            float(np.mean(angles)) if scoreable_count else 180.0
        ),
        "per_source_view": per_view,
    }


def _projected_point_prominence(
    camera_points: np.ndarray,
    *,
    mask: np.ndarray,
    horizontal_tangent: float,
    vertical_tangent: float,
    grid_size: int,
) -> dict[str, object]:
    """Measure how much image area one source view's excellent points occupy."""

    selected = np.asarray(camera_points, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if selected.shape[0] == 0:
        return {
            "projected_grid_size": grid_size,
            "projected_occupied_grid_cells": 0,
            "projected_grid_coverage_ratio": 0.0,
            "projected_bounding_box_ratio": 0.0,
        }
    normalized_x = selected[:, 0] / selected[:, 2] / horizontal_tangent
    normalized_y = selected[:, 1] / selected[:, 2] / vertical_tangent
    grid_x = np.clip(
        np.floor((normalized_x + 1.0) * 0.5 * grid_size).astype(np.int64),
        0,
        grid_size - 1,
    )
    grid_y = np.clip(
        np.floor((normalized_y + 1.0) * 0.5 * grid_size).astype(np.int64),
        0,
        grid_size - 1,
    )
    occupied = int(np.unique(grid_y * grid_size + grid_x).size)
    bounding_width = int(np.max(grid_x) - np.min(grid_x) + 1)
    bounding_height = int(np.max(grid_y) - np.min(grid_y) + 1)
    grid_area = grid_size * grid_size
    return {
        "projected_grid_size": grid_size,
        "projected_occupied_grid_cells": occupied,
        "projected_grid_coverage_ratio": occupied / grid_area,
        "projected_bounding_box_ratio": (bounding_width * bounding_height / grid_area),
    }


def _near_point_keep_masks(
    raw_camera: np.ndarray,
    *,
    control_camera: np.ndarray,
    cuboid_diagonal: float,
    removal_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Remove points closer than a fraction of the robust cuboid diagonal."""

    raw = np.asarray(raw_camera, dtype=np.float64).reshape(-1, 3)
    controls = np.asarray(control_camera, dtype=np.float64).reshape(-1, 3)
    threshold = cuboid_diagonal * removal_ratio
    raw_remove = (raw[:, 2] > 1e-6) & (raw[:, 2] < threshold)
    control_remove = (controls[:, 2] > 1e-6) & (controls[:, 2] < threshold)
    render_keep = ~raw_remove
    control_keep = ~control_remove
    fallback_reason: str | None = None
    if (
        np.count_nonzero(control_keep & (controls[:, 2] > 1e-6)) < 100
        or np.count_nonzero(render_keep & (raw[:, 2] > 1e-6)) < 100
    ):
        fallback_reason = "near_filter_would_leave_fewer_than_100_positive_points"
        render_keep = np.ones(raw.shape[0], dtype=bool)
        control_keep = np.ones(controls.shape[0], dtype=bool)
    return (
        render_keep,
        control_keep,
        {
            "method": "camera_forward_depth_threshold",
            "threshold_ratio_of_cuboid_diagonal": removal_ratio,
            "threshold_world": threshold,
            "raw_points": int(raw.shape[0]),
            "control_voxels": int(controls.shape[0]),
            "removed_raw_points_before_fallback": int(np.count_nonzero(raw_remove)),
            "removed_raw_ratio_before_fallback": float(np.mean(raw_remove)),
            "removed_control_voxels_before_fallback": int(
                np.count_nonzero(control_remove)
            ),
            "fallback_reason": fallback_reason,
            "applied_removed_raw_points": int(np.count_nonzero(~render_keep)),
            "applied_removed_raw_ratio": float(np.mean(~render_keep)),
            "applied_removed_control_voxels": int(np.count_nonzero(~control_keep)),
        },
    )


def _sphere_behind_occlusion_severity(
    camera_points: np.ndarray,
    *,
    sphere_radius: float,
) -> tuple[dict[str, object], np.ndarray]:
    """Count farther controls hidden behind nearer control-voxel spheres."""

    points = np.asarray(camera_points, dtype=np.float64).reshape(-1, 3)
    positive = points[:, 2] > 1e-6
    visible = points[positive]
    if visible.shape[0] < 100:
        raise RuntimeError("too few control voxels remain for occlusion scoring")
    radial_distance = np.linalg.norm(visible, axis=1)
    directions = visible / radial_distance[:, None]
    angular_radius = np.arcsin(
        np.clip(sphere_radius / np.maximum(radial_distance, sphere_radius), 0.0, 1.0)
    )
    chord_radius = 2.0 * np.sin(angular_radius / 2.0)
    neighborhoods = cKDTree(directions).query_ball_point(
        directions,
        r=chord_radius,
        workers=native_cpu_workers(),
    )
    behind_counts = np.zeros(visible.shape[0], dtype=np.int64)
    occluded = np.zeros(visible.shape[0], dtype=bool)
    for point_index, neighbor_indices in enumerate(neighborhoods):
        neighbors = np.asarray(neighbor_indices, dtype=np.int64)
        center = visible[point_index]
        ray_directions = directions[neighbors]
        closest_distance = ray_directions @ center
        perpendicular_squared = np.maximum(
            0.0,
            radial_distance[point_index] ** 2 - closest_distance**2,
        )
        intersects = (closest_distance > 0.0) & (
            perpendicular_squared <= sphere_radius**2
        )
        far_intersection = closest_distance + np.sqrt(
            np.maximum(0.0, sphere_radius**2 - perpendicular_squared)
        )
        behind = neighbors[
            intersects & (radial_distance[neighbors] > far_intersection + 1e-8)
        ]
        behind_counts[point_index] = behind.size
        occluded[behind] = True
    occluding = behind_counts > 0
    total_pairs = int(np.sum(behind_counts))
    input_occluded = np.zeros(points.shape[0], dtype=bool)
    input_occluded[np.flatnonzero(positive)[occluded]] = True
    return {
        "computed_after_near_point_removal": True,
        "sphere_radius_world": sphere_radius,
        "positive_control_voxels": int(visible.shape[0]),
        "occluding_control_voxels": int(np.count_nonzero(occluding)),
        "occluding_control_ratio": float(np.mean(occluding)),
        "unique_occluded_control_voxels": int(np.count_nonzero(occluded)),
        "unique_occluded_control_ratio": float(np.mean(occluded)),
        "total_behind_pairs": total_pairs,
        "behind_pairs_per_positive_control": total_pairs / visible.shape[0],
        "maximum_behind_count_for_one_occluder": int(np.max(behind_counts)),
        "mean_behind_count_for_occluders": (
            float(np.mean(behind_counts[occluding])) if np.any(occluding) else 0.0
        ),
    }, input_occluded


def _select_excellent_point_camera_candidate(
    candidates: Sequence[Mapping[str, object]],
    *,
    minimum_excellent_ratio: float,
    minimum_scoreable_fraction: float,
    priority_view_indices: Sequence[int] = (),
    priority_history_coverage_floor_ratio: float = 0.0,
    priority_global_coverage_floor_ratio: float = 0.0,
) -> dict[str, object]:
    """Vote with direct-new sources, else maximize global excellent points."""

    if len(candidates) != 16:
        raise ValueError("excellent-point selection requires exactly 16 candidates")
    del priority_history_coverage_floor_ratio
    del priority_global_coverage_floor_ratio
    if priority_view_indices:
        priority = _validated_priority_view_indices(
            priority_view_indices,
            view_count=_candidate_per_view_count(candidates[0]),
        )
        candidate_metrics: list[dict[str, object]] = []
        for candidate_index, candidate in enumerate(candidates):
            excellent = candidate.get("excellent_points")
            if not isinstance(excellent, Mapping):
                raise TypeError("candidate excellent_points must be a mapping")
            per_view = excellent.get("per_source_view")
            if not isinstance(per_view, Sequence) or isinstance(
                per_view,
                str | bytes | bytearray,
            ):
                raise TypeError("candidate per_source_view must be an array")
            candidate_metrics.append(
                {
                    "candidate_index": candidate_index,
                    "anchor_label": str(candidate["anchor_label"]),
                    "new_sources": _aggregate_source_view_metrics(
                        per_view,
                        priority,
                    ),
                }
            )

        def new_source_rank(
            index: int,
        ) -> tuple[int, float, float, float, float, float, int]:
            """Rank one camera by visibility of direct-new source geometry."""

            values = candidate_metrics[index]["new_sources"]
            if not isinstance(values, Mapping):
                raise TypeError("new-source metrics must be a mapping")
            return (
                int(values["excellent_points"]),
                float(values["mean_projected_grid_coverage_ratio"]),
                float(values["mean_projected_bounding_box_ratio"]),
                float(values["excellent_input_coverage"]),
                float(values["scoreable_input_coverage"]),
                -float(values["mean_scoreable_direction_angle_degrees"]),
                -index,
            )

        selected = max(range(len(candidates)), key=new_source_rank)
        selected_metrics = candidate_metrics[selected]["new_sources"]
        if not isinstance(selected_metrics, Mapping):
            raise TypeError("selected new-source metrics must be a mapping")
        return {
            "candidate_index": selected,
            "anchor_label": str(candidates[selected]["anchor_label"]),
            "candidate_count": len(candidates),
            "primary_candidate_index": selected,
            "primary_anchor_label": str(candidates[selected]["anchor_label"]),
            "primary_excellent_point_count": int(selected_metrics["excellent_points"]),
            "primary_excellent_point_ratio": float(selected_metrics["excellent_ratio"]),
            "primary_scoreable_point_count": int(selected_metrics["scoreable_points"]),
            "primary_mean_scoreable_direction_angle_degrees": float(
                selected_metrics["mean_scoreable_direction_angle_degrees"]
            ),
            "second_stage_minimum_excellent_ratio_exclusive": (minimum_excellent_ratio),
            "second_stage_minimum_scoreable_fraction_exclusive": (
                minimum_scoreable_fraction
            ),
            "second_stage_minimum_scoreable_count_exclusive": None,
            "second_stage_candidate_indices": list(range(len(candidates))),
            "selected_excellent_point_count": int(selected_metrics["excellent_points"]),
            "selected_excellent_point_ratio": float(
                selected_metrics["excellent_ratio"]
            ),
            "selected_scoreable_point_count": int(selected_metrics["scoreable_points"]),
            "selected_mean_scoreable_direction_angle_degrees": float(
                selected_metrics["mean_scoreable_direction_angle_degrees"]
            ),
            "selected_behind_pairs_per_positive_control": None,
            "priority_view_indices": list(priority),
            "history_view_vote": "disabled",
            "global_view_vote": "disabled",
            "new_source_candidate_metrics": candidate_metrics,
            "decision_reason": "maximize_direct_new_source_excellent_points_only",
        }

    def metrics(index: int) -> tuple[int, float, int, float, float]:
        excellent = candidates[index]["excellent_points"]
        occlusion = candidates[index]["occlusion_severity"]
        if not isinstance(excellent, Mapping) or not isinstance(occlusion, Mapping):
            raise TypeError("candidate metrics must be mappings")
        return (
            int(excellent["excellent_point_count"]),
            float(excellent["excellent_point_ratio"]),
            int(excellent["scoreable_unoccluded_points"]),
            float(excellent["mean_scoreable_direction_angle_degrees"]),
            float(occlusion["behind_pairs_per_positive_control"]),
        )

    selected = max(
        range(len(candidates)),
        key=lambda index: (
            metrics(index)[0],
            metrics(index)[1],
            -metrics(index)[4],
            -index,
        ),
    )
    count, ratio, scoreable, mean_angle, behind_pairs = metrics(selected)
    return {
        "candidate_index": selected,
        "anchor_label": str(candidates[selected]["anchor_label"]),
        "candidate_count": len(candidates),
        "primary_candidate_index": selected,
        "primary_anchor_label": str(candidates[selected]["anchor_label"]),
        "primary_excellent_point_count": count,
        "primary_excellent_point_ratio": ratio,
        "primary_scoreable_point_count": scoreable,
        "primary_mean_scoreable_direction_angle_degrees": mean_angle,
        "second_stage_minimum_excellent_ratio_exclusive": minimum_excellent_ratio,
        "second_stage_minimum_scoreable_fraction_exclusive": (
            minimum_scoreable_fraction
        ),
        "second_stage_minimum_scoreable_count_exclusive": None,
        "second_stage_candidate_indices": [],
        "selected_excellent_point_count": count,
        "selected_excellent_point_ratio": ratio,
        "selected_scoreable_point_count": scoreable,
        "selected_mean_scoreable_direction_angle_degrees": mean_angle,
        "selected_behind_pairs_per_positive_control": behind_pairs,
        "decision_reason": "maximum_visible_excellent_points",
    }


def _select_priority_view_camera_candidate(
    candidates: Sequence[Mapping[str, object]],
    *,
    priority_view_indices: Sequence[int],
    history_coverage_floor_ratio: float,
    global_coverage_floor_ratio: float,
    minimum_excellent_ratio: float,
    minimum_scoreable_fraction: float,
) -> dict[str, object] | None:
    """Prefer newly added views while retaining historical and global coverage."""

    if not priority_view_indices:
        return None
    per_view_count = _candidate_per_view_count(candidates[0])
    priority = _validated_priority_view_indices(
        priority_view_indices,
        view_count=per_view_count,
    )
    history = tuple(index for index in range(per_view_count) if index not in priority)
    if not history:
        return None
    metrics = [
        _priority_candidate_metrics(
            candidate,
            priority_view_indices=priority,
            history_view_indices=history,
        )
        for candidate in candidates
    ]
    best_history_coverage = max(
        float(item["history"]["excellent_input_coverage"]) for item in metrics
    )
    best_global_coverage = max(
        float(item["global"]["excellent_input_coverage"]) for item in metrics
    )
    minimum_history_coverage = best_history_coverage * history_coverage_floor_ratio
    minimum_global_coverage = best_global_coverage * global_coverage_floor_ratio
    eligible = [
        index
        for index, item in enumerate(metrics)
        if float(item["history"]["excellent_input_coverage"])
        >= minimum_history_coverage
        and float(item["global"]["excellent_input_coverage"]) >= minimum_global_coverage
    ]
    if not eligible:
        return None

    def rank(
        index: int,
    ) -> tuple[float, float, float, int, float, float, int]:
        item = metrics[index]
        priority_metrics = item["priority"]
        global_metrics = item["global"]
        return (
            float(priority_metrics["excellent_input_coverage"]),
            float(priority_metrics["scoreable_input_coverage"]),
            -float(priority_metrics["mean_scoreable_direction_angle_degrees"]),
            int(global_metrics["excellent_points"]),
            float(global_metrics["excellent_input_coverage"]),
            -float(item["behind_pairs_per_positive_control"]),
            -index,
        )

    selected = max(eligible, key=rank)
    selected_global = metrics[selected]["global"]
    return {
        "candidate_index": selected,
        "anchor_label": str(candidates[selected]["anchor_label"]),
        "candidate_count": len(candidates),
        "primary_candidate_index": selected,
        "primary_anchor_label": str(candidates[selected]["anchor_label"]),
        "primary_excellent_point_count": int(selected_global["excellent_points"]),
        "primary_excellent_point_ratio": float(selected_global["excellent_ratio"]),
        "primary_scoreable_point_count": int(selected_global["scoreable_points"]),
        "primary_mean_scoreable_direction_angle_degrees": float(
            selected_global["mean_scoreable_direction_angle_degrees"]
        ),
        "second_stage_minimum_excellent_ratio_exclusive": minimum_excellent_ratio,
        "second_stage_minimum_scoreable_fraction_exclusive": (
            minimum_scoreable_fraction
        ),
        "second_stage_minimum_scoreable_count_exclusive": None,
        "second_stage_candidate_indices": eligible,
        "selected_excellent_point_count": int(selected_global["excellent_points"]),
        "selected_excellent_point_ratio": float(selected_global["excellent_ratio"]),
        "selected_scoreable_point_count": int(selected_global["scoreable_points"]),
        "selected_mean_scoreable_direction_angle_degrees": float(
            selected_global["mean_scoreable_direction_angle_degrees"]
        ),
        "selected_behind_pairs_per_positive_control": float(
            metrics[selected]["behind_pairs_per_positive_control"]
        ),
        "priority_view_indices": list(priority),
        "history_view_indices": list(history),
        "priority_history_coverage_floor_ratio": history_coverage_floor_ratio,
        "priority_global_coverage_floor_ratio": global_coverage_floor_ratio,
        "best_history_excellent_input_coverage": best_history_coverage,
        "best_global_excellent_input_coverage": best_global_coverage,
        "minimum_history_excellent_input_coverage": minimum_history_coverage,
        "minimum_global_excellent_input_coverage": minimum_global_coverage,
        "eligible_candidate_indices": eligible,
        "priority_candidate_metrics": metrics,
        "decision_reason": (
            "maximize_priority_view_coverage_with_history_and_global_floors"
        ),
    }


def _priority_candidate_metrics(
    candidate: Mapping[str, object],
    *,
    priority_view_indices: Sequence[int],
    history_view_indices: Sequence[int],
) -> dict[str, object]:
    """Aggregate one candidate's per-view metrics into priority/history groups."""

    excellent = candidate.get("excellent_points")
    occlusion = candidate.get("occlusion_severity")
    if not isinstance(excellent, Mapping) or not isinstance(occlusion, Mapping):
        raise TypeError("candidate metrics must be mappings")
    per_view = excellent.get("per_source_view")
    if not isinstance(per_view, Sequence) or isinstance(
        per_view, str | bytes | bytearray
    ):
        raise TypeError("candidate per_source_view must be an array")
    rows: list[Mapping[str, object]] = []
    for expected_index, row in enumerate(per_view):
        if not isinstance(row, Mapping):
            raise TypeError("candidate per-source metrics must be mappings")
        if int(row.get("view_index", -1)) != expected_index:
            raise ValueError("candidate per-source metrics must be index ordered")
        rows.append(row)
    all_indices = tuple(range(len(rows)))
    return {
        "candidate_index": int(candidate["candidate_index"]),
        "anchor_label": str(candidate["anchor_label"]),
        "priority": _aggregate_source_view_metrics(rows, priority_view_indices),
        "history": _aggregate_source_view_metrics(rows, history_view_indices),
        "global": _aggregate_source_view_metrics(rows, all_indices),
        "behind_pairs_per_positive_control": float(
            occlusion["behind_pairs_per_positive_control"]
        ),
    }


def _aggregate_source_view_metrics(
    rows: Sequence[Mapping[str, object]],
    indices: Sequence[int],
) -> dict[str, object]:
    """Aggregate point coverage and angle metrics over selected source views."""

    selected = [rows[index] for index in indices]
    input_points = sum(int(row["input_points"]) for row in selected)
    scoreable_points = sum(int(row["scoreable_points"]) for row in selected)
    excellent_points = sum(int(row["excellent_points"]) for row in selected)
    weighted_angle = sum(
        float(row["mean_scoreable_direction_angle_degrees"])
        * int(row["scoreable_points"])
        for row in selected
    )
    projected_grid_coverage = [
        float(row.get("projected_grid_coverage_ratio", 0.0)) for row in selected
    ]
    projected_bounding_box = [
        float(row.get("projected_bounding_box_ratio", 0.0)) for row in selected
    ]
    return {
        "view_indices": list(indices),
        "input_points": input_points,
        "scoreable_points": scoreable_points,
        "excellent_points": excellent_points,
        "scoreable_input_coverage": scoreable_points / max(input_points, 1),
        "excellent_input_coverage": excellent_points / max(input_points, 1),
        "excellent_ratio": excellent_points / max(scoreable_points, 1),
        "mean_projected_grid_coverage_ratio": (
            float(np.mean(projected_grid_coverage)) if projected_grid_coverage else 0.0
        ),
        "mean_projected_bounding_box_ratio": (
            float(np.mean(projected_bounding_box)) if projected_bounding_box else 0.0
        ),
        "mean_scoreable_direction_angle_degrees": (
            weighted_angle / scoreable_points if scoreable_points else 180.0
        ),
    }


def _candidate_per_view_count(candidate: Mapping[str, object]) -> int:
    """Return one candidate's ordered source-view metric count."""

    excellent = candidate.get("excellent_points")
    if not isinstance(excellent, Mapping):
        raise TypeError("candidate excellent_points must be a mapping")
    per_view = excellent.get("per_source_view")
    if not isinstance(per_view, Sequence) or isinstance(
        per_view, str | bytes | bytearray
    ):
        raise TypeError("candidate per_source_view must be an array")
    return len(per_view)


def _validated_priority_view_indices(
    values: Sequence[int],
    *,
    view_count: int,
) -> tuple[int, ...]:
    """Validate unique priority view indices without accepting booleans."""

    indices = tuple(values)
    if any(type(index) is not int for index in indices):
        raise TypeError("priority_view_indices must contain integers")
    if len(indices) != len(set(indices)):
        raise ValueError("priority_view_indices must be unique")
    if any(index < 0 or index >= view_count for index in indices):
        raise ValueError("priority_view_indices contain an out-of-range index")
    return indices


def _resolve_horizontal_fov(
    camera_points: np.ndarray,
    *,
    width: int,
    height: int,
    coverage_percentile: float,
    margin_degrees: float,
    minimum_degrees: float,
    maximum_degrees: float,
) -> tuple[float, dict[str, object]]:
    """Choose horizontal FOV from the robust projected point envelope."""

    points = np.asarray(camera_points, dtype=np.float64)
    positive = points[:, 2] > 1e-6
    if np.count_nonzero(positive) < 100:
        raise RuntimeError("candidate camera sees too few points in front")
    visible = points[positive]
    ratios = np.maximum(
        np.abs(visible[:, 0] / visible[:, 2]),
        np.abs(visible[:, 1] / visible[:, 2]) * width / height,
    )
    robust_ratio = float(np.percentile(ratios, coverage_percentile))
    required = math.degrees(2.0 * math.atan(robust_ratio)) + margin_degrees
    resolved = float(np.clip(required, minimum_degrees, maximum_degrees))
    tangent = math.tan(math.radians(resolved) / 2.0)
    covered = ratios <= tangent
    return resolved, {
        "coverage_percentile": coverage_percentile,
        "margin_degrees": margin_degrees,
        "unclipped_required_horizontal_fov_degrees": required,
        "minimum_degrees": minimum_degrees,
        "maximum_degrees": maximum_degrees,
        "clipped": not math.isclose(required, resolved),
        "points_in_front": int(visible.shape[0]),
        "points_outside_resolved_fov": int(np.count_nonzero(~covered)),
        "resolved_coverage_ratio": float(np.mean(covered)),
    }


def _render_point_cloud(
    camera_points: np.ndarray,
    colors: np.ndarray,
    *,
    horizontal_fov_degrees: float,
    width: int,
    height: int,
    point_radius: int,
    supersample: int,
    adaptive_point_radius_max: float,
    radius_multipliers: np.ndarray | None = None,
) -> tuple[Image.Image, dict[str, object]]:
    """Render colored points through an adaptive supersampled z-buffer."""

    points = np.asarray(camera_points, dtype=np.float64).reshape(-1, 3)
    rgb = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if radius_multipliers is None:
        radius_scale = np.ones(points.shape[0], dtype=np.float64)
    else:
        radius_scale = np.asarray(radius_multipliers, dtype=np.float64).reshape(-1)
        if radius_scale.shape[0] != points.shape[0]:
            raise ValueError("radius_multipliers must align with camera_points")
        if not np.isfinite(radius_scale).all() or np.any(radius_scale < 1.0):
            raise ValueError("radius_multipliers must be finite and at least one")
    positive = points[:, 2] > 1e-6
    points = points[positive]
    rgb = rgb[positive]
    radius_scale = radius_scale[positive]
    if points.shape[0] == 0:
        raise RuntimeError("point cloud has no points in front of render camera")
    render_width = width * supersample
    render_height = height * supersample
    focal = render_width / (2.0 * math.tan(math.radians(horizontal_fov_degrees) / 2.0))
    center_x = np.rint(
        focal * points[:, 0] / points[:, 2] + (render_width - 1) / 2.0
    ).astype(np.int64)
    center_y = np.rint(
        focal * points[:, 1] / points[:, 2] + (render_height - 1) / 2.0
    ).astype(np.int64)
    median_depth = float(np.median(points[:, 2]))
    base_radius = point_radius * supersample
    maximum_radius = max(
        base_radius,
        int(math.ceil(adaptive_point_radius_max * supersample)),
    )
    if base_radius == 0:
        radii = np.zeros(points.shape[0], dtype=np.int16)
    else:
        depth_scale = np.sqrt(points[:, 2] / max(median_depth, 1e-8))
        radii = np.clip(
            np.rint(base_radius * depth_scale * radius_scale).astype(np.int16),
            1,
            maximum_radius,
        )
    z_buffer = np.full(render_height * render_width, np.inf, dtype=np.float64)
    radius_groups = {
        int(radius): np.flatnonzero(radii == radius) for radius in np.unique(radii)
    }
    for radius, indices in radius_groups.items():
        _splat_depths(
            z_buffer,
            center_x=center_x,
            center_y=center_y,
            depths=points[:, 2],
            source_indices=indices,
            radius=radius,
            width=render_width,
            height=render_height,
        )
    canvas = np.full((render_height * render_width, 3), 255, dtype=np.uint8)
    for radius, indices in radius_groups.items():
        _paint_visible_splats(
            canvas,
            z_buffer=z_buffer,
            center_x=center_x,
            center_y=center_y,
            depths=points[:, 2],
            colors=rgb,
            source_indices=indices,
            radius=radius,
            width=render_width,
            height=render_height,
        )
    image = Image.fromarray(canvas.reshape(render_height, render_width, 3), mode="RGB")
    if supersample > 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    white = np.all(np.asarray(image) >= 245, axis=2)
    radius_values, radius_counts = np.unique(radii, return_counts=True)
    return image, {
        "method": "adaptive_depth_splat_supersampled_exact_z_buffer",
        "focal_pixels_at_render_resolution": focal,
        "output_size": [width, height],
        "render_size": [render_width, render_height],
        "supersample": supersample,
        "base_point_radius_output_pixels": point_radius,
        "adaptive_point_radius_max_output_pixels": adaptive_point_radius_max,
        "radius_multiplier_min": float(np.min(radius_scale)),
        "radius_multiplier_max": float(np.max(radius_scale)),
        "median_positive_depth": median_depth,
        "render_radius_histogram": {
            str(int(radius)): int(count)
            for radius, count in zip(radius_values, radius_counts, strict=True)
        },
        "projected_source_points": int(points.shape[0]),
        "painted_pixels_at_render_resolution": int(
            np.count_nonzero(np.isfinite(z_buffer))
        ),
        "painted_pixels": int(np.count_nonzero(~white)),
        "white_pixel_ratio_rgb_ge_245": float(np.mean(white)),
    }


def _splat_depths(
    z_buffer: np.ndarray,
    *,
    center_x: np.ndarray,
    center_y: np.ndarray,
    depths: np.ndarray,
    source_indices: np.ndarray,
    radius: int,
    width: int,
    height: int,
) -> None:
    """Populate nearest depths for one adaptive-radius group."""

    for x_offset, y_offset in _disk_offsets(radius):
        x = center_x[source_indices] + x_offset
        y = center_y[source_indices] + y_offset
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        selected = source_indices[valid]
        pixels = y[valid] * width + x[valid]
        np.minimum.at(z_buffer, pixels, depths[selected])


def _paint_visible_splats(
    canvas: np.ndarray,
    *,
    z_buffer: np.ndarray,
    center_x: np.ndarray,
    center_y: np.ndarray,
    depths: np.ndarray,
    colors: np.ndarray,
    source_indices: np.ndarray,
    radius: int,
    width: int,
    height: int,
) -> None:
    """Paint only samples that own their pixel in the depth buffer."""

    for x_offset, y_offset in _disk_offsets(radius):
        x = center_x[source_indices] + x_offset
        y = center_y[source_indices] + y_offset
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        selected = source_indices[valid]
        pixels = y[valid] * width + x[valid]
        visible = depths[selected] == z_buffer[pixels]
        canvas[pixels[visible]] = colors[selected[visible]]


def _disk_offsets(radius: int) -> tuple[tuple[int, int], ...]:
    """Return deterministic integer offsets for one circular splat."""

    return tuple(
        (x_offset, y_offset)
        for y_offset in range(-radius, radius + 1)
        for x_offset in range(-radius, radius + 1)
        if x_offset * x_offset + y_offset * y_offset <= radius * radius
    )


def _voxel_centers_with_inverse(
    points: np.ndarray,
    *,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return equal-weight voxel centers and each point's voxel index."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    origin = np.median(values, axis=0)
    keys = np.floor((values - origin) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = int(np.max(inverse)) + 1
    point_counts = np.bincount(inverse, minlength=count).astype(np.float64)
    sums = np.zeros((count, 3), dtype=np.float64)
    np.add.at(sums, inverse, values)
    return sums / point_counts[:, None], inverse


def _inset_camera_from_anchor(
    anchor: np.ndarray,
    *,
    cuboid_center: np.ndarray,
    cuboid_diagonal: float,
    inset_ratio: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Move the virtual camera from its anchor toward cuboid center."""

    inward = _unit(cuboid_center - anchor)
    distance = cuboid_diagonal * inset_ratio
    return anchor + inward * distance, {
        "rule": "move from selected upper anchor toward cuboid center",
        "ratio_of_cuboid_diagonal": inset_ratio,
        "distance_world": distance,
        "direction_world": inward.tolist(),
    }


def _upright_camera_rotation(
    *,
    forward: np.ndarray,
    world_down: np.ndarray,
    fallback_right: np.ndarray,
) -> np.ndarray:
    """Build an OpenCV camera rotation with image top toward world-up."""

    forward = _unit(forward)
    camera_up = -_unit(world_down)
    camera_up -= float(np.dot(camera_up, forward)) * forward
    camera_up = _unit(camera_up, fallback=np.cross(forward, fallback_right))
    camera_y_down = -camera_up
    camera_right = _unit(np.cross(camera_y_down, forward), fallback=fallback_right)
    camera_y_down = _unit(np.cross(forward, camera_right), fallback=camera_y_down)
    return np.stack((camera_right, camera_y_down, forward), axis=1)


def _robust_scene_scale(points: np.ndarray) -> float:
    """Estimate scene scale from coordinate-wise P5-P95 bounds."""

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return max(
        float(
            np.linalg.norm(
                np.percentile(values, 95.0, axis=0) - np.percentile(values, 5.0, axis=0)
            )
        ),
        1e-6,
    )


def _orthogonal_axis(vector: np.ndarray) -> np.ndarray:
    """Return one deterministic axis orthogonal to a unit vector."""

    unit = _unit(vector)
    basis = np.eye(3, dtype=np.float64)
    candidate = basis[int(np.argmin(np.abs(basis @ unit)))]
    return _unit(candidate - float(np.dot(candidate, unit)) * unit)


def _unit(value: object, fallback: object | None = None) -> np.ndarray:
    """Normalize one finite vector with an optional fallback."""

    vector = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-8:
        if fallback is None:
            raise ValueError("cannot normalize a zero or non-finite vector")
        vector = np.asarray(fallback, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("normalization fallback is zero or non-finite")
    return vector / norm


def _portable_camera_candidate(candidate: Mapping[str, object]) -> dict[str, object]:
    """Serialize candidate metrics without transient point masks."""

    corner_index = candidate.get("corner_index")
    edge_fraction = candidate.get("edge_fraction")
    return {
        "candidate_index": int(candidate["candidate_index"]),
        "candidate_role": str(candidate["candidate_role"]),
        "anchor_label": str(candidate["anchor_label"]),
        "corner_index": int(corner_index) if corner_index is not None else None,
        "edge_axis": candidate.get("edge_axis"),
        "edge_fixed_axis": candidate.get("edge_fixed_axis"),
        "edge_fixed_side": candidate.get("edge_fixed_side"),
        "edge_fraction": float(edge_fraction) if edge_fraction is not None else None,
        "distance_from_corner_world": float(candidate["distance_from_corner_world"]),
        "anchor_coordinates": np.asarray(candidate["anchor_coordinates"]).tolist(),
        "anchor_world": np.asarray(candidate["anchor_world"]).tolist(),
        "camera_to_world": np.asarray(candidate["camera_to_world"]).tolist(),
        "position_world": np.asarray(candidate["camera_position"]).tolist(),
        "target_world": np.asarray(candidate["target_position"]).tolist(),
        "inset": candidate["camera_inset"],
        "target_rule": candidate["target_rule"],
        "vertical_flatness_compensation": candidate["vertical_compensation"],
        "horizontal_fov_degrees": float(candidate["horizontal_fov_degrees"]),
        "fov_resolution": candidate["fov_resolution"],
        "near_point_filter": candidate["near_point_filter"],
        "occlusion_severity": candidate["occlusion_severity"],
        "excellent_point_occlusion_filter": candidate[
            "excellent_point_occlusion_filter"
        ],
        "excellent_points": candidate["excellent_points"],
        "evaluated_points": int(candidate["evaluated_points"]),
        "rendered_points": int(candidate["rendered_points"]),
    }


def _portable_cuboid(cuboid: Mapping[str, object]) -> dict[str, object]:
    """Convert cuboid NumPy values to portable JSON values."""

    result: dict[str, object] = {}
    for key, value in cuboid.items():
        if isinstance(value, np.ndarray):
            result[key] = value.tolist()
        elif isinstance(value, np.floating):
            result[key] = float(value)
        else:
            result[key] = value
    return result
