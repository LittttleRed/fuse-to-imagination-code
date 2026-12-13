"""VGGT-backed geometry-guide rendering for Combine-BEV trajectories."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Protocol

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d
from PIL import Image
from scipy.spatial import cKDTree

from data.combine_bev.engine.fusion_camera import (
    matplotlib_target_camera_rotation,
    world_to_camera_matrix,
)
from data.combine_bev.engine.excellent_point_geometry import (
    ExcellentPointGeometryConfig,
    render_excellent_point_geometry,
)
from data.combine_bev.engine.guide import (
    AnnotatedSelectedImageResult,
    GeometryGuideCamera,
    GeometryGuideRequest,
    GeometryGuideResult,
)
from data.combine_bev.engine.key_object_guidance import (
    annotate_projected_geometry_guide,
    render_annotated_selected_images,
    resolve_key_object_markers,
)
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.vggt_utils import (
    as_numpy_array,
    background_keep_mask,
    vggt_view_colors,
)
from data.combine_bev.engine.vggt_execution import run_vggt_reconstruction
from data.combine_bev.provider_identity import provider_identity
from data.utils.async_cpu import (
    native_cpu_workers,
    run_cpu_bound,
)
from data.utils.camera_geometry import estimate_world_y_down


class VGGTReconstructionLike(Protocol):
    """Raw VGGT reconstruction fields needed for guide rendering."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    transform_info: object


class VGGTReconstructorLike(Protocol):
    """Minimal reconstructor protocol accepted by this backend."""

    name: str

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> VGGTReconstructionLike:
        """Run one ordered multi-view VGGT reconstruction."""


@dataclass(frozen=True)
class VGGTGeometryGuideConfig:
    """Rendering settings for selected-view geometry guides."""

    confidence_percentile: float = 0.0
    density_keep_ratio: float = 0.99
    density_knn_k: int = 12
    equalize_search_points_per_view: bool = False
    mask_white_background: bool = True
    mask_black_background: bool = False
    elev: float = -75.0
    azim: float = -90.0
    point_size: float = 1.0
    figure_size: float = 7.4
    axis_zoom: float = 1.5
    range_low_percentile: float = 1.0
    range_high_percentile: float = 99.0
    range_scale: float = 0.96
    key_object_sampling_radius: int = 3
    vertical_down_threshold_degrees: float = 15.0
    vertical_tilt_degrees: float = 30.0
    gravity_upright_enabled: bool = True
    upper_height_trim_ratio: float = 0.05
    priority_point_radius_multiplier: float = 1.5
    excellent_point: ExcellentPointGeometryConfig = ExcellentPointGeometryConfig()

    def __post_init__(self) -> None:
        """Validate bounded rendering parameters."""

        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be between 0 and 100")
        if not 0.0 < self.density_keep_ratio <= 1.0:
            raise ValueError("density_keep_ratio must be in (0, 1]")
        if self.density_knn_k <= 0:
            raise ValueError("density_knn_k must be positive")
        if not isinstance(self.equalize_search_points_per_view, bool):
            raise TypeError("equalize_search_points_per_view must be boolean")
        if self.point_size <= 0.0:
            raise ValueError("point_size must be positive")
        if self.figure_size <= 0.0:
            raise ValueError("figure_size must be positive")
        if self.axis_zoom <= 0.0:
            raise ValueError("axis_zoom must be positive")
        if self.range_scale <= 0.0:
            raise ValueError("range_scale must be positive")
        if self.key_object_sampling_radius < 0:
            raise ValueError("key_object_sampling_radius must be non-negative")
        if not 0.0 < self.vertical_down_threshold_degrees < 90.0:
            raise ValueError("vertical_down_threshold_degrees must be between 0 and 90")
        if not 0.0 < self.vertical_tilt_degrees < 90.0:
            raise ValueError("vertical_tilt_degrees must be between 0 and 90")
        if not 0.0 <= self.upper_height_trim_ratio < 1.0:
            raise ValueError("upper_height_trim_ratio must be in [0, 1)")
        if not 1.0 <= self.priority_point_radius_multiplier <= 2.0:
            raise ValueError("priority_point_radius_multiplier must be in [1, 2]")
        if not isinstance(self.excellent_point, ExcellentPointGeometryConfig):
            raise TypeError("excellent_point must be ExcellentPointGeometryConfig")
        if not 0.0 <= self.range_low_percentile < self.range_high_percentile <= 100.0:
            raise ValueError("range percentiles must satisfy 0 <= low < high <= 100")

    def to_dict(self) -> dict[str, object]:
        """Return portable metadata for persisted guide artifacts."""

        config = {
            "confidence_percentile": self.confidence_percentile,
            "density_keep_ratio": self.density_keep_ratio,
            "density_knn_k": self.density_knn_k,
            "mask_white_background": self.mask_white_background,
            "mask_black_background": self.mask_black_background,
            "elev": self.elev,
            "azim": self.azim,
            "point_size": self.point_size,
            "figure_size": self.figure_size,
            "axis_zoom": self.axis_zoom,
            "range_low_percentile": self.range_low_percentile,
            "range_high_percentile": self.range_high_percentile,
            "range_scale": self.range_scale,
            "show_axes": False,
            "key_object_sampling_radius": self.key_object_sampling_radius,
            "vertical_down_threshold_degrees": (self.vertical_down_threshold_degrees),
            "vertical_tilt_degrees": self.vertical_tilt_degrees,
            "gravity_upright_enabled": self.gravity_upright_enabled,
            "upper_height_trim_ratio": self.upper_height_trim_ratio,
            "priority_point_radius_multiplier": (self.priority_point_radius_multiplier),
            "excellent_point": self.excellent_point.to_dict(),
        }
        if self.equalize_search_points_per_view:
            config["equalize_search_points_per_view"] = True
        return config


@dataclass(frozen=True)
class VGGTGeometryGuideBackend:
    """Render selected image point subsets from a full-pool VGGT reconstruction."""

    reconstructor: VGGTReconstructorLike
    reconstruction_cache: AttemptReconstructionCache
    config: VGGTGeometryGuideConfig = VGGTGeometryGuideConfig()
    name: str = "vggt_geometry_guide"

    def build_config(self) -> dict[str, object]:
        """Return effective VGGT guide configuration for build identity."""

        return {
            "config": self.config.to_dict(),
            "reconstructor": provider_identity(self.reconstructor),
            "reconstruction_cache": self.reconstruction_cache.to_dict(),
        }

    def preflight(self) -> None:
        """Validate the shared VGGT runtime without loading model weights."""

        preflight = getattr(self.reconstructor, "preflight", None)
        if preflight is not None:
            if not callable(preflight):
                raise TypeError("reconstructor.preflight must be callable")
            if preflight() is not None:
                raise TypeError("reconstructor.preflight must return None")

    async def prepare(self, request: GeometryGuideRequest) -> None:
        """Reconstruct and cache one selected pool before generation routing."""

        cached = self.reconstruction_cache.find(
            record_id=request.record.record_id,
            attempt_index=request.attempt_index,
        )
        ordered_ids = request.reconstruction_plan.ordered_pool_image_ids
        if cached is not None:
            if cached.ordered_image_ids != ordered_ids:
                raise RuntimeError(
                    "prepared geometry reconstruction image order does not match request"
                )
            return
        reconstruction = await run_vggt_reconstruction(
            self.reconstructor,
            request.image_sources,
        )
        self.reconstruction_cache.put(
            record_id=request.record.record_id,
            attempt_index=request.attempt_index,
            ordered_image_ids=ordered_ids,
            reconstruction=reconstruction,
        )

    async def render(self, request: GeometryGuideRequest) -> GeometryGuideResult:
        """Reconstruct the whole image pool and render only selected view points."""

        await self.prepare(request)
        cached = self.reconstruction_cache.peek(
            record_id=request.record.record_id,
            attempt_index=request.attempt_index,
        )
        if (
            cached.ordered_image_ids
            != request.reconstruction_plan.ordered_pool_image_ids
        ):
            raise RuntimeError(
                "cached geometry reconstruction image order does not match request"
            )
        reconstruction = cached.reconstruction
        prepared = await run_cpu_bound(
            self._prepare_reconstruction,
            request,
            reconstruction,
            task_name="combine_bev.prepare_geometry_guide",
        )
        (
            vertices,
            colors,
            view_indices,
            dense_vertices,
            dense_colors,
            dense_view_indices,
            camera_poses,
            world_y_down,
            gravity,
            annotated_selected_images,
            key_object_markers,
            color_by_object_name,
            extraction,
        ) = prepared
        excellent_config = replace(
            self.config.excellent_point,
            upper_height_trim_ratio=self.config.upper_height_trim_ratio,
        )
        selected_image_ids = request.reconstruction_plan.selected_image_ids
        selected_index_by_id = {
            image_id: index for index, image_id in enumerate(selected_image_ids)
        }
        priority_view_indices = tuple(
            selected_index_by_id[image_id] for image_id in request.priority_image_ids
        )
        geometry = await run_cpu_bound(
            render_excellent_point_geometry,
            vertices,
            colors,
            view_indices,
            camera_poses=camera_poses,
            world_down=world_y_down,
            config=excellent_config,
            priority_view_indices=priority_view_indices,
            priority_history_coverage_floor_ratio=0.0,
            priority_global_coverage_floor_ratio=0.0,
            render_vertices=dense_vertices,
            render_colors=dense_colors,
            render_view_indices=dense_view_indices,
            priority_render_view_indices=priority_view_indices,
            priority_point_radius_multiplier=(
                self.config.priority_point_radius_multiplier
            ),
            task_name="combine_bev.render_geometry_guide",
        )
        annotated_guide, marker_projection = await run_cpu_bound(
            annotate_projected_geometry_guide,
            geometry.image,
            camera_to_world=geometry.camera_to_world,
            horizontal_fov_degrees=geometry.horizontal_fov_degrees,
            markers=key_object_markers,
            task_name="combine_bev.annotate_geometry_guide",
        )
        payload = await run_cpu_bound(
            _png_payload,
            annotated_guide,
            task_name="combine_bev.encode_geometry_guide",
        )
        unannotated_payload = await run_cpu_bound(
            _png_payload,
            geometry.image,
            task_name="combine_bev.encode_unannotated_geometry_guide",
        )
        render_camera = GeometryGuideCamera(
            camera_to_world=_matrix_rows(geometry.camera_to_world),
            intrinsic=_matrix_rows(geometry.intrinsic),
            image_size=excellent_config.image_size,
            horizontal_fov_degrees=geometry.horizontal_fov_degrees,
            vertical_fov_degrees=geometry.vertical_fov_degrees,
        )
        target_camera_to_world_rotation = np.asarray(
            render_camera.camera_to_world,
            dtype=np.float32,
        )[:3, :3]
        result = GeometryGuideResult(
            payload=payload,
            unannotated_payload=unannotated_payload,
            render_camera=render_camera,
            annotated_selected_images=annotated_selected_images,
            key_object_markers=tuple(key_object_markers),
            color_by_object_name={
                object_name: list(color)
                for object_name, color in color_by_object_name.items()
            },
            metadata={
                "reconstructor": self.reconstructor.name,
                "selected_image_ids": list(
                    request.reconstruction_plan.selected_image_ids
                ),
                "ordered_pool_image_ids": list(
                    request.reconstruction_plan.ordered_pool_image_ids
                ),
                "selected_view_indices": list(
                    request.reconstruction_plan.selected_view_indices
                ),
                "priority_image_ids": list(request.priority_image_ids),
                "priority_view_indices": list(priority_view_indices),
                "rendering": self.config.to_dict(),
                "extraction": extraction,
                "render_stats": dict(geometry.metadata),
                "key_object_projection": marker_projection,
                "camera_average": {
                    "mode": "excellent_point_perimeter_search",
                    "selected_image_ids": list(
                        request.reconstruction_plan.selected_image_ids
                    ),
                    "trace": [
                        {
                            "image_id": image_id,
                            "view_index": view_index,
                            "camera_to_world": pose.tolist(),
                        }
                        for image_id, view_index, pose in zip(
                            request.reconstruction_plan.selected_image_ids,
                            request.reconstruction_plan.selected_view_indices,
                            camera_poses,
                            strict=True,
                        )
                    ],
                    "gravity_alignment": {
                        "world_y_down": world_y_down.tolist(),
                        **gravity,
                    },
                    "target_render_camera": {
                        "camera_to_world_rotation": (
                            target_camera_to_world_rotation.tolist()
                        ),
                        "forward": target_camera_to_world_rotation[:, 2].tolist(),
                        "up": (-target_camera_to_world_rotation[:, 1]).tolist(),
                        "camera_to_world": [
                            list(row) for row in render_camera.camera_to_world
                        ],
                        "intrinsic": [list(row) for row in render_camera.intrinsic],
                        "image_size": list(render_camera.image_size),
                    },
                },
            },
        )
        return result

    def _prepare_reconstruction(
        self,
        request: GeometryGuideRequest,
        reconstruction: VGGTReconstructionLike,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[np.ndarray, ...],
        np.ndarray,
        dict[str, object],
        tuple[AnnotatedSelectedImageResult, ...],
        list[dict[str, object]],
        dict[str, tuple[int, int, int]],
        dict[str, object],
    ]:
        """Prepare generic multi-view geometry and preserve point provenance."""

        selected_indices = request.reconstruction_plan.selected_view_indices
        (
            vertices,
            colors,
            view_indices,
            dense_vertices,
            dense_colors,
            dense_view_indices,
            extraction,
        ) = _selected_search_and_dense_geometry(
            reconstruction,
            selected_indices=selected_indices,
            config=self.config,
            total_point_cap=self.config.excellent_point.density_input_cap,
        )
        camera_poses, camera_confidence = _selected_camera_poses(
            reconstruction,
            selected_indices=selected_indices,
        )
        world_y_down, gravity = estimate_world_y_down(
            [pose[:3, 0] for pose in camera_poses],
            [pose[:3, 1] for pose in camera_poses],
            confidence=camera_confidence,
        )
        key_object_markers, color_by_object_name = resolve_key_object_markers(
            reconstruction=reconstruction,
            request=request,
            fallback_radius=self.config.key_object_sampling_radius,
        )
        annotated_selected_images = render_annotated_selected_images(
            request=request,
            markers=key_object_markers,
        )
        return (
            vertices,
            colors,
            view_indices,
            dense_vertices,
            dense_colors,
            dense_view_indices,
            camera_poses,
            world_y_down,
            gravity,
            annotated_selected_images,
            key_object_markers,
            color_by_object_name,
            extraction,
        )

    def clear_record(self, record_id: str) -> None:
        """Release incomplete attempt reconstructions for one record."""

        self.reconstruction_cache.clear_record(record_id)

    def prepare_retry(
        self,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Expose the selected-set reconstruction to one generation retry."""

        self.reconstruction_cache.prepare_retry(
            record_id=record_id,
            guide_attempt_index=guide_attempt_index,
            attempt_index=attempt_index,
        )

    def release_selection(
        self,
        record_id: str,
        guide_attempt_index: int,
    ) -> None:
        """Release the reusable selected-set reconstruction after Pass@K."""

        self.reconstruction_cache.release_selection(
            record_id=record_id,
            guide_attempt_index=guide_attempt_index,
        )


def _gravity_aligned_world_to_camera(
    *,
    world_to_camera: np.ndarray,
    selected_camera_matrices: Sequence[np.ndarray],
    reconstruction: VGGTReconstructionLike,
    request: GeometryGuideRequest,
    config: VGGTGeometryGuideConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    """Correct only near-vertical or explicitly inverted guide cameras."""

    source_ids, source_poses, confidence = _source_camera_gravity_inputs(
        reconstruction=reconstruction,
        request=request,
    )
    world_y_down, gravity = estimate_world_y_down(
        [pose[:3, 0] for pose in source_poses],
        [pose[:3, 1] for pose in source_poses],
        confidence=confidence,
    )
    current_world_to_camera = np.asarray(world_to_camera, dtype=np.float64)
    current_camera_to_world = np.linalg.inv(current_world_to_camera)
    current_target_rotation = np.asarray(
        matplotlib_target_camera_rotation(
            world_to_camera=current_world_to_camera,
            elev_degrees=config.elev,
            azim_degrees=config.azim,
        ),
        dtype=np.float64,
    )
    current_forward = _unit_vector(
        current_target_rotation[:, 2],
        np.array([0.0, 0.0, 1.0]),
    )
    current_up = _unit_vector(
        -current_target_rotation[:, 1],
        -world_y_down,
    )
    downward_angle_before = _vector_angle_degrees(current_forward, world_y_down)
    expected_up = _project_onto_plane(-world_y_down, current_forward)
    up_alignment_before = (
        None if expected_up is None else float(np.dot(current_up, expected_up))
    )
    inverted = (
        config.gravity_upright_enabled
        and up_alignment_before is not None
        and up_alignment_before < 0.0
    )
    near_vertical = (
        downward_angle_before <= config.vertical_down_threshold_degrees
        and len(selected_camera_matrices) >= 2
    )

    diagnostics: dict[str, object] = {
        "status": "unchanged",
        "reason": "camera_outside_adjustment_gate",
        "world_y_down": world_y_down.tolist(),
        "source_image_ids": source_ids,
        "gravity_estimation": gravity,
        "downward_angle_before_degrees": downward_angle_before,
        "downward_angle_after_degrees": downward_angle_before,
        "vertical_down_threshold_degrees": (config.vertical_down_threshold_degrees),
        "vertical_tilt_degrees": config.vertical_tilt_degrees,
        "camera_up_alignment_before": up_alignment_before,
        "camera_up_alignment_after": up_alignment_before,
        "selected_camera_pair": None,
    }
    if not near_vertical and not inverted:
        return current_world_to_camera.astype(np.float32, copy=False), diagnostics

    desired_forward = current_forward
    selected_pair: tuple[int, int] | None = None
    if near_vertical:
        selected_pair = _farthest_camera_pair(selected_camera_matrices)
        baseline = _horizontal_baseline_axis(
            selected_camera_matrices=selected_camera_matrices,
            pair=selected_pair,
            world_y_down=world_y_down,
            fallback=current_target_rotation[:, 0],
        )
        tilt_radians = math.radians(config.vertical_tilt_degrees)
        candidates = (
            _rotate_vector(world_y_down, baseline, tilt_radians),
            _rotate_vector(world_y_down, baseline, -tilt_radians),
        )
        desired_forward = max(
            candidates,
            key=lambda candidate: float(np.dot(candidate, current_forward)),
        )

    desired_rotation = _upright_camera_rotation(
        forward=desired_forward,
        world_y_down=world_y_down,
        fallback_right=current_target_rotation[:, 0],
    )
    local_target_rotation = np.asarray(
        matplotlib_target_camera_rotation(
            world_to_camera=np.eye(4, dtype=np.float32),
            elev_degrees=config.elev,
            azim_degrees=config.azim,
        ),
        dtype=np.float64,
    )
    adjusted_camera_to_world = current_camera_to_world.copy()
    adjusted_camera_to_world[:3, :3] = desired_rotation @ local_target_rotation.T
    adjusted_world_to_camera = np.linalg.inv(adjusted_camera_to_world)
    adjusted_forward = desired_rotation[:, 2]
    adjusted_up = -desired_rotation[:, 1]
    adjusted_expected_up = _project_onto_plane(-world_y_down, adjusted_forward)
    up_alignment_after = (
        None
        if adjusted_expected_up is None
        else float(np.dot(adjusted_up, adjusted_expected_up))
    )
    diagnostics.update(
        {
            "status": "adjusted",
            "reason": (
                "near_vertical_world_down"
                if near_vertical
                else "camera_up_points_below_world_horizon"
            ),
            "downward_angle_after_degrees": _vector_angle_degrees(
                adjusted_forward,
                world_y_down,
            ),
            "camera_up_alignment_after": up_alignment_after,
            "selected_camera_pair": (
                [
                    request.reconstruction_plan.selected_image_ids[selected_pair[0]],
                    request.reconstruction_plan.selected_image_ids[selected_pair[1]],
                ]
                if selected_pair is not None
                else None
            ),
        }
    )
    return adjusted_world_to_camera.astype(np.float32, copy=False), diagnostics


def _source_camera_gravity_inputs(
    *,
    reconstruction: VGGTReconstructionLike,
    request: GeometryGuideRequest,
) -> tuple[list[str], list[np.ndarray], list[float]]:
    """Collect original source-camera axes and confidence in guide world space."""

    ordered_ids = request.reconstruction_plan.ordered_pool_image_ids
    index_by_id = {image_id: index for index, image_id in enumerate(ordered_ids)}
    confidence_map = as_numpy_array(
        reconstruction.world_points_conf,
        dtype=np.float32,
    )
    if confidence_map.ndim < 2 or confidence_map.shape[0] != len(ordered_ids):
        raise ValueError(
            "world_points_conf must contain one map per ordered pool image"
        )
    source_ids: list[str] = []
    source_poses: list[np.ndarray] = []
    confidence: list[float] = []
    for entry in request.context.image_pool:
        if entry.kind != "source":
            continue
        view_index = index_by_id.get(entry.image_id)
        if view_index is None:
            raise RuntimeError(
                f"source image is absent from geometry reconstruction: {entry.image_id}"
            )
        source_ids.append(entry.image_id)
        source_poses.append(
            np.linalg.inv(
                world_to_camera_matrix(reconstruction.extrinsic, view_index)
            ).astype(np.float64, copy=False)
        )
        values = confidence_map[view_index].reshape(-1)
        valid = values[np.isfinite(values) & (values > 1e-6)]
        confidence.append(float(np.mean(valid)) if valid.size else 0.0)
    if not source_poses:
        raise RuntimeError("geometry guide requires at least one source camera")
    return source_ids, source_poses, confidence


def _farthest_camera_pair(
    world_to_camera_matrices: Sequence[np.ndarray],
) -> tuple[int, int]:
    """Choose the selected-camera pair with the largest world-space baseline."""

    if len(world_to_camera_matrices) < 2:
        raise ValueError("camera-pair selection requires at least two cameras")
    centers = [
        np.linalg.inv(np.asarray(matrix, dtype=np.float64))[:3, 3]
        for matrix in world_to_camera_matrices
    ]
    return max(
        (
            (left, right)
            for left in range(len(centers) - 1)
            for right in range(left + 1, len(centers))
        ),
        key=lambda pair: float(np.linalg.norm(centers[pair[1]] - centers[pair[0]])),
    )


def _horizontal_baseline_axis(
    *,
    selected_camera_matrices: Sequence[np.ndarray],
    pair: tuple[int, int],
    world_y_down: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    """Return the pair baseline projected onto the world-horizontal plane."""

    centers = [
        np.linalg.inv(np.asarray(matrix, dtype=np.float64))[:3, 3]
        for matrix in selected_camera_matrices
    ]
    baseline = centers[pair[1]] - centers[pair[0]]
    baseline -= float(np.dot(baseline, world_y_down)) * world_y_down
    fallback_horizontal = np.asarray(fallback, dtype=np.float64)
    fallback_horizontal -= (
        float(np.dot(fallback_horizontal, world_y_down)) * world_y_down
    )
    if float(np.linalg.norm(fallback_horizontal)) <= 1e-8:
        fallback_horizontal = _orthogonal_axis(world_y_down)
    return _unit_vector(baseline, fallback_horizontal)


def _upright_camera_rotation(
    *,
    forward: np.ndarray,
    world_y_down: np.ndarray,
    fallback_right: np.ndarray,
) -> np.ndarray:
    """Build an OpenCV camera rotation whose image top points world-up."""

    forward = _unit_vector(forward, np.array([0.0, 0.0, 1.0]))
    camera_up = _project_onto_plane(-world_y_down, forward)
    if camera_up is None:
        fallback_up = np.cross(forward, fallback_right)
        camera_up = _unit_vector(fallback_up, -world_y_down)
    camera_y_down = -camera_up
    camera_right = _unit_vector(
        np.cross(camera_y_down, forward),
        fallback_right,
    )
    camera_y_down = _unit_vector(
        np.cross(forward, camera_right),
        camera_y_down,
    )
    return np.stack((camera_right, camera_y_down, forward), axis=1)


def _rotate_vector(vector: np.ndarray, axis: np.ndarray, radians: float) -> np.ndarray:
    """Rotate one vector around a unit axis with Rodrigues' formula."""

    axis = _unit_vector(axis, _orthogonal_axis(vector))
    vector = _unit_vector(vector, np.array([0.0, 1.0, 0.0]))
    cosine = math.cos(radians)
    sine = math.sin(radians)
    rotated = (
        vector * cosine
        + np.cross(axis, vector) * sine
        + axis * float(np.dot(axis, vector)) * (1.0 - cosine)
    )
    return _unit_vector(rotated, vector)


def _project_onto_plane(vector: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """Return a unit plane projection, or None at the vertical singularity."""

    projected = np.asarray(vector, dtype=np.float64) - (
        float(np.dot(vector, normal)) * np.asarray(normal, dtype=np.float64)
    )
    norm = float(np.linalg.norm(projected))
    return None if norm <= 1e-8 else projected / norm


def _orthogonal_axis(vector: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector orthogonal to one vector."""

    vector = _unit_vector(vector, np.array([0.0, 1.0, 0.0]))
    basis = np.eye(3, dtype=np.float64)
    candidate = basis[int(np.argmin(np.abs(basis @ vector)))]
    return _unit_vector(
        candidate - float(np.dot(candidate, vector)) * vector,
        np.array([1.0, 0.0, 0.0]),
    )


def _unit_vector(vector: object, fallback: object) -> np.ndarray:
    """Normalize one finite three-vector with a deterministic fallback."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if not math.isfinite(norm) or norm <= 1e-8:
        value = np.asarray(fallback, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(value))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("normalization requires a finite nonzero vector")
    return value / norm


def _vector_angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    """Return the stable unsigned angle between two vectors."""

    left = _unit_vector(left, np.array([0.0, 0.0, 1.0]))
    right = _unit_vector(right, left)
    sine = float(np.linalg.norm(np.cross(left, right)))
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    return math.degrees(math.atan2(sine, cosine))


def _trim_upper_height_band(
    vertices: np.ndarray,
    colors: np.ndarray,
    *,
    world_y_down: np.ndarray,
    trim_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Remove every point inside the scene's uppermost height band."""

    vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if vertices.shape[0] != colors.shape[0]:
        raise ValueError("vertices and colors must contain the same number of points")
    if not 0.0 <= trim_ratio < 1.0:
        raise ValueError("trim_ratio must be in [0, 1)")

    base_stats: dict[str, object] = {
        "trim_ratio": trim_ratio,
        "input_points": int(vertices.shape[0]),
        "removed_points": 0,
        "kept_points": int(vertices.shape[0]),
    }
    if vertices.shape[0] == 0:
        return vertices, colors, {**base_stats, "status": "skipped_empty"}
    if trim_ratio == 0.0:
        return vertices, colors, {**base_stats, "status": "disabled"}

    down = _unit_vector(world_y_down, np.array([0.0, 1.0, 0.0]))
    heights = vertices.astype(np.float64, copy=False) @ down
    upper_height = float(np.min(heights))
    lower_height = float(np.max(heights))
    height_span = lower_height - upper_height
    if not math.isfinite(height_span) or height_span <= 1e-8:
        return (
            vertices,
            colors,
            {
                **base_stats,
                "status": "skipped_degenerate_height",
                "upper_height": upper_height,
                "lower_height": lower_height,
                "height_span": height_span,
            },
        )

    cutoff = upper_height + trim_ratio * height_span
    keep_mask = heights > cutoff
    removed_points = int(np.count_nonzero(~keep_mask))
    return (
        vertices[keep_mask],
        colors[keep_mask],
        {
            **base_stats,
            "status": "applied",
            "world_y_down": down.tolist(),
            "upper_height": upper_height,
            "lower_height": lower_height,
            "height_span": height_span,
            "cutoff_height": cutoff,
            "removed_points": removed_points,
            "kept_points": int(np.count_nonzero(keep_mask)),
        },
    )


def _balanced_selected_vertices_and_colors(
    reconstruction: VGGTReconstructionLike,
    *,
    selected_indices: Sequence[int],
    config: VGGTGeometryGuideConfig,
    total_point_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Extract equal-budget selected views while retaining local provenance."""

    vertices, colors, view_indices, _, _, _, extraction = (
        _selected_search_and_dense_geometry(
            reconstruction,
            selected_indices=selected_indices,
            config=config,
            total_point_cap=total_point_cap,
        )
    )
    return vertices, colors, view_indices, extraction


def _selected_search_and_dense_geometry(
    reconstruction: VGGTReconstructionLike,
    *,
    selected_indices: Sequence[int],
    config: VGGTGeometryGuideConfig,
    total_point_cap: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, object],
]:
    """Extract bounded search points and dense final-render points in one pass."""

    if len(selected_indices) < 2:
        raise ValueError("geometry guidance requires at least two selected views")
    if total_point_cap < len(selected_indices):
        raise ValueError("total point cap must allow at least one point per view")
    per_view_cap = max(1, total_point_cap // len(selected_indices))
    filtered_views: list[
        tuple[np.ndarray, np.ndarray, dict[str, object], int, int]
    ] = []
    dense_vertex_parts: list[np.ndarray] = []
    dense_color_parts: list[np.ndarray] = []
    dense_view_parts: list[np.ndarray] = []
    for local_view_index, reconstruction_view_index in enumerate(selected_indices):
        vertices, colors, extraction = _extract_view_vertices_and_colors(
            reconstruction,
            view_index=reconstruction_view_index,
            config=config,
        )
        input_count = int(vertices.shape[0])
        vertices, colors = _apply_density_filter(
            vertices,
            colors,
            density_keep_ratio=config.density_keep_ratio,
            density_knn_k=config.density_knn_k,
        )
        density_output = int(vertices.shape[0])
        dense_vertex_parts.append(vertices)
        dense_color_parts.append(colors)
        dense_view_parts.append(
            np.full(vertices.shape[0], local_view_index, dtype=np.int32)
        )
        filtered_views.append(
            (vertices, colors, extraction, input_count, density_output)
        )

    equalized_point_count: int | None = None
    if config.equalize_search_points_per_view:
        equalized_point_count = min(
            per_view_cap,
            *(item[4] for item in filtered_views),
        )
        if equalized_point_count <= 0:
            raise RuntimeError(
                "cannot equalize excellent-point search inputs when a selected "
                "view has no usable points"
            )

    vertex_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    view_parts: list[np.ndarray] = []
    view_stats: list[dict[str, object]] = []
    for local_view_index, (
        vertices,
        colors,
        extraction,
        input_count,
        density_output,
    ) in enumerate(filtered_views):
        target_count = (
            equalized_point_count
            if equalized_point_count is not None
            else min(density_output, per_view_cap)
        )
        sampling_applied = density_output > target_count
        if sampling_applied:
            indices = np.linspace(
                0,
                density_output - 1,
                target_count,
                dtype=np.int64,
            )
            vertices = vertices[indices]
            colors = colors[indices]
        vertex_parts.append(vertices)
        color_parts.append(colors)
        view_parts.append(np.full(vertices.shape[0], local_view_index, dtype=np.int32))
        view_stats.append(
            {
                "local_view_index": local_view_index,
                "reconstruction_view_index": reconstruction_view_index,
                "extraction": extraction,
                "deterministic_cap": {
                    "input_points": density_output,
                    "output_points": int(vertices.shape[0]),
                    "maximum_points": per_view_cap,
                    "applied": sampling_applied,
                    "method": (
                        "deterministic_even_stride" if sampling_applied else None
                    ),
                },
                "density_filter_input_points": input_count,
                "density_filter_output_points": density_output,
                **(
                    {"equalized_search_points": equalized_point_count}
                    if equalized_point_count is not None
                    else {}
                ),
            }
        )
    vertices = np.concatenate(vertex_parts, axis=0)
    colors = np.concatenate(color_parts, axis=0)
    view_indices = np.concatenate(view_parts, axis=0)
    dense_vertices = np.concatenate(dense_vertex_parts, axis=0)
    dense_colors = np.concatenate(dense_color_parts, axis=0)
    dense_view_indices = np.concatenate(dense_view_parts, axis=0)
    if vertices.shape[0] == 0:
        raise RuntimeError("no finite selected point-cloud vertices to render")
    return (
        vertices,
        colors,
        view_indices,
        dense_vertices,
        dense_colors,
        dense_view_indices,
        {
            "policy": (
                "density filtering before exact equal per-view search sampling"
                if equalized_point_count is not None
                else "density filtering before equal per-view search budget"
            ),
            "num_selected_views": len(selected_indices),
            "total_point_cap": total_point_cap,
            "per_view_cap": per_view_cap,
            **(
                {"equalized_search_points_per_view": equalized_point_count}
                if equalized_point_count is not None
                else {}
            ),
            "num_points_after_density_filter": int(vertices.shape[0]),
            "views": view_stats,
            "final_render_geometry": {
                "policy": "restore_density_filtered_points_before_search_cap",
                "num_points_after_density_filter": int(dense_vertices.shape[0]),
            },
        },
    )


def _selected_camera_poses(
    reconstruction: VGGTReconstructionLike,
    *,
    selected_indices: Sequence[int],
) -> tuple[tuple[np.ndarray, ...], tuple[float, ...]]:
    """Return actual VGGT selected-view poses and confidence weights."""

    confidence_maps = as_numpy_array(
        reconstruction.world_points_conf,
        dtype=np.float32,
    )
    poses: list[np.ndarray] = []
    confidence: list[float] = []
    for view_index in selected_indices:
        if view_index < 0 or view_index >= confidence_maps.shape[0]:
            raise IndexError(f"selected view index out of range: {view_index}")
        poses.append(
            np.linalg.inv(
                world_to_camera_matrix(reconstruction.extrinsic, view_index)
            ).astype(np.float64, copy=False)
        )
        values = confidence_maps[view_index].reshape(-1)
        valid = values[np.isfinite(values) & (values > 1e-6)]
        confidence.append(float(np.mean(valid)) if valid.size else 0.0)
    return tuple(poses), tuple(confidence)


def _png_payload(image: Image.Image) -> bytes:
    """Encode one RGB geometry guide as deterministic PNG bytes."""

    output = BytesIO()
    image.convert("RGB").save(output, format="PNG")
    return output.getvalue()


def _selected_vertices_and_colors(
    reconstruction: VGGTReconstructionLike,
    *,
    selected_indices: Sequence[int],
    config: VGGTGeometryGuideConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Extract and merge selected per-view point subsets."""

    if not selected_indices:
        raise ValueError("selected_indices must not be empty")

    vertex_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    view_stats: list[dict[str, object]] = []
    for view_index in selected_indices:
        view_vertices, view_colors, stats = _extract_view_vertices_and_colors(
            reconstruction,
            view_index=view_index,
            config=config,
        )
        vertex_parts.append(view_vertices)
        color_parts.append(view_colors)
        view_stats.append({"view_index": view_index, **stats})

    if vertex_parts:
        vertices = np.concatenate(vertex_parts, axis=0)
        colors = np.concatenate(color_parts, axis=0)
    else:
        vertices = np.empty((0, 3), dtype=np.float32)
        colors = np.empty((0, 3), dtype=np.uint8)

    return (
        vertices,
        colors,
        {
            "num_selected_views": len(selected_indices),
            "num_points_before_density_filter": int(vertices.shape[0]),
            "views": view_stats,
        },
    )


def _extract_view_vertices_and_colors(
    reconstruction: VGGTReconstructionLike,
    *,
    view_index: int,
    config: VGGTGeometryGuideConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Extract confidence-filtered VGGT world points and RGB colors."""

    points_map = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence_map = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if points_map.ndim < 4 or points_map.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence_map.shape[0] != points_map.shape[0]:
        raise ValueError("world_points_conf view count does not match world_points")
    if view_index < 0 or view_index >= points_map.shape[0]:
        raise IndexError(f"selected view index out of range: {view_index}")

    colors_map = vggt_view_colors(reconstruction.image_tensor, view_index)
    view_points = points_map[view_index]
    view_confidence = confidence_map[view_index]
    if view_confidence.shape != view_points.shape[:-1]:
        raise ValueError(
            "world_points_conf shape must match world_points spatial shape"
        )
    if colors_map.shape[:2] != view_points.shape[:2]:
        raise ValueError("image_tensor spatial shape must match world_points")

    flat_points = view_points.reshape(-1, 3)
    flat_confidence = view_confidence.reshape(-1)
    flat_colors = colors_map.reshape(-1, 3)

    keep_mask = (
        np.isfinite(flat_points).all(axis=1)
        & np.isfinite(flat_confidence)
        & (flat_confidence > 1e-5)
    )
    valid_count = int(np.count_nonzero(keep_mask))
    confidence_threshold = 0.0
    if valid_count > 0 and config.confidence_percentile > 0.0:
        confidence_threshold = float(
            np.percentile(flat_confidence[keep_mask], config.confidence_percentile)
        )
        keep_mask &= flat_confidence >= confidence_threshold
    keep_mask &= background_keep_mask(
        flat_colors,
        mask_white_background=config.mask_white_background,
        mask_black_background=config.mask_black_background,
    )

    return (
        flat_points[keep_mask].astype(np.float32, copy=False),
        flat_colors[keep_mask].astype(np.uint8, copy=False),
        {
            "valid_points": valid_count,
            "confidence_threshold": confidence_threshold,
            "kept_points": int(np.count_nonzero(keep_mask)),
        },
    )


def _render_vertices_with_mid_camera(
    *,
    vertices: np.ndarray,
    colors: np.ndarray,
    vertices_before_density: int,
    world_to_camera: np.ndarray,
    key_object_markers: Sequence[Mapping[str, object]],
    config: VGGTGeometryGuideConfig,
) -> tuple[bytes, dict[str, object], GeometryGuideCamera]:
    """Render merged selected-view points as one PNG guide image."""

    vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if vertices.shape[0] != colors.shape[0]:
        raise ValueError("vertices and colors must contain the same number of points")
    if vertices.shape[0] == 0:
        raise RuntimeError("no finite selected point-cloud vertices to render")
    if not np.isfinite(vertices).all():
        raise ValueError("prepared point-cloud vertices must be finite")

    vertices_h = np.concatenate(
        [vertices, np.ones((vertices.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    camera_vertices = (vertices_h @ world_to_camera.T)[:, :3]

    fig = plt.figure(
        figsize=(config.figure_size, config.figure_size),
        facecolor="white",
    )
    ax = fig.add_axes(
        [0.0, 0.0, 1.0, 1.0],
        projection="3d",
        facecolor="white",
    )
    ax.computed_zorder = False
    ax.scatter(
        camera_vertices[:, 0],
        camera_vertices[:, 1],
        camera_vertices[:, 2],
        c=colors[:, :3] / 255.0,
        s=config.point_size,
        depthshade=False,
    )
    markers_by_name: dict[str, list[Mapping[str, object]]] = {}
    pending_labels: list[tuple[str, np.ndarray, np.ndarray]] = []
    for marker in key_object_markers:
        markers_by_name.setdefault(str(marker["object_name"]), []).append(marker)
    for object_name, object_markers in markers_by_name.items():
        marker_world_points = np.asarray(
            [marker["world_point"] for marker in object_markers],
            dtype=np.float32,
        ).reshape(-1, 3)
        marker_points_h = np.concatenate(
            [
                marker_world_points,
                np.ones((marker_world_points.shape[0], 1), dtype=np.float32),
            ],
            axis=1,
        )
        marker_camera_points = (marker_points_h @ world_to_camera.T)[:, :3]
        color_rgb = np.asarray(object_markers[0]["color_rgb"], dtype=np.float32) / 255.0
        ax.scatter(
            marker_camera_points[:, 0],
            marker_camera_points[:, 1],
            marker_camera_points[:, 2],
            c=np.ones((marker_camera_points.shape[0], 3), dtype=np.float32),
            s=max(72.0, config.point_size * 36.0),
            marker="o",
            depthshade=False,
            zorder=19,
        )
        ax.scatter(
            marker_camera_points[:, 0],
            marker_camera_points[:, 1],
            marker_camera_points[:, 2],
            c=np.repeat(color_rgb[None, :], marker_camera_points.shape[0], axis=0),
            s=max(42.0, config.point_size * 24.0),
            marker="o",
            edgecolors=(0.05, 0.05, 0.05),
            linewidths=0.6,
            depthshade=False,
            zorder=20,
        )
        label_index = int(
            np.argmax([float(marker["world_confidence"]) for marker in object_markers])
        )
        pending_labels.append(
            (object_name, marker_camera_points[label_index].copy(), color_rgb)
        )
    ax.view_init(elev=config.elev, azim=config.azim)
    ax.set_axis_off()
    ax.grid(False)

    plot_center, plot_half_extent = _set_equal_percentile_limits(
        ax,
        camera_vertices,
        low_percentile=config.range_low_percentile,
        high_percentile=config.range_high_percentile,
        range_scale=config.range_scale,
    )
    ax.set_box_aspect((1.0, 1.0, 1.0), zoom=config.axis_zoom)
    center_2d_x, center_2d_y, _ = proj3d.proj_transform(
        plot_center[0],
        plot_center[1],
        plot_center[2],
        ax.get_proj(),
    )
    for object_name, label_point, color_rgb in pending_labels:
        label_2d_x, label_2d_y, _ = proj3d.proj_transform(
            float(label_point[0]),
            float(label_point[1]),
            float(label_point[2]),
            ax.get_proj(),
        )
        horizontal_offset = 6.0 if label_2d_x <= center_2d_x else -6.0
        vertical_offset = 3.0 if label_2d_y <= center_2d_y else -3.0
        ax.annotate(
            object_name,
            xy=(label_2d_x, label_2d_y),
            xytext=(horizontal_offset, vertical_offset),
            textcoords="offset points",
            color=color_rgb,
            fontsize=8,
            fontweight="bold",
            horizontalalignment="left" if horizontal_offset > 0.0 else "right",
            verticalalignment="bottom" if vertical_offset > 0.0 else "top",
            annotation_clip=True,
            zorder=21,
        )
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    output = BytesIO()
    fig.savefig(output, format="png", bbox_inches="tight", pad_inches=0.0)
    payload = output.getvalue()
    with Image.open(BytesIO(payload)) as rendered_image:
        image_size = rendered_image.size
    render_camera = _geometry_guide_camera(
        axes=ax,
        world_to_camera=world_to_camera,
        plot_center=plot_center,
        plot_half_extent=plot_half_extent,
        image_size=image_size,
        config=config,
    )
    plt.close(fig)
    return (
        payload,
        {
            "num_points_before_density_filter": vertices_before_density,
            "num_points_rendered": int(vertices.shape[0]),
            "key_object_marker_count": len(key_object_markers),
            "key_object_label_count": len(pending_labels),
            "plot_center_average_camera": plot_center.tolist(),
            "plot_half_extent": plot_half_extent,
        },
        render_camera,
    )


def _geometry_guide_camera(
    *,
    axes: object,
    world_to_camera: np.ndarray,
    plot_center: np.ndarray,
    plot_half_extent: float,
    image_size: tuple[int, int],
    config: VGGTGeometryGuideConfig,
) -> GeometryGuideCamera:
    """Recover the OpenCV perspective camera represented by Matplotlib axes."""

    box_aspect = np.asarray(getattr(axes, "_box_aspect"), dtype=np.float64)
    if box_aspect.shape != (3,) or not np.isfinite(box_aspect).all():
        raise RuntimeError("Matplotlib box aspect is unavailable")
    if not np.allclose(box_aspect, box_aspect[0], rtol=1e-6, atol=1e-8):
        raise RuntimeError("geometry-guide camera requires an equal box aspect")
    plot_distance = float(getattr(axes, "_dist"))
    focal_length = float(getattr(axes, "_focal_length"))
    if (
        not math.isfinite(plot_distance)
        or plot_distance <= 0.0
        or not math.isfinite(focal_length)
        or focal_length <= 0.0
    ):
        raise RuntimeError("geometry-guide camera requires perspective projection")

    elev = math.radians(config.elev)
    azim = math.radians(config.azim)
    eye_direction = np.array(
        [
            math.cos(elev) * math.cos(azim),
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
        ],
        dtype=np.float64,
    )
    data_to_plot_scale = float(box_aspect[0]) / (2.0 * plot_half_extent)
    camera_distance = plot_distance * focal_length / data_to_plot_scale
    camera_position_average = (
        np.asarray(plot_center, dtype=np.float64) + camera_distance * eye_direction
    )
    average_camera_to_world = np.linalg.inv(
        np.asarray(world_to_camera, dtype=np.float64)
    )
    camera_position_world = (
        average_camera_to_world @ np.append(camera_position_average, 1.0)
    )[:3]
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = matplotlib_target_camera_rotation(
        world_to_camera=world_to_camera,
        elev_degrees=config.elev,
        azim_degrees=config.azim,
    )
    camera_to_world[:3, 3] = camera_position_world

    width, height = image_size
    view_bounds = np.asarray(getattr(axes, "viewLim").bounds, dtype=np.float64)
    if (
        view_bounds.shape != (4,)
        or not np.isfinite(view_bounds).all()
        or view_bounds[2] <= 0.0
        or view_bounds[3] <= 0.0
    ):
        raise RuntimeError("Matplotlib projected view limits are unavailable")
    view_x_min, view_y_min, view_width, view_height = view_bounds
    focal_x = width * focal_length / view_width
    focal_y = height * focal_length / view_height
    principal_x = -width * view_x_min / view_width
    principal_y = height * (view_y_min + view_height) / view_height
    intrinsic = np.array(
        [
            [focal_x, 0.0, principal_x],
            [0.0, focal_y, principal_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    horizontal_fov = math.degrees(2.0 * math.atan(width / (2.0 * focal_x)))
    vertical_fov = math.degrees(2.0 * math.atan(height / (2.0 * focal_y)))
    return GeometryGuideCamera(
        camera_to_world=_matrix_rows(camera_to_world),
        intrinsic=_matrix_rows(intrinsic),
        image_size=(width, height),
        horizontal_fov_degrees=horizontal_fov,
        vertical_fov_degrees=vertical_fov,
    )


def _matrix_rows(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """Convert one finite NumPy matrix to immutable Python rows."""

    value = np.asarray(matrix, dtype=np.float64)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("matrix must be finite and two-dimensional")
    return tuple(tuple(float(item) for item in row) for row in value)


def _apply_density_filter(
    vertices: np.ndarray,
    colors: np.ndarray,
    *,
    density_keep_ratio: float,
    density_knn_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the densest point fraction by local kNN distance."""

    if vertices.shape[0] <= 1 or density_keep_ratio >= 0.999999:
        return vertices, colors

    keep_count = max(1, int(math.ceil(vertices.shape[0] * density_keep_ratio)))
    if keep_count >= vertices.shape[0]:
        return vertices, colors

    k = min(max(2, int(density_knn_k) + 1), vertices.shape[0])
    tree = cKDTree(vertices)
    try:
        distances, _ = tree.query(vertices, k=k, workers=native_cpu_workers())
    except TypeError:
        distances, _ = tree.query(vertices, k=k)

    if k == 2:
        local_mean_distance = distances[:, 1].astype(np.float32, copy=False)
    else:
        local_mean_distance = np.mean(distances[:, 1:], axis=1).astype(
            np.float32,
            copy=False,
        )

    keep_indices = np.argpartition(local_mean_distance, keep_count - 1)[:keep_count]
    keep_mask = np.zeros((vertices.shape[0],), dtype=bool)
    keep_mask[keep_indices] = True
    return vertices[keep_mask], colors[keep_mask]


def _set_equal_percentile_limits(
    ax: object,
    vertices: np.ndarray,
    *,
    low_percentile: float,
    high_percentile: float,
    range_scale: float,
) -> tuple[np.ndarray, float]:
    """Set equal 3D axis ranges from robust point-cloud percentiles."""

    low = np.percentile(vertices, low_percentile, axis=0)
    high = np.percentile(vertices, high_percentile, axis=0)
    mid = (high + low) / 2.0
    max_range = (
        max(
            float(high[0] - low[0]),
            float(high[1] - low[1]),
            float(high[2] - low[2]),
            1e-6,
        )
        / 2.0
        * range_scale
    )
    ax.set_xlim(float(mid[0] - max_range), float(mid[0] + max_range))
    ax.set_ylim(float(mid[1] - max_range), float(mid[1] + max_range))
    ax.set_zlim(float(mid[2] - max_range), float(mid[2] + max_range))
    return mid.astype(np.float32, copy=False), max_range
