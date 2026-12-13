"""Build a source-only top-down XZ reference map for target-view planning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewSceneEvidenceConfig
from data.target_view.contracts.planner import SelectTargetViewCameraPose
from data.target_view.engine.coordinate_frame import (
    world_to_planner_direction,
    world_to_planner_position,
)
from data.target_view.engine.reconstruction import (
    as_numpy_array,
    extract_source_camera_geometries,
)
from data.target_view.engine.scene_evidence import (
    FrozenTargetViewScene,
    TargetViewSceneEvidencePreparer,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.async_cpu import run_cpu_bound
from data.utils.provider_telemetry import emit_runtime_event


@dataclass(frozen=True)
class XZPlannerMapConfig:
    """Control robust point selection, hull extraction, and map rasterization."""

    outer_trim_fraction: float = 0.01
    hull_sample_count: int = 8
    hull_grid_long_side: int = 512
    output_long_side: int = 1024
    confidence_percentile: float = 15.0
    maximum_close_radius: int = 64
    point_radius_pixels: int = 1
    viewport_padding_fraction: float = 0.03
    occlusion_enabled: bool = True
    occlusion_grid_long_side: int = 256
    occlusion_vertical_bin_count: int = 32
    occlusion_min_vertical_bins: int = 3
    occlusion_blocker_dilation_pixels: int = 1
    occlusion_angular_bin_count: int = 4096
    occlusion_camera_clearance_cells: float = 2.0
    occlusion_depth_margin_cells: float = 1.5

    def __post_init__(self) -> None:
        """Validate all map-rendering parameters."""

        if not 0.0 <= self.outer_trim_fraction < 0.5:
            raise ValueError("outer_trim_fraction must be in [0, 0.5)")
        if self.hull_sample_count < 3:
            raise ValueError("hull_sample_count must be at least three")
        if self.hull_grid_long_side < 64:
            raise ValueError("hull_grid_long_side must be at least 64")
        if self.output_long_side < 256:
            raise ValueError("output_long_side must be at least 256")
        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be in [0, 100]")
        if self.maximum_close_radius < 1:
            raise ValueError("maximum_close_radius must be positive")
        if not 0 <= self.point_radius_pixels <= 4:
            raise ValueError("point_radius_pixels must be between zero and four")
        if not 0.0 <= self.viewport_padding_fraction <= 0.25:
            raise ValueError("viewport_padding_fraction must be in [0, 0.25]")
        if type(self.occlusion_enabled) is not bool:
            raise TypeError("occlusion_enabled must be a boolean")
        if self.occlusion_grid_long_side < 64:
            raise ValueError("occlusion_grid_long_side must be at least 64")
        if self.occlusion_vertical_bin_count < 4:
            raise ValueError("occlusion_vertical_bin_count must be at least four")
        if (
            not 2
            <= self.occlusion_min_vertical_bins
            <= (self.occlusion_vertical_bin_count)
        ):
            raise ValueError(
                "occlusion_min_vertical_bins must be between two and "
                "occlusion_vertical_bin_count"
            )
        if not 0 <= self.occlusion_blocker_dilation_pixels <= 8:
            raise ValueError(
                "occlusion_blocker_dilation_pixels must be between zero and eight"
            )
        if self.occlusion_angular_bin_count < 360:
            raise ValueError("occlusion_angular_bin_count must be at least 360")
        if self.occlusion_camera_clearance_cells < 0.0:
            raise ValueError("occlusion_camera_clearance_cells must be non-negative")
        if self.occlusion_depth_margin_cells < 0.0:
            raise ValueError("occlusion_depth_margin_cells must be non-negative")

    def to_dict(self) -> dict[str, object]:
        """Return a portable map policy."""

        return {
            "outer_trim_fraction": self.outer_trim_fraction,
            "hull_sample_count": self.hull_sample_count,
            "hull_grid_long_side": self.hull_grid_long_side,
            "output_long_side": self.output_long_side,
            "confidence_percentile": self.confidence_percentile,
            "maximum_close_radius": self.maximum_close_radius,
            "point_radius_pixels": self.point_radius_pixels,
            "viewport_padding_fraction": self.viewport_padding_fraction,
            "occlusion_enabled": self.occlusion_enabled,
            "occlusion_grid_long_side": self.occlusion_grid_long_side,
            "occlusion_vertical_bin_count": self.occlusion_vertical_bin_count,
            "occlusion_min_vertical_bins": self.occlusion_min_vertical_bins,
            "occlusion_blocker_dilation_pixels": (
                self.occlusion_blocker_dilation_pixels
            ),
            "occlusion_angular_bin_count": self.occlusion_angular_bin_count,
            "occlusion_camera_clearance_cells": (self.occlusion_camera_clearance_cells),
            "occlusion_depth_margin_cells": self.occlusion_depth_margin_cells,
            "point_source": "source_views_only_from_frozen_vggt_reconstruction",
            "outer_trim_metric": "axis_normalized_robust_xz_radius",
            "hull_sampling": "uniform_closed_perimeter_arclength",
            "occlusion_vote_policy": (
                "black_only_outside_concave_hull_when_occluded_from_every_source_camera"
            ),
            "occlusion_camera_policy": (
                "source_cameras_only_bev_helper_cameras_do_not_vote"
            ),
        }


@dataclass(frozen=True)
class XZPlannerReferenceMap:
    """Persisted planner map and exact structured geometry shown in the image."""

    image_artifact: ArtifactRef
    manifest_artifact: ArtifactRef
    candidate_points_xz: tuple[tuple[float, float], ...]
    hull_bounds_xz: tuple[tuple[float, float], tuple[float, float]]
    cameras: tuple[XZPlannerCamera, ...]
    image_size: tuple[int, int]
    source_point_count: int
    retained_point_count: int
    hull_method: str

    def __post_init__(self) -> None:
        """Validate artifact and geometric result consistency."""

        if self.image_artifact.artifact_type != "image/png":
            raise ValueError("XZ planner map image must be a PNG artifact")
        if len(self.candidate_points_xz) < 3:
            raise ValueError("XZ planner map requires at least three hull samples")
        if not self.cameras:
            raise ValueError("XZ planner map requires at least one input camera")
        if any(not isinstance(camera, XZPlannerCamera) for camera in self.cameras):
            raise TypeError("XZ planner map cameras must be XZPlannerCamera values")
        if len({camera.image_id for camera in self.cameras}) != len(self.cameras):
            raise ValueError("XZ planner map camera image ids must be unique")
        if self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError("XZ planner map image size must be positive")
        if self.source_point_count <= 0 or self.retained_point_count <= 0:
            raise ValueError("XZ planner map point counts must be positive")
        if self.retained_point_count > self.source_point_count:
            raise ValueError("retained point count exceeds source point count")

    def to_dict(self) -> dict[str, object]:
        """Return planner-visible map metadata without embedding image bytes."""

        return {
            "schema_version": "target_view/xz_planner_map_ref/v1",
            "image_artifact": self.image_artifact.to_dict(),
            "manifest_artifact": self.manifest_artifact.to_dict(),
            "candidate_points_xz": [
                {"id": f"H{index}", "x": point[0], "z": point[1]}
                for index, point in enumerate(self.candidate_points_xz, start=1)
            ],
            "hull_bounds_xz": {
                "min": {
                    "x": self.hull_bounds_xz[0][0],
                    "z": self.hull_bounds_xz[0][1],
                },
                "max": {
                    "x": self.hull_bounds_xz[1][0],
                    "z": self.hull_bounds_xz[1][1],
                },
            },
            "cameras": [camera.to_dict() for camera in self.cameras],
            "image_size": list(self.image_size),
            "source_point_count": self.source_point_count,
            "retained_point_count": self.retained_point_count,
            "hull_method": self.hull_method,
        }


@dataclass(frozen=True)
class XZPlannerCamera:
    """One full input-camera pose projected onto the XZ review map."""

    image_id: str
    position_xyz: tuple[float, float, float]
    forward_xyz: tuple[float, float, float]

    def __post_init__(self) -> None:
        """Validate one finite full camera pose and normalize its direction."""

        if not isinstance(self.image_id, str) or not self.image_id:
            raise ValueError("XZ planner camera image_id must be non-empty")
        position = _finite_xyz_tuple(self.position_xyz, "position_xyz")
        forward = np.asarray(
            _finite_xyz_tuple(self.forward_xyz, "forward_xyz"),
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(forward))
        if norm <= 1e-8:
            raise ValueError("forward_xyz must not be the zero vector")
        normalized_forward = forward / norm
        object.__setattr__(self, "position_xyz", position)
        object.__setattr__(
            self,
            "forward_xyz",
            tuple(float(value) for value in normalized_forward),
        )

    @property
    def position_xz(self) -> tuple[float, float]:
        """Return the position projected onto the XZ map."""

        return self.position_xyz[0], self.position_xyz[2]

    @property
    def forward_xz(self) -> tuple[float, float]:
        """Return a unit horizontal projection for drawing the map arrow."""

        projected = np.asarray(
            (self.forward_xyz[0], self.forward_xyz[2]),
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(projected))
        if norm <= 1e-8:
            return 0.0, 0.0
        projected /= norm
        return float(projected[0]), float(projected[1])

    def to_dict(self) -> dict[str, object]:
        """Return the role-neutral full camera packet shown to the planner."""

        return {
            "image_id": self.image_id,
            "position_xyz": _xyz_payload(self.position_xyz),
            "forward_xyz": _xyz_payload(self.forward_xyz),
        }


@dataclass(frozen=True)
class XZPlannerMapScene(FrozenTargetViewScene):
    """Frozen target-view scene augmented with one source-only XZ map."""

    planner_reference_map: XZPlannerReferenceMap | None = None

    def __post_init__(self) -> None:
        """Validate the inherited scene and require the planner map."""

        super().__post_init__()
        if not isinstance(self.planner_reference_map, XZPlannerReferenceMap):
            raise TypeError("planner_reference_map must be XZPlannerReferenceMap")


@dataclass(frozen=True)
class XZPlannerMapRenderer:
    """Render one source-view-only VGGT map and persist exact geometry metadata."""

    artifact_store: LocalArtifactStore
    config: XZPlannerMapConfig = field(default_factory=XZPlannerMapConfig)
    name: str = "target_view_xz_planner_map_renderer"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate renderer dependencies."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.config, XZPlannerMapConfig):
            raise TypeError("config must be XZPlannerMapConfig")

    def build_config(self) -> dict[str, object]:
        """Return the complete deterministic map identity."""

        return {
            "config": self.config.to_dict(),
            "render_axes": {"horizontal": "+X", "vertical": "+Z_up"},
            "viewport": "concave_hull_and_all_input_camera_axis_aligned_xz_bounds",
            "camera_marker_policy": (
                "source_and_accepted_bev_helper_cameras_share_blue_marker_style"
            ),
            "key_object_policy": "all_complete_source_or_helper_anchors",
        }

    def render(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
    ) -> XZPlannerReferenceMap:
        """Render and persist one annotated XZ map for the given frozen scene."""

        render_started = time.perf_counter()
        source_count = len(scene.evidence.source_image_ids)
        points_world, colors, confidence = _source_view_points(
            scene,
            source_count=source_count,
        )
        points_world, colors, confidence_threshold = _filter_source_points(
            points_world,
            colors,
            confidence,
            confidence_percentile=self.config.confidence_percentile,
        )
        points_planner = _world_to_planner_points(
            points_world,
            scene.evidence.coordinate_frame,
        )
        cameras = _all_input_camera_poses(scene)
        points_prepared_at = time.perf_counter()
        source_point_count = int(points_planner.shape[0])
        points_planner, colors, outer_cutoff = _trim_outer_xz_points(
            points_planner,
            colors,
            trim_fraction=self.config.outer_trim_fraction,
        )
        outer_trimmed_at = time.perf_counter()
        hull, hull_method, hull_grid_size, close_radius = _concave_hull_xz(
            points_planner[:, (0, 2)],
            grid_long_side=self.config.hull_grid_long_side,
            maximum_close_radius=self.config.maximum_close_radius,
        )
        candidate_points = _sample_closed_perimeter(
            hull,
            count=self.config.hull_sample_count,
        )
        hull_prepared_at = time.perf_counter()
        image, rendering, raster_runtime = _render_xz_map(
            points_planner,
            colors,
            hull,
            candidate_points,
            scene,
            cameras=cameras,
            source_camera_count=source_count,
            output_long_side=self.config.output_long_side,
            point_radius_pixels=self.config.point_radius_pixels,
            viewport_padding_fraction=self.config.viewport_padding_fraction,
            occlusion_config=self.config,
        )
        rasterized_at = time.perf_counter()
        emit_runtime_event(
            "target_view_xz_planner_map_rendered",
            record_id=record.record_id,
            source_point_count=source_point_count,
            retained_point_count=int(points_planner.shape[0]),
            point_filter_frame_and_cameras_seconds=round(
                points_prepared_at - render_started,
                6,
            ),
            outer_trim_seconds=round(outer_trimmed_at - points_prepared_at, 6),
            concave_hull_and_samples_seconds=round(
                hull_prepared_at - outer_trimmed_at,
                6,
            ),
            raster_occlusion_and_annotations_seconds=round(
                rasterized_at - hull_prepared_at,
                6,
            ),
            total_before_persistence_seconds=round(
                rasterized_at - render_started,
                6,
            ),
            raster_runtime=raster_runtime,
        )
        metadata = {
            "component": self.name,
            "version": self.version,
            "record_id": record.record_id,
            "reconstruction_id": scene.evidence.reconstruction_id,
            "coordinate_frame_id": scene.evidence.coordinate_frame.frame_id,
            "point_source": "source_views_only",
        }
        scoped = self.artifact_store.scoped(record.id)
        image_artifact = scoped.put_pil_image(
            "target-view-xz-planner-map",
            image,
            metadata=metadata,
        )
        hull_min = np.min(hull, axis=0)
        hull_max = np.max(hull, axis=0)
        manifest = {
            "schema_version": "target_view/xz_planner_map/v1",
            **metadata,
            "config": self.config.to_dict(),
            "source_image_ids": list(scene.evidence.source_image_ids),
            "helper_image_ids_excluded_from_pointcloud": list(
                scene.evidence.accepted_bev_helper_ids
            ),
            "camera_image_ids": [camera.image_id for camera in cameras],
            "source_point_count_after_confidence_filter": source_point_count,
            "retained_point_count_after_outer_trim": int(points_planner.shape[0]),
            "confidence_threshold": confidence_threshold,
            "outer_radius_cutoff": outer_cutoff,
            "hull_method": hull_method,
            "hull_grid_size": list(hull_grid_size),
            "hull_close_radius_pixels": close_radius,
            "hull_vertices_xz": [_xz_payload(point) for point in hull],
            "hull_candidate_points": [
                {"id": f"H{index}", **_xz_payload(point)}
                for index, point in enumerate(candidate_points, start=1)
            ],
            "hull_bounds_xz": {
                "min": _xz_payload(hull_min),
                "max": _xz_payload(hull_max),
            },
            "rendering": rendering,
            "image_artifact": image_artifact.to_dict(),
        }
        manifest_artifact = scoped.put_json(
            "target-view-xz-planner-map-manifest",
            manifest,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "target-view-xz-planner-map+json"
            ),
            metadata=metadata,
        )
        return XZPlannerReferenceMap(
            image_artifact=image_artifact,
            manifest_artifact=manifest_artifact,
            candidate_points_xz=tuple(
                (round(float(point[0]), 6), round(float(point[1]), 6))
                for point in candidate_points
            ),
            hull_bounds_xz=(
                (round(float(hull_min[0]), 6), round(float(hull_min[1]), 6)),
                (round(float(hull_max[0]), 6), round(float(hull_max[1]), 6)),
            ),
            cameras=cameras,
            image_size=image.size,
            source_point_count=source_point_count,
            retained_point_count=int(points_planner.shape[0]),
            hull_method=hull_method,
        )


@dataclass(frozen=True)
class XZPlannerSelectionRenderer:
    """Persist GPT-selected camera poses over the source-only XZ planner map."""

    artifact_store: LocalArtifactStore
    viewport_padding_fraction: float = 0.03
    name: str = "target_view_xz_planner_selection_renderer"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate the review-only renderer configuration."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not 0.0 <= self.viewport_padding_fraction <= 0.25:
            raise ValueError("viewport_padding_fraction must be in [0, 0.25]")

    def build_config(self) -> dict[str, object]:
        """Return the deterministic selection-overlay policy."""

        return {
            "viewport_padding_fraction": self.viewport_padding_fraction,
            "outside_viewport_policy": "expand_canvas_and_preserve_base_map",
            "persistence": "png_plus_json_per_valid_camera_selection",
            "feedback_to_planner": False,
        }

    def render(
        self,
        record: ProcessedRecord,
        planner_map: XZPlannerReferenceMap,
        action: SelectTargetViewCameraPose,
        *,
        selection_index: int,
    ) -> tuple[ArtifactRef, ArtifactRef]:
        """Draw and persist one valid GPT camera selection for human review."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        if not isinstance(planner_map, XZPlannerReferenceMap):
            raise TypeError("planner_map must be XZPlannerReferenceMap")
        if not isinstance(action, SelectTargetViewCameraPose):
            raise TypeError("action must be SelectTargetViewCameraPose")
        if type(selection_index) is not int or selection_index <= 0:
            raise ValueError("selection_index must be a positive integer")

        base_image_path = self.artifact_store.path_for(planner_map.image_artifact)
        base_manifest_path = self.artifact_store.path_for(planner_map.manifest_artifact)
        with Image.open(base_image_path) as opened:
            base_image = opened.convert("RGB")
        base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(base_manifest, Mapping):
            raise TypeError("XZ planner map manifest must contain a JSON object")
        rendering = base_manifest.get("rendering")
        if not isinstance(rendering, Mapping):
            raise TypeError("XZ planner map manifest requires rendering metadata")
        viewport = rendering.get("viewport_xz")
        if not isinstance(viewport, Mapping):
            raise TypeError("XZ planner map rendering requires viewport_xz")
        old_minimum = _xz_from_payload(viewport.get("min"), "viewport_xz.min")
        old_maximum = _xz_from_payload(viewport.get("max"), "viewport_xz.max")

        position = np.asarray(
            (action.pose.position[0], action.pose.position[2]),
            dtype=np.float64,
        )
        forward = np.asarray(
            (action.pose.forward[0], action.pose.forward[2]),
            dtype=np.float64,
        )
        forward_norm = float(np.linalg.norm(forward))
        if forward_norm <= 1e-8:
            raise ValueError("selected camera horizontal forward vector is zero")
        forward /= forward_norm
        old_extent = old_maximum - old_minimum
        arrow_length = 0.10 * float(np.max(old_extent))
        arrow_target = position + arrow_length * forward
        image, minimum, maximum, viewport_expanded = _expand_overlay_viewport(
            base_image,
            old_minimum,
            old_maximum,
            extra_points=np.stack((position, arrow_target), axis=0),
            padding_fraction=self.viewport_padding_fraction,
        )
        width, height = image.size
        draw = ImageDraw.Draw(image)
        start = _xz_to_pixel(
            position,
            minimum,
            maximum,
            width,
            height,
            clip=False,
        )
        end = _xz_to_pixel(
            arrow_target,
            minimum,
            maximum,
            width,
            height,
            clip=False,
        )
        selection_color = (173, 20, 168)
        draw.line((start, end), fill=selection_color, width=6)
        _draw_arrow_head(draw, start, end, fill=selection_color)
        _draw_marker(
            draw,
            start,
            radius=8,
            fill=selection_color,
            outline=(55, 0, 65),
        )
        _draw_label(
            draw,
            (start[0] + 10, start[1] - 24),
            (f"GPT P{selection_index} ({position[0]:+.3f},{position[1]:+.3f})"),
            font=_map_font(max(12, int(round(max(width, height) / 80)))),
            image_size=(width, height),
            fill=(105, 0, 120),
        )

        artifact_name = f"target-view-xz-planner-selection-{selection_index:04d}"
        metadata = {
            "component": self.name,
            "version": self.version,
            "record_id": record.record_id,
            "selection_index": selection_index,
            "coordinate_frame_id": action.pose.coordinate_frame_id,
            "review_only": True,
        }
        scoped = self.artifact_store.scoped(record.id)
        image_artifact = scoped.put_pil_image(
            artifact_name,
            image,
            metadata=metadata,
        )
        manifest = {
            "schema_version": "target_view/xz_planner_selection/v1",
            **metadata,
            "base_planner_map_artifact": planner_map.image_artifact.to_dict(),
            "selected_camera_position_xyz": _xyz_payload(action.pose.position),
            "selected_camera_forward_xyz": _xyz_payload(action.pose.forward),
            "selected_camera_position_xz": _xz_payload(position),
            "selected_camera_forward_xz": _xz_payload(forward),
            "reason_summary": action.reason_summary,
            "base_viewport_xz": {
                "min": _xz_payload(old_minimum),
                "max": _xz_payload(old_maximum),
            },
            "rendered_viewport_xz": {
                "min": _xz_payload(minimum),
                "max": _xz_payload(maximum),
            },
            "viewport_expanded": viewport_expanded,
            "image_artifact": image_artifact.to_dict(),
        }
        manifest_artifact = scoped.put_json(
            f"{artifact_name}-manifest",
            manifest,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "target-view-xz-planner-selection+json"
            ),
            metadata=metadata,
        )
        return image_artifact, manifest_artifact


@dataclass(frozen=True)
class XZPlannerMapScenePreparer:
    """Decorate the production scene preparer with the planner reference map."""

    base: TargetViewSceneEvidencePreparer
    map_renderer: XZPlannerMapRenderer
    name: str = "target_view_xz_planner_map_scene_preparer"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Require the decorator and base preparer to share one artifact store."""

        if not isinstance(self.base, TargetViewSceneEvidencePreparer):
            raise TypeError("base must be TargetViewSceneEvidencePreparer")
        if not isinstance(self.map_renderer, XZPlannerMapRenderer):
            raise TypeError("map_renderer must be XZPlannerMapRenderer")
        if self.base.artifact_store is not self.map_renderer.artifact_store:
            raise ValueError("base preparer and map renderer must share artifact_store")

    @property
    def artifact_store(self) -> LocalArtifactStore:
        """Expose the shared artifact store for engine lifecycle validation."""

        return self.base.artifact_store

    @property
    def config(self) -> TargetViewSceneEvidenceConfig:
        """Expose the production scene-evidence config unchanged."""

        return self.base.config

    @property
    def key_object_selector(self) -> object:
        """Expose the production selector for engine config validation."""

        return self.base.key_object_selector

    @property
    def reconstructor(self) -> object:
        """Expose the shared reconstruction provider for assembly inspection."""

        return self.base.reconstructor

    def build_config(self) -> dict[str, object]:
        """Return the decorated preparer identity."""

        return {
            "base": self.base.build_config(),
            "map_renderer": self.map_renderer.build_config(),
            "planner_camera_override": (
                "all_source_and_accepted_bev_helper_input_cameras_role_neutral"
            ),
        }

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> XZPlannerMapScene:
        """Build production evidence, then add the source-only planner map."""

        scene = await self.base.prepare(record, manifest, bev_trajectory)
        planner_map = await run_cpu_bound(
            self.map_renderer.render,
            record,
            scene,
            task_name="target_view.render_xz_planner_map",
        )
        return XZPlannerMapScene(
            evidence=scene.evidence,
            key_object_selection=scene.key_object_selection,
            scene_images=scene.scene_images,
            reconstruction=scene.reconstruction,
            scene_points=scene.scene_points,
            scene_colors=scene.scene_colors,
            scene_confidence=scene.scene_confidence,
            reconstruction_bundle_artifact=scene.reconstruction_bundle_artifact,
            planner_reference_map=planner_map,
        )


def _source_view_points(
    scene: FrozenTargetViewScene,
    *,
    source_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract only source-view point pixels from the frozen reconstruction."""

    points = as_numpy_array(scene.reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(
        scene.reconstruction.world_points_conf,
        dtype=np.float32,
    )
    images = as_numpy_array(scene.reconstruction.image_tensor)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != points.shape[:3]:
        raise ValueError("world_points_conf must match world_points pixels")
    if images.ndim != 4:
        raise ValueError("image_tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    if images.shape != points.shape:
        raise ValueError("image_tensor must match world_points pixels")
    if source_count <= 0 or source_count > points.shape[0]:
        raise ValueError("source_count must select a non-empty reconstruction prefix")
    source_images = images[:source_count].astype(np.float32, copy=False)
    if source_images.size and float(np.nanmax(source_images)) <= 1.5:
        source_images = source_images * 255.0
    return (
        points[:source_count].reshape(-1, 3),
        np.clip(source_images, 0.0, 255.0).astype(np.uint8).reshape(-1, 3),
        confidence[:source_count].reshape(-1),
    )


def _filter_source_points(
    points: np.ndarray,
    colors: np.ndarray,
    confidence: np.ndarray,
    *,
    confidence_percentile: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply confidence and white-background filtering without helper points."""

    finite = (
        np.isfinite(points).all(axis=1) & np.isfinite(confidence) & (confidence > 1e-5)
    )
    if not np.any(finite):
        raise ValueError("source views contain no finite confident VGGT points")
    threshold = (
        float(np.percentile(confidence[finite], confidence_percentile))
        if confidence_percentile > 0.0
        else 0.0
    )
    keep = finite & (confidence >= threshold)
    keep &= ~((colors > 240).all(axis=1))
    if int(np.count_nonzero(keep)) < 32:
        raise ValueError("source-view filtering retained fewer than 32 points")
    return points[keep], colors[keep], threshold


def _world_to_planner_points(points: np.ndarray, frame: object) -> np.ndarray:
    """Transform world-space points into normalized planner coordinates."""

    origin = np.asarray(getattr(frame, "origin_world"), dtype=np.float64)
    basis = np.asarray(getattr(frame, "basis_columns_world"), dtype=np.float64)
    scale = float(getattr(frame, "scene_scale"))
    transformed = (np.asarray(points, dtype=np.float64) - origin) @ basis / scale
    return transformed.astype(np.float32)


def _all_input_camera_poses(
    scene: FrozenTargetViewScene,
) -> tuple[XZPlannerCamera, ...]:
    """Project source and accepted-helper cameras into one role-neutral XZ list."""

    image_ids = tuple(image.image_id for image in scene.scene_images)
    camera_geometries = extract_source_camera_geometries(
        scene.reconstruction,
        source_image_ids=image_ids,
    )
    if len(camera_geometries) != len(scene.scene_images):
        raise ValueError("camera geometry count must match all scene images")
    coordinate_frame = scene.evidence.coordinate_frame
    cameras: list[XZPlannerCamera] = []
    for image, camera in zip(
        scene.scene_images,
        camera_geometries,
        strict=True,
    ):
        if camera.source_view_index != image.reconstruction_view_index:
            raise ValueError("camera view index must match frozen scene image order")
        planner_position = world_to_planner_position(
            camera.center,
            coordinate_frame,
        )
        planner_forward = world_to_planner_direction(
            camera.forward,
            coordinate_frame,
        )
        cameras.append(
            XZPlannerCamera(
                image_id=image.image_id,
                position_xyz=planner_position,
                forward_xyz=planner_forward,
            )
        )
    return tuple(cameras)


def _trim_outer_xz_points(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    trim_fraction: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Remove exactly the outer fraction under a robust axis-normalized radius."""

    xz = points[:, (0, 2)].astype(np.float64)
    center = np.median(xz, axis=0)
    spread = np.percentile(np.abs(xz - center), 90.0, axis=0)
    positive = spread[spread > 1e-8]
    fallback = float(np.median(positive)) if positive.size else 1.0
    spread = np.where(spread > 1e-8, spread, fallback)
    radius = np.linalg.norm((xz - center) / spread, axis=1)
    keep_count = max(32, int(math.floor(points.shape[0] * (1.0 - trim_fraction))))
    keep_count = min(points.shape[0], keep_count)
    order = np.argsort(radius, kind="stable")[:keep_count]
    cutoff = float(radius[order[-1]])
    return points[order], colors[order], cutoff


def _concave_hull_xz(
    points_xz: np.ndarray,
    *,
    grid_long_side: int,
    maximum_close_radius: int,
) -> tuple[np.ndarray, str, tuple[int, int], int]:
    """Approximate a concave hull through a metric occupancy contour."""

    minimum = np.min(points_xz, axis=0)
    maximum = np.max(points_xz, axis=0)
    extent = maximum - minimum
    if np.any(extent <= 1e-8):
        raise ValueError("source-view XZ points are degenerate")
    if extent[0] >= extent[1]:
        width = grid_long_side
        height = max(32, int(round(grid_long_side * extent[1] / extent[0])))
    else:
        height = grid_long_side
        width = max(32, int(round(grid_long_side * extent[0] / extent[1])))
    pixels = _xz_to_pixels(points_xz, minimum, maximum, width, height)
    occupancy = np.zeros((height, width), dtype=np.uint8)
    occupancy[pixels[:, 1], pixels[:, 0]] = 255
    occupancy = cv2.dilate(
        occupancy,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    radii = tuple(
        radius
        for radius in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
        if radius <= maximum_close_radius
    )
    selected_contour: np.ndarray | None = None
    selected_radius = radii[-1] if radii else 1
    for radius in radii or (1,):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * radius + 1, 2 * radius + 1),
        )
        closed = cv2.morphologyEx(occupancy, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_NONE,
        )
        contours = [contour for contour in contours if contour.shape[0] >= 3]
        if len(contours) == 1:
            selected_contour = contours[0][:, 0, :]
            selected_radius = radius
            break
    method = "occupancy_morphological_concave_hull"
    if selected_contour is None:
        selected_contour = cv2.convexHull(pixels.astype(np.int32))[:, 0, :]
        method = "convex_fallback_after_disconnected_occupancy"
    epsilon = max(0.75, 0.001 * cv2.arcLength(selected_contour, True))
    simplified = cv2.approxPolyDP(
        selected_contour.astype(np.float32),
        epsilon,
        True,
    )[:, 0, :]
    if simplified.shape[0] < 3:
        simplified = selected_contour
    hull = _pixels_to_xz(simplified, minimum, maximum, width, height)
    return hull, method, (width, height), selected_radius


def _sample_closed_perimeter(points: np.ndarray, *, count: int) -> np.ndarray:
    """Sample a closed polygon at uniform perimeter arc-length intervals."""

    polygon = np.asarray(points, dtype=np.float64)
    following = np.roll(polygon, -1, axis=0)
    lengths = np.linalg.norm(following - polygon, axis=1)
    valid = lengths > 1e-10
    polygon = polygon[valid]
    following = following[valid]
    lengths = lengths[valid]
    perimeter = float(np.sum(lengths))
    if polygon.shape[0] < 3 or perimeter <= 1e-8:
        raise ValueError("concave hull has no usable perimeter")
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    samples: list[np.ndarray] = []
    for target in np.linspace(0.0, perimeter, count, endpoint=False):
        segment = min(
            int(np.searchsorted(cumulative, target, side="right") - 1), len(lengths) - 1
        )
        fraction = (target - cumulative[segment]) / lengths[segment]
        samples.append(
            polygon[segment] + fraction * (following[segment] - polygon[segment])
        )
    return np.asarray(samples, dtype=np.float32)


def _render_xz_map(
    points: np.ndarray,
    colors: np.ndarray,
    hull: np.ndarray,
    candidate_points: np.ndarray,
    scene: FrozenTargetViewScene,
    *,
    cameras: tuple[XZPlannerCamera, ...],
    source_camera_count: int,
    output_long_side: int,
    point_radius_pixels: int,
    viewport_padding_fraction: float,
    occlusion_config: XZPlannerMapConfig,
) -> tuple[Image.Image, dict[str, object], dict[str, float]]:
    """Render source points, visibility constraints, and input cameras."""

    if source_camera_count <= 0 or source_camera_count > len(cameras):
        raise ValueError("source_camera_count must select a non-empty camera prefix")
    render_started = time.perf_counter()

    camera_positions = np.asarray(
        [camera.position_xz for camera in cameras],
        dtype=np.float64,
    ).reshape(-1, 2)
    minimum, maximum, viewport_padding = _render_viewport_bounds(
        hull,
        camera_positions,
        padding_fraction=viewport_padding_fraction,
    )
    extent = maximum - minimum
    if extent[0] >= extent[1]:
        width = output_long_side
        height = max(64, int(round(output_long_side * extent[1] / extent[0])))
    else:
        height = output_long_side
        width = max(64, int(round(output_long_side * extent[0] / extent[1])))
    xz = points[:, (0, 2)]
    inside = (
        (xz[:, 0] >= minimum[0])
        & (xz[:, 0] <= maximum[0])
        & (xz[:, 1] >= minimum[1])
        & (xz[:, 1] <= maximum[1])
    )
    point_pixels = _xz_to_pixels(xz[inside], minimum, maximum, width, height)
    point_y = points[inside, 1]
    point_colors = colors[inside]
    linear = point_pixels[:, 1].astype(np.int64) * width + point_pixels[:, 0]
    minimum_y = np.full(width * height, np.inf, dtype=point_y.dtype)
    np.minimum.at(minimum_y, linear, point_y)
    nearest = point_y == minimum_y[linear]
    point_indices = np.arange(point_y.shape[0], dtype=np.int64)
    first_nearest = np.full(width * height, point_y.shape[0], dtype=np.int64)
    np.minimum.at(first_nearest, linear[nearest], point_indices[nearest])
    visible = first_nearest[first_nearest < point_y.shape[0]]
    raster = np.full((height, width, 3), 255, dtype=np.uint8)
    raster[
        point_pixels[visible, 1],
        point_pixels[visible, 0],
    ] = point_colors[visible]
    occupied = np.zeros((height, width), dtype=bool)
    occupied[
        point_pixels[visible, 1],
        point_pixels[visible, 0],
    ] = True
    raster, occupied = _splat_raster_points(
        raster,
        occupied,
        radius=point_radius_pixels,
    )
    points_rasterized_at = time.perf_counter()
    forbidden_mask, occlusion = _all_source_camera_occlusion_mask(
        points,
        hull,
        cameras[:source_camera_count],
        minimum=minimum,
        maximum=maximum,
        output_width=width,
        output_height=height,
        config=occlusion_config,
    )
    raster[forbidden_mask] = 0
    occlusion_rasterized_at = time.perf_counter()
    image = Image.fromarray(raster, mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _map_font(max(12, int(round(output_long_side / 80))))
    small_font = _map_font(max(10, int(round(output_long_side / 96))))
    hull_pixels = _xz_to_pixels(hull, minimum, maximum, width, height)
    draw.line(
        [tuple(pixel) for pixel in hull_pixels] + [tuple(hull_pixels[0])],
        fill=(0, 150, 136),
        width=max(2, output_long_side // 340),
    )
    centroid = np.mean(candidate_points, axis=0)
    for index, point in enumerate(candidate_points, start=1):
        pixel = _xz_to_pixel(point, minimum, maximum, width, height, clip=True)
        _draw_marker(draw, pixel, radius=5, fill=(255, 193, 7), outline=(20, 20, 20))
        direction = centroid - point
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-8 else np.array([1.0, 1.0])
        label_at = (
            pixel[0] + int(round(direction[0] * 10.0)),
            pixel[1] - int(round(direction[1] * 10.0)),
        )
        _draw_label(
            draw,
            label_at,
            f"H{index} ({point[0]:+.3f},{point[1]:+.3f})",
            font=small_font,
            image_size=(width, height),
            fill=(92, 62, 0),
        )
    objects: list[dict[str, object]] = []
    for anchor in scene.evidence.object_anchors:
        if anchor.status != "complete" or anchor.planner_position is None:
            continue
        xz_position = np.asarray(
            (anchor.planner_position[0], anchor.planner_position[2]),
            dtype=np.float64,
        )
        pixel, clipped = _project_annotation(
            xz_position,
            minimum,
            maximum,
            width,
            height,
        )
        _draw_marker(draw, pixel, radius=5, fill=(229, 57, 53), outline=(70, 0, 0))
        label = (
            f"O:{anchor.key_object.object_name} "
            f"({xz_position[0]:+.3f},{xz_position[1]:+.3f})"
        )
        _draw_label(
            draw,
            (pixel[0] + 7, pixel[1] + 7),
            label,
            font=small_font,
            image_size=(width, height),
            fill=(145, 0, 0),
        )
        objects.append(
            {
                "object_id": anchor.key_object.object_id,
                "object_name": anchor.key_object.object_name,
                "image_id": anchor.key_object.image_id,
                "position_xz": _xz_payload(xz_position),
                "marker_edge_clamped": clipped,
            }
        )
    rendered_cameras: list[dict[str, object]] = []
    hull_extent = np.max(hull, axis=0) - np.min(hull, axis=0)
    arrow_length = 0.10 * float(max(hull_extent))
    for camera in cameras:
        position = np.asarray(camera.position_xz, dtype=np.float64)
        forward = np.asarray(camera.forward_xz, dtype=np.float64)
        pixel, clipped = _project_annotation(
            position,
            minimum,
            maximum,
            width,
            height,
        )
        target = position + arrow_length * forward
        target_pixel = _xz_to_pixel(
            target,
            minimum,
            maximum,
            width,
            height,
            clip=True,
        )
        draw.line((pixel, target_pixel), fill=(25, 118, 210), width=4)
        _draw_arrow_head(draw, pixel, target_pixel, fill=(25, 118, 210))
        _draw_marker(draw, pixel, radius=5, fill=(25, 118, 210), outline=(0, 35, 90))
        _draw_label(
            draw,
            (pixel[0] + 7, pixel[1] - 20),
            (f"C:{camera.image_id} ({position[0]:+.3f},{position[1]:+.3f})"),
            font=small_font,
            image_size=(width, height),
            fill=(0, 55, 130),
        )
        rendered_cameras.append(
            {
                **camera.to_dict(),
                "position_xz": _xz_payload(position),
                "forward_xz": _xz_payload(forward),
                "marker_edge_clamped": clipped,
            }
        )
    _draw_label(
        draw,
        (8, 8),
        (
            "Source-only VGGT points | black: hidden from all source cameras | "
            "+X right | +Z up"
        ),
        font=font,
        image_size=(width, height),
        fill=(0, 0, 0),
    )
    annotations_rendered_at = time.perf_counter()
    rendering = {
        "image_size": [width, height],
        "viewport_xz": {"min": _xz_payload(minimum), "max": _xz_payload(maximum)},
        "viewport_policy": "concave_hull_plus_all_input_camera_positions",
        "viewport_padding_xz": viewport_padding,
        "visible_raster_point_count": int(visible.shape[0]),
        "painted_raster_pixel_count": int(np.count_nonzero(occupied)),
        "point_radius_pixels": point_radius_pixels,
        "occlusion": occlusion,
        "key_objects": objects,
        "input_cameras": rendered_cameras,
        "legend": {
            "hull": "teal line",
            "candidate": "yellow H1-H8",
            "key_object": "red O:<name>",
            "input_camera": "blue C:<image_id> with forward arrow",
            "forbidden": (
                "black outside-hull area occluded from every source camera; "
                "BEV helper cameras do not vote"
            ),
        },
    }
    runtime = {
        "viewport_and_point_raster_seconds": round(
            points_rasterized_at - render_started,
            6,
        ),
        "all_source_camera_occlusion_seconds": round(
            occlusion_rasterized_at - points_rasterized_at,
            6,
        ),
        "annotations_seconds": round(
            annotations_rendered_at - occlusion_rasterized_at,
            6,
        ),
        "total_seconds": round(annotations_rendered_at - render_started, 6),
    }
    return image, rendering, runtime


def _all_source_camera_occlusion_mask(
    points: np.ndarray,
    hull: np.ndarray,
    source_cameras: tuple[XZPlannerCamera, ...],
    *,
    minimum: np.ndarray,
    maximum: np.ndarray,
    output_width: int,
    output_height: int,
    config: XZPlannerMapConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    """Black only outside-hull cells hidden from every source camera."""

    if not source_cameras:
        raise ValueError("occlusion voting requires at least one source camera")
    if not config.occlusion_enabled:
        return np.zeros((output_height, output_width), dtype=bool), {
            "enabled": False,
            "policy": "disabled",
            "source_camera_ids": [camera.image_id for camera in source_cameras],
        }
    grid_width, grid_height = _aspect_raster_size(
        output_width,
        output_height,
        long_side=config.occlusion_grid_long_side,
    )
    blockers, blocker_metadata = _vertical_blocker_grid(
        points,
        minimum=minimum,
        maximum=maximum,
        width=grid_width,
        height=grid_height,
        vertical_bin_count=config.occlusion_vertical_bin_count,
        minimum_vertical_bins=config.occlusion_min_vertical_bins,
        dilation_pixels=config.occlusion_blocker_dilation_pixels,
    )
    hull_pixels = _xz_to_pixels(
        hull,
        minimum,
        maximum,
        grid_width,
        grid_height,
    )
    inside_hull = np.zeros((grid_height, grid_width), dtype=np.uint8)
    cv2.fillPoly(inside_hull, [hull_pixels.astype(np.int32)], 1)
    all_occluded = np.ones((grid_height, grid_width), dtype=bool)
    camera_votes: list[dict[str, object]] = []
    for camera in source_cameras:
        camera_occluded = _camera_occlusion_grid(
            blockers,
            np.asarray(camera.position_xz, dtype=np.float64),
            minimum=minimum,
            maximum=maximum,
            angular_bin_count=config.occlusion_angular_bin_count,
            camera_clearance_cells=config.occlusion_camera_clearance_cells,
            depth_margin_cells=config.occlusion_depth_margin_cells,
        )
        all_occluded &= camera_occluded
        outside = inside_hull == 0
        camera_votes.append(
            {
                "image_id": camera.image_id,
                "occluded_outside_cell_count": int(
                    np.count_nonzero(camera_occluded & outside)
                ),
                "occluded_outside_fraction": round(
                    float(np.mean(camera_occluded[outside]))
                    if np.any(outside)
                    else 0.0,
                    6,
                ),
            }
        )
    forbidden_grid = all_occluded & (inside_hull == 0)
    forbidden_mask = cv2.resize(
        forbidden_grid.astype(np.uint8),
        (output_width, output_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    full_hull_pixels = _xz_to_pixels(
        hull,
        minimum,
        maximum,
        output_width,
        output_height,
    )
    full_inside_hull = np.zeros((output_height, output_width), dtype=np.uint8)
    cv2.fillPoly(full_inside_hull, [full_hull_pixels.astype(np.int32)], 1)
    forbidden_mask[full_inside_hull != 0] = False
    outside_grid = inside_hull == 0
    return forbidden_mask, {
        "enabled": True,
        "policy": ("outside_concave_hull_and_occluded_from_every_source_camera"),
        "helper_camera_policy": "excluded_from_occlusion_vote",
        "line_of_sight_model": (
            "nearest_vertical_blocker_in_camera_centered_angular_bins"
        ),
        "grid_size": [grid_width, grid_height],
        "angular_bin_count": config.occlusion_angular_bin_count,
        "camera_clearance_cells": config.occlusion_camera_clearance_cells,
        "depth_margin_cells": config.occlusion_depth_margin_cells,
        "source_camera_ids": [camera.image_id for camera in source_cameras],
        "source_camera_votes": camera_votes,
        "outside_hull_cell_count": int(np.count_nonzero(outside_grid)),
        "forbidden_cell_count": int(np.count_nonzero(forbidden_grid)),
        "forbidden_outside_fraction": round(
            float(np.mean(forbidden_grid[outside_grid]))
            if np.any(outside_grid)
            else 0.0,
            6,
        ),
        **blocker_metadata,
    }


def _aspect_raster_size(
    width: int,
    height: int,
    *,
    long_side: int,
) -> tuple[int, int]:
    """Scale one raster to a fixed long side while preserving its aspect ratio."""

    if width <= 0 or height <= 0 or long_side <= 0:
        raise ValueError("raster dimensions and long_side must be positive")
    if width >= height:
        return long_side, max(32, int(round(long_side * height / width)))
    return max(32, int(round(long_side * width / height))), long_side


def _vertical_blocker_grid(
    points: np.ndarray,
    *,
    minimum: np.ndarray,
    maximum: np.ndarray,
    width: int,
    height: int,
    vertical_bin_count: int,
    minimum_vertical_bins: int,
    dilation_pixels: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Rasterize wall-like cells while excluding flat floor and ceiling surfaces."""

    point_array = np.asarray(points, dtype=np.float64)
    if point_array.ndim != 2 or point_array.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if point_array.shape[0] == 0 or not np.isfinite(point_array).all():
        raise ValueError("points must contain finite values")
    pixels = _xz_to_pixels(
        point_array[:, (0, 2)],
        minimum,
        maximum,
        width,
        height,
    )
    y_minimum, y_maximum = np.percentile(point_array[:, 1], (1.0, 99.0))
    y_extent = float(y_maximum - y_minimum)
    if y_extent <= 1e-8:
        return np.zeros((height, width), dtype=bool), {
            "vertical_blocker_cell_count": 0,
            "vertical_blocker_y_range": [float(y_minimum), float(y_maximum)],
            "vertical_blocker_reason": "degenerate_y_extent",
        }
    normalized_y = np.clip(
        (point_array[:, 1] - y_minimum) / y_extent,
        0.0,
        1.0,
    )
    y_bins = np.minimum(
        np.floor(normalized_y * vertical_bin_count).astype(np.int64),
        vertical_bin_count - 1,
    )
    linear = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
    encoded = linear * vertical_bin_count + y_bins
    vertical_occupancy = np.zeros(
        width * height * vertical_bin_count,
        dtype=bool,
    )
    vertical_occupancy[encoded] = True
    vertical_counts = vertical_occupancy.reshape(
        width * height,
        vertical_bin_count,
    ).sum(axis=1, dtype=np.int16)
    vertical_counts = vertical_counts.reshape(height, width)
    blockers = vertical_counts >= minimum_vertical_bins
    raw_count = int(np.count_nonzero(blockers))
    if dilation_pixels > 0 and raw_count:
        kernel_size = 2 * dilation_pixels + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        blockers = cv2.dilate(blockers.astype(np.uint8), kernel).astype(bool)
    return blockers, {
        "vertical_blocker_cell_count_before_dilation": raw_count,
        "vertical_blocker_cell_count": int(np.count_nonzero(blockers)),
        "vertical_blocker_y_range": [
            round(float(y_minimum), 6),
            round(float(y_maximum), 6),
        ],
        "vertical_bin_count": vertical_bin_count,
        "minimum_vertical_bins_per_blocker": minimum_vertical_bins,
        "blocker_dilation_pixels": dilation_pixels,
    }


def _camera_occlusion_grid(
    blockers: np.ndarray,
    camera_xz: np.ndarray,
    *,
    minimum: np.ndarray,
    maximum: np.ndarray,
    angular_bin_count: int,
    camera_clearance_cells: float,
    depth_margin_cells: float,
) -> np.ndarray:
    """Mark cells lying behind a vertical blocker from one source camera."""

    blocker_grid = np.asarray(blockers, dtype=bool)
    if blocker_grid.ndim != 2:
        raise ValueError("blockers must be a two-dimensional array")
    height, width = blocker_grid.shape
    camera = np.asarray(camera_xz, dtype=np.float64).reshape(-1)
    if camera.shape != (2,) or not np.isfinite(camera).all():
        raise ValueError("camera_xz must contain two finite coordinates")
    pixel_y, pixel_x = np.indices((height, width), dtype=np.float64)
    centers = _pixels_to_xz(
        np.stack((pixel_x.ravel(), pixel_y.ravel()), axis=1),
        minimum,
        maximum,
        width,
        height,
    ).astype(np.float64)
    vectors = centers - camera[None, :]
    distances = np.linalg.norm(vectors, axis=1)
    angles = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2.0 * math.pi)
    angle_scale = angular_bin_count / (2.0 * math.pi)
    candidate_bins = np.floor(angles * angle_scale).astype(np.int64)

    cell_x = float((maximum[0] - minimum[0]) / max(width - 1, 1))
    cell_z = float((maximum[1] - minimum[1]) / max(height - 1, 1))
    cell_diagonal = math.hypot(cell_x, cell_z)
    blocker_flat = blocker_grid.ravel()
    blocker_distances = distances[blocker_flat]
    blocker_angles = angles[blocker_flat]
    usable = blocker_distances > camera_clearance_cells * cell_diagonal
    nearest = np.full(angular_bin_count, np.inf, dtype=np.float64)
    if np.any(usable):
        usable_distances = blocker_distances[usable]
        usable_bins = np.floor(blocker_angles[usable] * angle_scale).astype(np.int64)
        half_angles = np.arctan2(0.75 * cell_diagonal, usable_distances)
        half_bins = np.maximum(1, np.ceil(half_angles * angle_scale).astype(np.int64))
        half_bins = np.minimum(half_bins, angular_bin_count // 8)
        front_distances = np.maximum(
            0.0,
            usable_distances - 0.75 * cell_diagonal,
        )
        for offset in range(-int(np.max(half_bins)), int(np.max(half_bins)) + 1):
            active = half_bins >= abs(offset)
            np.minimum.at(
                nearest,
                (usable_bins[active] + offset) % angular_bin_count,
                front_distances[active],
            )
    margin = depth_margin_cells * cell_diagonal
    occluded = distances > nearest[candidate_bins] + margin
    return occluded.reshape(height, width)


def _render_viewport_bounds(
    hull: np.ndarray,
    camera_positions: np.ndarray,
    *,
    padding_fraction: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Bound the scene hull and every input camera with isotropic XZ padding."""

    hull_xz = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    cameras_xz = np.asarray(camera_positions, dtype=np.float64).reshape(-1, 2)
    if hull_xz.shape[0] < 3 or not np.isfinite(hull_xz).all():
        raise ValueError("hull must contain at least three finite XZ points")
    if cameras_xz.size and not np.isfinite(cameras_xz).all():
        raise ValueError("input camera XZ positions must be finite")
    content = (
        np.concatenate((hull_xz, cameras_xz), axis=0) if cameras_xz.size else hull_xz
    )
    content_minimum = np.min(content, axis=0)
    content_maximum = np.max(content, axis=0)
    maximum_span = float(np.max(content_maximum - content_minimum))
    if maximum_span <= 1e-8:
        raise ValueError("XZ viewport content is degenerate")
    padding = maximum_span * padding_fraction
    return content_minimum - padding, content_maximum + padding, padding


def _xz_from_payload(value: object, name: str) -> np.ndarray:
    """Parse one finite XZ coordinate from persisted map metadata."""

    if not isinstance(value, Mapping) or set(value) != {"x", "z"}:
        raise ValueError(f"{name} must contain exactly x and z")
    coordinates: list[float] = []
    for axis in ("x", "z"):
        raw = value[axis]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise TypeError(f"{name}.{axis} must be a number")
        coordinate = float(raw)
        if not math.isfinite(coordinate):
            raise ValueError(f"{name}.{axis} must be finite")
        coordinates.append(coordinate)
    return np.asarray(coordinates, dtype=np.float64)


def _expand_overlay_viewport(
    base_image: Image.Image,
    old_minimum: np.ndarray,
    old_maximum: np.ndarray,
    *,
    extra_points: np.ndarray,
    padding_fraction: float,
) -> tuple[Image.Image, np.ndarray, np.ndarray, bool]:
    """Expand a map viewport to retain out-of-bounds review annotations."""

    if not isinstance(base_image, Image.Image):
        raise TypeError("base_image must be a PIL image")
    minimum = np.asarray(old_minimum, dtype=np.float64).reshape(-1)
    maximum = np.asarray(old_maximum, dtype=np.float64).reshape(-1)
    points = np.asarray(extra_points, dtype=np.float64).reshape(-1, 2)
    if minimum.shape != (2,) or maximum.shape != (2,):
        raise ValueError("XZ viewport bounds must each contain two coordinates")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError("XZ viewport bounds must be finite")
    if np.any(maximum - minimum <= 1e-8):
        raise ValueError("XZ viewport bounds must be non-degenerate")
    if points.shape[0] == 0 or not np.isfinite(points).all():
        raise ValueError("extra_points must contain finite XZ coordinates")
    if not 0.0 <= padding_fraction <= 0.25:
        raise ValueError("padding_fraction must be in [0, 0.25]")

    inside = np.all((points >= minimum) & (points <= maximum), axis=1)
    if bool(np.all(inside)):
        return base_image.copy(), minimum.copy(), maximum.copy(), False

    content = np.concatenate((minimum[None, :], maximum[None, :], points), axis=0)
    content_minimum = np.min(content, axis=0)
    content_maximum = np.max(content, axis=0)
    maximum_span = float(np.max(content_maximum - content_minimum))
    if maximum_span <= 1e-8:
        raise ValueError("expanded XZ viewport content is degenerate")
    padding = maximum_span * padding_fraction
    expanded_minimum = content_minimum - padding
    expanded_maximum = content_maximum + padding
    expanded_extent = expanded_maximum - expanded_minimum
    output_long_side = max(base_image.size)
    if expanded_extent[0] >= expanded_extent[1]:
        width = output_long_side
        height = max(
            64,
            int(round(output_long_side * expanded_extent[1] / expanded_extent[0])),
        )
    else:
        height = output_long_side
        width = max(
            64,
            int(round(output_long_side * expanded_extent[0] / expanded_extent[1])),
        )

    top_left = _xz_to_pixel(
        np.asarray((minimum[0], maximum[1]), dtype=np.float64),
        expanded_minimum,
        expanded_maximum,
        width,
        height,
        clip=True,
    )
    bottom_right = _xz_to_pixel(
        np.asarray((maximum[0], minimum[1]), dtype=np.float64),
        expanded_minimum,
        expanded_maximum,
        width,
        height,
        clip=True,
    )
    paste_width = max(1, bottom_right[0] - top_left[0] + 1)
    paste_height = max(1, bottom_right[1] - top_left[1] + 1)
    resized = base_image.resize(
        (paste_width, paste_height),
        resample=Image.Resampling.NEAREST,
    )
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    canvas.paste(resized, top_left)
    return canvas, expanded_minimum, expanded_maximum, True


def _splat_raster_points(
    raster: np.ndarray,
    occupied: np.ndarray,
    *,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand each original point into a small deterministic nearest-color splat."""

    if radius <= 0:
        return raster, occupied
    height, width = occupied.shape
    source_raster = raster.copy()
    source_occupied = occupied.copy()
    expanded_raster = raster.copy()
    expanded_occupied = occupied.copy()
    offsets = sorted(
        (
            (dy, dx)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if dy != 0 or dx != 0
        ),
        key=lambda offset: (
            offset[0] * offset[0] + offset[1] * offset[1],
            abs(offset[0]),
            offset[0],
            offset[1],
        ),
    )
    for dy, dx in offsets:
        source_y = slice(max(0, -dy), min(height, height - dy))
        source_x = slice(max(0, -dx), min(width, width - dx))
        target_y = slice(max(0, dy), min(height, height + dy))
        target_x = slice(max(0, dx), min(width, width + dx))
        fill = (
            source_occupied[source_y, source_x]
            & ~expanded_occupied[
                target_y,
                target_x,
            ]
        )
        expanded_raster[target_y, target_x][fill] = source_raster[
            source_y,
            source_x,
        ][fill]
        expanded_occupied[target_y, target_x][fill] = True
    return expanded_raster, expanded_occupied


def _xz_to_pixels(
    points: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Project XZ points into a +Z-up raster."""

    extent = np.maximum(maximum - minimum, 1e-8)
    normalized = (np.asarray(points, dtype=np.float64) - minimum) / extent
    x = np.rint(normalized[:, 0] * (width - 1))
    y = np.rint((1.0 - normalized[:, 1]) * (height - 1))
    pixels = np.stack((x, y), axis=1)
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)
    return pixels.astype(np.int32)


def _xz_to_pixel(
    point: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    width: int,
    height: int,
    *,
    clip: bool,
) -> tuple[int, int]:
    """Project one XZ point into a map pixel."""

    value = np.asarray(point, dtype=np.float64)
    if clip:
        value = np.clip(value, minimum, maximum)
    pixel = _xz_to_pixels(value[None, :], minimum, maximum, width, height)[0]
    return int(pixel[0]), int(pixel[1])


def _pixels_to_xz(
    pixels: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Convert +Z-up raster coordinates back to planner XZ."""

    pixel_array = np.asarray(pixels, dtype=np.float64)
    x = minimum[0] + pixel_array[:, 0] / max(width - 1, 1) * (maximum[0] - minimum[0])
    z = maximum[1] - pixel_array[:, 1] / max(height - 1, 1) * (maximum[1] - minimum[1])
    return np.stack((x, z), axis=1).astype(np.float32)


def _project_annotation(
    point: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[int, int], bool]:
    """Project an annotation and report whether it was clipped to the viewport."""

    clipped_point = np.clip(point, minimum, maximum)
    clipped = not np.allclose(clipped_point, point, atol=1e-9, rtol=0.0)
    return (
        _xz_to_pixel(
            clipped_point,
            minimum,
            maximum,
            width,
            height,
            clip=True,
        ),
        clipped,
    )


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    pixel: tuple[int, int],
    *,
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    """Draw one fixed-size circular map marker."""

    x, y = pixel
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=fill,
        outline=outline,
        width=2,
    )


def _draw_arrow_head(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    fill: tuple[int, int, int],
) -> None:
    """Draw a small triangular head at one camera direction endpoint."""

    direction = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-8:
        return
    unit = direction / norm
    normal = np.asarray((-unit[1], unit[0]))
    tip = np.asarray(end, dtype=np.float64)
    base = tip - 12.0 * unit
    left = base + 5.0 * normal
    right = base - 5.0 * normal
    draw.polygon(
        [tuple(tip.astype(int)), tuple(left.astype(int)), tuple(right.astype(int))],
        fill=fill,
    )


def _draw_label(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    image_size: tuple[int, int],
    fill: tuple[int, int, int],
) -> None:
    """Draw readable text while clamping its box to the map image."""

    box = draw.textbbox((0, 0), text, font=font, stroke_width=2)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    x = min(max(2, position[0]), max(2, image_size[0] - text_width - 2))
    y = min(max(2, position[1]), max(2, image_size[1] - text_height - 2))
    draw.text(
        (x, y),
        text,
        font=font,
        fill=fill,
        stroke_width=2,
        stroke_fill=(255, 255, 255),
    )


def _map_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a common scalable font with a deterministic Pillow fallback."""

    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _finite_xyz_tuple(
    value: tuple[float, float, float],
    name: str,
) -> tuple[float, float, float]:
    """Return one finite three-coordinate tuple."""

    if not isinstance(value, tuple) or len(value) != 3:
        raise TypeError(f"{name} must be a three-value tuple")
    result: list[float] = []
    for coordinate in value:
        if isinstance(coordinate, bool) or not isinstance(coordinate, int | float):
            raise TypeError(f"{name} coordinates must be numbers")
        parsed = float(coordinate)
        if not math.isfinite(parsed):
            raise ValueError(f"{name} coordinates must be finite")
        result.append(parsed)
    return result[0], result[1], result[2]


def _xz_payload(point: np.ndarray) -> dict[str, float]:
    """Return rounded XZ values from one two-vector."""

    array = np.asarray(point, dtype=np.float64).reshape(2)
    return {"x": round(float(array[0]), 6), "z": round(float(array[1]), 6)}


def _xyz_payload(point: object) -> dict[str, float]:
    """Return rounded XYZ values from one three-vector."""

    array = np.asarray(point, dtype=np.float64).reshape(3)
    return {
        "x": round(float(array[0]), 6),
        "y": round(float(array[1]), 6),
        "z": round(float(array[2]), 6),
    }
