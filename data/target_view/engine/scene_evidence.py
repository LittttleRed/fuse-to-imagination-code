"""Assemble frozen target-view scene evidence from one reconstruction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewSceneEvidenceConfig
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewObjectAnchor,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.key_objects import TargetViewKeyObjectSelection
from data.target_view.engine.coordinate_frame import (
    SourceCameraGeometry,
    build_target_view_coordinate_frame,
    planner_bounds,
    world_to_planner_direction,
    world_to_planner_position,
)
from data.target_view.engine.key_objects import TargetViewKeyObjectSelector
from data.target_view.engine.object_anchors import (
    ImageSource,
    resolve_target_view_object_anchors,
)
from data.target_view.engine.reconstruction import (
    TargetViewSceneReconstruction,
    TargetViewSceneReconstructor,
    estimate_target_view_scene_scale,
    export_target_view_reconstruction_bundle,
    extract_source_camera_geometries,
    extract_target_view_scene_points,
    validate_target_view_reconstruction,
)
from data.target_view.engine.scene_inputs import (
    TargetViewSceneImage,
    collect_target_view_scene_images,
)
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.async_cpu import run_cpu_bound
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.reconstruction import run_serialized_reconstruction


@dataclass(frozen=True)
class FrozenTargetViewScene:
    """Runtime frozen-scene boundary shared by all target camera candidates."""

    evidence: TargetViewSceneEvidence
    key_object_selection: TargetViewKeyObjectSelection
    scene_images: tuple[TargetViewSceneImage, ...]
    reconstruction: TargetViewSceneReconstruction
    scene_points: np.ndarray
    scene_colors: np.ndarray
    scene_confidence: np.ndarray
    reconstruction_bundle_artifact: ArtifactRef | None = None

    def __post_init__(self) -> None:
        """Freeze filtered arrays and validate reconstruction input identity."""

        image_ids = tuple(image.image_id for image in self.scene_images)
        expected_ids = (
            *self.evidence.source_image_ids,
            *self.evidence.accepted_bev_helper_ids,
        )
        if image_ids != expected_ids:
            raise ValueError("scene image order must match frozen evidence order")
        source_image_ids = set(self.evidence.source_image_ids)
        if any(
            not set(image.covered_source_image_ids).issubset(source_image_ids)
            for image in self.scene_images
        ):
            raise ValueError(
                "scene image source coverage must reference frozen source images"
            )
        expected_indices = tuple(range(len(self.scene_images)))
        actual_indices = tuple(
            image.reconstruction_view_index for image in self.scene_images
        )
        if actual_indices != expected_indices:
            raise ValueError("scene reconstruction view indices must be contiguous")
        if self.key_object_selection.image_ids != image_ids:
            raise ValueError("key-object selection must match all scene images")
        if self.reconstruction_bundle_artifact is not None and not isinstance(
            self.reconstruction_bundle_artifact,
            ArtifactRef,
        ):
            raise TypeError("reconstruction_bundle_artifact must be an ArtifactRef")
        points = np.array(self.scene_points, dtype=np.float32, copy=True)
        colors = np.array(self.scene_colors, dtype=np.uint8, copy=True)
        confidence = np.array(self.scene_confidence, dtype=np.float32, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError("scene_points must have non-empty shape [points, 3]")
        if colors.shape != points.shape:
            raise ValueError("scene_colors must match scene_points")
        if confidence.shape != (points.shape[0],):
            raise ValueError("scene_confidence must match scene point count")
        points.setflags(write=False)
        colors.setflags(write=False)
        confidence.setflags(write=False)
        object.__setattr__(self, "scene_points", points)
        object.__setattr__(self, "scene_colors", colors)
        object.__setattr__(self, "scene_confidence", confidence)


@dataclass(frozen=True)
class TargetViewSceneEvidencePreparer:
    """Run answer-free selection and one record-local frozen reconstruction."""

    key_object_selector: TargetViewKeyObjectSelector
    reconstructor: TargetViewSceneReconstructor
    artifact_store: LocalArtifactStore
    config: TargetViewSceneEvidenceConfig = field(
        default_factory=TargetViewSceneEvidenceConfig
    )
    name: str = "target_view_scene_evidence"
    version: str = "v3"

    def __post_init__(self) -> None:
        """Validate configured components and scene-evidence policy."""

        component_identity(self.key_object_selector, label="key_object_selector")
        component_identity(self.reconstructor, label="reconstructor")
        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.config, TargetViewSceneEvidenceConfig):
            raise TypeError("config must be TargetViewSceneEvidenceConfig")

    def build_config(self) -> dict[str, object]:
        """Return complete credential-free evidence and execution identity."""

        return {
            "config": self.config.to_dict(),
            "key_object_selector": component_identity(self.key_object_selector),
            "reconstructor": component_identity(self.reconstructor),
            "artifact_store": self.artifact_store.to_dict(),
            "reconstruction_execution": "one_call_per_record_async_serial_backend",
            "reconstruction_input_order": (
                "source_images_then_all_accepted_bev_helpers"
            ),
            "worldstereo_pointcloud_view_policy": (
                "all_accepted_bev_helpers_plus_sources_not_covered_by_helpers"
            ),
            "planner_camera_policy": "source_cameras_only",
            "scene_scale": "P5-P95 filtered point-cloud bounding-box diagonal",
            "global_views": "disabled_not_consumed_by_planner",
        }

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_trajectory: Mapping[str, object],
    ) -> FrozenTargetViewScene:
        """Build all planner bootstrap evidence from one frozen reconstruction."""

        scene_images = collect_target_view_scene_images(
            record,
            manifest,
            bev_trajectory,
        )
        selection = await self.key_object_selector.select(
            record,
            manifest,
            scene_images,
        )
        reconstruction = await run_serialized_reconstruction(
            self.reconstructor,
            tuple(image.payload for image in scene_images),
        )
        return await run_cpu_bound(
            self._prepare_reconstruction,
            record,
            manifest,
            selection,
            scene_images,
            reconstruction,
            task_name="target_view.prepare_scene_evidence",
        )

    def _prepare_reconstruction(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        selection: TargetViewKeyObjectSelection,
        scene_images: tuple[TargetViewSceneImage, ...],
        reconstruction: TargetViewSceneReconstruction,
    ) -> FrozenTargetViewScene:
        """Build persisted scene evidence on the bounded CPU worker pool."""

        validate_target_view_reconstruction(
            reconstruction,
            expected_view_count=len(scene_images),
        )
        record_artifacts = self.artifact_store.scoped(record.id)
        (
            reconstruction_artifact,
            reconstruction_bundle_artifact,
        ) = export_target_view_reconstruction_bundle(
            artifact_store=record_artifacts,
            record=record,
            scene_images=scene_images,
            reconstruction=reconstruction,
            component_name=self.name,
            component_version=self.version,
        )
        reconstruction_id = (
            f"target-reconstruction-{reconstruction_artifact.sha256[:24]}"
        )
        scene_points, scene_colors, scene_confidence, confidence_summary = (
            extract_target_view_scene_points(
                reconstruction,
                config=self.config,
            )
        )
        if scene_points.shape[0] == 0:
            raise RuntimeError(
                "dense reconstruction produced no usable target-view scene points"
            )
        source_image_ids = tuple(image.image_id for image in manifest.images)
        source_cameras = extract_source_camera_geometries(
            reconstruction,
            source_image_ids=source_image_ids,
        )
        coordinate_frame = build_target_view_coordinate_frame(
            scene_points=scene_points,
            source_cameras=source_cameras,
            scene_scale=estimate_target_view_scene_scale(scene_points),
            reconstruction_id=reconstruction_id,
        )
        cameras = _camera_evidence(
            source_cameras,
            coordinate_frame=coordinate_frame,
        )
        images: dict[str, ImageSource] = {
            image.image_id: image.payload for image in scene_images
        }
        view_indices = {
            image.image_id: image.reconstruction_view_index for image in scene_images
        }
        object_anchors = resolve_target_view_object_anchors(
            reconstruction=reconstruction,
            selection=selection,
            images=images,
            view_indices=view_indices,
            coordinate_frame=coordinate_frame,
            fallback_radius=self.config.object_point_fallback_radius,
        )
        helper_ids = tuple(
            image.image_id
            for image in scene_images
            if image.kind == "accepted_bev_helper"
        )
        evidence = _build_scene_evidence(
            artifact_store=record_artifacts,
            record=record,
            reconstruction_artifact=reconstruction_artifact,
            selection=selection,
            coordinate_frame=coordinate_frame,
            cameras=cameras,
            object_anchors=object_anchors,
            scene_points=scene_points,
            confidence_summary=confidence_summary,
            source_image_ids=source_image_ids,
            accepted_bev_helper_ids=helper_ids,
            component_name=self.name,
            component_version=self.version,
        )
        return FrozenTargetViewScene(
            evidence=evidence,
            key_object_selection=selection,
            scene_images=scene_images,
            reconstruction=reconstruction,
            scene_points=scene_points,
            scene_colors=scene_colors,
            scene_confidence=scene_confidence,
            reconstruction_bundle_artifact=reconstruction_bundle_artifact,
        )


def _camera_evidence(
    source_cameras: Sequence[SourceCameraGeometry],
    *,
    coordinate_frame: TargetViewCoordinateFrame,
) -> tuple[TargetViewCameraEvidence, ...]:
    """Convert source camera geometry to explicit world/planner evidence."""

    cameras: list[TargetViewCameraEvidence] = []
    for camera_index, camera in enumerate(source_cameras, start=1):
        cameras.append(
            TargetViewCameraEvidence(
                camera_id=f"target-camera-{camera_index:02d}",
                source_image_id=camera.source_image_id,
                source_view_index=camera.source_view_index,
                reconstruction_id=coordinate_frame.reconstruction_id,
                coordinate_frame_id=coordinate_frame.frame_id,
                center_world=camera.center,
                forward_world=camera.forward,
                x_right_world=camera.x_right,
                y_down_world=camera.y_down,
                intrinsic=camera.intrinsic,
                planner_position=world_to_planner_position(
                    camera.center,
                    coordinate_frame,
                ),
                planner_forward=world_to_planner_direction(
                    camera.forward,
                    coordinate_frame,
                ),
                planner_y_down=world_to_planner_direction(
                    camera.y_down,
                    coordinate_frame,
                ),
                world_confidence_mean=camera.world_confidence_mean,
                world_confidence_p95=camera.world_confidence_p95,
            )
        )
    return tuple(cameras)


def _build_scene_evidence(
    *,
    artifact_store: ScopedArtifactStore,
    record: ProcessedRecord,
    reconstruction_artifact: ArtifactRef,
    selection: TargetViewKeyObjectSelection,
    coordinate_frame: TargetViewCoordinateFrame,
    cameras: Sequence[TargetViewCameraEvidence],
    object_anchors: Sequence[TargetViewObjectAnchor],
    scene_points: np.ndarray,
    confidence_summary: Mapping[str, object],
    source_image_ids: tuple[str, ...],
    accepted_bev_helper_ids: tuple[str, ...],
    component_name: str,
    component_version: str,
) -> TargetViewSceneEvidence:
    """Persist compact planner packets and build canonical scene evidence."""

    metadata = {
        "component": component_name,
        "version": component_version,
        "record_id": record.record_id,
        "reconstruction_id": coordinate_frame.reconstruction_id,
        "coordinate_frame_id": coordinate_frame.frame_id,
    }
    key_objects_artifact = artifact_store.put_json(
        "target-key-objects",
        selection.to_dict(),
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-key-objects+json"
        ),
        metadata=metadata,
    )
    coordinate_frame_artifact = artifact_store.put_json(
        "target-coordinate-frame",
        coordinate_frame.to_dict(),
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-coordinate-frame+json"
        ),
        metadata=metadata,
    )
    object_anchors_artifact = artifact_store.put_json(
        "target-object-anchors",
        {
            "schema_version": "target_view/object_anchors/v2",
            "reconstruction_id": coordinate_frame.reconstruction_id,
            "coordinate_frame_id": coordinate_frame.frame_id,
            "objects": [anchor.to_dict() for anchor in object_anchors],
        },
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-object-anchors+json"
        ),
        metadata=metadata,
    )
    bounds = planner_bounds(scene_points, coordinate_frame)
    camera_packet_artifact = artifact_store.put_json(
        "target-camera-packet",
        {
            "schema_version": "target_view/source_camera_packet/v1",
            "reconstruction_id": coordinate_frame.reconstruction_id,
            "coordinate_frame_id": coordinate_frame.frame_id,
            "planner_bounds": bounds.to_dict(),
            "cameras": [camera.to_dict() for camera in cameras],
        },
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-camera-packet+json"
        ),
        metadata=metadata,
    )
    return TargetViewSceneEvidence(
        reconstruction_id=coordinate_frame.reconstruction_id,
        reconstruction_artifact=reconstruction_artifact,
        key_objects_artifact=key_objects_artifact,
        coordinate_frame_artifact=coordinate_frame_artifact,
        object_anchors_artifact=object_anchors_artifact,
        camera_packet_artifact=camera_packet_artifact,
        coordinate_frame=coordinate_frame,
        planner_bounds=bounds,
        filtered_point_count=int(scene_points.shape[0]),
        filtered_confidence_summary=confidence_summary,
        source_image_ids=source_image_ids,
        accepted_bev_helper_ids=accepted_bev_helper_ids,
        cameras=tuple(cameras),
        object_anchors=tuple(object_anchors),
        global_views=(),
    )
