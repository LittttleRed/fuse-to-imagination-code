"""Geometry-guide renderer adapter for Combine-BEV generation attempts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Protocol

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import (
    PlannerKeyObject,
    validate_key_object_coverage,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.reconstruction_plan import (
    BevReconstructionPlan,
    build_bev_reconstruction_plan,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.json import normalize_json
from data.utils.path import validate_path_segment


ImageSource = Path | bytes
MatrixRows = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class GeometryGuideCamera:
    """Perspective camera used by the point-cloud geometry guide."""

    camera_to_world: MatrixRows
    intrinsic: MatrixRows
    image_size: tuple[int, int]
    horizontal_fov_degrees: float
    vertical_fov_degrees: float

    def __post_init__(self) -> None:
        """Validate a finite OpenCV camera and positive image dimensions."""

        _validate_matrix(self.camera_to_world, (4, 4), "camera_to_world")
        _validate_matrix(self.intrinsic, (3, 3), "intrinsic")
        if len(self.image_size) != 2 or any(
            type(value) is not int or value <= 0 for value in self.image_size
        ):
            raise ValueError("image_size must contain two positive integers")
        for value, name in (
            (self.horizontal_fov_degrees, "horizontal_fov_degrees"),
            (self.vertical_fov_degrees, "vertical_fov_degrees"),
        ):
            if not math.isfinite(value) or not 0.0 < value < 180.0:
                raise ValueError(f"{name} must be finite and in (0, 180)")

    def to_dict(self) -> dict[str, object]:
        """Return the persisted OpenCV camera contract."""

        return {
            "coordinate_convention": "OpenCV camera-to-world, +Z forward",
            "camera_to_world": [list(row) for row in self.camera_to_world],
            "intrinsic": [list(row) for row in self.intrinsic],
            "image_size": list(self.image_size),
            "horizontal_fov_degrees": self.horizontal_fov_degrees,
            "vertical_fov_degrees": self.vertical_fov_degrees,
        }


@dataclass(frozen=True)
class GeometryGuideRequest:
    """Backend request for one selected-view point-cloud guide render."""

    record: ProcessedRecord
    manifest: CombineBevManifest
    estimated_evidence: Mapping[str, object]
    context: BevTrajectoryContext
    reconstruction_plan: BevReconstructionPlan
    image_sources: tuple[ImageSource, ...]
    key_objects: tuple[PlannerKeyObject, ...]
    attempt_index: int
    priority_image_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate image ordering and action-scoped key-object coverage."""

        if len(self.image_sources) != len(
            self.reconstruction_plan.ordered_pool_image_ids
        ):
            raise ValueError("image_sources must align with ordered_pool_image_ids")
        validate_key_object_coverage(
            self.key_objects,
            self.reconstruction_plan.selected_image_ids,
        )
        if self.attempt_index <= 0:
            raise ValueError("attempt_index must be positive")
        if len(self.priority_image_ids) != len(set(self.priority_image_ids)):
            raise ValueError("priority_image_ids must be unique")
        selected_ids = set(self.reconstruction_plan.selected_image_ids)
        if any(image_id not in selected_ids for image_id in self.priority_image_ids):
            raise ValueError("priority_image_ids must be selected image ids")


@dataclass(frozen=True)
class AnnotatedSelectedImageResult:
    """One backend-rendered selected image with a key-object overlay."""

    image_id: str
    payload: bytes
    artifact_type: str = "image/png"
    suffix: str = ".png"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the annotated payload and portable metadata."""

        validate_path_segment(self.image_id, "annotated_selected_image.image_id")
        if not self.payload:
            raise ValueError("annotated selected image payload must not be empty")
        if not self.artifact_type:
            raise ValueError("annotated selected image artifact_type must not be empty")
        metadata = normalize_json(self.metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("annotated selected image metadata must be a JSON object")
        object.__setattr__(self, "metadata", metadata)


@dataclass(frozen=True)
class GeometryGuideResult:
    """Rendered geometry-guide bytes returned by a backend implementation."""

    payload: bytes
    unannotated_payload: bytes
    render_camera: GeometryGuideCamera
    annotated_selected_images: tuple[AnnotatedSelectedImageResult, ...]
    key_object_markers: tuple[Mapping[str, object], ...]
    color_by_object_name: Mapping[str, object]
    artifact_type: str = "image/png"
    suffix: str = ".png"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate backend payload metadata."""

        if not self.payload:
            raise ValueError("geometry guide payload must not be empty")
        if not self.unannotated_payload:
            raise ValueError("unannotated geometry guide payload must not be empty")
        if not self.artifact_type:
            raise ValueError("artifact_type must not be empty")
        if not isinstance(self.render_camera, GeometryGuideCamera):
            raise TypeError("render_camera must be GeometryGuideCamera")
        if len(self.annotated_selected_images) < 2:
            raise ValueError("geometry guide result requires annotated selected images")
        image_ids = [image.image_id for image in self.annotated_selected_images]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("annotated selected image ids must be unique")
        if not self.key_object_markers:
            raise ValueError("geometry guide result requires key-object markers")
        markers = normalize_json(self.key_object_markers)
        if not isinstance(markers, list) or not all(
            isinstance(item, Mapping) for item in markers
        ):
            raise TypeError("key_object_markers must contain JSON objects")
        colors = normalize_json(self.color_by_object_name)
        if not isinstance(colors, Mapping):
            raise TypeError("color_by_object_name must be a JSON object")
        metadata = normalize_json(self.metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("geometry guide metadata must be a JSON object")
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "key_object_markers", tuple(markers))
        object.__setattr__(self, "color_by_object_name", colors)


class GeometryGuideBackend(Protocol):
    """Backend that renders one point-cloud geometry guide."""

    name: str

    async def prepare(self, request: GeometryGuideRequest) -> None:
        """Prepare one reconstruction without rendering or persisting a guide."""

    async def render(self, request: GeometryGuideRequest) -> GeometryGuideResult:
        """Render one geometry guide from a full-pool reconstruction plan."""


@dataclass(frozen=True)
class CombineBevGeometryGuideRenderer:
    """Render and persist selected-view BEV geometry guides."""

    backend: GeometryGuideBackend
    artifact_store: LocalArtifactStore
    name: str = "combine_bev_geometry_guide"
    version: str = "v5"

    def build_config(self) -> dict[str, object]:
        """Return effective guide-renderer configuration for build identity."""

        return {
            "backend": provider_identity(self.backend),
            "artifact_store": self.artifact_store.to_dict(),
        }

    def preflight(self) -> None:
        """Validate optional backend runtime requirements."""

        _run_optional_preflight(self.backend, "geometry guide backend")

    def clear_record(self, record_id: str) -> None:
        """Release optional record-scoped backend state."""

        clear_record = getattr(self.backend, "clear_record", None)
        if clear_record is None:
            return
        if not callable(clear_record):
            raise TypeError("geometry guide backend clear_record must be callable")
        clear_record(record_id)

    def prepare_retry(
        self,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Prepare optional backend state while reusing persisted guide artifacts."""

        prepare_retry = getattr(self.backend, "prepare_retry", None)
        if prepare_retry is None:
            return
        if not callable(prepare_retry):
            raise TypeError("geometry guide backend prepare_retry must be callable")
        prepare_retry(record_id, guide_attempt_index, attempt_index)

    def release_selection(
        self,
        record_id: str,
        guide_attempt_index: int,
    ) -> None:
        """Release optional backend state retained across generation retries."""

        release_selection = getattr(self.backend, "release_selection", None)
        if release_selection is None:
            return
        if not callable(release_selection):
            raise TypeError("geometry guide backend release_selection must be callable")
        release_selection(record_id, guide_attempt_index)

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
        *,
        priority_image_ids: tuple[str, ...] = (),
    ) -> None:
        """Prepare reconstruction state before choosing the generation route."""

        request = _geometry_guide_request(
            record=record,
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            context=context,
            selected_image_ids=selected_image_ids,
            key_objects=key_objects,
            attempt_index=attempt_index,
            artifact_store=self.artifact_store,
            priority_image_ids=priority_image_ids,
        )
        await self.backend.prepare(request)

    async def render(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
        *,
        priority_image_ids: tuple[str, ...] = (),
    ) -> GeometryGuideArtifacts:
        """Build the full-pool plan and persist all geometry-guide artifacts."""

        request = _geometry_guide_request(
            record=record,
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            context=context,
            selected_image_ids=selected_image_ids,
            key_objects=key_objects,
            attempt_index=attempt_index,
            artifact_store=self.artifact_store,
            priority_image_ids=priority_image_ids,
        )
        plan = request.reconstruction_plan
        result = await self.backend.render(request)
        expected_image_ids = plan.selected_image_ids
        actual_image_ids = tuple(
            image.image_id for image in result.annotated_selected_images
        )
        if actual_image_ids != expected_image_ids:
            raise ValueError(
                "annotated selected image results must follow selected image order"
            )
        if len(result.key_object_markers) != len(key_objects):
            raise ValueError(
                "key-object marker results must align with planner annotations"
            )
        record_artifacts = self.artifact_store.scoped(record.id)
        annotated_artifacts_list = []
        for selected_index, image in enumerate(
            result.annotated_selected_images,
            start=1,
        ):
            annotated_artifacts_list.append(
                await run_io_bound(
                    record_artifacts.put_bytes,
                    (f"selected-{selected_index:02d}-annotated-{attempt_index:04d}"),
                    image.payload,
                    artifact_type=image.artifact_type,
                    suffix=image.suffix,
                    metadata={
                        "provider": self.name,
                        "version": self.version,
                        "backend": self.backend.name,
                        "attempt_index": attempt_index,
                        "selected_index": selected_index,
                        "image_id": image.image_id,
                        **dict(image.metadata),
                    },
                    task_name="combine_bev.persist_annotated_selection",
                )
            )
        annotated_artifacts = tuple(annotated_artifacts_list)
        marker_artifact = await run_io_bound(
            record_artifacts.put_json,
            f"key-object-markers-{attempt_index:04d}",
            {
                "schema_version": "combine_bev/key_object_markers/v1",
                "coordinate_convention": {
                    "normalized_point_xy": (
                        "discrete [0,1000], origin at image top-left"
                    ),
                    "processed_pixel_xy": "VGGT preprocessed image coordinates",
                    "world_point": "VGGT shared world frame for the active image pool",
                },
                "color_by_object_name": dict(result.color_by_object_name),
                "markers": list(result.key_object_markers),
                "annotated_selected_images": [
                    artifact.to_dict() for artifact in annotated_artifacts
                ],
            },
            metadata={
                "provider": self.name,
                "version": self.version,
                "backend": self.backend.name,
                "attempt_index": attempt_index,
            },
            task_name="combine_bev.persist_key_object_markers",
        )
        metadata = {
            "provider": self.name,
            "version": self.version,
            "backend": self.backend.name,
            "attempt_index": attempt_index,
            "reconstruction_plan": plan.to_dict(),
            "annotated_selected_images": [
                artifact.to_dict() for artifact in annotated_artifacts
            ],
            "key_object_markers": marker_artifact.to_dict(),
            "render_camera": result.render_camera.to_dict(),
            **dict(result.metadata),
        }
        unannotated_geometry_guide = await run_io_bound(
            record_artifacts.put_bytes,
            f"geometry-guide-{attempt_index:04d}-unannotated",
            result.unannotated_payload,
            artifact_type=result.artifact_type,
            suffix=result.suffix,
            metadata={
                **metadata,
                "key_object_annotations": False,
            },
            task_name="combine_bev.persist_unannotated_geometry_guide",
        )
        geometry_guide = await run_io_bound(
            record_artifacts.put_bytes,
            f"geometry-guide-{attempt_index:04d}",
            result.payload,
            artifact_type=result.artifact_type,
            suffix=result.suffix,
            metadata={
                **metadata,
                "key_object_annotations": True,
                "unannotated_geometry_guide": (
                    unannotated_geometry_guide.to_dict()
                ),
            },
            task_name="combine_bev.persist_geometry_guide",
        )
        return GeometryGuideArtifacts(
            geometry_guide=geometry_guide,
            unannotated_geometry_guide=unannotated_geometry_guide,
            annotated_selected_images=annotated_artifacts,
            key_object_markers=marker_artifact,
        )


def _geometry_guide_request(
    *,
    record: ProcessedRecord,
    manifest: CombineBevManifest,
    estimated_evidence: Mapping[str, object],
    context: BevTrajectoryContext,
    selected_image_ids: tuple[str, ...],
    key_objects: tuple[PlannerKeyObject, ...],
    attempt_index: int,
    artifact_store: LocalArtifactStore,
    priority_image_ids: tuple[str, ...] = (),
) -> GeometryGuideRequest:
    """Build the shared reconstruction request for prepare and render phases."""

    plan = build_bev_reconstruction_plan(context.image_pool, selected_image_ids)
    return GeometryGuideRequest(
        record=record,
        manifest=manifest,
        estimated_evidence=estimated_evidence,
        context=context,
        reconstruction_plan=plan,
        image_sources=_image_sources_for_plan(
            record,
            context.image_pool,
            plan,
            artifact_store,
        ),
        key_objects=key_objects,
        attempt_index=attempt_index,
        priority_image_ids=priority_image_ids,
    )


def _image_sources_for_plan(
    record: ProcessedRecord,
    image_pool,
    plan: BevReconstructionPlan,
    artifact_store: LocalArtifactStore,
) -> tuple[ImageSource, ...]:
    """Resolve ordered image-pool entries to local VGGT image sources."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    return tuple(
        _image_source(record, pool_by_id[image_id], artifact_store)
        for image_id in plan.ordered_pool_image_ids
    )


def _image_source(
    record: ProcessedRecord,
    entry,
    artifact_store: LocalArtifactStore,
) -> ImageSource:
    """Resolve one source or generated image into a VGGT-readable payload."""

    if entry.kind == "source":
        return _source_payload(record, entry.media_id)
    if entry.artifact is None:
        raise ValueError("generated image entries require artifacts")
    return artifact_store.path_for(entry.artifact)


def _source_payload(record: ProcessedRecord, media_id: str | None) -> ImageSource:
    """Return one source media payload by id."""

    if media_id is None:
        raise ValueError("source image entries require media_id")
    for media in record.media:
        if media.media_id == media_id:
            return _media_payload(media)
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _media_payload(media: MediaInput) -> ImageSource:
    """Return a media payload accepted by a local VGGT backend."""

    if isinstance(media.payload, Path | bytes):
        return media.payload
    raise TypeError("media payload must be pathlib.Path or bytes")


def _run_optional_preflight(component: object, label: str) -> None:
    """Invoke one optional synchronous component preflight."""

    preflight = getattr(component, "preflight", None)
    if preflight is None:
        return
    if not callable(preflight):
        raise TypeError(f"{label}.preflight must be callable")
    if preflight() is not None:
        raise TypeError(f"{label}.preflight must return None")


def _validate_matrix(value: MatrixRows, shape: tuple[int, int], name: str) -> None:
    """Require one exact finite tuple-backed matrix."""

    rows, columns = shape
    if len(value) != rows or any(len(row) != columns for row in value):
        raise ValueError(f"{name} must have shape {shape}")
    if any(
        isinstance(item, bool) or not math.isfinite(float(item))
        for row in value
        for item in row
    ):
        raise ValueError(f"{name} must contain finite numbers")
