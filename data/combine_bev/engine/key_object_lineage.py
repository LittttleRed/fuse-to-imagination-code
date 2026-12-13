"""Record-scoped key-object reuse across multi-step fusion plans."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from PIL import Image

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import (
    PlannerKeyObject,
    validate_key_object_coverage,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import ImagePoolEntry
from data.combine_bev.engine.key_object_guidance import (
    annotate_projected_geometry_guide,
)
from data.combine_bev.engine.loop import BevKeyObjectAnnotator, BevTrajectoryContext
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import ProcessedRecord
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


@dataclass
class LineageCachingBevKeyObjectAnnotator:
    """Annotate only newly introduced sources and inherit fusion annotations."""

    annotator: BevKeyObjectAnnotator
    artifact_store: LocalArtifactStore
    max_images_per_request: int = 4
    max_generated_key_objects: int = 2
    name: str = "lineage_caching_bev_key_object_annotator"
    version: str = "v1"
    _annotations: dict[tuple[str, str], tuple[PlannerKeyObject, ...]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Validate the wrapped annotator and bounded request policy."""

        provider_identity(self.annotator)
        if self.max_images_per_request <= 0:
            raise ValueError("max_images_per_request must be positive")
        if self.max_generated_key_objects <= 0:
            raise ValueError("max_generated_key_objects must be positive")

    def build_config(self) -> dict[str, object]:
        """Return the annotation reuse policy for transform hashing."""

        return {
            "annotator": provider_identity(self.annotator),
            "policy": "annotate_direct_new_sources_and_inherit_fusion_parents/v1",
            "max_images_per_request": self.max_images_per_request,
            "max_generated_key_objects": self.max_generated_key_objects,
            "generated_annotation_projection": (
                "reuse_parent_world_markers_in_accepted_guide_camera"
            ),
        }

    def preflight(self) -> None:
        """Validate the wrapped provider without issuing a request."""

        preflight = getattr(self.annotator, "preflight", None)
        if callable(preflight) and preflight() is not None:
            raise TypeError("annotator.preflight must return None")

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Fetch only uncached source points and reuse every known parent point."""

        pool_by_id = {entry.image_id: entry for entry in context.image_pool}
        selected_entries = _selected_entries(pool_by_id, selected_image_ids)
        missing_source_ids = tuple(
            entry.image_id
            for entry in selected_entries
            if entry.kind == "source"
            and (record.record_id, entry.image_id) not in self._annotations
        )
        for batch in _annotation_batches(
            missing_source_ids,
            max_batch_size=self.max_images_per_request,
        ):
            annotations = tuple(
                await self.annotator.annotate_key_objects(
                    record,
                    manifest,
                    context,
                    batch,
                )
            )
            validate_key_object_coverage(annotations, batch)
            for image_id in batch:
                self._annotations[(record.record_id, image_id)] = tuple(
                    item for item in annotations if item.image_id == image_id
                )

        selected_annotations: list[PlannerKeyObject] = []
        for entry in selected_entries:
            cached = self._annotations.get((record.record_id, entry.image_id))
            if cached is None:
                kind = "fusion" if entry.kind == "generated" else "source"
                raise RuntimeError(
                    f"missing inherited {kind} annotation for image {entry.image_id}"
                )
            selected_annotations.extend(cached)
        result = tuple(selected_annotations)
        validate_key_object_coverage(result, selected_image_ids)
        return result

    async def register_generated_image(
        self,
        record: ProcessedRecord,
        *,
        image_id: str,
        generated_image: ArtifactRef,
        guide_artifacts: GeometryGuideArtifacts,
    ) -> None:
        """Project inherited parent markers into one accepted fusion image."""

        marker_payload = await run_io_bound(
            _load_json_object,
            self.artifact_store.path_for(guide_artifacts.key_object_markers),
            task_name="combine_bev.load_inherited_key_object_markers",
        )
        markers = marker_payload.get("markers")
        if not isinstance(markers, Sequence) or isinstance(
            markers, str | bytes | bytearray
        ):
            raise TypeError("key-object marker artifact markers must be an array")
        if not all(isinstance(marker, Mapping) for marker in markers):
            raise TypeError("key-object marker entries must be JSON objects")

        camera = guide_artifacts.geometry_guide.metadata.get("render_camera")
        if not isinstance(camera, Mapping):
            raise TypeError("geometry guide requires render_camera metadata")
        camera_to_world = camera.get("camera_to_world")
        horizontal_fov = camera.get("horizontal_fov_degrees")
        if not isinstance(horizontal_fov, int | float):
            raise TypeError("geometry guide horizontal FOV must be numeric")
        generated_payload = await run_io_bound(
            self.artifact_store.path_for(generated_image).read_bytes,
            task_name="combine_bev.load_generated_image_for_annotation",
        )
        annotations = await run_cpu_bound(
            _project_generated_key_objects,
            generated_payload,
            camera_to_world=camera_to_world,
            horizontal_fov_degrees=float(horizontal_fov),
            markers=tuple(markers),
            image_id=image_id,
            max_objects=self.max_generated_key_objects,
            task_name="combine_bev.project_inherited_key_objects",
        )
        self._annotations[(record.record_id, image_id)] = annotations

    def clear_record(self, record_id: str) -> None:
        """Release annotation lineage once one record has terminated."""

        stale = [key for key in self._annotations if key[0] == record_id]
        for key in stale:
            self._annotations.pop(key, None)
        clear_record = getattr(self.annotator, "clear_record", None)
        if callable(clear_record):
            clear_record(record_id)


def _selected_entries(
    pool_by_id: Mapping[str, ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> tuple[ImagePoolEntry, ...]:
    """Resolve one ordered selection without silently dropping unknown IDs."""

    entries: list[ImagePoolEntry] = []
    for image_id in selected_image_ids:
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is absent from image pool: {image_id}")
        entries.append(entry)
    return tuple(entries)


def _annotation_batches(
    image_ids: Sequence[str],
    *,
    max_batch_size: int,
) -> tuple[tuple[str, ...], ...]:
    """Partition only currently missing source IDs into bounded VLM calls."""

    return tuple(
        tuple(image_ids[offset : offset + max_batch_size])
        for offset in range(0, len(image_ids), max_batch_size)
    )


def _projected_key_objects(
    projection: Mapping[str, object],
    *,
    image_id: str,
    max_objects: int,
) -> tuple[PlannerKeyObject, ...]:
    """Choose visible inherited markers as normalized fusion annotations."""

    image_size = projection.get("image_size")
    markers = projection.get("markers")
    if not isinstance(image_size, Sequence) or len(image_size) != 2:
        raise TypeError("projection image_size must contain width and height")
    width, height = (int(value) for value in image_size)
    if width <= 1 or height <= 1:
        raise ValueError("projection image_size must be at least 2x2")
    if not isinstance(markers, Sequence) or isinstance(
        markers, str | bytes | bytearray
    ):
        raise TypeError("projection markers must be an array")
    visible = [
        marker
        for marker in markers
        if isinstance(marker, Mapping) and marker.get("projection_status") == "visible"
    ]
    visible.sort(
        key=lambda marker: float(marker.get("world_confidence", 0.0)),
        reverse=True,
    )
    annotations: list[PlannerKeyObject] = []
    used_names: set[str] = set()
    for marker in visible:
        object_name = str(marker.get("object_name", ""))
        point = marker.get("guide_pixel_xy")
        if (
            object_name in used_names
            or not isinstance(point, Sequence)
            or len(point) != 2
        ):
            continue
        x = max(0, min(1000, round(float(point[0]) / (width - 1) * 1000)))
        y = max(0, min(1000, round(float(point[1]) / (height - 1) * 1000)))
        annotations.append(
            PlannerKeyObject(
                image_id=image_id,
                object_name=object_name,
                point_xy=(x, y),
            )
        )
        used_names.add(object_name)
        if len(annotations) >= max_objects:
            break
    if not annotations:
        raise ValueError("accepted fusion has no visible inherited key-object marker")
    return tuple(annotations)


def _load_json_object(path: Path) -> Mapping[str, object]:
    """Load one persisted JSON object on the bounded I/O executor."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("key-object marker artifact must contain a JSON object")
    return payload


def _project_generated_key_objects(
    generated_payload: bytes,
    *,
    camera_to_world: object,
    horizontal_fov_degrees: float,
    markers: tuple[Mapping[str, object], ...],
    image_id: str,
    max_objects: int,
) -> tuple[PlannerKeyObject, ...]:
    """Decode one accepted fusion and project inherited world markers into it."""

    with Image.open(BytesIO(generated_payload)) as opened:
        generated = opened.convert("RGB")
    _, projection = annotate_projected_geometry_guide(
        generated,
        camera_to_world=camera_to_world,
        horizontal_fov_degrees=horizontal_fov_degrees,
        markers=markers,
    )
    return _projected_key_objects(
        projection,
        image_id=image_id,
        max_objects=max_objects,
    )
