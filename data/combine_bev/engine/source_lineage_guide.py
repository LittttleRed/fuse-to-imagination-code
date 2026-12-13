"""Use original source lineages for geometry while preserving fusion inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import ImagePoolEntry
from data.combine_bev.engine.guide import CombineBevGeometryGuideRenderer
from data.combine_bev.engine.key_object_guidance import (
    _draw_key_object_annotation,
    _load_annotation_font,
)
from data.combine_bev.engine.loop import BevKeyObjectAnnotator, BevTrajectoryContext
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import ProcessedRecord
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import (
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    LocalArtifactStore,
)
from data.utils.artifacts import ArtifactRef


_KEY_OBJECT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 25, 75),
    (0, 130, 200),
    (60, 180, 75),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 180, 0),
    (0, 128, 128),
    (170, 110, 40),
)


@dataclass(frozen=True)
class _PreparedSourceGuide:
    """Retain one source-only request between prepare and render."""

    source_context: BevTrajectoryContext
    source_image_ids: tuple[str, ...]
    priority_image_ids: tuple[str, ...]
    source_key_objects: tuple[PlannerKeyObject, ...]


@dataclass
class SourceLineageGeometryGuideRenderer:
    """Exclude fusion pixels from guide VGGT while keeping verifier VGGT intact."""

    verifier_renderer: CombineBevGeometryGuideRenderer
    source_renderer: CombineBevGeometryGuideRenderer
    key_object_annotator: BevKeyObjectAnnotator
    artifact_store: LocalArtifactStore
    name: str = "source_lineage_geometry_guide"
    version: str = "v3"
    _prepared: dict[tuple[str, int], _PreparedSourceGuide | None] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def build_config(self) -> dict[str, object]:
        """Return the split guide/verifier reconstruction policy."""

        return {
            "policy": "expand_selected_fusions_to_original_sources/v3",
            "seedream_selection": "actual_selected_source_or_fusion_images",
            "geometry_guide_vggt": "recursive_original_source_lineage",
            "geometry_camera_vote": "direct_new_sources_only_else_global_maximum",
            "verifier_vggt": "actual_selected_pool_images",
            "verifier_renderer": provider_identity(self.verifier_renderer),
            "source_renderer": provider_identity(self.source_renderer),
            "key_object_annotator": provider_identity(self.key_object_annotator),
        }

    def preflight(self) -> None:
        """Validate both renderers and the annotation cache."""

        self.verifier_renderer.preflight()
        self.source_renderer.preflight()
        preflight = getattr(self.key_object_annotator, "preflight", None)
        if callable(preflight) and preflight() is not None:
            raise TypeError("key_object_annotator.preflight must return None")

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
    ) -> None:
        """Prepare actual-input verifier state and optional source-only guide state."""

        key = (record.record_id, attempt_index)
        if key in self._prepared:
            raise RuntimeError(f"duplicate source-lineage guide preparation: {key}")
        await self.verifier_renderer.prepare(
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            key_objects,
            attempt_index,
        )
        if not _selection_contains_fusion(context.image_pool, selected_image_ids):
            self._prepared[key] = None
            return

        source_image_ids, priority_image_ids = source_image_groups_for_selection(
            context.image_pool,
            selected_image_ids,
        )
        source_context = replace(
            context,
            image_pool=tuple(
                entry for entry in context.image_pool if entry.kind == "source"
            ),
        )
        source_key_objects = tuple(
            await self.key_object_annotator.annotate_key_objects(
                record,
                manifest,
                source_context,
                source_image_ids,
            )
        )
        await self.source_renderer.prepare(
            record,
            manifest,
            estimated_evidence,
            source_context,
            source_image_ids,
            source_key_objects,
            attempt_index,
            priority_image_ids=priority_image_ids,
        )
        self._prepared[key] = _PreparedSourceGuide(
            source_context=source_context,
            source_image_ids=source_image_ids,
            priority_image_ids=priority_image_ids,
            source_key_objects=source_key_objects,
        )

    async def render(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        key_objects: tuple[PlannerKeyObject, ...],
        attempt_index: int,
    ) -> GeometryGuideArtifacts:
        """Render source-lineage geometry and locally annotate actual inputs."""

        key = (record.record_id, attempt_index)
        if key not in self._prepared:
            raise RuntimeError(f"source-lineage guide was not prepared: {key}")
        prepared = self._prepared[key]
        if prepared is None:
            return await self.verifier_renderer.render(
                record,
                manifest,
                estimated_evidence,
                context,
                selected_image_ids,
                key_objects,
                attempt_index,
            )

        source_artifacts = await self.source_renderer.render(
            record,
            manifest,
            estimated_evidence,
            prepared.source_context,
            prepared.source_image_ids,
            prepared.source_key_objects,
            attempt_index,
            priority_image_ids=prepared.priority_image_ids,
        )
        selected_artifacts = await self._annotate_seedream_selection(
            record,
            context,
            selected_image_ids=selected_image_ids,
            key_objects=key_objects,
            attempt_index=attempt_index,
        )
        return GeometryGuideArtifacts(
            geometry_guide=source_artifacts.geometry_guide,
            unannotated_geometry_guide=(
                source_artifacts.unannotated_geometry_guide
            ),
            annotated_selected_images=selected_artifacts,
            key_object_markers=source_artifacts.key_object_markers,
        )

    def prepare_retry(
        self,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Expose both prepared reconstructions to one later generation retry."""

        self.verifier_renderer.prepare_retry(
            record_id,
            guide_attempt_index,
            attempt_index,
        )
        if self._prepared.get((record_id, guide_attempt_index)) is not None:
            self.source_renderer.prepare_retry(
                record_id,
                guide_attempt_index,
                attempt_index,
            )

    def release_selection(self, record_id: str, guide_attempt_index: int) -> None:
        """Release both reconstruction caches after generation Pass@K."""

        self.verifier_renderer.release_selection(record_id, guide_attempt_index)
        prepared = self._prepared.pop((record_id, guide_attempt_index), None)
        if prepared is not None:
            self.source_renderer.release_selection(record_id, guide_attempt_index)

    def clear_record(self, record_id: str) -> None:
        """Release incomplete state from both renderers."""

        self.verifier_renderer.clear_record(record_id)
        self.source_renderer.clear_record(record_id)
        stale = [key for key in self._prepared if key[0] == record_id]
        for key in stale:
            self._prepared.pop(key, None)

    async def _annotate_seedream_selection(
        self,
        record: ProcessedRecord,
        context: BevTrajectoryContext,
        *,
        selected_image_ids: Sequence[str],
        key_objects: Sequence[PlannerKeyObject],
        attempt_index: int,
    ) -> tuple[ArtifactRef, ...]:
        """Draw cached points directly without sending fusion pixels through VGGT."""

        pool_by_id = {entry.image_id: entry for entry in context.image_pool}
        color_by_name: dict[str, tuple[int, int, int]] = {}
        artifacts: list[ArtifactRef] = []
        scope = self.artifact_store.scoped(record.id)
        for selected_index, image_id in enumerate(selected_image_ids, start=1):
            entry = pool_by_id.get(image_id)
            if entry is None:
                raise ValueError(f"selected image is absent from pool: {image_id}")
            image_objects = tuple(
                item for item in key_objects if item.image_id == image_id
            )
            payload = await run_cpu_bound(
                _annotated_image_payload,
                record,
                entry,
                image_objects,
                color_by_name,
                self.artifact_store,
                task_name="combine_bev.annotate_seedream_selection",
            )
            artifacts.append(
                await run_io_bound(
                    scope.put_bytes,
                    (
                        f"seedream-selected-{selected_index:02d}-annotated-"
                        f"{attempt_index:04d}"
                    ),
                    payload,
                    artifact_type="image/png",
                    suffix=".png",
                    metadata={
                        "provider": self.name,
                        "version": self.version,
                        "attempt_index": attempt_index,
                        "selected_index": selected_index,
                        "image_id": image_id,
                        "key_object_marker_count": len(image_objects),
                        "vggt_input": False,
                    },
                    retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
                    task_name="combine_bev.persist_seedream_selection",
                )
            )
        return tuple(artifacts)


def source_image_ids_for_selection(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> tuple[str, ...]:
    """Expand selected fusion entries into ordered original source lineages."""

    source_image_ids, _ = source_image_groups_for_selection(
        image_pool,
        selected_image_ids,
    )
    return source_image_ids


def source_image_groups_for_selection(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Expand source lineage and identify direct-new source camera voters."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    selected_entries: list[ImagePoolEntry] = []
    recursive_parent_ids: set[str] = set()
    for image_id in selected_image_ids:
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is absent from pool: {image_id}")
        selected_entries.append(entry)
        if entry.kind == "generated":
            recursive_parent_ids.update(entry.source_image_ids)

    source_ids: list[str] = []
    seen: set[str] = set()
    for entry in selected_entries:
        expanded = (
            (entry.image_id,) if entry.kind == "source" else entry.source_image_ids
        )
        for source_id in expanded:
            source_entry = pool_by_id.get(source_id)
            if source_entry is None or source_entry.kind != "source":
                raise ValueError(
                    f"fusion lineage is not an original image: {source_id}"
                )
            if source_id not in seen:
                seen.add(source_id)
                source_ids.append(source_id)
    if len(source_ids) < 2:
        raise ValueError("source-lineage geometry requires at least two images")
    priority_ids = tuple(
        entry.image_id
        for entry in selected_entries
        if entry.kind == "source" and entry.image_id not in recursive_parent_ids
    )
    return tuple(source_ids), priority_ids


def _selection_contains_fusion(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> bool:
    """Return whether a selection includes any accepted generated image."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    return any(
        pool_by_id[image_id].kind == "generated" for image_id in selected_image_ids
    )


def _annotated_image_payload(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    key_objects: Sequence[PlannerKeyObject],
    color_by_name: dict[str, tuple[int, int, int]],
    artifact_store: LocalArtifactStore,
) -> bytes:
    """Draw normalized cached points on a selected source or fusion image."""

    source = _entry_source(record, entry, artifact_store)
    stream = BytesIO(source) if isinstance(source, bytes) else source
    with Image.open(stream) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _load_annotation_font(image.size)
    occupied_text_boxes: list[tuple[int, int, int, int]] = []
    for key_object in key_objects:
        color = color_by_name.get(key_object.object_name)
        if color is None:
            color = _KEY_OBJECT_PALETTE[len(color_by_name) % len(_KEY_OBJECT_PALETTE)]
            color_by_name[key_object.object_name] = color
        point_xy = (
            key_object.point_xy[0] / 1000.0 * max(image.width - 1, 0),
            key_object.point_xy[1] / 1000.0 * max(image.height - 1, 0),
        )
        _draw_key_object_annotation(
            draw=draw,
            image_size=image.size,
            point_xy=point_xy,
            label=key_object.object_name,
            color=color,
            font=font,
            occupied_text_boxes=occupied_text_boxes,
        )
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _entry_source(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    artifact_store: LocalArtifactStore,
) -> Path | bytes:
    """Resolve one pool entry to its local image payload."""

    if entry.kind == "source":
        for media in record.media:
            if media.media_id == entry.media_id:
                if not isinstance(media.payload, Path | bytes):
                    raise TypeError("source media payload must be Path or bytes")
                return media.payload
        raise ValueError(f"record is missing source media: {entry.media_id}")
    if entry.artifact is None:
        raise ValueError("generated image entry requires an artifact")
    return artifact_store.path_for(entry.artifact)
