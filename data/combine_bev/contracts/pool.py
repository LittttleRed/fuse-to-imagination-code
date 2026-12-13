"""Image-pool helpers for Combine-BEV planning loops."""

from __future__ import annotations

from collections.abc import Sequence

from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    ImagePoolEntry,
)
from data.utils.artifacts import ArtifactRef
from data.utils.path import validate_path_segment


def source_image_pool(manifest: CombineBevManifest) -> tuple[ImagePoolEntry, ...]:
    """Create the initial planner image pool from ordered source images."""

    return tuple(
        ImagePoolEntry(
            image_id=image.image_id,
            kind="source",
            source_image_ids=(image.image_id,),
            media_id=image.media_id,
        )
        for image in manifest.images
    )


def register_generated_image(
    image_pool: Sequence[ImagePoolEntry],
    *,
    selected_image_ids: Sequence[str],
    artifact: ArtifactRef,
    image_id: str | None = None,
    overlap_with_pool_images: FusionPoolOverlapEvidence | None = None,
) -> tuple[ImagePoolEntry, ...]:
    """Append one generated image while preserving existing pool entries."""

    selected_entries = _lookup_selected_entries(image_pool, selected_image_ids)
    next_image_id = image_id or next_generated_image_id(image_pool)
    _validate_new_image_id(next_image_id, image_pool)
    if overlap_with_pool_images is not None:
        _validate_pool_overlap(
            overlap_with_pool_images,
            selected_entries=selected_entries,
            image_pool=image_pool,
        )
    return (
        *tuple(image_pool),
        ImagePoolEntry(
            image_id=next_image_id,
            kind="generated",
            source_image_ids=_merged_source_image_ids(selected_entries),
            parent_image_ids=tuple(entry.image_id for entry in selected_entries),
            artifact=artifact,
            overlap_with_pool_images=overlap_with_pool_images,
        ),
    )


def next_generated_image_id(image_pool: Sequence[ImagePoolEntry]) -> str:
    """Allocate the next numeric planner image id."""

    max_id = 0
    for entry in image_pool:
        if not entry.image_id.isdecimal():
            raise ValueError(f"image ids must be numeric: {entry.image_id}")
        max_id = max(max_id, int(entry.image_id))
    return str(max_id + 1)


def _validate_new_image_id(
    image_id: str,
    image_pool: Sequence[ImagePoolEntry],
) -> None:
    """Validate one image id before adding it to the pool."""

    validate_path_segment(image_id, "image_id")
    if not image_id.isdecimal():
        raise ValueError("generated image ids must be numeric")
    if image_id in {entry.image_id for entry in image_pool}:
        raise ValueError(f"duplicate image id: {image_id}")


def _lookup_selected_entries(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> tuple[ImagePoolEntry, ...]:
    """Resolve selected image ids into pool entries."""

    selected = tuple(str(image_id).strip() for image_id in selected_image_ids)
    if len(selected) < 2:
        raise ValueError("generated images require at least two selected images")
    if len(set(selected)) != len(selected):
        raise ValueError("selected image ids must be unique")

    entries_by_id = {entry.image_id: entry for entry in image_pool}
    entries: list[ImagePoolEntry] = []
    for image_id in selected:
        validate_path_segment(image_id, "selected_image_id")
        entry = entries_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is unknown: {image_id}")
        entries.append(entry)
    return tuple(entries)


def _merged_source_image_ids(
    entries: Sequence[ImagePoolEntry],
) -> tuple[str, ...]:
    """Merge source-image lineage while preserving first-seen order."""

    merged: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        for source_image_id in entry.source_image_ids:
            if source_image_id not in seen:
                merged.append(source_image_id)
                seen.add(source_image_id)
    return tuple(merged)


def _validate_pool_overlap(
    evidence: FusionPoolOverlapEvidence,
    *,
    selected_entries: Sequence[ImagePoolEntry],
    image_pool: Sequence[ImagePoolEntry],
) -> None:
    """Validate pool-overlap targets and roles against the active image pool."""

    expected: dict[str, tuple[str, set[str]]] = {}
    for entry in selected_entries:
        kind = "original" if entry.kind == "source" else "fusion"
        expected[entry.image_id] = (kind, {"parent"})
    for entry in image_pool:
        if entry.kind != "generated":
            continue
        kind, roles = expected.get(entry.image_id, ("fusion", set()))
        expected[entry.image_id] = (kind, {*roles, "fusion"})

    actual = {item.image_id: item for item in evidence.items}
    if set(actual) != set(expected):
        raise ValueError(
            "pool-overlap items must cover every parent and active fusion image"
        )
    for image_id, (kind, roles) in expected.items():
        item = actual[image_id]
        if item.kind != kind or set(item.roles) != roles:
            raise ValueError(
                f"pool-overlap kind or roles do not match image {image_id}"
            )
