"""Deterministic routing for simple Combine-BEV source-image sets."""

from __future__ import annotations

from collections.abc import Sequence


def direct_annotation_image_ids(
    source_image_ids: Sequence[str],
) -> tuple[str, ...]:
    """Route every two- or three-image record directly to annotation."""

    image_ids = tuple(source_image_ids)
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("source_image_ids must be unique")
    if len(image_ids) in (2, 3):
        return image_ids
    return ()


def direct_annotation_routing_config() -> dict[str, object]:
    """Return the portable fixed-routing policy for build provenance."""

    return {
        "two_image": "single_stage_all_sources",
        "three_image": "single_stage_all_sources",
        "three_image_overlap_routing": "disabled",
    }
