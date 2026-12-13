"""Tests for Combine-BEV image-pool helpers."""

from __future__ import annotations

import pytest

from data.utils.artifacts import ArtifactRef
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import (
    next_generated_image_id,
    register_generated_image,
    source_image_pool,
)
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    FusionPoolOverlapItem,
)


_DIGEST = "0" * 64


def _artifact(artifact_id: str = "helper") -> ArtifactRef:
    """Create one deterministic generated-image artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _manifest() -> CombineBevManifest:
    """Create one minimal multi-image manifest."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
            CombineBevImage(image_id="3", media_id="m3"),
        ),
    )


def test_source_image_pool_uses_manifest_order_and_media_refs() -> None:
    """Initialize planner source images from the manifest."""

    pool = source_image_pool(_manifest())

    assert [entry.image_id for entry in pool] == ["1", "2", "3"]
    assert [entry.media_id for entry in pool] == ["m1", "m2", "m3"]
    assert all(entry.kind == "source" for entry in pool)


def test_register_generated_image_allocates_next_numeric_id() -> None:
    """Append one helper image with merged source-image lineage."""

    pool = source_image_pool(_manifest())
    updated = register_generated_image(
        pool,
        selected_image_ids=("2", "3"),
        artifact=_artifact(),
    )

    generated = updated[-1]
    assert generated.image_id == "4"
    assert generated.kind == "generated"
    assert generated.parent_image_ids == ("2", "3")
    assert generated.source_image_ids == ("2", "3")
    assert next_generated_image_id(updated) == "5"


def test_register_generated_image_preserves_nested_lineage_order() -> None:
    """Merge lineage from selected generated and source images deterministically."""

    pool = source_image_pool(_manifest())
    with_helper = register_generated_image(
        pool,
        selected_image_ids=("1", "3"),
        artifact=_artifact("helper-4"),
    )
    updated = register_generated_image(
        with_helper,
        selected_image_ids=("4", "2"),
        artifact=_artifact("helper-5"),
    )

    assert updated[-1].image_id == "5"
    assert updated[-1].parent_image_ids == ("4", "2")
    assert updated[-1].source_image_ids == ("1", "3", "2")


def test_register_generated_image_validates_pool_overlap_roles() -> None:
    """Require overlap evidence for direct parents and every active fusion."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "3"),
        artifact=_artifact("helper-4"),
    )
    evidence = FusionPoolOverlapEvidence(
        distance_threshold_ratio=0.02,
        items=(
            FusionPoolOverlapItem("2", "original", ("parent",), 0.1),
            FusionPoolOverlapItem("4", "fusion", ("parent", "fusion"), 0.2),
        ),
    )

    updated = register_generated_image(
        pool,
        selected_image_ids=("4", "2"),
        artifact=_artifact("helper-5"),
        overlap_with_pool_images=evidence,
    )

    assert updated[-1].overlap_with_pool_images == evidence

    invalid = FusionPoolOverlapEvidence(
        distance_threshold_ratio=0.02,
        items=(
            FusionPoolOverlapItem("2", "original", ("parent",), 0.1),
            FusionPoolOverlapItem("4", "fusion", ("parent",), 0.2),
        ),
    )
    with pytest.raises(ValueError, match="kind or roles"):
        register_generated_image(
            pool,
            selected_image_ids=("4", "2"),
            artifact=_artifact("bad-helper"),
            overlap_with_pool_images=invalid,
        )


def test_register_generated_image_requires_known_unique_selection() -> None:
    """Reject unknown or duplicate selections before building helper lineage."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact(),
    )
    with pytest.raises(ValueError, match="unknown"):
        register_generated_image(
            pool,
            selected_image_ids=("3", "99"),
            artifact=_artifact("bad-helper"),
        )
    with pytest.raises(ValueError, match="unique"):
        register_generated_image(
            pool,
            selected_image_ids=("1", "1"),
            artifact=_artifact("bad-helper"),
        )
