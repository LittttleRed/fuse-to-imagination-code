"""Tests for Combine-BEV reconstruction input planning."""

from __future__ import annotations

import pytest

from data.utils.artifacts import ArtifactRef
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import (
    register_generated_image,
    source_image_pool,
)
from data.combine_bev.contracts.reconstruction_plan import (
    BevReconstructionPlan,
    build_bev_reconstruction_plan,
)


_DIGEST = "0" * 64


def _artifact() -> ArtifactRef:
    """Return a deterministic helper artifact."""

    return ArtifactRef(
        artifact_id="helper",
        artifact_type="image/png",
        uri="artifacts/helper.png",
        sha256=_DIGEST,
    )


def _pool() -> tuple:
    """Create an image pool with three source images and one helper."""

    manifest = CombineBevManifest(
        question="Where is the chair?",
        answer="A",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
            CombineBevImage(image_id="3", media_id="m3"),
        ),
    )
    return register_generated_image(
        source_image_pool(manifest),
        selected_image_ids=("1", "2"),
        artifact=_artifact(),
    )


def test_build_plan_places_selected_images_first() -> None:
    """Use the full image pool but put selected views first for rendering."""

    plan = build_bev_reconstruction_plan(
        _pool(),
        selected_image_ids=("4", "2", "1"),
    )

    assert plan == BevReconstructionPlan(
        selected_image_ids=("4", "2", "1"),
        ordered_pool_image_ids=("4", "2", "1", "3"),
        selected_view_indices=(0, 1, 2),
    )
    assert plan.to_dict()["selected_view_indices"] == [0, 1, 2]


def test_build_plan_rejects_missing_or_duplicate_selection() -> None:
    """Fail before a provider can run VGGT with an invalid selected set."""

    with pytest.raises(ValueError, match="unknown"):
        build_bev_reconstruction_plan(_pool(), selected_image_ids=("99", "1"))
    with pytest.raises(ValueError, match="unique"):
        build_bev_reconstruction_plan(_pool(), selected_image_ids=("1", "1"))
    with pytest.raises(ValueError, match="at least two"):
        build_bev_reconstruction_plan(_pool(), selected_image_ids=("1",))
