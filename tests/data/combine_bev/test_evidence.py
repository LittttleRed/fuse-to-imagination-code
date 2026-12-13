"""Tests for Combine-BEV VGGT evidence schemas."""

from __future__ import annotations

import pytest

from data.utils.artifacts import ArtifactRef
from data.combine_bev.contracts.evidence import (
    VGGTEstimatedEvidence,
    VGGTGlobalGeometryView,
    VGGTOverlapPair,
    VGGTViewEvidence,
)


_DIGEST = "0" * 64


def _artifact() -> ArtifactRef:
    """Create one deterministic reconstruction artifact reference."""

    return ArtifactRef(
        artifact_id="vggt-bundle",
        artifact_type="vggt/reconstruction-bundle",
        uri="artifacts/vggt/manifest.json",
        sha256=_DIGEST,
    )


def _views() -> tuple[VGGTViewEvidence, ...]:
    """Create two view evidence records."""

    return (
        VGGTViewEvidence(
            image_id="1",
            view_index=0,
            num_points=100,
            conf_threshold=1.0,
            confidence_summary={"p95": 1.25},
        ),
        VGGTViewEvidence(
            image_id="2",
            view_index=1,
            num_points=120,
            conf_threshold=1.1,
            confidence_summary={"p95": 1.31},
        ),
    )


def _global_views() -> tuple[VGGTGlobalGeometryView, ...]:
    """Create two non-selectable global geometry artifacts."""

    return tuple(
        VGGTGlobalGeometryView(
            view_id=f"global_geometry_view_{index:02d}",
            source_image_ids=(str(index),),
            center=(float(index - 1), 0.0, 0.0),
            forward=(0.0, 0.0, 1.0),
            y_down=(0.0, 1.0, 0.0),
            artifact=ArtifactRef(
                artifact_id=f"geometry-{index}",
                artifact_type="image/png",
                uri=f"artifacts/geometry-{index}.png",
                sha256=_DIGEST,
            ),
        )
        for index in (1, 2)
    )


def test_vggt_estimated_evidence_serializes_json_contract() -> None:
    """Serialize reconstruction artifacts, view summaries, and overlap pairs."""

    evidence = VGGTEstimatedEvidence(
        reconstruction_bundle=_artifact(),
        scene_scale=2.5,
        views=_views(),
        overlap_pairs=(
            VGGTOverlapPair(
                image_ids=("1", "2"),
                rank=1,
                score=0.42,
                left_overlap_rate=0.4,
                right_overlap_rate=0.44,
                distance_threshold=0.05,
            ),
        ),
        global_geometry_views=_global_views(),
        method={"model": "VGGT-1B", "conf_percentile": 70},
    )

    payload = evidence.to_dict()

    assert payload["scene_scale"] == 2.5
    assert payload["views"][0]["image_id"] == "1"
    assert payload["overlap_pairs"][0]["score"] == 0.42
    assert payload["global_geometry_views"][0]["role"] == (
        "global_3d_geometry_reference_only"
    )
    assert payload["method"] == {"model": "VGGT-1B", "conf_percentile": 70}


def test_overlap_pair_rejects_invalid_scores_or_self_pairs() -> None:
    """Fail closed on malformed overlap metrics."""

    with pytest.raises(ValueError, match="distinct"):
        VGGTOverlapPair(
            image_ids=("1", "1"),
            rank=1,
            score=0.2,
            left_overlap_rate=0.2,
            right_overlap_rate=0.2,
            distance_threshold=0.05,
        )
    with pytest.raises(ValueError, match="between 0 and 1"):
        VGGTOverlapPair(
            image_ids=("1", "2"),
            rank=1,
            score=1.2,
            left_overlap_rate=0.2,
            right_overlap_rate=0.2,
            distance_threshold=0.05,
        )


def test_estimated_evidence_requires_known_pair_image_ids() -> None:
    """Reject overlap pairs that are not tied to declared views."""

    with pytest.raises(ValueError, match="unknown image ids"):
        VGGTEstimatedEvidence(
            reconstruction_bundle=_artifact(),
            scene_scale=1.0,
            views=_views(),
            overlap_pairs=(
                VGGTOverlapPair(
                    image_ids=("1", "9"),
                    rank=1,
                    score=0.2,
                    left_overlap_rate=0.2,
                    right_overlap_rate=0.2,
                    distance_threshold=0.05,
                ),
            ),
            global_geometry_views=_global_views(),
        )


def test_estimated_evidence_requires_global_views_to_partition_sources() -> None:
    """Reject geometry references that omit an original source camera."""

    with pytest.raises(ValueError, match="partition all"):
        VGGTEstimatedEvidence(
            reconstruction_bundle=_artifact(),
            scene_scale=1.0,
            views=_views(),
            overlap_pairs=(),
            global_geometry_views=(_global_views()[0],),
        )
