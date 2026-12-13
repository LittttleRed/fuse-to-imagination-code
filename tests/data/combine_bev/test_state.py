"""Tests for portable Combine-BEV state records."""

from __future__ import annotations

import pytest

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    FusionPoolOverlapItem,
    GenerationAttempt,
    ImagePoolEntry,
    VerifierComponent,
    VerifierSummary,
    VisualTrajectoryState,
)
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


def _artifact(artifact_id: str = "artifact") -> ArtifactRef:
    """Return a small deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _guide_artifacts() -> GeometryGuideArtifacts:
    """Return one deterministic persisted geometry-guide bundle."""

    return GeometryGuideArtifacts(
        geometry_guide=_artifact("guide"),
        unannotated_geometry_guide=_artifact("clean-guide"),
        annotated_selected_images=(
            _artifact("annotated-1"),
            _artifact("annotated-2"),
        ),
        key_object_markers=_artifact("markers"),
    )


def test_visual_trajectory_state_serializes_portable_json() -> None:
    """Serialize accepted and rejected state fields without embedded payloads."""

    source = ImagePoolEntry(
        image_id="1",
        kind="source",
        source_image_ids=("1",),
        media_id="m0",
    )
    generated = ImagePoolEntry(
        image_id="3",
        kind="generated",
        source_image_ids=("1", "2"),
        parent_image_ids=("1", "2"),
        artifact=_artifact("helper"),
    )
    verifier = VerifierSummary(
        verifier_name="vggt_confidence",
        passed=True,
        metrics={"p95": 1.25},
    )
    attempt = GenerationAttempt(
        attempt_id="attempt-001",
        selected_image_ids=("1", "2"),
        key_objects=(
            PlannerKeyObject("1", "sofa", (500, 500)),
            PlannerKeyObject("2", "sofa", (400, 500)),
        ),
        status="accepted",
        generated_image=_artifact("helper"),
        verifier_summaries=(verifier,),
        guide_artifacts=_guide_artifacts(),
    )

    state = VisualTrajectoryState(
        status="accepted",
        image_pool=(source, generated),
        attempts=(attempt,),
        stop_reason="planner_stop",
    )

    assert state.to_dict()["status"] == "accepted"
    assert state.to_dict()["attempts"][0]["verifier_summaries"][0]["metrics"] == {
        "p95": 1.25
    }
    assert state.to_dict()["attempts"][0]["key_objects"][0] == {
        "image_id": "1",
        "object_name": "sofa",
        "point_xy": [500, 500],
    }
    assert (
        state.to_dict()["attempts"][0]["annotated_selected_images"][0]["artifact_id"]
        == "annotated-1"
    )
    assert (
        state.to_dict()["attempts"][0]["unannotated_geometry_guide"]["artifact_id"]
        == "clean-guide"
    )


def test_pool_overlap_evidence_uses_stage6_event_shape() -> None:
    """Serialize planner overlap evidence with three significant digits."""

    evidence = FusionPoolOverlapEvidence(
        distance_threshold_ratio=0.02004,
        items=(
            FusionPoolOverlapItem(
                image_id="1",
                kind="original",
                roles=("parent",),
                overlap_score=0.01924,
            ),
            FusionPoolOverlapItem(
                image_id="4",
                kind="fusion",
                roles=("parent", "fusion"),
                overlap_score=0.54321,
            ),
        ),
    )

    assert evidence.to_dict() == {
        "description": (
            "3D overlap between the new fusion and every parent plus every other "
            "active fusion."
        ),
        "distance_threshold_ratio": 0.02,
        "items": [
            {
                "image_id": "1",
                "kind": "original",
                "roles": ["parent"],
                "overlap_score": 0.0192,
            },
            {
                "image_id": "4",
                "kind": "fusion",
                "roles": ["parent", "fusion"],
                "overlap_score": 0.543,
            },
        ],
    }


def test_verifier_summary_serializes_structured_components() -> None:
    """Expose component-level verifier signals for reward attribution."""

    summary = VerifierSummary(
        verifier_name="vggt_confidence",
        passed=True,
        metrics={"p95": 1.25},
        components=(
            VerifierComponent(
                name="helper_world_points_confidence",
                signal_class="estimated",
                passed=True,
                score=1.25,
                threshold=1.2,
                diagnostics={"selection_metric": "p95"},
                uncertainty={"p99": 1.6},
            ),
        ),
    )

    assert summary.to_dict()["components"] == [
        {
            "name": "helper_world_points_confidence",
            "signal_class": "estimated",
            "passed": True,
            "score": 1.25,
            "threshold": 1.2,
            "diagnostics": {"selection_metric": "p95"},
            "uncertainty": {"p99": 1.6},
        }
    ]


def test_rejected_attempt_requires_reason() -> None:
    """Require explicit diagnostics when verifier rejects a helper candidate."""

    with pytest.raises(ValueError, match="reason"):
        GenerationAttempt(
            attempt_id="attempt-001",
            selected_image_ids=("1", "2"),
            key_objects=(
                PlannerKeyObject("1", "sofa", (500, 500)),
                PlannerKeyObject("2", "sofa", (400, 500)),
            ),
            status="rejected",
            generated_image=_artifact("bad-helper"),
            verifier_summaries=(),
            guide_artifacts=_guide_artifacts(),
        )


def test_generated_image_pool_entry_requires_artifact() -> None:
    """Keep generated images tied to durable artifact references."""

    with pytest.raises(ValueError, match="artifact"):
        ImagePoolEntry(
            image_id="3",
            kind="generated",
            source_image_ids=("1", "2"),
            parent_image_ids=("1", "2"),
        )
