"""Tests for verifier-approved visual-action replay."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.reasoning.replay import (
    IncompleteActionLineage,
    build_verified_action_replay,
)
from data.utils.artifact_store import LocalArtifactStore


def _fixture(
    tmp_path: Path,
) -> tuple[
    ProcessedRecord,
    SpatialInterleaveManifest,
    dict[str, object],
    dict[str, object],
]:
    """Build one two-step BEV DAG followed by one target view."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    ancestor = store.put_pil_image("fusion-ancestor", Image.new("RGB", (4, 4)))
    final = store.put_pil_image("fusion-final", Image.new("RGB", (4, 4)))
    target = store.put_pil_image("target-final", Image.new("RGB", (4, 4)))
    record = ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("source-1", "png", "image/png", b"source-one"),
            MediaInput("source-2", "png", "image/png", b"source-two"),
            MediaInput(
                "combine_bev_helper_3",
                "png",
                "image/png",
                store.path_for(ancestor),
            ),
            MediaInput(
                "combine_bev_helper_4",
                "png",
                "image/png",
                store.path_for(final),
            ),
            MediaInput(
                "target_view_001",
                "png",
                "image/png",
                store.path_for(target),
            ),
        ),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={},
    )
    manifest = SpatialInterleaveManifest(
        question="Question?",
        answer="left",
        images=(
            SpatialInterleaveImage("1", "source-1"),
            SpatialInterleaveImage("2", "source-2"),
        ),
    )
    trajectory = {
        "state": {
            "image_pool": [
                {
                    "image_id": "1",
                    "kind": "source",
                    "media_id": "source-1",
                },
                {
                    "image_id": "2",
                    "kind": "source",
                    "media_id": "source-2",
                },
                {
                    "image_id": "3",
                    "kind": "generated",
                    "parent_image_ids": ["1", "2"],
                    "artifact": ancestor.to_dict(),
                },
                {
                    "image_id": "4",
                    "kind": "generated",
                    "parent_image_ids": ["3", "2"],
                    "artifact": final.to_dict(),
                },
            ],
            "attempts": [
                {
                    "attempt_id": "attempt-1",
                    "selected_image_ids": ["1", "2"],
                    "status": "accepted",
                    "generated_image": ancestor.to_dict(),
                },
                {
                    "attempt_id": "attempt-2",
                    "selected_image_ids": ["3", "2"],
                    "status": "accepted",
                    "generated_image": final.to_dict(),
                },
            ],
        }
    }
    target_view = {
        "status": "accepted",
        "accepted_views": [
            {
                "candidate_id": "target-view-candidate-0001",
                "media_id": "target_view_001",
                "artifact": target.to_dict(),
                "planner_reason_summary": "从门口观察桌椅前后关系。",
                "requested_camera": {
                    "position": [987.654, 2.0, 3.0],
                    "look_at": [0.0, 0.0, 0.0],
                },
            }
        ],
    }
    return record, manifest, trajectory, target_view


def test_replay_includes_all_accepted_bev_generations(tmp_path: Path) -> None:
    """Replay every accepted generation in deterministic image-pool order."""

    record, manifest, trajectory, target_view = _fixture(tmp_path)

    steps = build_verified_action_replay(
        record,
        manifest,
        trajectory,
        target_view,
    )

    assert [step.helper_media_id for step in steps] == [
        "combine_bev_helper_3",
        "combine_bev_helper_4",
        "target_view_001",
    ]
    assert steps[0].lineage_role == "final_visible"
    assert steps[1].parent_media_ids == (
        "combine_bev_helper_3",
        "source-2",
    )
    assert steps[2].camera_intent == "从门口观察桌椅前后关系。"
    assert steps[2].provenance["requested_camera"]["position"][0] == 987.654


@pytest.mark.parametrize("status", ("skipped", "abstained"))
def test_replay_uses_bev_only_when_target_view_is_unavailable(
    tmp_path: Path,
    status: str,
) -> None:
    """Keep valid BEV reasoning when target-view filtering or synthesis stops."""

    record, manifest, trajectory, _ = _fixture(tmp_path)

    steps = build_verified_action_replay(
        record,
        manifest,
        trajectory,
        {"status": status},
    )

    assert [step.action_kind for step in steps] == ["combine_bev", "combine_bev"]
    assert [step.helper_media_id for step in steps] == [
        "combine_bev_helper_3",
        "combine_bev_helper_4",
    ]


def test_replay_abstains_instead_of_inventing_missing_lineage(
    tmp_path: Path,
) -> None:
    """Reject a final fusion whose accepted ancestor attempt is absent."""

    record, manifest, trajectory, target_view = _fixture(tmp_path)
    trajectory["state"]["attempts"] = trajectory["state"]["attempts"][1:]

    with pytest.raises(IncompleteActionLineage, match="no matching accepted attempt"):
        build_verified_action_replay(
            record,
            manifest,
            trajectory,
            target_view,
        )


def test_replay_rejects_numeric_camera_data_inside_semantic_intent(
    tmp_path: Path,
) -> None:
    """Keep coordinates out even when planner prose accidentally repeats them."""

    record, manifest, trajectory, target_view = _fixture(tmp_path)
    target_view["accepted_views"][0]["planner_reason_summary"] = (
        "将相机放到 x=0.25 后观察桌子。"
    )

    with pytest.raises(IncompleteActionLineage, match="numeric pose"):
        build_verified_action_replay(
            record,
            manifest,
            trajectory,
            target_view,
        )
