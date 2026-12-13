"""Tests for direct-new source priority in planned geometry guides."""

from __future__ import annotations

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.excellent_point_geometry import (
    _select_excellent_point_camera_candidate,
)
from data.combine_bev.engine.source_lineage_guide import (
    source_image_groups_for_selection,
)
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


def test_production_policy_aggressively_favors_direct_new_view() -> None:
    """Ignore historical and global coverage when direct-new sources exist."""

    candidates = [
        _candidate(index, history_excellent=100, priority_excellent=20)
        for index in range(16)
    ]
    candidates[1] = _candidate(1, history_excellent=85, priority_excellent=90)
    candidates[2] = _candidate(2, history_excellent=0, priority_excellent=100)

    selection = _select_excellent_point_camera_candidate(
        candidates,
        minimum_excellent_ratio=0.95,
        minimum_scoreable_fraction=0.50,
        priority_view_indices=(1,),
    )

    assert selection["candidate_index"] == 2
    assert selection["priority_view_indices"] == [1]
    assert selection["history_view_vote"] == "disabled"
    assert selection["global_view_vote"] == "disabled"
    assert selection["decision_reason"] == (
        "maximize_direct_new_source_excellent_points_only"
    )


def test_production_policy_prefers_new_view_projected_prominence() -> None:
    """Use projected prominence to break an equal new-point-count tie."""

    candidates = [
        _candidate(
            index,
            history_excellent=90,
            priority_excellent=90,
            priority_projected_coverage=0.10,
        )
        for index in range(16)
    ]
    candidates[1] = _candidate(
        1,
        history_excellent=70,
        priority_excellent=90,
        priority_projected_coverage=0.35,
    )

    selection = _select_excellent_point_camera_candidate(
        candidates,
        minimum_excellent_ratio=0.95,
        minimum_scoreable_fraction=0.50,
        priority_view_indices=(1,),
    )

    assert selection["candidate_index"] == 1
    assert selection["decision_reason"] == (
        "maximize_direct_new_source_excellent_points_only"
    )


def test_production_policy_without_priority_uses_maximum_excellent_count() -> None:
    """Do not apply the former 95-percent mean-angle second-stage override."""

    candidates = [
        _candidate(index, history_excellent=70, priority_excellent=20)
        for index in range(16)
    ]
    candidates[3] = _candidate(3, history_excellent=100, priority_excellent=100)
    candidates[4] = _candidate(4, history_excellent=99, priority_excellent=99)
    candidates[3]["excellent_points"]["mean_scoreable_direction_angle_degrees"] = 80.0
    candidates[4]["excellent_points"]["mean_scoreable_direction_angle_degrees"] = 1.0

    selection = _select_excellent_point_camera_candidate(
        candidates,
        minimum_excellent_ratio=0.95,
        minimum_scoreable_fraction=0.50,
    )

    assert selection["candidate_index"] == 3
    assert selection["second_stage_candidate_indices"] == []
    assert selection["decision_reason"] == "maximum_visible_excellent_points"


def test_source_lineage_marks_direct_sources_as_new_and_fusion_parents_as_history() -> (
    None
):
    """Keep direct inputs separate from recursively expanded fusion lineage."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact("fusion-4"),
        image_id="4",
    )
    source_ids, priority_ids = source_image_groups_for_selection(pool, ("3", "4"))

    assert source_ids == ("3", "1", "2")
    assert priority_ids == ("3",)


def test_source_lineage_does_not_mark_repeated_fusion_parent_as_new() -> None:
    """Treat a direct source already present in a selected fusion as history."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact("fusion-4"),
        image_id="4",
    )
    source_ids, priority_ids = source_image_groups_for_selection(pool, ("1", "4"))

    assert source_ids == ("1", "2")
    assert priority_ids == ()


def _manifest() -> CombineBevManifest:
    """Create one three-source manifest for lineage tests."""

    return CombineBevManifest(
        question="Where is the object?",
        answer="A",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, 4)
        ),
    )


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one deterministic generated-image artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _candidate(
    index: int,
    *,
    history_excellent: int,
    priority_excellent: int,
    priority_projected_coverage: float = 0.0,
) -> dict[str, object]:
    """Build one compact two-view candidate with equal point budgets."""

    total_excellent = history_excellent + priority_excellent
    return {
        "candidate_index": index,
        "anchor_label": f"candidate-{index}",
        "excellent_points": {
            "excellent_point_count": total_excellent,
            "excellent_point_ratio": total_excellent / 200,
            "scoreable_unoccluded_points": 200,
            "mean_scoreable_direction_angle_degrees": 20.0,
            "per_source_view": [
                {
                    "view_index": 0,
                    "input_points": 100,
                    "scoreable_points": 100,
                    "excellent_points": history_excellent,
                    "excellent_ratio": history_excellent / 100,
                    "scoreable_input_coverage": 1.0,
                    "excellent_input_coverage": history_excellent / 100,
                    "projected_grid_coverage_ratio": 0.1,
                    "projected_bounding_box_ratio": 0.1,
                    "mean_scoreable_direction_angle_degrees": 20.0,
                },
                {
                    "view_index": 1,
                    "input_points": 100,
                    "scoreable_points": 100,
                    "excellent_points": priority_excellent,
                    "excellent_ratio": priority_excellent / 100,
                    "scoreable_input_coverage": 1.0,
                    "excellent_input_coverage": priority_excellent / 100,
                    "projected_grid_coverage_ratio": priority_projected_coverage,
                    "projected_bounding_box_ratio": priority_projected_coverage,
                    "mean_scoreable_direction_angle_degrees": 20.0,
                },
            ],
        },
        "occlusion_severity": {
            "behind_pairs_per_positive_control": float(index),
        },
    }
