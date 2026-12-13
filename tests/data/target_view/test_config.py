"""Tests for target-view algorithm configuration contracts."""

from __future__ import annotations

import pytest

from data.target_view.contracts.config import TargetViewConfig


def test_default_config_serializes_every_effective_section() -> None:
    """Expose complete defaults for deterministic build identity."""

    config = TargetViewConfig().to_dict()

    assert config["entry_filter"] == {
        "max_response_validation_attempts": 3,
        "temperature": 0.0,
        "request_timeout_seconds": 120.0,
    }
    assert config["key_objects"] == {
        "max_objects": 8,
        "temperature": 0.0,
        "request_timeout_seconds": 120.0,
    }
    assert config["planner"] == {
        "max_planner_steps": 4,
        "max_orientation_queries": 1,
        "max_action_validation_attempts": 3,
        "temperature": 0.0,
    }
    assert config["orientation"] == {
        "confidence_threshold": 0.5,
        "crop_padding_ratio": 0.1,
    }
    assert config["scene_evidence"]["max_global_views"] == 0
    assert config["candidate"]["point_radius"] == 1
    assert config["candidate"]["fov_degrees"] == 90.0
    assert config["scene_evidence"]["confidence_percentile"] == 15.0
    assert config["candidate"]["confidence_percentile"] == 15.0
    assert config["candidate"]["depth_near_percentile"] == 2.0
    assert config["candidate"]["depth_far_percentile"] == 98.0
    assert config["candidate"]["blank_ratio_threshold"] == 0.90
    assert config["candidate"]["near_camera_cone_enabled"] is True
    assert config["candidate"]["duplicate_position_tolerance_scene_ratio"] == 0.01
    assert config["candidate"]["duplicate_forward_tolerance_degrees"] == 3.0
    assert config["candidate"]["lab_cleanup"]["delta_e_threshold"] == 30.0
    assert config["candidate"]["lab_cleanup"]["enabled"] is True
    assert "helper_projection" not in config
    assert "helper_warp" not in config
    assert config["generation"] == {
        "max_attempts": 2,
        "max_accepted_views": 2,
        "include_bev_helpers": True,
        "max_scene_points": 1_200_000,
        "point_confidence_percentile": 5.0,
        "trajectory_frames": 21,
        "render_width": 768,
        "render_height": 576,
    }
    assert config["verification"] == {
        "camera_full_rotation_threshold_degrees": 30.0,
        "camera_position_threshold_scene_ratio": 0.1,
    }


def test_config_parses_nested_overrides_without_dropping_defaults() -> None:
    """Apply explicit overrides while retaining every other effective value."""

    config = TargetViewConfig.from_mapping(
        {
            "entry_filter": {"max_response_validation_attempts": 2},
            "planner": {"max_planner_steps": 6},
            "candidate": {
                "fov_degrees": 95,
                "lab_cleanup": {"radius": 10},
            },
            "generation": {
                "max_accepted_views": 2,
                "point_confidence_percentile": 7.5,
            },
        }
    )

    assert config.planner.max_planner_steps == 6
    assert config.entry_filter.max_response_validation_attempts == 2
    assert config.planner.max_orientation_queries == 1
    assert config.candidate.fov_degrees == 95.0
    assert config.candidate.lab_cleanup.radius == 10.0
    assert config.candidate.lab_cleanup.max_neighbors == 32
    assert config.generation.max_accepted_views == 2
    assert config.generation.point_confidence_percentile == 7.5


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"unknown": {}}, "unknown target_view config fields"),
        (
            {"entry_filter": {"max_response_validation_attempts": 0}},
            "max_response_validation_attempts",
        ),
        ({"key_objects": {"max_objects": 9}}, "max_objects"),
        ({"camera_presets": {}}, "unknown target_view config fields"),
        ({"candidate": {"helper_region": {}}}, "unknown candidate config fields"),
        (
            {"candidate": {"lab_cleanup": {"unknown": 1}}},
            "unknown candidate.lab_cleanup config fields",
        ),
        ({"planner": {"max_planner_steps": True}}, "must be an integer"),
        (
            {"planner": {"max_action_validation_attempts": 0}},
            "max_action_validation_attempts",
        ),
        ({"candidate": {"fov_degrees": 180}}, "fov_degrees"),
        (
            {"candidate": {"near_camera_cone_half_angle_degrees": 90}},
            "near_camera_cone_half_angle_degrees",
        ),
        ({"candidate": {"depth_near_percentile": 98}}, "depth_near"),
        ({"orientation": {"confidence_threshold": 1.1}}, "confidence_threshold"),
        ({"helper_warp": {}}, "unknown target_view config fields"),
        ({"helper_projection": {}}, "unknown target_view config fields"),
        ({"generation": {"max_accepted_views": 3}}, "max_accepted_views"),
        (
            {"generation": {"render_width": 640, "render_height": 480}},
            "fixed at 768x576",
        ),
        (
            {"verification": {"camera_full_rotation_threshold_degrees": 0}},
            "camera_full_rotation_threshold_degrees",
        ),
        (
            {"verification": {"camera_position_threshold_scene_ratio": 0}},
            "camera_position_threshold_scene_ratio",
        ),
    ],
)
def test_config_rejects_unknown_or_invalid_values(
    payload: dict[str, object],
    message: str,
) -> None:
    """Fail at the owning configuration boundary."""

    with pytest.raises((TypeError, ValueError), match=message):
        TargetViewConfig.from_mapping(payload)
