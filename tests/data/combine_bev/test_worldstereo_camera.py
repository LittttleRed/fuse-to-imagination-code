"""Tests for the production two-view WorldStereo routing geometry."""

from __future__ import annotations

import math

import numpy as np

from data.combine_bev.engine.worldstereo_camera import (
    WorldStereoBevShortcutConfig,
    homogeneous_extrinsics,
    is_worldstereo_angle_eligible,
    source_forward_angle_degrees,
)


def _two_camera_extrinsics(angle_degrees: float) -> np.ndarray:
    """Build two world-to-camera matrices separated around world Y."""

    angle = math.radians(angle_degrees)
    camera_to_world = np.eye(4, dtype=np.float64)
    camera_to_world[:3, :3] = np.array(
        (
            (math.cos(angle), 0.0, math.sin(angle)),
            (0.0, 1.0, 0.0),
            (-math.sin(angle), 0.0, math.cos(angle)),
        ),
        dtype=np.float64,
    )
    return np.stack((np.eye(4), np.linalg.inv(camera_to_world)))


def test_source_forward_angle_matches_camera_rotation() -> None:
    """Measure the source-camera angle in camera-to-world coordinates."""

    assert np.isclose(
        source_forward_angle_degrees(_two_camera_extrinsics(59.5)),
        59.5,
    )


def test_source_forward_angle_accepts_three_by_four_extrinsics() -> None:
    """Normalize older VGGT 3x4 matrices before applying the route."""

    extrinsics = _two_camera_extrinsics(60.0)[:, :3, :]
    normalized = homogeneous_extrinsics(extrinsics)

    assert normalized.shape == (2, 4, 4)
    assert np.isclose(source_forward_angle_degrees(extrinsics), 60.0)


def test_shortcut_contract_uses_strict_sixty_degree_route_and_120_fov() -> None:
    """Keep the approved boundary and maximum dynamic FOV explicit."""

    config = WorldStereoBevShortcutConfig()

    assert config.source_angle_threshold_degrees == 60.0
    assert config.max_horizontal_fov_degrees == 120.0
    assert config.render_size == (768, 576)
    assert config.to_dict()["source_angle_comparison"] == "strictly_less_than"


def test_strict_angle_boundary_absorbs_floating_point_noise() -> None:
    """Keep values numerically equal to sixty degrees on the Seedream route."""

    assert is_worldstereo_angle_eligible(59.0)
    assert not is_worldstereo_angle_eligible(60.0)
    assert not is_worldstereo_angle_eligible(60.0 - 1e-12)
