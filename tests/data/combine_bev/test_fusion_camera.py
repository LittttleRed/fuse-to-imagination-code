"""Tests for recursive and cross-reconstruction camera geometry."""

from __future__ import annotations

import numpy as np
import pytest

from data.combine_bev.engine.fusion_camera import (
    compare_helper_camera_rotation,
    matplotlib_target_camera_rotation,
)


def test_matplotlib_target_rotation_matches_stage6_view_convention() -> None:
    """Recover the target forward axis for the Stage6 elevation and azimuth."""

    rotation = matplotlib_target_camera_rotation(
        world_to_camera=np.eye(4, dtype=np.float32),
        elev_degrees=-75.0,
        azim_degrees=-90.0,
    )

    assert rotation[:, 2] == pytest.approx(
        [0.0, 0.258819, 0.965926],
        abs=1e-6,
    )
    assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)


def test_helper_camera_rotation_aligns_independent_vggt_world_frames() -> None:
    """Remove a shared augmented-frame rotation before comparing the helper."""

    shared_rotation = _rotation_y(47.0)
    reference_extrinsics = np.stack(
        [_extrinsic(np.eye(3, dtype=np.float32)) for _ in range(2)]
    )
    augmented_extrinsics = np.stack(
        [_extrinsic(shared_rotation) for _ in range(3)]
    )

    metric = compare_helper_camera_rotation(
        reference_extrinsics=reference_extrinsics,
        augmented_extrinsics=augmented_extrinsics,
        target_camera_to_world_rotation=np.eye(3, dtype=np.float32),
        alignment_view_index_pairs=((0, 0), (1, 1)),
        helper_view_index=2,
    )

    assert metric["num_alignment_source_views"] == 2
    assert metric["rotation_error_degrees"] == pytest.approx(0.0, abs=1e-5)
    assert metric["forward_error_degrees"] == pytest.approx(0.0, abs=1e-5)
    assert metric["up_error_degrees"] == pytest.approx(0.0, abs=1e-5)


def test_helper_camera_rotation_reports_forward_error() -> None:
    """Measure helper forward drift after parent-based frame alignment."""

    identity = np.eye(3, dtype=np.float32)
    reference_extrinsics = np.stack([_extrinsic(identity) for _ in range(2)])
    augmented_extrinsics = np.stack(
        [
            _extrinsic(identity),
            _extrinsic(identity),
            _extrinsic(_rotation_y(34.0)),
        ]
    )

    metric = compare_helper_camera_rotation(
        reference_extrinsics=reference_extrinsics,
        augmented_extrinsics=augmented_extrinsics,
        target_camera_to_world_rotation=identity,
        alignment_view_index_pairs=((0, 0), (1, 1)),
        helper_view_index=2,
    )

    assert metric["forward_error_degrees"] == pytest.approx(34.0, abs=1e-5)


def _rotation_y(degrees: float) -> np.ndarray:
    """Return one camera-to-world rotation around the Y axis."""

    angle = np.radians(degrees)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    return np.array(
        [
            [cosine, 0.0, sine],
            [0.0, 1.0, 0.0],
            [-sine, 0.0, cosine],
        ],
        dtype=np.float32,
    )


def _extrinsic(camera_to_world_rotation: np.ndarray) -> np.ndarray:
    """Convert one camera rotation into a homogeneous VGGT extrinsic."""

    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, :3] = camera_to_world_rotation
    return np.linalg.inv(camera_to_world).astype(np.float32, copy=False)
