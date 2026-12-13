"""Tests for shared camera-axis geometry helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from data.utils.camera_geometry import estimate_world_y_down


def test_world_down_falls_back_when_camera_x_axes_differ_by_less_than_ten_degrees() -> (
    None
):
    """Avoid the unstable common orthogonal of two nearly parallel x axes."""

    angle = math.radians(5.0)
    x_axes = np.array(
        [
            [1.0, 0.0, 0.0],
            [math.cos(angle), math.sin(angle), 0.0],
        ],
        dtype=np.float64,
    )
    y_axes = np.array(
        [
            [0.0, 1.0, 0.0],
            [-math.sin(angle), math.cos(angle), 0.0],
        ],
        dtype=np.float64,
    )

    world_y_down, diagnostics = estimate_world_y_down(x_axes, y_axes)
    expected = np.sum(y_axes, axis=0)
    expected /= np.linalg.norm(expected)

    np.testing.assert_allclose(world_y_down, expected, atol=1e-8)
    assert diagnostics["fallback_used"] is True
    assert diagnostics["fallback_reasons"] == ["camera_x_axes_nearly_parallel"]
    assert diagnostics["camera_x_max_pairwise_axis_angle_degrees"] == pytest.approx(5.0)
    assert diagnostics["camera_x_parallel_fallback_threshold_degrees"] == 10.0
