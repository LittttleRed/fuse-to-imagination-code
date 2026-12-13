"""Tests for the production source-only XZ planner reference map."""

from __future__ import annotations

import numpy as np
import pytest

from data.target_view.engine.xz_planner_map import (
    XZPlannerCamera,
    XZPlannerMapConfig,
    _all_source_camera_occlusion_mask,
    _concave_hull_xz,
    _render_viewport_bounds,
    _sample_closed_perimeter,
    _trim_outer_xz_points,
    _xz_to_pixel,
)


def test_xz_map_trims_exact_outer_fraction_and_samples_concave_hull() -> None:
    """Retain point alignment and expose eight perimeter references."""

    x, z = np.meshgrid(
        np.linspace(-1.0, 1.0, 80, dtype=np.float32),
        np.linspace(-1.0, 1.0, 80, dtype=np.float32),
    )
    keep = (x < -0.1) | (z < -0.1)
    points = np.stack(
        (x[keep], np.zeros(np.count_nonzero(keep), dtype=np.float32), z[keep]),
        axis=1,
    )
    colors = np.full(points.shape, 128, dtype=np.uint8)

    retained, retained_colors, _ = _trim_outer_xz_points(
        points,
        colors,
        trim_fraction=0.01,
    )
    hull, method, _, _ = _concave_hull_xz(
        retained[:, (0, 2)],
        grid_long_side=256,
        maximum_close_radius=32,
    )
    samples = _sample_closed_perimeter(hull, count=8)

    assert retained.shape[0] == int(np.floor(points.shape[0] * 0.99))
    assert retained_colors.shape == retained.shape
    assert method == "occupancy_morphological_concave_hull"
    assert samples.shape == (8, 2)
    assert np.isfinite(samples).all()


def test_xz_map_viewport_contains_hull_and_every_input_camera() -> None:
    """Keep off-hull source and helper camera markers inside the map."""

    hull = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        dtype=np.float64,
    )
    cameras = np.asarray(((-2.0, 0.5), (1.5, 3.0)), dtype=np.float64)

    minimum, maximum, padding = _render_viewport_bounds(
        hull,
        cameras,
        padding_fraction=0.03,
    )

    assert padding == pytest.approx(0.105)
    assert np.all(cameras > minimum)
    assert np.all(cameras < maximum)
    assert np.all(hull > minimum)
    assert np.all(hull < maximum)


def test_xz_black_region_requires_occlusion_from_every_source_camera() -> None:
    """Never let a helper camera vote and never black the hull interior."""

    wall_z, wall_y = np.meshgrid(
        np.linspace(-0.5, 0.5, 81, dtype=np.float32),
        np.linspace(-0.5, 0.5, 17, dtype=np.float32),
    )
    points = np.stack(
        (
            np.zeros(wall_z.size, dtype=np.float32),
            wall_y.ravel(),
            wall_z.ravel(),
        ),
        axis=1,
    )
    hull = np.asarray(
        ((-0.2, -0.5), (0.2, -0.5), (0.2, 0.5), (-0.2, 0.5)),
        dtype=np.float32,
    )
    minimum = np.asarray((-1.0, -1.0), dtype=np.float64)
    maximum = np.asarray((1.0, 1.0), dtype=np.float64)
    left = XZPlannerCamera(
        "left",
        (-0.75, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    right = XZPlannerCamera(
        "right",
        (0.8, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
    )
    config = XZPlannerMapConfig(
        occlusion_grid_long_side=128,
        occlusion_vertical_bin_count=16,
        occlusion_min_vertical_bins=2,
        occlusion_angular_bin_count=2048,
    )

    left_only, _ = _all_source_camera_occlusion_mask(
        points,
        hull,
        (left,),
        minimum=minimum,
        maximum=maximum,
        output_width=256,
        output_height=256,
        config=config,
    )
    both, metadata = _all_source_camera_occlusion_mask(
        points,
        hull,
        (left, right),
        minimum=minimum,
        maximum=maximum,
        output_width=256,
        output_height=256,
        config=config,
    )
    outside = _xz_to_pixel(
        np.asarray((0.7, 0.0)),
        minimum,
        maximum,
        256,
        256,
        clip=True,
    )
    inside = _xz_to_pixel(
        np.asarray((0.0, 0.0)),
        minimum,
        maximum,
        256,
        256,
        clip=True,
    )

    assert left_only[outside[1], outside[0]]
    assert not both[outside[1], outside[0]]
    assert not left_only[inside[1], inside[0]]
    assert metadata["source_camera_ids"] == ["left", "right"]
    assert metadata["helper_camera_policy"] == "excluded_from_occlusion_vote"
