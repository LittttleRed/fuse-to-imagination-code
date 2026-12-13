"""Tests for Stage7-compatible target-view LAB cleanup."""

from __future__ import annotations

import numpy as np
from PIL import Image

from data.target_view.contracts.config import TargetViewLabCleanupConfig
from data.target_view.engine.color_cleanup import clean_target_view_lab_outliers


def test_disabled_cleanup_preserves_image_and_returns_empty_mask() -> None:
    """Avoid importing or applying OpenCV when cleanup is disabled."""

    pixels = np.full((5, 7, 3), (20, 40, 60), dtype=np.uint8)
    result = clean_target_view_lab_outliers(
        Image.fromarray(pixels),
        config=TargetViewLabCleanupConfig(enabled=False),
        mask_dilation_radius=1,
        white_threshold=250,
    )

    np.testing.assert_array_equal(np.asarray(result.image), pixels)
    assert not np.any(np.asarray(result.outlier_mask))
    assert result.diagnostics["enabled"] is False
    assert result.diagnostics["reason"] == "disabled_by_config"


def test_cleanup_repairs_small_outlier_in_coherent_colored_context() -> None:
    """Detect and inpaint an isolated LAB outlier without replacing its region."""

    pixels = np.full((11, 11, 3), (80, 90, 100), dtype=np.uint8)
    pixels[5, 5] = (255, 0, 0)
    result = clean_target_view_lab_outliers(
        Image.fromarray(pixels),
        config=TargetViewLabCleanupConfig(
            radius=2.0,
            delta_e_threshold=15.0,
            min_neighbors=4,
            max_neighbors=12,
            max_component_area=4,
            min_background_ratio=0.25,
            min_color_consensus_ratio=0.50,
        ),
        mask_dilation_radius=0,
        white_threshold=250,
    )

    mask = np.asarray(result.outlier_mask)
    cleaned = np.asarray(result.image)
    assert mask[5, 5] == 255
    assert int(np.count_nonzero(mask)) == 1
    assert cleaned[5, 5].tolist() != [255, 0, 0]
    assert result.diagnostics["retained_component_count"] == 1
    assert result.diagnostics["inpainted_pixel_count"] == 1
