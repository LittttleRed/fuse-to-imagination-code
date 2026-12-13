"""Tests for generic image, box, and mask helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from data.utils.vision import (
    box_iou,
    clamp_bbox_xyxy,
    mask_bbox_xyxy,
    mask_to_image,
    normalize_bbox_xyxy,
    overlay_mask,
)


def test_bbox_and_mask_helpers_validate_geometry() -> None:
    """Keep shared vision geometry metadata deterministic and explicit."""

    assert normalize_bbox_xyxy((1, 2, 3, 4)) == (1.0, 2.0, 3.0, 4.0)
    assert clamp_bbox_xyxy((-1, -2, 10, 9), width=5, height=4) == (
        0.0,
        0.0,
        4.0,
        3.0,
    )
    assert box_iou((0, 0, 4, 4), (2, 2, 6, 6)) == pytest.approx(4 / 28)

    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 2:5] = True
    assert mask_bbox_xyxy(mask) == (2.0, 1.0, 4.0, 2.0)
    assert mask_to_image(mask).mode == "L"
    assert overlay_mask(Image.new("RGB", (5, 4)), mask).size == (5, 4)

    with pytest.raises(ValueError):
        normalize_bbox_xyxy((1, 1, 1, 3))
