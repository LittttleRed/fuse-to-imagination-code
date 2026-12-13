"""Tests for the SAM2 box segmentation provider."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from provider.sam2 import (
    SAM2BoxSegmenter,
    SAM2Config,
)


class _FakePredictor:
    """Minimal SAM2 predictor stub."""

    def __init__(self) -> None:
        self.images: list[Image.Image] = []
        self.boxes = []

    def set_image(self, image: Image.Image) -> None:
        self.images.append(image)

    def predict(self, **kwargs):
        self.boxes.append(kwargs["box"])
        mask = np.zeros((4, 5), dtype=bool)
        mask[1:3, 2:4] = True
        return np.asarray([mask]), np.asarray([0.91], dtype=np.float32), None


def test_sam2_box_segmenter_uses_box_prompt_with_fake_predictor() -> None:
    """Run the segmenter contract without requiring SAM2 weights."""

    predictor = _FakePredictor()
    segmenter = SAM2BoxSegmenter(
        SAM2Config(device="cpu"),
        predictor=predictor,
    )

    result = segmenter.segment(Image.new("RGB", (5, 4), "white"), (1, 1, 4, 3))

    assert result.score == pytest.approx(0.91)
    assert result.mask_area == 4
    assert result.mask_bbox_xyxy == (2.0, 1.0, 3.0, 2.0)
    assert result.prompt_mask_iou > 0.0
    assert predictor.images[0].size == (5, 4)
    assert tuple(predictor.boxes[0].shape) == (1, 4)


def test_sam2_box_segmenter_exposes_async_serial_execution() -> None:
    """Run the same segment contract through its non-blocking entry point."""

    segmenter = SAM2BoxSegmenter(
        SAM2Config(device="cpu"),
        predictor=_FakePredictor(),
    )

    result = asyncio.run(
        segmenter.segment_async(Image.new("RGB", (5, 4)), (1, 1, 4, 3))
    )

    assert result.mask_area == 4
    assert segmenter.build_config()["execution"] == {
        "mode": "async_thread_serialized",
        "max_concurrency": 1,
    }


def test_sam2_box_segmenter_fails_fast_when_checkpoint_missing() -> None:
    """Report missing local SAM2 checkpoint before model construction."""

    segmenter = SAM2BoxSegmenter(
        SAM2Config(
            checkpoint=Path("tools/third_party/sam2/checkpoints/missing.pt"),
            device="cpu",
        )
    )

    with pytest.raises(FileNotFoundError, match="SAM2 checkpoint not found"):
        segmenter.segment(Image.new("RGB", (5, 4)), (1, 1, 4, 3))


def test_sam2_config_build_identity_uses_project_relative_checkpoint() -> None:
    """Keep machine-local absolute paths out of SAM2 build metadata."""

    config = SAM2Config(
        checkpoint=Path("tools/third_party/sam2/checkpoints/model.pt"),
        device="cpu",
    )

    checkpoint = config.to_dict()["checkpoint"]
    assert isinstance(checkpoint, str)
    assert not Path(checkpoint).is_absolute()


def test_sam2_config_parses_explicit_geometry_device() -> None:
    """Allow recipe assembly to place SAM2 on the geometry GPU."""

    config = SAM2Config.from_mapping(
        {
            "device": "cuda:1",
            "autocast_dtype": "float16",
        }
    )

    assert config.device == "cuda:1"
    assert config.autocast_dtype == "float16"


def test_sam2_config_rejects_checkpoint_outside_project(tmp_path) -> None:
    """Reject machine-local checkpoint paths in portable config."""

    with pytest.raises(ValueError, match="project root"):
        SAM2Config(checkpoint=tmp_path / "model.pt")
