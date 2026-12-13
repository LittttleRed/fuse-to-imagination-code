"""Tests for white-heavy Combine-BEV Qwen postprocessing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data.combine_bev.engine.qwen_postprocess import (
    NEAR_WHITE_MIN_CHANNEL_VALUE,
    NEAR_WHITE_PIXEL_RATIO_THRESHOLD,
    QwenBevFusionPostprocessor,
    near_white_pixel_ratio,
)
from data.target_view.prompts.builders import (
    target_view_qwen_postprocess_template_text,
)
from data.utils.artifact_store import LocalArtifactStore
from provider.qwen_image import QwenImageCompletionResult


class _Completer:
    """Return a complete deterministic image and record exact references."""

    name = "fake_qwen_image_completer"
    version = "v1"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def build_config(self) -> dict[str, object]:
        """Return portable fake-provider identity."""

        return {"runtime": "synthetic"}

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Return a solid output with the unchanged condition dimensions."""

        with Image.open(reference_path) as opened:
            reference_size = opened.size
        self.calls.append(
            {
                "prompt": prompt,
                "reference_path": reference_path,
                "reference_size": reference_size,
                "seed": seed,
            }
        )
        return QwenImageCompletionResult(
            image=Image.new("RGB", reference_size, (17, 31, 47)),
            diagnostics={"elapsed_seconds": 1.0},
        )


class _WhiteThenCompleteCompleter(_Completer):
    """Leave white space once, then fill the reinjected generated image."""

    def __init__(self) -> None:
        super().__init__()
        self.reference_pixels: list[np.ndarray] = []

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Return an all-white first pass and a complete second pass."""

        with Image.open(reference_path) as opened:
            reference = opened.convert("RGB")
            self.reference_pixels.append(np.asarray(reference).copy())
            reference_size = reference.size
        self.calls.append(
            {
                "prompt": prompt,
                "reference_path": reference_path,
                "reference_size": reference_size,
                "seed": seed,
            }
        )
        color = (255, 255, 255) if len(self.calls) == 1 else (17, 31, 47)
        return QwenImageCompletionResult(
            image=Image.new("RGB", reference_size, color),
            diagnostics={"elapsed_seconds": 1.0},
        )


def test_white_ratio_trigger_sends_downsampled_output_and_uses_full_qwen_output(
    tmp_path: Path,
) -> None:
    """Use Qwen's complete output without copying Seedream pixels back."""

    source_array = np.full((576, 768, 3), (10, 20, 30), dtype=np.uint8)
    source_array[:, :160] = 255
    source = Image.fromarray(source_array, mode="RGB")
    completer = _Completer()
    store = LocalArtifactStore(tmp_path / "artifacts")

    artifact = asyncio.run(
        QwenBevFusionPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_id="fusion-0001",
            source=source,
            metadata={"attempt_index": 1},
        )
    )

    assert len(completer.calls) == 1
    assert completer.calls[0]["reference_size"] == (768, 576)
    assert completer.calls[0]["prompt"] == (
        target_view_qwen_postprocess_template_text()
    )
    with Image.open(store.path_for(artifact)) as opened:
        output = np.asarray(opened.convert("RGB"))
    assert np.all(output == np.asarray([17, 31, 47]))
    assert np.any(output[:, 160:] != source_array[:, 160:])
    manifest = json.loads(
        (
            tmp_path / "artifacts/sample/fusion-0001-qwen-postprocess-manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["qwen_invoked"] is True
    assert manifest["schema_version"] == "combine_bev/qwen_postprocess/v4"
    assert manifest["dependencies"]["seedream_condition"]["artifact_id"] == (
        "sample-fusion-0001-seedream-downsampled-condition"
    )
    assert manifest["output_policy"] == (
        "use_complete_qwen_output_without_pixel_copyback"
    )


def test_exactly_twenty_percent_near_white_does_not_invoke_qwen(
    tmp_path: Path,
) -> None:
    """Keep the strict greater-than threshold stable at the boundary."""

    source_array = np.zeros((10, 10, 3), dtype=np.uint8)
    source_array[:2] = 245
    source = Image.fromarray(source_array, mode="RGB")
    completer = _Completer()
    store = LocalArtifactStore(tmp_path / "artifacts")

    artifact = asyncio.run(
        QwenBevFusionPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_id="fusion-0001",
            source=source,
            metadata={},
        )
    )

    assert near_white_pixel_ratio(source) == NEAR_WHITE_PIXEL_RATIO_THRESHOLD
    assert NEAR_WHITE_MIN_CHANNEL_VALUE == 245
    assert completer.calls == []
    assert artifact.metadata["postprocess"]["qwen_invoked"] is False
    with Image.open(store.path_for(artifact)) as opened:
        np.testing.assert_array_equal(np.asarray(opened.convert("RGB")), source_array)


def test_build_config_records_exact_trigger_and_direct_output_policy() -> None:
    """Bind the conditional Qwen path into immutable build identity."""

    config = QwenBevFusionPostprocessor(completer=_Completer()).build_config()

    assert config["trigger"] == {
        "pixel_definition": "all_rgb_channels_greater_than_or_equal_to_245",
        "minimum_rgb_channel_value": 245,
        "near_white_pixel_ratio_threshold": 0.2,
        "comparison": "strictly_greater_than",
    }
    assert config["request"]["condition_geometry"] == "downsampled_seedream_output"
    assert config["request"]["expected_width"] == 768
    assert config["request"]["expected_height"] == 576
    assert config["output_policy"] == (
        "use_complete_qwen_output_without_pixel_copyback"
    )
    assert config["output_validation"]["residual_white_retry"] == {
        "minimum_rgb_channel_value": 245,
        "trigger_ratio": 0.2,
        "comparison": "strictly_greater_than",
        "max_completion_passes": 3,
        "retry_reference_policy": "fixed_initial_qwen_condition",
        "prompt_policy": "reuse_unchanged",
        "seed_policy": "base_seed_plus_completion_pass_index",
        "exhaustion_policy": "raise_quality_exhausted",
    }


def test_qwen_retries_large_residual_white_area_from_initial_condition(
    tmp_path: Path,
) -> None:
    """Reuse the initial Seedream condition after a white-heavy Qwen result."""

    source_array = np.full((576, 768, 3), (10, 20, 30), dtype=np.uint8)
    source_array[:, :200] = 255
    source = Image.fromarray(source_array, mode="RGB")
    completer = _WhiteThenCompleteCompleter()
    store = LocalArtifactStore(tmp_path / "artifacts")

    artifact = asyncio.run(
        QwenBevFusionPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_id="fusion-0001",
            source=source,
            metadata={},
        )
    )

    assert len(completer.calls) == 2
    assert completer.calls[0]["prompt"] == completer.calls[1]["prompt"]
    np.testing.assert_array_equal(
        completer.reference_pixels[1],
        completer.reference_pixels[0],
    )
    assert [call["seed"] for call in completer.calls] == [42, 43]
    runtime = artifact.metadata["runtime"]
    assert runtime["white_retry_triggered"] is True
    assert runtime["white_retry_exhausted"] is False
    assert runtime["completion_pass_count"] == 2
    assert runtime["completion_passes"][0]["reference_role"] == (
        "initial_white_condition"
    )
    assert runtime["completion_passes"][1]["reference_role"] == (
        "initial_white_condition"
    )
    with Image.open(store.path_for(artifact)) as opened:
        assert np.all(np.asarray(opened.convert("RGB")) == np.asarray([17, 31, 47]))
