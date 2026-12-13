"""Tests for exact Qwen postprocessing of WorldStereo target views."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import data.target_view.engine.qwen_postprocess as postprocess_module
from data.target_view.engine.qwen_postprocess import (
    BLACK_DILATION_RADIUS,
    COMPLETION_BASE_SEED,
    DIRECT_ACCEPT_REAL_REGION_RATIO,
    MASK_MIN_COMPONENT_AREA,
    MAX_ATTEMPTS,
    MAX_COMPLETION_PASSES,
    MINIMUM_OPAQUE_FRACTION,
    MODEL_MULTIPLE,
    REQUEST_SIZE,
    RESIDUAL_WHITE_MIN_CHANNEL_VALUE,
    RESIDUAL_WHITE_RETRY_RATIO,
    WALL_FRAME_DIRECT_ACCEPT_REAL_REGION_RATIO,
    WHITE_RGB,
    QwenCompletionQualityExhaustedError,
    QwenTargetViewPostprocessor,
    QwenTargetViewWallFramePostprocessor,
    preprocess_qwen_edit_mask,
    qwen_condition_image,
    qwen_residual_white_metrics,
    select_qwen_postprocess_route,
    should_retry_qwen_completion,
    white_mask_reference,
)
from data.target_view.prompts.builders import (
    target_view_qwen_postprocess_template_text,
    target_view_qwen_wall_frame_template_text,
)
from data.utils.artifact_store import LocalArtifactStore
from provider.qwen_image import QwenImageCompletionResult


class _Completer:
    """Return deterministic local Qwen-shaped images for lightweight tests."""

    name = "fake_qwen_image_completer"
    version = "v1"

    def __init__(
        self,
        *,
        failures: int = 0,
        color: tuple[int, int, int] = (210, 30, 40),
    ) -> None:
        self.failures = failures
        self.color = color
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
        """Fail a configured number of times, then match the condition size."""

        with Image.open(reference_path) as reference:
            size = reference.size
            reference_pixels = np.asarray(reference.convert("RGB")).copy()
        self.calls.append(
            {
                "prompt": prompt,
                "reference_path": reference_path,
                "reference_size": size,
                "reference_pixels": reference_pixels,
                "seed": seed,
            }
        )
        if len(self.calls) <= self.failures:
            raise RuntimeError("temporary failure")
        return QwenImageCompletionResult(
            image=Image.new("RGB", size, self.color),
            diagnostics={"elapsed_seconds": 3.0},
        )


class _SequentialCompleter:
    """Return one configured image per successful completion call."""

    name = "fake_sequential_qwen_image_completer"
    version = "v1"

    def __init__(self, colors: tuple[tuple[int, int, int], ...]) -> None:
        self.colors = colors
        self.calls: list[dict[str, object]] = []

    def build_config(self) -> dict[str, object]:
        """Return portable fake-provider identity."""

        return {"runtime": "synthetic_sequence"}

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Return the next solid image while retaining the exact reference."""

        with Image.open(reference_path) as reference:
            size = reference.size
            reference_pixels = np.asarray(reference.convert("RGB")).copy()
        call_index = len(self.calls)
        if call_index >= len(self.colors):
            raise AssertionError("sequential completer received too many calls")
        self.calls.append(
            {
                "prompt": prompt,
                "reference_size": size,
                "reference_pixels": reference_pixels,
                "seed": seed,
            }
        )
        return QwenImageCompletionResult(
            image=Image.new("RGB", size, self.colors[call_index]),
            diagnostics={"elapsed_seconds": 3.0 + call_index},
        )


class _TransparentThenCompleteCompleter:
    """Return one mostly transparent result followed by an opaque completion."""

    name = "fake_transparent_then_complete_qwen_image_completer"
    version = "v1"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def build_config(self) -> dict[str, object]:
        """Return portable fake-provider identity."""

        return {"runtime": "synthetic_transparent_sequence"}

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Expose the reinjected reference and complete it on the second pass."""

        with Image.open(reference_path) as reference:
            size = reference.size
            reference_pixels = np.asarray(reference.convert("RGB")).copy()
        self.calls.append(
            {
                "prompt": prompt,
                "reference_size": size,
                "reference_pixels": reference_pixels,
                "seed": seed,
            }
        )
        if len(self.calls) == 1:
            pixels = np.full(
                (size[1], size[0], 4),
                (90, 100, 110, 0),
                dtype=np.uint8,
            )
            pixels[:, int(size[0] * 0.6) :, 3] = 255
            image = Image.fromarray(pixels, mode="RGBA")
        else:
            image = Image.new("RGB", size, (17, 31, 47))
        return QwenImageCompletionResult(
            image=image,
            diagnostics={"elapsed_seconds": 3.0},
        )


def test_wall_frame_postprocessor_edits_original_frame_at_or_below_eighty_percent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use the unchanged WorldStereo frame for the Target-View-only cleanup."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : int(REQUEST_SIZE[0] * 0.4)] = False

    def fake_preprocess(
        _mask: np.ndarray,
        *,
        min_component_area: int,
        black_dilation_radius: int,
    ) -> tuple[np.ndarray, dict[str, int | float | str]]:
        assert min_component_area == MASK_MIN_COMPONENT_AREA
        assert black_dilation_radius == BLACK_DILATION_RADIUS
        return processed_mask, {"processed_region": "black_reliable_region"}

    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        fake_preprocess,
    )
    source = Image.new("RGB", REQUEST_SIZE, (11, 22, 33))
    completer = _Completer(color=(44, 55, 66))
    store = LocalArtifactStore(tmp_path / "artifacts")

    result = asyncio.run(
        QwenTargetViewWallFramePostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_prefix="candidate-generation-01",
            source=source,
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert result.route == "qwen_completion"
    assert result.final_image == result.generated_raw
    assert result.to_dict()["schema_version"] == (
        "target_view/qwen_wall_frame_postprocess/v1"
    )
    assert completer.calls[0]["prompt"] == (target_view_qwen_wall_frame_template_text())
    np.testing.assert_array_equal(
        completer.calls[0]["reference_pixels"],
        np.asarray(source),
    )
    assert target_view_qwen_wall_frame_template_text() == (
        "Remove all picture frames hanging on walls, and restore the corresponding "
        "areas to the original wall, matching the surrounding material, color, and "
        "lighting. Leave all other content in the image unchanged.\n"
        "Picture frames usually have black frames and colorful contents. Do not "
        "mistakenly remove whiteboards, windows, doors, posters, or other structures.\n"
        "If you do not see any picture frames, do not change the original image."
    )
    chinese_template = (
        Path(__file__).parents[3]
        / "data/target_view/prompts/templates/target_view_qwen_wall_frame_cleanup_cn.txt"
    )
    assert chinese_template.read_text(encoding="utf-8").strip() == (
        "去掉全部墙壁上挂着的画框，并将对应区域恢复为与周围材质、颜色和光照一致的"
        "原始墙壁。保留图片中的其他内容不变。\n"
        "画框通常为黑框彩色内容.不要误删白板,窗户,门,海报等结构。\n"
        "如果你没看到画框,则不要更改原图。"
    )


def test_wall_frame_postprocessor_accepts_only_above_eighty_percent_directly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Do not call Qwen only when processed real coverage exceeds eighty percent."""

    processed_mask = np.zeros((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : int(REQUEST_SIZE[0] * 0.19)] = True
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (processed_mask, {}),
    )
    completer = _Completer()
    store = LocalArtifactStore(tmp_path / "artifacts")

    result = asyncio.run(
        QwenTargetViewWallFramePostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_prefix="candidate-generation-01",
            source=Image.new("RGB", REQUEST_SIZE, (11, 22, 33)),
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={},
        )
    )

    assert result.route == "worldstereo_direct"
    assert completer.calls == []
    assert WALL_FRAME_DIRECT_ACCEPT_REAL_REGION_RATIO == 0.80
    assert QwenTargetViewWallFramePostprocessor(completer=completer).build_config()[
        "routing"
    ] == {
        "qwen_when_real_region_ratio": "less_than_or_equal_to_0.8",
        "direct_accept_when_real_region_ratio": "strictly_greater_than_0.8",
        "mask_preprocessing": {
            "minimum_component_area_pixels": 300,
            "black_dilation_radius_pixels": 5,
            "editable_component_policy": "keep_only_boundary_connected",
        },
    }


def test_postprocessor_records_the_exact_experiment_policy() -> None:
    """Bind every fixed mask, request, retry, geometry, and prompt parameter."""

    payload = QwenTargetViewPostprocessor(completer=_Completer()).build_config()
    encoded = json.dumps(payload, sort_keys=True)

    assert payload["mask_preprocessing"] == {
        "processed_region": "black_reliable_region",
        "connectivity": 8,
        "minimum_component_area_pixels": 300,
        "black_dilation_radius_pixels": 5,
        "dilation_shape": "euclidean_disk",
        "editable_component_policy": "keep_only_boundary_connected",
    }
    assert payload["white_reference"] == {
        "editable_region_rgb": [255, 255, 255],
        "reliable_region_policy": "copy_source_pixels_exactly",
    }
    assert payload["routing"] == {
        "direct_accept_real_region_ratio": 0.6,
        "comparison": "strictly_greater_than",
        "near_white_override": {
            "minimum_rgb_channel_value": 245,
            "trigger_ratio": 0.2,
            "comparison": "strictly_greater_than",
            "route": "qwen_completion",
        },
    }
    assert payload["request"] == {
        "condition_geometry": "fixed_768_by_576_4_by_3",
        "model_multiple": 32,
        "width": 768,
        "height": 576,
        "max_attempts": 3,
        "retry_delay_seconds": 3.0,
        "retry_schedule": "delay_seconds_times_failed_attempt_index",
        "reference_count": 1,
        "completion_base_seed": 42,
    }
    assert payload["output_validation"] == {
        "minimum_opaque_fraction": 0.99,
        "insufficient_opacity_retry": {
            "max_completion_passes": 3,
            "retry_reference_policy": "fixed_initial_qwen_condition",
            "prompt_policy": "reuse_unchanged",
            "seed_policy": "base_seed_plus_completion_pass_index",
            "exhaustion_policy": "raise_quality_exhausted",
        },
        "residual_white_retry": {
            "minimum_rgb_channel_value": 245,
            "trigger_ratio": 0.2,
            "comparison": "strictly_greater_than",
            "max_completion_passes": 3,
            "retry_reference_policy": "fixed_initial_qwen_condition",
            "prompt_policy": "reuse_unchanged",
            "seed_policy": "base_seed_plus_completion_pass_index",
            "exhaustion_policy": "raise_quality_exhausted",
        },
    }
    assert len(payload["prompt"]["sha256"]) == 64
    assert "fake_qwen_image_completer" in encoded
    assert MASK_MIN_COMPONENT_AREA == 300
    assert BLACK_DILATION_RADIUS == 5
    assert MODEL_MULTIPLE == 32
    assert REQUEST_SIZE == (768, 576)
    assert MINIMUM_OPAQUE_FRACTION == 0.99
    assert MAX_ATTEMPTS == 3
    assert MAX_COMPLETION_PASSES == 3
    assert COMPLETION_BASE_SEED == 42
    assert WHITE_RGB == (255, 255, 255)
    assert RESIDUAL_WHITE_MIN_CHANNEL_VALUE == 245
    assert RESIDUAL_WHITE_RETRY_RATIO == 0.20
    assert DIRECT_ACCEPT_REAL_REGION_RATIO == 0.60
    assert target_view_qwen_postprocess_template_text() == (
        "Complete the entire image with natural extensions of the ceiling, floor, "
        "walls, and objects within the scene. Do not generate new objects or change "
        "the positions, orientations, colors, or other properties of existing "
        "objects.\n"
        "Do not modify existing regions in any way. Your only purpose is to extend "
        "and fill the pure-white regions in a simple, unadorned manner.\n"
        "Do not leave any blank areas of any kind. Simulate a real camera and fill "
        "the entire frame with the real scene."
    )
    chinese_template = (
        Path(__file__).parents[3]
        / "data/target_view/prompts/templates/target_view_qwen_postprocess_cn.txt"
    )
    assert chinese_template.read_text(encoding="utf-8").strip() == (
        "用天花板，地面，墙壁，以及场景内物体的自然填充，补全整张图片，"
        "要求禁止生成新物体，禁止修改当前存在的物体的位置，朝向，颜色等信息。"
        "\n禁止对当前已存在区域进行任何形式的修改，你的唯一目的是将纯白区域朴素的"
        "延申补全。"
        "\n禁止任何形式的留白，模拟真实摄像头，将真实场景填满整个画面。"
    )
    assert payload["prompt"]["version"] == "v1"


def test_white_mask_reference_is_white_and_preserves_real_pixels() -> None:
    """Replace only the editable region with pure white pixels."""

    source = Image.new("RGB", (2, 1), (10, 20, 30))
    mask = np.asarray([[True, False]], dtype=bool)

    reference = np.asarray(white_mask_reference(source, mask))

    np.testing.assert_array_equal(reference[0, 0], np.asarray([255, 255, 255]))
    np.testing.assert_array_equal(reference[0, 1], np.asarray([10, 20, 30]))


def test_qwen_condition_requires_canonical_four_by_three_geometry() -> None:
    """Keep the canonical condition pixel exact and reject silent stretching."""

    source = Image.new("RGB", REQUEST_SIZE, (10, 20, 30))
    condition = qwen_condition_image(source)

    assert condition.size == (768, 576)
    assert condition is not source
    with pytest.raises(ValueError, match="must be 768x576"):
        qwen_condition_image(Image.new("RGB", (720, 512), "white"))


def test_mask_preprocessing_expands_reliable_region_and_removes_enclosed_edit() -> None:
    """Preserve the experiment's component, dilation, and boundary semantics."""

    mask = np.ones((50, 80), dtype=bool)
    mask[1:11, 1:31] = False
    mask[20:30, 40:69] = False
    mask[15:20, 70:75] = False

    processed, stats = preprocess_qwen_edit_mask(
        mask,
        min_component_area=300,
        black_dilation_radius=1,
    )

    assert not processed[5, 15]
    assert not processed[11, 15]
    assert processed[25, 50]
    assert stats["processed_region"] == "black_reliable_region"
    assert stats["reliable_removed_component_count"] == 2
    assert (
        stats["reliable_pixels_after_dilation"]
        > stats["reliable_pixels_after_component_filter"]
    )


def test_postprocess_retries_and_preserves_known_pixels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep intermediates ephemeral and preserve pixels outside the edit mask."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : REQUEST_SIZE[0] // 2] = False

    def fake_preprocess(
        _mask: np.ndarray,
        *,
        min_component_area: int,
        black_dilation_radius: int,
    ) -> tuple[np.ndarray, dict[str, int | float | str]]:
        assert min_component_area == MASK_MIN_COMPONENT_AREA
        assert black_dilation_radius == BLACK_DILATION_RADIUS
        return processed_mask, {"processed_region": "black_reliable_region"}

    monkeypatch.setattr(
        postprocess_module, "preprocess_qwen_edit_mask", fake_preprocess
    )
    monkeypatch.setattr(postprocess_module, "RETRY_DELAY_SECONDS", 0.0)
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    scope = store.scoped("sample")
    source = Image.new("RGB", REQUEST_SIZE, (10, 20, 30))
    completer = _Completer(failures=2)

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            scope,
            artifact_prefix="candidate-0001-generation-01",
            source=source,
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert len(completer.calls) == 3
    assert completer.calls[-1]["prompt"] == target_view_qwen_postprocess_template_text()
    reference_path = Path(completer.calls[-1]["reference_path"])
    assert not reference_path.exists()
    reference = np.asarray(completer.calls[-1]["reference_pixels"])
    source_array = np.asarray(source)
    assert np.all(reference[processed_mask] == np.asarray([255, 255, 255]))
    np.testing.assert_array_equal(
        reference[~processed_mask], source_array[~processed_mask]
    )
    assert result.route == "qwen_completion"
    assert result.materialized_image == result.generated_raw
    assert result.runtime["attempt_count"] == 3
    assert result.runtime["qwen_invoked"] is True
    assert result.generated_raw is not None

    with Image.open(store.path_for(result.final_image)) as opened_final:
        final = np.asarray(opened_final.convert("RGB"))
    np.testing.assert_array_equal(final[~processed_mask], source_array[~processed_mask])
    assert np.all(final[processed_mask] == np.asarray([210, 30, 40]))
    assert result.provenance["schema_version"] == "target_view/qwen_postprocess/v8"
    assert result.provenance["white_rgb"] == (255, 255, 255)
    assert result.provenance["qwen_invoked"] is True
    assert result.provenance["metrics"]["preserved_outside_changed_pixels"] == 0
    json.dumps(result.to_dict())
    persisted = {
        path.name
        for path in (tmp_path / "artifacts" / "sample").glob(
            "candidate-0001-generation-01-*"
        )
    }
    assert persisted == {
        "candidate-0001-generation-01-final-image.png",
        "candidate-0001-generation-01-qwen-generated-raw.png",
    }


def test_postprocess_retries_white_output_from_the_initial_condition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reuse the original grounded condition after a mostly white result."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : REQUEST_SIZE[0] // 2] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    completer = _SequentialCompleter(
        (
            (250, 251, 252),
            (210, 30, 40),
        )
    )
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    source = Image.new("RGB", REQUEST_SIZE, (10, 20, 30))

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_prefix="candidate-0001-generation-01",
            source=source,
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert len(completer.calls) == 2
    assert completer.calls[0]["prompt"] == completer.calls[1]["prompt"]
    assert completer.calls[1]["prompt"] == (
        target_view_qwen_postprocess_template_text()
    )
    np.testing.assert_array_equal(
        completer.calls[1]["reference_pixels"],
        completer.calls[0]["reference_pixels"],
    )
    assert [call["seed"] for call in completer.calls] == [42, 43]
    assert result.runtime["attempt_count"] == 2
    assert result.runtime["completion_pass_count"] == 2
    assert result.runtime["white_retry_triggered"] is True
    assert result.runtime["white_retry_exhausted"] is False
    assert result.runtime["completion_passes"][0]["residual_white"]["ratio"] == 1.0
    assert result.runtime["completion_passes"][1]["residual_white"]["ratio"] == 0.0
    with Image.open(store.path_for(result.final_image)) as opened:
        final = np.asarray(opened.convert("RGB"))
    source_pixels = np.asarray(source)
    np.testing.assert_array_equal(
        final[~processed_mask], source_pixels[~processed_mask]
    )
    assert np.all(final[processed_mask] == np.asarray([210, 30, 40]))


def test_postprocess_retries_transparent_output_from_the_initial_condition(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Repair a low-opacity result without feeding that result back to Qwen."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : REQUEST_SIZE[0] // 2] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    completer = _TransparentThenCompleteCompleter()
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_prefix="candidate-0001-generation-01",
            source=Image.new("RGB", REQUEST_SIZE, (10, 20, 30)),
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert len(completer.calls) == 2
    assert completer.calls[0]["prompt"] == completer.calls[1]["prompt"]
    np.testing.assert_array_equal(
        completer.calls[1]["reference_pixels"],
        completer.calls[0]["reference_pixels"],
    )
    assert [call["seed"] for call in completer.calls] == [42, 43]
    assert result.runtime["completion_pass_count"] == 2
    assert result.runtime["opacity_retry_triggered"] is True
    assert result.runtime["opacity_retry_exhausted"] is False
    assert result.runtime["completion_passes"][0]["retry_reasons"] == (
        "insufficient_opacity",
        "residual_near_white",
    )
    assert result.generated_raw is not None
    with Image.open(store.path_for(result.generated_raw)) as opened:
        assert opened.mode == "RGB"


def test_residual_white_retry_threshold_is_strictly_greater_than_twenty_percent() -> (
    None
):
    """Treat RGB channels at least 245 as white and keep equality accepted."""

    pixels = np.zeros((1, 5, 3), dtype=np.uint8)
    pixels[0, 0] = 245
    metrics = qwen_residual_white_metrics(Image.fromarray(pixels, mode="RGB"))

    assert metrics["ratio"] == 0.2
    assert should_retry_qwen_completion(metrics) is False
    pixels[0, 1] = 245
    metrics = qwen_residual_white_metrics(Image.fromarray(pixels, mode="RGB"))
    assert metrics["ratio"] == 0.4
    assert should_retry_qwen_completion(metrics) is True


def test_postprocess_exhausts_three_fixed_condition_completions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject three white outputs without ever reinjecting generated pixels."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, : REQUEST_SIZE[0] // 2] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    completer = _SequentialCompleter(((255, 255, 255),) * 3)

    with pytest.raises(QwenCompletionQualityExhaustedError) as captured:
        asyncio.run(
            QwenTargetViewPostprocessor(completer=completer).process(
                LocalArtifactStore(tmp_path / "artifacts").scoped("sample"),
                artifact_prefix="candidate-0001-generation-01",
                source=Image.new("RGB", REQUEST_SIZE, (10, 20, 30)),
                synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
                metadata={"candidate_id": "candidate-0001"},
            )
        )

    assert len(completer.calls) == 3
    assert [call["seed"] for call in completer.calls] == [42, 43, 44]
    for call in completer.calls[1:]:
        np.testing.assert_array_equal(
            call["reference_pixels"],
            completer.calls[0]["reference_pixels"],
        )
    assert captured.value.to_dict()["completion_pass_count"] == 3
    assert captured.value.to_dict()["residual_white"]["ratio"] == 1.0


def test_postprocess_directly_accepts_above_sixty_percent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Skip Qwen and persist only the canonical final image above threshold."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, :538] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    scope = store.scoped("sample")
    source = Image.new("RGB", REQUEST_SIZE, (10, 20, 30))
    completer = _Completer()

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            scope,
            artifact_prefix="candidate-0001-generation-01",
            source=source,
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert result.route == "worldstereo_direct"
    assert store.path_for(result.final_image).is_file()
    assert result.generated_raw is None
    assert result.materialized_image == result.final_image
    assert result.runtime["qwen_invoked"] is False
    assert completer.calls == []
    assert {
        path.name
        for path in (tmp_path / "artifacts" / "sample").glob(
            "candidate-0001-generation-01-*"
        )
    } == {"candidate-0001-generation-01-final-image.png"}


def test_postprocess_can_force_qwen_above_sixty_percent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Allow an experiment to invoke Qwen while preserving the default route."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, :538] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    source = Image.new("RGB", REQUEST_SIZE, (10, 20, 30))
    completer = _Completer()

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            store.scoped("sample"),
            artifact_prefix="candidate-0001-generation-01",
            source=source,
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
            force_completion=True,
        )
    )

    assert result.route == "qwen_completion"
    assert len(completer.calls) == 1
    assert result.generated_raw is not None
    assert result.materialized_image == result.generated_raw
    assert result.provenance["force_completion"] is True
    with Image.open(store.path_for(result.final_image)) as opened:
        final = np.asarray(opened.convert("RGB"))
    np.testing.assert_array_equal(
        final[~processed_mask],
        np.asarray(source)[~processed_mask],
    )


def test_postprocess_near_white_output_overrides_direct_accept_route(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Send a near-white WorldStereo output to Qwen despite high real coverage."""

    processed_mask = np.ones((REQUEST_SIZE[1], REQUEST_SIZE[0]), dtype=bool)
    processed_mask[:, :538] = False
    monkeypatch.setattr(
        postprocess_module,
        "preprocess_qwen_edit_mask",
        lambda *_args, **_kwargs: (
            processed_mask,
            {"processed_region": "black_reliable_region"},
        ),
    )
    source_pixels = np.full(
        (REQUEST_SIZE[1], REQUEST_SIZE[0], 3),
        (10, 20, 30),
        dtype=np.uint8,
    )
    source_pixels[:, :160] = 245
    completer = _Completer()

    result = asyncio.run(
        QwenTargetViewPostprocessor(completer=completer).process(
            LocalArtifactStore(tmp_path / "artifacts").scoped("sample"),
            artifact_prefix="candidate-0001-generation-01",
            source=Image.fromarray(source_pixels, mode="RGB"),
            synthesis_mask=np.ones(processed_mask.shape, dtype=bool),
            metadata={"candidate_id": "candidate-0001"},
        )
    )

    assert result.route == "qwen_completion"
    assert len(completer.calls) == 1
    assert (
        result.provenance["mask_preprocessing"]["source_near_white_forced_completion"]
        is True
    )


def test_route_threshold_is_strict() -> None:
    """Invoke Qwen at equality and use direct WorldStereo only above threshold."""

    assert select_qwen_postprocess_route(0.60) == "qwen_completion"
    assert select_qwen_postprocess_route(0.600001) == "worldstereo_direct"


def test_postprocess_rejects_noncanonical_worldstereo_frame(tmp_path: Path) -> None:
    """Fail before routing when WorldStereo silently changes image geometry."""

    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    scope = store.scoped("sample")
    source = Image.new("RGB", (720, 512), (10, 20, 30))
    with pytest.raises(ValueError, match="canonical target-view size 768x576"):
        asyncio.run(
            QwenTargetViewPostprocessor(completer=_Completer()).process(
                scope,
                artifact_prefix="candidate-0001-generation-01",
                source=source,
                synthesis_mask=np.zeros((512, 720), dtype=bool),
                metadata={"candidate_id": "candidate-0001"},
            )
        )
