"""Qwen completion for Seedream BEV fusions with excessive near-white area."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from data.target_view.contracts.config import TARGET_VIEW_IMAGE_SIZE
from data.target_view.engine.qwen_postprocess import (
    COMPLETION_BASE_SEED,
    MAX_COMPLETION_PASSES,
    RESIDUAL_WHITE_MIN_CHANNEL_VALUE,
    RESIDUAL_WHITE_RETRY_RATIO,
    complete_qwen_with_white_retry,
)
from data.target_view.prompts.builders import (
    TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
    target_view_qwen_postprocess_template_text,
)
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import (
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    ScopedArtifactStore,
)
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from provider.qwen_image import QwenImageCompletionResult


NEAR_WHITE_MIN_CHANNEL_VALUE = RESIDUAL_WHITE_MIN_CHANNEL_VALUE
NEAR_WHITE_PIXEL_RATIO_THRESHOLD = RESIDUAL_WHITE_RETRY_RATIO
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 3.0
MINIMUM_OPAQUE_FRACTION = 0.99


class BevFusionQwenCompleter(Protocol):
    """Narrow local Qwen inference surface used by BEV postprocessing."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable model and execution identity."""

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Complete one image from its white-region reference."""


@dataclass(frozen=True)
class QwenBevFusionPostprocessor:
    """Replace white-heavy Seedream fusions with complete Qwen outputs."""

    completer: BevFusionQwenCompleter
    near_white_ratio_threshold: float = NEAR_WHITE_PIXEL_RATIO_THRESHOLD
    minimum_opaque_fraction: float = MINIMUM_OPAQUE_FRACTION
    name: str = "qwen_bev_fusion_postprocessor"
    version: str = "v4"

    def __post_init__(self) -> None:
        """Validate the trigger threshold and local provider identity."""

        component_identity(self.completer, label="completer")
        for value, field_name in (
            (self.near_white_ratio_threshold, "near_white_ratio_threshold"),
            (self.minimum_opaque_fraction, "minimum_opaque_fraction"),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            parsed = float(value)
            if not 0.0 <= parsed <= 1.0:
                raise ValueError(f"{field_name} must be in [0, 1]")
            object.__setattr__(self, field_name, parsed)

    def build_config(self) -> dict[str, object]:
        """Return the exact trigger, prompt, retry, and provider identity."""

        prompt = target_view_qwen_postprocess_template_text()
        return {
            "name": self.name,
            "version": self.version,
            "trigger": {
                "pixel_definition": "all_rgb_channels_greater_than_or_equal_to_245",
                "minimum_rgb_channel_value": NEAR_WHITE_MIN_CHANNEL_VALUE,
                "near_white_pixel_ratio_threshold": self.near_white_ratio_threshold,
                "comparison": "strictly_greater_than",
            },
            "request": {
                "condition_geometry": "downsampled_seedream_output",
                "expected_width": TARGET_VIEW_IMAGE_SIZE[0],
                "expected_height": TARGET_VIEW_IMAGE_SIZE[1],
                "required_dimension_multiple": 32,
                "max_attempts": MAX_ATTEMPTS,
                "retry_delay_seconds": RETRY_DELAY_SECONDS,
                "retry_schedule": "delay_seconds_times_failed_attempt_index",
                "reference_count": 1,
                "completion_base_seed": COMPLETION_BASE_SEED,
            },
            "output_policy": "use_complete_qwen_output_without_pixel_copyback",
            "output_validation": {
                "same_dimensions_as_condition_image": True,
                "minimum_opaque_fraction": self.minimum_opaque_fraction,
                "insufficient_opacity_retry": {
                    "max_completion_passes": MAX_COMPLETION_PASSES,
                    "retry_reference_policy": "fixed_initial_qwen_condition",
                    "prompt_policy": "reuse_unchanged",
                    "seed_policy": "base_seed_plus_completion_pass_index",
                    "exhaustion_policy": "raise_quality_exhausted",
                },
                "residual_white_retry": {
                    "minimum_rgb_channel_value": RESIDUAL_WHITE_MIN_CHANNEL_VALUE,
                    "trigger_ratio": RESIDUAL_WHITE_RETRY_RATIO,
                    "comparison": "strictly_greater_than",
                    "max_completion_passes": MAX_COMPLETION_PASSES,
                    "retry_reference_policy": "fixed_initial_qwen_condition",
                    "prompt_policy": "reuse_unchanged",
                    "seed_policy": "base_seed_plus_completion_pass_index",
                    "exhaustion_policy": "raise_quality_exhausted",
                },
            },
            "prompt": {
                "version": TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "shared_with": "target_view_qwen_postprocess",
            },
            "provider": component_identity(self.completer),
        }

    def preflight(self) -> None:
        """Validate the local Qwen runtime before processing records."""

        preflight = getattr(self.completer, "preflight", None)
        if callable(preflight):
            preflight()

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_id: str,
        source: Image.Image,
        metadata: Mapping[str, object],
    ) -> ArtifactRef:
        """Persist a fusion directly or replace it with one complete Qwen result."""

        if not isinstance(scope, ScopedArtifactStore):
            raise TypeError("scope must be ScopedArtifactStore")
        if not artifact_id:
            raise ValueError("artifact_id must not be empty")
        if not isinstance(source, Image.Image):
            raise TypeError("source must be a PIL image")
        source_rgb = source.convert("RGB")
        white_ratio = near_white_pixel_ratio(source_rgb)
        invoked = white_ratio > self.near_white_ratio_threshold
        route_metadata: dict[str, object] = {
            "schema_version": "combine_bev/qwen_postprocess/v4",
            "qwen_invoked": invoked,
            "near_white_pixel_ratio": white_ratio,
            "near_white_pixel_ratio_threshold": self.near_white_ratio_threshold,
            "trigger_comparison": "strictly_greater_than",
            "pixel_definition": "all_rgb_channels_greater_than_or_equal_to_245",
            "minimum_rgb_channel_value": NEAR_WHITE_MIN_CHANNEL_VALUE,
            "output_policy": "use_complete_qwen_output_without_pixel_copyback",
            "condition_image_size": list(source_rgb.size),
        }
        common_metadata = {
            **dict(metadata),
            "postprocess": route_metadata,
        }
        if not invoked:
            return await run_io_bound(
                scope.put_pil_image,
                artifact_id,
                source_rgb,
                metadata=common_metadata,
                task_name="combine_bev.persist_direct_fusion",
            )

        _validate_qwen_dimensions(source_rgb.size)
        source_artifact = await run_io_bound(
            scope.put_pil_image,
            f"{artifact_id}-seedream-downsampled-condition",
            source_rgb,
            metadata={
                **common_metadata,
                "artifact_role": "qwen_condition_image_downsampled",
            },
            retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
            task_name="combine_bev.persist_qwen_condition",
        )
        prompt = target_view_qwen_postprocess_template_text()
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        prompt_artifact = await run_io_bound(
            scope.put_bytes,
            f"{artifact_id}-qwen-prompt",
            prompt.encode("utf-8"),
            artifact_type="text/plain",
            suffix=".txt",
            metadata={
                **common_metadata,
                "prompt_version": TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
                "prompt_sha256": prompt_sha256,
            },
            retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
            task_name="combine_bev.persist_qwen_prompt",
        )
        with tempfile.TemporaryDirectory(prefix="combine-bev-qwen-") as root:
            generated, runtime = await complete_qwen_with_white_retry(
                prompt,
                initial_condition=source_rgb,
                reference_path=Path(root) / "condition.png",
                invoke=self._invoke_with_retry,
                minimum_opaque_fraction=self.minimum_opaque_fraction,
                write_task_name="combine_bev.write_temporary_qwen_condition",
                output_label="Qwen BEV",
                base_seed=COMPLETION_BASE_SEED,
            )
        final_artifact = await run_io_bound(
            scope.put_pil_image,
            artifact_id,
            generated.convert("RGB"),
            metadata={
                **common_metadata,
                "seedream_condition": source_artifact.to_dict(),
                "prompt_artifact": prompt_artifact.to_dict(),
                "runtime": runtime,
            },
            task_name="combine_bev.persist_qwen_output",
        )
        await run_io_bound(
            scope.put_json,
            f"{artifact_id}-qwen-postprocess-manifest",
            {
                **route_metadata,
                "status": "complete",
                "prompt_version": TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
                "prompt_sha256": prompt_sha256,
                "provider": self.build_config()["provider"],
                "runtime": runtime,
                "dependencies": {
                    "seedream_condition": source_artifact.to_dict(),
                    "prompt": prompt_artifact.to_dict(),
                },
                "final_image": final_artifact.to_dict(),
            },
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "combine-bev-qwen-postprocess+json"
            ),
            metadata=common_metadata,
            retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
            task_name="combine_bev.persist_qwen_manifest",
        )
        return final_artifact

    async def _invoke_with_retry(
        self,
        prompt: str,
        *,
        reference_path: Path,
        seed: int,
    ) -> tuple[Image.Image, dict[str, object]]:
        """Invoke Qwen with the same bounded retry schedule as target-view."""

        errors: list[dict[str, object]] = []
        started = time.perf_counter()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            attempt_started = time.perf_counter()
            try:
                result = await self.completer.complete_async(
                    prompt=prompt,
                    reference_path=reference_path,
                    seed=seed,
                )
                return result.image.copy(), {
                    "qwen_invoked": True,
                    "elapsed_seconds": time.perf_counter() - started,
                    "attempt_count": attempt,
                    "failed_attempts": errors,
                    "provider_diagnostics": dict(result.diagnostics),
                    "seed": seed,
                }
            except (OSError, RuntimeError) as error:
                errors.append(
                    {
                        "attempt": attempt,
                        "elapsed_seconds": time.perf_counter() - attempt_started,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                if attempt >= MAX_ATTEMPTS:
                    raise RuntimeError(
                        f"Qwen BEV postprocessing failed after {MAX_ATTEMPTS} "
                        f"attempts: {error}"
                    ) from error
                await asyncio.sleep(RETRY_DELAY_SECONDS * attempt)
        raise AssertionError("unreachable Qwen BEV retry state")


def near_white_pixel_ratio(image: Image.Image) -> float:
    """Return the fraction of pixels whose RGB channels are all at least 245."""

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return float(np.mean(np.all(pixels >= NEAR_WHITE_MIN_CHANNEL_VALUE, axis=2)))


def _validate_qwen_dimensions(size: tuple[int, int]) -> None:
    """Require the shared persisted dimensions accepted by the Qwen worker."""

    width, height = size
    if size != TARGET_VIEW_IMAGE_SIZE:
        raise ValueError(
            "Qwen BEV input must use the shared output size "
            f"{TARGET_VIEW_IMAGE_SIZE[0]}x{TARGET_VIEW_IMAGE_SIZE[1]}, got "
            f"{width}x{height}"
        )
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(
            "white-heavy Seedream fusion dimensions must be divisible by 32 for "
            f"Qwen, got {width}x{height}"
        )
