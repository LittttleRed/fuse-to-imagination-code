"""Qwen postprocessing for WorldStereo target-view frames."""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol

import numpy as np
from PIL import Image

from data.target_view.contracts.config import TARGET_VIEW_IMAGE_SIZE
from data.target_view.prompts.builders import (
    TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
    TARGET_VIEW_QWEN_WALL_FRAME_PROMPT_VERSION,
    target_view_qwen_postprocess_template_text,
    target_view_qwen_wall_frame_template_text,
)
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.json import freeze_json, normalize_json
from provider.qwen_image import QwenImageCompletionResult


MASK_MIN_COMPONENT_AREA = 300
BLACK_DILATION_RADIUS = 5
MODEL_MULTIPLE = 32
REQUEST_SIZE = TARGET_VIEW_IMAGE_SIZE
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 3.0
WHITE_RGB = (255, 255, 255)
RESIDUAL_WHITE_MIN_CHANNEL_VALUE = 245
RESIDUAL_WHITE_RETRY_RATIO = 0.20
MAX_COMPLETION_PASSES = 3
COMPLETION_BASE_SEED = 42
DIRECT_ACCEPT_REAL_REGION_RATIO = 0.60
WALL_FRAME_DIRECT_ACCEPT_REAL_REGION_RATIO = 0.80
MINIMUM_OPAQUE_FRACTION = 0.99

QwenPostprocessRoute = Literal[
    "worldstereo_direct",
    "qwen_completion",
]


class TargetViewQwenCompleter(Protocol):
    """Narrow local Qwen inference surface consumed by this postprocessor."""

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
        """Complete one white-region reference image."""


class QwenCompletionInvoker(Protocol):
    """One provider invocation with bounded transport retries."""

    async def __call__(
        self,
        prompt: str,
        *,
        reference_path: Path,
        seed: int,
    ) -> tuple[Image.Image, dict[str, object]]:
        """Generate one image and return portable invocation diagnostics."""


class QwenCompletionQualityExhaustedError(RuntimeError):
    """Report that every fixed-condition Qwen completion remained unusable."""

    def __init__(self, runtime: Mapping[str, object]) -> None:
        """Retain portable quality diagnostics for record-local recovery."""

        normalized = freeze_json(runtime)
        if not isinstance(normalized, Mapping):
            raise TypeError("Qwen completion runtime must be a JSON object")
        super().__init__(
            "Qwen completion remained insufficiently opaque or too white after "
            f"{MAX_COMPLETION_PASSES} fixed-condition passes"
        )
        self.runtime = MappingProxyType(dict(normalized))

    def to_dict(self) -> dict[str, object]:
        """Return bounded diagnostics suitable for trajectory provenance."""

        residual_white = self.runtime.get("residual_white", {})
        alpha_metrics = self.runtime.get("alpha_metrics", {})
        return {
            "error_type": type(self).__name__,
            "reason_code": "qwen_completion_quality_exhausted",
            "completion_pass_count": self.runtime.get("completion_pass_count"),
            "residual_white": normalize_json(residual_white),
            "alpha_metrics": normalize_json(alpha_metrics),
        }


@dataclass(frozen=True)
class QwenTargetViewPostprocessResult:
    """One routed result with only training and requested review artifacts."""

    route: QwenPostprocessRoute
    final_image: ArtifactRef
    generated_raw: ArtifactRef | None
    provenance: Mapping[str, object]
    runtime: Mapping[str, object]
    prompt_version: str = TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION
    schema_version: str = "target_view/qwen_postprocess/v8"

    @property
    def materialized_image(self) -> ArtifactRef:
        """Return the Qwen-native image selected for verification and training."""

        return self.generated_raw or self.final_image

    def __post_init__(self) -> None:
        """Validate image roles and freeze runtime diagnostics."""

        if self.route not in ("worldstereo_direct", "qwen_completion"):
            raise ValueError(f"unsupported Qwen postprocess route: {self.route}")
        if not isinstance(self.final_image, ArtifactRef):
            raise TypeError("final_image must be ArtifactRef")
        if not self.final_image.artifact_type.startswith("image/"):
            raise ValueError("final_image must be an image")
        if self.generated_raw is not None and (
            not isinstance(self.generated_raw, ArtifactRef)
            or not self.generated_raw.artifact_type.startswith("image/")
        ):
            raise ValueError("generated_raw must be an image or None")
        if self.route == "qwen_completion" and self.generated_raw is None:
            raise ValueError("Qwen completion requires its raw review artifact")
        if self.route == "worldstereo_direct" and self.generated_raw is not None:
            raise ValueError("direct acceptance must not claim generated artifacts")
        provenance = freeze_json(self.provenance)
        if not isinstance(provenance, Mapping):
            raise TypeError("provenance must be a JSON object")
        runtime = freeze_json(self.runtime)
        if not isinstance(runtime, Mapping):
            raise TypeError("runtime must be a JSON object")
        object.__setattr__(self, "provenance", MappingProxyType(dict(provenance)))
        object.__setattr__(self, "runtime", MappingProxyType(dict(runtime)))
        if not isinstance(self.prompt_version, str) or not self.prompt_version:
            raise ValueError("prompt_version must be a non-empty string")
        if not isinstance(self.schema_version, str) or not self.schema_version:
            raise ValueError("schema_version must be a non-empty string")

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable postprocess result."""

        return {
            "schema_version": self.schema_version,
            "status": "complete",
            "route": self.route,
            "prompt_version": self.prompt_version,
            "provenance": normalize_json(self.provenance),
            "runtime": normalize_json(self.runtime),
            "artifacts": {
                "materialized_image": self.materialized_image.to_dict(),
                "final_image": self.final_image.to_dict(),
                "generated_raw": (
                    self.generated_raw.to_dict()
                    if self.generated_raw is not None
                    else None
                ),
            },
        }


@dataclass(frozen=True)
class QwenTargetViewPostprocessor:
    """Complete white regions or directly accept sufficiently observed frames."""

    completer: TargetViewQwenCompleter
    minimum_opaque_fraction: float = MINIMUM_OPAQUE_FRACTION
    name: str = "qwen_target_view_postprocessor"
    version: str = "v8"

    def __post_init__(self) -> None:
        """Validate the local provider and output-opacity policy."""

        component_identity(self.completer, label="completer")
        if isinstance(self.minimum_opaque_fraction, bool) or not isinstance(
            self.minimum_opaque_fraction, int | float
        ):
            raise TypeError("minimum_opaque_fraction must be a number")
        value = float(self.minimum_opaque_fraction)
        if not 0.0 <= value <= 1.0:
            raise ValueError("minimum_opaque_fraction must be in [0, 1]")
        object.__setattr__(self, "minimum_opaque_fraction", value)

    def build_config(self) -> dict[str, object]:
        """Return exact prompt, mask, request, and provider identity."""

        prompt = target_view_qwen_postprocess_template_text()
        return {
            "name": self.name,
            "version": self.version,
            "mask_preprocessing": {
                "processed_region": "black_reliable_region",
                "connectivity": 8,
                "minimum_component_area_pixels": MASK_MIN_COMPONENT_AREA,
                "black_dilation_radius_pixels": BLACK_DILATION_RADIUS,
                "dilation_shape": "euclidean_disk",
                "editable_component_policy": "keep_only_boundary_connected",
            },
            "white_reference": {
                "editable_region_rgb": list(WHITE_RGB),
                "reliable_region_policy": "copy_source_pixels_exactly",
            },
            "routing": {
                "direct_accept_real_region_ratio": (DIRECT_ACCEPT_REAL_REGION_RATIO),
                "comparison": "strictly_greater_than",
                "near_white_override": {
                    "minimum_rgb_channel_value": (RESIDUAL_WHITE_MIN_CHANNEL_VALUE),
                    "trigger_ratio": RESIDUAL_WHITE_RETRY_RATIO,
                    "comparison": "strictly_greater_than",
                    "route": "qwen_completion",
                },
            },
            "request": {
                "condition_geometry": "fixed_768_by_576_4_by_3",
                "model_multiple": MODEL_MULTIPLE,
                "width": REQUEST_SIZE[0],
                "height": REQUEST_SIZE[1],
                "max_attempts": MAX_ATTEMPTS,
                "retry_delay_seconds": RETRY_DELAY_SECONDS,
                "retry_schedule": "delay_seconds_times_failed_attempt_index",
                "reference_count": 1,
                "completion_base_seed": COMPLETION_BASE_SEED,
            },
            "output_validation": {
                "minimum_opaque_fraction": self.minimum_opaque_fraction,
                "insufficient_opacity_retry": {
                    "max_completion_passes": MAX_COMPLETION_PASSES,
                    "retry_reference_policy": "fixed_initial_qwen_condition",
                    "prompt_policy": "reuse_unchanged",
                    "seed_policy": "base_seed_plus_completion_pass_index",
                    "exhaustion_policy": "raise_quality_exhausted",
                },
                "residual_white_retry": {
                    "minimum_rgb_channel_value": (RESIDUAL_WHITE_MIN_CHANNEL_VALUE),
                    "trigger_ratio": RESIDUAL_WHITE_RETRY_RATIO,
                    "comparison": "strictly_greater_than",
                    "max_completion_passes": MAX_COMPLETION_PASSES,
                    "retry_reference_policy": "fixed_initial_qwen_condition",
                    "prompt_policy": "reuse_unchanged",
                    "seed_policy": "base_seed_plus_completion_pass_index",
                    "exhaustion_policy": "raise_quality_exhausted",
                },
            },
            "output_policy": ("direct_accept_or_resize_then_copy_only_editable_pixels"),
            "prompt": {
                "version": TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            },
            "provider": component_identity(self.completer),
        }

    def preflight(self) -> None:
        """Validate the injected Qwen runtime without loading model weights."""

        preflight = getattr(self.completer, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("completer.preflight must be callable")
        if preflight() is not None:
            raise TypeError("completer.preflight must return None")

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_prefix: str,
        source: Image.Image,
        synthesis_mask: np.ndarray,
        metadata: Mapping[str, object],
        force_completion: bool = False,
    ) -> QwenTargetViewPostprocessResult:
        """Run the tested edit while keeping intermediate images ephemeral."""

        if not isinstance(scope, ScopedArtifactStore):
            raise TypeError("scope must be ScopedArtifactStore")
        if not isinstance(source, Image.Image):
            raise TypeError("source must be a PIL image")
        if type(force_completion) is not bool:
            raise TypeError("force_completion must be a boolean")
        source_rgb = source.convert("RGB")
        if source_rgb.size != REQUEST_SIZE:
            raise ValueError(
                "WorldStereo source must match the canonical target-view size "
                f"{REQUEST_SIZE[0]}x{REQUEST_SIZE[1]}, got "
                f"{source_rgb.width}x{source_rgb.height}"
            )
        raw_mask = np.asarray(synthesis_mask)
        if raw_mask.dtype != np.bool_ or raw_mask.ndim != 2:
            raise ValueError("synthesis_mask must be a two-dimensional boolean array")
        if raw_mask.shape != (source_rgb.height, source_rgb.width):
            raise ValueError("synthesis_mask dimensions must match the source image")

        processed_mask, mask_stats = await run_cpu_bound(
            preprocess_qwen_edit_mask,
            raw_mask,
            min_component_area=MASK_MIN_COMPONENT_AREA,
            black_dilation_radius=BLACK_DILATION_RADIUS,
            task_name="target_view.preprocess_qwen_mask",
        )
        editable_region_ratio = float(np.mean(processed_mask))
        real_region_ratio = 1.0 - editable_region_ratio
        if editable_region_ratio >= 1.0:
            raise ValueError(
                "processed edit mask leaves no real region for grounded completion"
            )
        source_white_metrics = qwen_residual_white_metrics(source_rgb)
        source_requires_completion = should_retry_qwen_completion(source_white_metrics)
        route: QwenPostprocessRoute = (
            "qwen_completion"
            if force_completion or source_requires_completion
            else select_qwen_postprocess_route(
                real_region_ratio,
                direct_accept_ratio=DIRECT_ACCEPT_REAL_REGION_RATIO,
            )
        )
        mask_statistics = {
            **mask_stats,
            "editable_region_ratio": editable_region_ratio,
            "real_region_ratio": real_region_ratio,
            "direct_accept_real_region_ratio": DIRECT_ACCEPT_REAL_REGION_RATIO,
            "direct_accept_comparison": "strictly_greater_than",
            "source_near_white": source_white_metrics,
            "source_near_white_forced_completion": source_requires_completion,
            "selected_route": route,
        }
        if force_completion:
            mask_statistics["force_completion"] = True
        condition_image = await run_cpu_bound(
            _prepare_condition_image,
            source_rgb,
            processed_mask,
            task_name="target_view.prepare_qwen_condition",
        )
        common_metadata = {
            **dict(metadata),
            "component": self.name,
            "version": self.version,
            "postprocess_route": route,
            "real_region_ratio": real_region_ratio,
        }
        prompt = target_view_qwen_postprocess_template_text()
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        generated_raw_artifact: ArtifactRef | None = None
        if route == "worldstereo_direct":
            final_image = source_rgb
            runtime: dict[str, object] = {
                "route": route,
                "qwen_invoked": False,
                "attempt_count": 0,
                "failed_attempts": [],
            }
            metrics: dict[str, int | float] = {
                "mask_pixels": int(np.count_nonzero(processed_mask)),
                "real_pixels": int(np.count_nonzero(~processed_mask)),
                "final_changed_pixels": 0,
            }
        else:
            with tempfile.TemporaryDirectory(prefix="target-view-qwen-") as root:
                reference_path = Path(root) / "condition.png"
                generated, runtime = await self._complete_with_white_retry(
                    prompt,
                    initial_condition=condition_image,
                    reference_path=reference_path,
                )
            generated_raw_artifact = await run_io_bound(
                scope.put_pil_image,
                f"{artifact_prefix}-qwen-generated-raw",
                generated,
                metadata={
                    **common_metadata,
                    "artifact_role": "training_target_view",
                },
                task_name="target_view.persist_qwen_raw",
            )
            _, final_image, metrics = await run_cpu_bound(
                _prepare_completed_image,
                source_rgb,
                generated,
                processed_mask,
                task_name="target_view.finalize_qwen_image",
            )
            if metrics["preserved_outside_changed_pixels"] != 0:
                raise AssertionError(
                    "known-region preservation changed unmasked pixels"
                )
            residual_white = runtime["residual_white"]
            if not isinstance(residual_white, Mapping):
                raise TypeError("Qwen residual-white metrics must be a mapping")
            metrics = {
                **metrics,
                "residual_near_white_pixels": int(residual_white["pixels"]),
                "residual_near_white_ratio": float(residual_white["ratio"]),
            }
        final_image_artifact = await run_io_bound(
            scope.put_pil_image,
            f"{artifact_prefix}-final-image",
            final_image,
            image_format="PNG",
            artifact_type="image/png",
            suffix=".png",
            metadata={
                **common_metadata,
                "artifact_role": (
                    "training_target_view"
                    if route == "worldstereo_direct"
                    else "human_review_known_region_composite"
                ),
            },
            task_name="target_view.persist_final_image",
        )
        provenance = {
            "schema_version": "target_view/qwen_postprocess/v8",
            "qwen_invoked": route == "qwen_completion",
            "prompt": {
                "used": route == "qwen_completion",
                "version": TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION,
                "sha256": prompt_sha256,
            },
            "provider": self.build_config()["provider"],
            "request": self.build_config()["request"],
            "editable_region_ratio": editable_region_ratio,
            "real_region_ratio": real_region_ratio,
            "direct_accept_real_region_ratio": DIRECT_ACCEPT_REAL_REGION_RATIO,
            "direct_accept_comparison": "strictly_greater_than",
            "source_near_white": source_white_metrics,
            "mask_preprocessing": mask_statistics,
            "white_rgb": list(WHITE_RGB),
            "metrics": metrics,
        }
        if force_completion:
            provenance["force_completion"] = True
        return QwenTargetViewPostprocessResult(
            route=route,
            final_image=final_image_artifact,
            generated_raw=generated_raw_artifact,
            provenance=provenance,
            runtime=runtime,
        )

    async def _complete_with_white_retry(
        self,
        prompt: str,
        *,
        initial_condition: Image.Image,
        reference_path: Path,
    ) -> tuple[Image.Image, dict[str, object]]:
        """Retry an incomplete fill from the unchanged initial condition."""

        return await complete_qwen_with_white_retry(
            prompt,
            initial_condition=initial_condition,
            reference_path=reference_path,
            invoke=self._invoke_with_retry,
            minimum_opaque_fraction=self.minimum_opaque_fraction,
            write_task_name="target_view.write_temporary_qwen_condition",
            output_label="Qwen",
            base_seed=COMPLETION_BASE_SEED,
        )

    async def _invoke_with_retry(
        self,
        prompt: str,
        *,
        reference_path: Path,
        seed: int,
    ) -> tuple[Image.Image, dict[str, object]]:
        """Invoke Qwen with the experiment's bounded retry schedule."""

        return await _invoke_qwen_with_retry(
            self.completer,
            prompt,
            reference_path=reference_path,
            seed=seed,
        )


@dataclass(frozen=True)
class QwenTargetViewWallFramePostprocessor:
    """Clean wall-frame hallucinations only for low-coverage Target Views."""

    completer: TargetViewQwenCompleter
    real_region_threshold: float = WALL_FRAME_DIRECT_ACCEPT_REAL_REGION_RATIO
    name: str = "qwen_target_view_wall_frame_postprocessor"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate the local provider and strict low-coverage threshold."""

        component_identity(self.completer, label="completer")
        if isinstance(self.real_region_threshold, bool) or not isinstance(
            self.real_region_threshold,
            int | float,
        ):
            raise TypeError("real_region_threshold must be a number")
        threshold = float(self.real_region_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("real_region_threshold must be in [0, 1]")
        object.__setattr__(self, "real_region_threshold", threshold)

    def build_config(self) -> dict[str, object]:
        """Return the exact Target-View-only cleanup identity."""

        prompt = target_view_qwen_wall_frame_template_text()
        return {
            "name": self.name,
            "version": self.version,
            "routing": {
                "qwen_when_real_region_ratio": (
                    f"less_than_or_equal_to_{self.real_region_threshold}"
                ),
                "direct_accept_when_real_region_ratio": (
                    f"strictly_greater_than_{self.real_region_threshold}"
                ),
                "mask_preprocessing": {
                    "minimum_component_area_pixels": MASK_MIN_COMPONENT_AREA,
                    "black_dilation_radius_pixels": BLACK_DILATION_RADIUS,
                    "editable_component_policy": "keep_only_boundary_connected",
                },
            },
            "request": {
                "condition": "unaltered_worldstereo_final_frame",
                "condition_geometry": "fixed_768_by_576_4_by_3",
                "max_attempts": MAX_ATTEMPTS,
                "retry_delay_seconds": RETRY_DELAY_SECONDS,
                "seed": COMPLETION_BASE_SEED,
            },
            "output_policy": "unaltered_worldstereo_or_aligned_qwen_native_image",
            "prompt": {
                "version": TARGET_VIEW_QWEN_WALL_FRAME_PROMPT_VERSION,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            },
            "provider": component_identity(self.completer),
        }

    def preflight(self) -> None:
        """Validate the injected Qwen runtime without loading model weights."""

        preflight = getattr(self.completer, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("completer.preflight must be callable")
        if preflight() is not None:
            raise TypeError("completer.preflight must return None")

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_prefix: str,
        source: Image.Image,
        synthesis_mask: np.ndarray,
        metadata: Mapping[str, object],
        force_completion: bool = False,
    ) -> QwenTargetViewPostprocessResult:
        """Edit the complete frame only when grounded source coverage is low."""

        if not isinstance(scope, ScopedArtifactStore):
            raise TypeError("scope must be ScopedArtifactStore")
        if not isinstance(source, Image.Image):
            raise TypeError("source must be a PIL image")
        if type(force_completion) is not bool:
            raise TypeError("force_completion must be a boolean")
        source_rgb = source.convert("RGB")
        if source_rgb.size != REQUEST_SIZE:
            raise ValueError(
                "WorldStereo source must match the canonical target-view size "
                f"{REQUEST_SIZE[0]}x{REQUEST_SIZE[1]}, got "
                f"{source_rgb.width}x{source_rgb.height}"
            )
        raw_mask = np.asarray(synthesis_mask)
        if raw_mask.dtype != np.bool_ or raw_mask.ndim != 2:
            raise ValueError("synthesis_mask must be a two-dimensional boolean array")
        if raw_mask.shape != (source_rgb.height, source_rgb.width):
            raise ValueError("synthesis_mask dimensions must match the source image")
        processed_mask, mask_stats = await run_cpu_bound(
            preprocess_qwen_edit_mask,
            raw_mask,
            min_component_area=MASK_MIN_COMPONENT_AREA,
            black_dilation_radius=BLACK_DILATION_RADIUS,
            task_name="target_view.preprocess_wall_frame_route_mask",
        )
        real_region_ratio = 1.0 - float(np.mean(processed_mask))
        invoke_qwen = force_completion or (
            real_region_ratio <= self.real_region_threshold
        )
        route: QwenPostprocessRoute = (
            "qwen_completion" if invoke_qwen else "worldstereo_direct"
        )
        common_metadata = {
            **dict(metadata),
            "component": self.name,
            "version": self.version,
            "postprocess_route": route,
            "real_region_ratio": real_region_ratio,
        }
        if not invoke_qwen:
            final_artifact = await run_io_bound(
                scope.put_pil_image,
                f"{artifact_prefix}-final-image",
                source_rgb,
                image_format="PNG",
                artifact_type="image/png",
                suffix=".png",
                metadata={
                    **common_metadata,
                    "artifact_role": "training_target_view",
                },
                task_name="target_view.persist_direct_worldstereo_frame",
            )
            runtime: dict[str, object] = {
                "route": route,
                "qwen_invoked": False,
                "attempt_count": 0,
                "failed_attempts": [],
            }
            generated_artifact = None
        else:
            prompt = target_view_qwen_wall_frame_template_text()
            with tempfile.TemporaryDirectory(prefix="target-view-wall-frame-") as root:
                reference_path = Path(root) / "worldstereo.png"
                await run_io_bound(
                    _save_png,
                    source_rgb,
                    reference_path,
                    task_name="target_view.write_wall_frame_condition",
                )
                generated, runtime = await _invoke_qwen_with_retry(
                    self.completer,
                    prompt,
                    reference_path=reference_path,
                    seed=COMPLETION_BASE_SEED,
                )
            aligned = await run_cpu_bound(
                align_qwen_generated_image,
                generated,
                output_size=REQUEST_SIZE,
                task_name="target_view.align_wall_frame_cleanup",
            )
            generated_artifact = await run_io_bound(
                scope.put_pil_image,
                f"{artifact_prefix}-qwen-generated-raw",
                aligned,
                image_format="PNG",
                artifact_type="image/png",
                suffix=".png",
                metadata={
                    **common_metadata,
                    "artifact_role": "training_target_view",
                },
                task_name="target_view.persist_wall_frame_cleanup",
            )
            final_artifact = generated_artifact
        prompt = target_view_qwen_wall_frame_template_text()
        provenance = {
            "schema_version": "target_view/qwen_wall_frame_postprocess/v1",
            "qwen_invoked": invoke_qwen,
            "force_completion": force_completion,
            "prompt": {
                "used": invoke_qwen,
                "version": TARGET_VIEW_QWEN_WALL_FRAME_PROMPT_VERSION,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            },
            "provider": self.build_config()["provider"],
            "real_region_ratio": real_region_ratio,
            "qwen_real_region_threshold": self.real_region_threshold,
            "qwen_comparison": "less_than_or_equal_to",
            "mask_preprocessing": mask_stats,
        }
        return QwenTargetViewPostprocessResult(
            route=route,
            final_image=final_artifact,
            generated_raw=generated_artifact,
            provenance=provenance,
            runtime=runtime,
            prompt_version=TARGET_VIEW_QWEN_WALL_FRAME_PROMPT_VERSION,
            schema_version="target_view/qwen_wall_frame_postprocess/v1",
        )


async def _invoke_qwen_with_retry(
    completer: TargetViewQwenCompleter,
    prompt: str,
    *,
    reference_path: Path,
    seed: int,
) -> tuple[Image.Image, dict[str, object]]:
    """Invoke Qwen with the shared bounded transport retry schedule."""

    errors: list[dict[str, object]] = []
    started = time.perf_counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempt_started = time.perf_counter()
        try:
            result = await completer.complete_async(
                prompt=prompt,
                reference_path=reference_path,
                seed=seed,
            )
            return result.image.copy(), {
                "route": "qwen_completion",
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
                    f"Qwen failed after {MAX_ATTEMPTS} attempts: {error}"
                ) from error
            await asyncio.sleep(RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable Qwen retry state")


async def complete_qwen_with_white_retry(
    prompt: str,
    *,
    initial_condition: Image.Image,
    reference_path: Path,
    invoke: QwenCompletionInvoker,
    minimum_opaque_fraction: float,
    write_task_name: str,
    output_label: str,
    base_seed: int = COMPLETION_BASE_SEED,
) -> tuple[Image.Image, dict[str, object]]:
    """Retry incomplete outputs from one immutable initial Qwen condition."""

    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    condition = qwen_condition_image(initial_condition)
    completion_passes: list[dict[str, object]] = []
    failed_attempts: list[dict[str, object]] = []
    total_attempts = 0
    started = time.perf_counter()
    aligned_generated: Image.Image | None = None
    final_provider_diagnostics: dict[str, object] = {}
    final_alpha_metrics: dict[str, int | float | bool] = {}
    final_white_metrics: dict[str, int | float] = {}
    white_retry_triggered = False
    opacity_retry_triggered = False

    await run_io_bound(
        _save_png,
        condition,
        reference_path,
        task_name=write_task_name,
    )
    for completion_pass in range(1, MAX_COMPLETION_PASSES + 1):
        seed = base_seed + completion_pass - 1
        generated, invocation = await invoke(
            prompt,
            reference_path=reference_path,
            seed=seed,
        )
        alpha_metrics = qwen_alpha_metrics(generated)
        aligned = align_qwen_generated_image(generated)
        aligned_generated = aligned
        white_metrics = qwen_residual_white_metrics(aligned)
        opacity_retry_required = (
            float(alpha_metrics["opaque_fraction"]) < minimum_opaque_fraction
        )
        white_retry_required = should_retry_qwen_completion(white_metrics)
        retry_reasons: list[str] = []
        if opacity_retry_required:
            retry_reasons.append("insufficient_opacity")
        if white_retry_required:
            retry_reasons.append("residual_near_white")
        invocation_failures = invocation["failed_attempts"]
        if not isinstance(invocation_failures, list):
            raise TypeError("Qwen failed_attempts must be a list")
        failed_attempts.extend(
            {**dict(failure), "completion_pass": completion_pass}
            for failure in invocation_failures
        )
        invocation_attempts = invocation["attempt_count"]
        if type(invocation_attempts) is not int:
            raise TypeError("Qwen attempt_count must be an integer")
        total_attempts += invocation_attempts
        provider_diagnostics = invocation["provider_diagnostics"]
        if not isinstance(provider_diagnostics, Mapping):
            raise TypeError("Qwen provider_diagnostics must be a mapping")
        completion_passes.append(
            {
                "completion_pass": completion_pass,
                "reference_role": "initial_white_condition",
                "seed": seed,
                "attempt_count": invocation_attempts,
                "failed_attempts": invocation_failures,
                "elapsed_seconds": float(invocation["elapsed_seconds"]),
                "alpha_metrics": alpha_metrics,
                "residual_white": white_metrics,
                "retry_reasons": retry_reasons,
                "provider_diagnostics": dict(provider_diagnostics),
            }
        )
        final_provider_diagnostics = dict(provider_diagnostics)
        final_alpha_metrics = alpha_metrics
        final_white_metrics = white_metrics
        if not retry_reasons:
            break
        white_retry_triggered |= white_retry_required
        opacity_retry_triggered |= opacity_retry_required

    if aligned_generated is None:
        raise AssertionError("Qwen completion produced no image")
    white_retry_exhausted = should_retry_qwen_completion(final_white_metrics)
    opacity_retry_exhausted = (
        float(final_alpha_metrics["opaque_fraction"]) < minimum_opaque_fraction
    )
    runtime: dict[str, object] = {
        "route": "qwen_completion",
        "qwen_invoked": True,
        "elapsed_seconds": time.perf_counter() - started,
        "attempt_count": total_attempts,
        "failed_attempts": failed_attempts,
        "completion_pass_count": len(completion_passes),
        "completion_passes": completion_passes,
        "completion_retry_triggered": len(completion_passes) > 1,
        "completion_retry_exhausted": (
            white_retry_exhausted or opacity_retry_exhausted
        ),
        "white_retry_triggered": white_retry_triggered,
        "white_retry_exhausted": white_retry_exhausted,
        "opacity_retry_triggered": opacity_retry_triggered,
        "opacity_retry_exhausted": opacity_retry_exhausted,
        "alpha_metrics": final_alpha_metrics,
        "residual_white": final_white_metrics,
        "output_label": output_label,
        "provider_diagnostics": final_provider_diagnostics,
    }
    if white_retry_exhausted or opacity_retry_exhausted:
        raise QwenCompletionQualityExhaustedError(runtime)
    return aligned_generated.copy(), runtime


def _prepare_condition_image(
    source: Image.Image,
    processed_mask: np.ndarray,
) -> Image.Image:
    """Build the unchanged canonical white-region model condition."""

    white_reference = white_mask_reference(source, processed_mask)
    return qwen_condition_image(white_reference)


def _prepare_completed_image(
    source: Image.Image,
    generated: Image.Image,
    processed_mask: np.ndarray,
) -> tuple[Image.Image, Image.Image, dict[str, int | float]]:
    """Align Qwen output, restore known pixels, and compute audit metrics."""

    aligned = align_qwen_generated_image(generated, output_size=source.size)
    final_image = preserve_known_region(source, aligned, processed_mask)
    metrics = qwen_edit_metrics(
        source,
        aligned,
        final_image,
        processed_mask,
    )
    return aligned, final_image, metrics


def _save_png(image: Image.Image, path: Path) -> None:
    """Write one short-lived cross-process Qwen condition."""

    image.save(path, format="PNG")


def preprocess_qwen_edit_mask(
    mask: np.ndarray,
    *,
    min_component_area: int,
    black_dilation_radius: int,
) -> tuple[np.ndarray, dict[str, int | float | str]]:
    """Filter black reliable islands and expand the surviving black region."""

    reliable = ~mask
    cleaned_reliable, component_stats = _remove_small_components(
        reliable,
        min_area=min_component_area,
    )
    expanded_reliable = _dilate_disk(
        cleaned_reliable,
        radius=black_dilation_radius,
    )
    edit_mask_after_dilation = ~expanded_reliable
    processed_mask, boundary_stats = _keep_boundary_components(edit_mask_after_dilation)
    total_pixels = int(mask.size)
    return processed_mask, {
        "processed_region": "black_reliable_region",
        "connectivity": 8,
        "minimum_component_area_pixels": min_component_area,
        "black_dilation_radius_pixels": black_dilation_radius,
        "dilation_shape": "euclidean_disk",
        "mask_pixels_before": int(np.count_nonzero(mask)),
        "mask_pixels_after_black_dilation": int(
            np.count_nonzero(edit_mask_after_dilation)
        ),
        "mask_pixels_after": int(np.count_nonzero(processed_mask)),
        "mask_ratio_before": float(np.mean(mask)),
        "mask_ratio_after": float(np.mean(processed_mask)),
        "reliable_pixels_before": int(np.count_nonzero(reliable)),
        "reliable_pixels_after_component_filter": int(
            np.count_nonzero(cleaned_reliable)
        ),
        "reliable_pixels_after_dilation": int(np.count_nonzero(expanded_reliable)),
        "total_pixels": total_pixels,
        **{f"reliable_{key}": value for key, value in component_stats.items()},
        **boundary_stats,
    }


def select_qwen_postprocess_route(
    real_region_ratio: float,
    *,
    direct_accept_ratio: float = DIRECT_ACCEPT_REAL_REGION_RATIO,
) -> QwenPostprocessRoute:
    """Select direct acceptance only when real evidence strictly exceeds threshold."""

    for value, name in (
        (real_region_ratio, "real_region_ratio"),
        (direct_accept_ratio, "direct_accept_ratio"),
    ):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a number")
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if float(real_region_ratio) > float(direct_accept_ratio):
        return "worldstereo_direct"
    return "qwen_completion"


def white_mask_reference(source: Image.Image, mask: np.ndarray) -> Image.Image:
    """Replace the editable region with pure white and preserve real pixels."""

    source_array = np.asarray(source.convert("RGB"), dtype=np.uint8)
    if mask.shape != source_array.shape[:2]:
        raise ValueError(
            f"mask/source shape mismatch: {mask.shape} vs {source_array.shape[:2]}"
        )
    output = source_array.copy()
    output[mask] = np.asarray(WHITE_RGB, dtype=np.uint8)
    return Image.fromarray(output, mode="RGB")


def qwen_condition_image(reference: Image.Image) -> Image.Image:
    """Return one exact canonical 768x576 Qwen condition image."""

    image = reference.convert("RGB")
    if image.size != REQUEST_SIZE:
        raise ValueError(
            f"Qwen condition must be {REQUEST_SIZE[0]}x{REQUEST_SIZE[1]}, "
            f"got {image.width}x{image.height}"
        )
    return image.copy()


def qwen_alpha_metrics(image: Image.Image) -> dict[str, int | float | bool]:
    """Measure whether a generated photographic image is effectively opaque."""

    if "A" not in image.getbands():
        return {
            "has_alpha": False,
            "alpha_min": 255,
            "alpha_max": 255,
            "alpha_mean": 255.0,
            "opaque_fraction": 1.0,
            "transparent_fraction": 0.0,
        }
    alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
    return {
        "has_alpha": True,
        "alpha_min": int(alpha.min()),
        "alpha_max": int(alpha.max()),
        "alpha_mean": float(alpha.mean()),
        "opaque_fraction": float(np.mean(alpha >= 250)),
        "transparent_fraction": float(np.mean(alpha <= 5)),
    }


def align_qwen_generated_image(
    image: Image.Image,
    *,
    output_size: tuple[int, int] = REQUEST_SIZE,
) -> Image.Image:
    """Composite one Qwen result on white in canonical opaque RGB geometry."""

    if (
        not isinstance(output_size, tuple)
        or len(output_size) != 2
        or any(type(value) is not int or value <= 0 for value in output_size)
    ):
        raise ValueError("output_size must contain two positive integers")
    if "A" not in image.getbands():
        return image.convert("RGB").resize(output_size, Image.Resampling.LANCZOS)
    resized = image.convert("RGBA").resize(output_size, Image.Resampling.LANCZOS)
    white = Image.new("RGBA", output_size, (*WHITE_RGB, 255))
    return Image.alpha_composite(white, resized).convert("RGB")


def qwen_residual_white_metrics(image: Image.Image) -> dict[str, int | float]:
    """Measure visually white pixels left in one completed Qwen image."""

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    near_white = np.all(pixels >= RESIDUAL_WHITE_MIN_CHANNEL_VALUE, axis=2)
    white_pixels = int(np.count_nonzero(near_white))
    return {
        "minimum_rgb_channel_value": RESIDUAL_WHITE_MIN_CHANNEL_VALUE,
        "pixels": white_pixels,
        "total_pixels": int(near_white.size),
        "ratio": float(np.mean(near_white)),
        "trigger_ratio": RESIDUAL_WHITE_RETRY_RATIO,
    }


def should_retry_qwen_completion(metrics: Mapping[str, object]) -> bool:
    """Return whether residual near-white area strictly exceeds the limit."""

    ratio = metrics.get("ratio")
    if isinstance(ratio, bool) or not isinstance(ratio, int | float):
        raise TypeError("residual-white ratio must be a number")
    if not 0.0 <= float(ratio) <= 1.0:
        raise ValueError("residual-white ratio must be in [0, 1]")
    return float(ratio) > RESIDUAL_WHITE_RETRY_RATIO


def preserve_known_region(
    source: Image.Image,
    generated: Image.Image,
    mask: np.ndarray,
) -> Image.Image:
    """Copy generated pixels only into the white editable region."""

    source_array = np.asarray(source.convert("RGB"), dtype=np.uint8)
    generated_array = np.asarray(generated.convert("RGB"), dtype=np.uint8)
    if generated_array.shape != source_array.shape:
        raise ValueError("generated and source images must have identical dimensions")
    if mask.shape != source_array.shape[:2]:
        raise ValueError("mask and source images must have identical dimensions")
    output = np.where(mask[..., None], generated_array, source_array)
    return Image.fromarray(output.astype(np.uint8), mode="RGB")


def qwen_edit_metrics(
    source: Image.Image,
    generated: Image.Image,
    preserved: Image.Image,
    mask: np.ndarray,
) -> dict[str, int | float]:
    """Measure direct Qwen drift and strict preservation invariants."""

    source_array = np.asarray(source.convert("RGB"), dtype=np.int16)
    generated_array = np.asarray(generated.convert("RGB"), dtype=np.int16)
    preserved_array = np.asarray(preserved.convert("RGB"), dtype=np.int16)
    outside = ~mask
    direct_changed = np.any(generated_array != source_array, axis=2)
    preserved_changed = np.any(preserved_array != source_array, axis=2)
    direct_absolute = np.abs(generated_array - source_array)
    return {
        "mask_pixels": int(np.count_nonzero(mask)),
        "outside_pixels": int(np.count_nonzero(outside)),
        "direct_outside_changed_pixels": int(
            np.count_nonzero(direct_changed & outside)
        ),
        "direct_outside_changed_ratio": float(np.mean(direct_changed[outside])),
        "direct_outside_mean_absolute_error": float(np.mean(direct_absolute[outside])),
        "preserved_outside_changed_pixels": int(
            np.count_nonzero(preserved_changed & outside)
        ),
    }


def _remove_small_components(
    region: np.ndarray,
    *,
    min_area: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Remove 8-connected foreground components smaller than ``min_area``."""

    if region.ndim != 2 or region.dtype != np.bool_:
        raise ValueError("region must be a two-dimensional boolean array")
    height, width = region.shape
    visited = np.zeros_like(region, dtype=bool)
    cleaned = np.zeros_like(region, dtype=bool)
    component_count = 0
    kept_components = 0
    removed_pixels = 0
    for start_y, start_x in zip(*np.nonzero(region), strict=True):
        if visited[start_y, start_x]:
            continue
        component_count += 1
        visited[start_y, start_x] = True
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        pixels: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            pixels.append((y, x))
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    neighbor_y = y + delta_y
                    neighbor_x = x + delta_x
                    if not (0 <= neighbor_y < height and 0 <= neighbor_x < width):
                        continue
                    if (
                        visited[neighbor_y, neighbor_x]
                        or not region[neighbor_y, neighbor_x]
                    ):
                        continue
                    visited[neighbor_y, neighbor_x] = True
                    queue.append((neighbor_y, neighbor_x))
        if len(pixels) >= min_area:
            kept_components += 1
            ys, xs = zip(*pixels, strict=True)
            cleaned[np.asarray(ys), np.asarray(xs)] = True
        else:
            removed_pixels += len(pixels)
    return cleaned, {
        "component_count_before": component_count,
        "component_count_after": kept_components,
        "removed_component_count": component_count - kept_components,
        "removed_component_pixels": removed_pixels,
    }


def _dilate_disk(region: np.ndarray, *, radius: int) -> np.ndarray:
    """Dilate a boolean region with an integer-radius Euclidean disk."""

    if region.ndim != 2 or region.dtype != np.bool_:
        raise ValueError("region must be a two-dimensional boolean array")
    if radius < 0:
        raise ValueError("dilation radius must not be negative")
    if radius == 0:
        return region.copy()
    height, width = region.shape
    padded = np.pad(region, radius, mode="constant", constant_values=False)
    dilated = np.zeros_like(region, dtype=bool)
    for delta_y in range(-radius, radius + 1):
        for delta_x in range(-radius, radius + 1):
            if delta_x * delta_x + delta_y * delta_y > radius * radius:
                continue
            y_start = radius + delta_y
            x_start = radius + delta_x
            dilated |= padded[y_start : y_start + height, x_start : x_start + width]
    return dilated


def _keep_boundary_components(
    region: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Keep only 8-connected foreground components touching the image boundary."""

    if region.ndim != 2 or region.dtype != np.bool_:
        raise ValueError("region must be a two-dimensional boolean array")
    height, width = region.shape
    visited = np.zeros_like(region, dtype=bool)
    kept = np.zeros_like(region, dtype=bool)
    component_count = 0
    boundary_component_count = 0
    removed_pixels = 0
    for start_y, start_x in zip(*np.nonzero(region), strict=True):
        if visited[start_y, start_x]:
            continue
        component_count += 1
        visited[start_y, start_x] = True
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        pixels: list[tuple[int, int]] = []
        touches_boundary = False
        while queue:
            y, x = queue.popleft()
            pixels.append((y, x))
            touches_boundary |= y == 0 or y == height - 1 or x == 0 or x == width - 1
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    neighbor_y = y + delta_y
                    neighbor_x = x + delta_x
                    if not (0 <= neighbor_y < height and 0 <= neighbor_x < width):
                        continue
                    if (
                        visited[neighbor_y, neighbor_x]
                        or not region[neighbor_y, neighbor_x]
                    ):
                        continue
                    visited[neighbor_y, neighbor_x] = True
                    queue.append((neighbor_y, neighbor_x))
        if touches_boundary:
            boundary_component_count += 1
            ys, xs = zip(*pixels, strict=True)
            kept[np.asarray(ys), np.asarray(xs)] = True
        else:
            removed_pixels += len(pixels)
    return kept, {
        "editable_component_count_before_boundary_filter": component_count,
        "editable_boundary_component_count": boundary_component_count,
        "editable_enclosed_component_count_removed": (
            component_count - boundary_component_count
        ),
        "editable_enclosed_pixels_removed": removed_pixels,
    }
