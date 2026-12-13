"""Spatial interleave reasoning source recipe and transform binding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from data.combine_bev.factory import transform_names as combine_bev_transform_names
from data.pipeline import Transform
from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.recipe.spatial_interleave_reasoning.reader import (
    SpatialInterleaveJsonlReader,
)
from data.recipe.spatial_interleave_reasoning.runtime import (
    SpatialInterleaveRuntimeResources,
)
from data.recipe.spatial_interleave_reasoning.source import (
    SpatialInterleaveJsonlSource,
)
from data.recipe.spatial_interleave_reasoning.spec import (
    SPATIAL_INTERLEAVE_REASONING_DATASET_ID,
    build_spec,
)
from data.spatial_interleave.providers import (
    OpenAIJsonStaticSceneCompatibilityProvider,
)
from data.spatial_interleave.reasoning.provider import (
    INTERLEAVE_REASONING_SCHEMA,
    OpenAIJsonInterleaveReasoningProvider,
)
from data.spatial_interleave.transforms import (
    INTERLEAVE_REASONING_TRANSFORM_NAME,
    STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
    InterleaveReasoningTransform,
    StaticSceneCompatibilityTransform,
)
from data.target_view.contracts.config import TargetViewConfig
from data.target_view.transforms import (
    TARGET_VIEW_TRANSFORM_NAME,
    TargetViewSynthesisTransform,
)
from provider.vlm import (
    VLMJsonRetryPolicy,
    load_planner_vlm_config,
    load_write_vlm_config,
)


__all__ = [
    "build_spec",
    "create_reader",
    "create_source",
    "create_source_from_path",
    "create_transform_resolver",
    "resolve_transform",
    "transform_names",
]


dataset_id = SPATIAL_INTERLEAVE_REASONING_DATASET_ID


class SpatialInterleaveTransformResolver:
    """Resolve one transform chain against shared process-local resources."""

    def __init__(
        self,
        resources: SpatialInterleaveRuntimeResources | None = None,
    ) -> None:
        """Bind one resource owner to this transform-chain invocation."""

        self.resources = resources or SpatialInterleaveRuntimeResources()

    def resolve_transform(
        self,
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Create one configured transform using this invocation's resources."""

        return _resolve_transform(name, config, self.resources)


def create_transform_resolver() -> SpatialInterleaveTransformResolver:
    """Create one isolated resolver for a complete CLI transform chain."""

    return SpatialInterleaveTransformResolver()


def create_source() -> SpatialInterleaveJsonlSource:
    """Create an unbound local JSONL source requiring explicit --source."""

    return SpatialInterleaveJsonlSource()


def create_source_from_path(source_path: Path) -> SpatialInterleaveJsonlSource:
    """Bind an explicit local JSONL source path and compute its revision."""

    return SpatialInterleaveJsonlSource.from_path(source_path)


def create_reader(
    source: Source,
    *,
    batch_size: int,
) -> SourceReader[ProcessedRecord]:
    """Create the canonical reader bound to a local JSONL source."""

    if not isinstance(source, SpatialInterleaveJsonlSource):
        raise TypeError(
            "Spatial interleave reasoning recipe requires a local JSONL source"
        )
    return SpatialInterleaveJsonlReader(source, batch_size=batch_size)


def transform_names() -> tuple[str, ...]:
    """Return registered transform names in pipeline order."""

    return (
        STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        *combine_bev_transform_names(),
        TARGET_VIEW_TRANSFORM_NAME,
        INTERLEAVE_REASONING_TRANSFORM_NAME,
    )


def resolve_transform(
    name: str,
    config: Mapping[str, object],
) -> Transform:
    """Create one standalone transform with an isolated runtime scope."""

    return create_transform_resolver().resolve_transform(name, config)


def _resolve_transform(
    name: str,
    config: Mapping[str, object],
    resources: SpatialInterleaveRuntimeResources,
) -> Transform:
    """Create one configured transform against explicit runtime resources."""

    if name == STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME:
        return _resolve_static_scene_compatibility_transform(config)
    if name in combine_bev_transform_names():
        return _resolve_combine_bev_transform(name, config, resources)
    if name == TARGET_VIEW_TRANSFORM_NAME:
        return _resolve_target_view_transform(config, resources)
    if name == INTERLEAVE_REASONING_TRANSFORM_NAME:
        return _resolve_interleave_reasoning_transform(config, resources)
    raise ValueError(f"unknown spatial interleave transform: {name}")


def _resolve_interleave_reasoning_transform(
    config: Mapping[str, object],
    resources: SpatialInterleaveRuntimeResources,
) -> InterleaveReasoningTransform:
    """Instantiate prefix-safe reasoning replay with the dedicated write VLM."""

    _reject_unknown_fields(
        config,
        {
            "artifact_root",
            "artifact_uri_prefix",
            "artifact_metadata",
            "model",
            "temperature",
            "request_timeout_seconds",
            "max_response_validation_attempts",
            "json_retry",
            "rewrite_existing_accepted_only",
        },
    )
    artifact_root = config.get("artifact_root")
    if not isinstance(artifact_root, str) or not artifact_root:
        raise ValueError(
            "write_interleave_reasoning requires transform config with non-empty "
            "artifact_root"
        )
    model = config.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise TypeError("model must be a non-empty string when provided")
    temperature = _bounded_float(
        config,
        "temperature",
        default=0.0,
        minimum=0.0,
        maximum=2.0,
    )
    request_timeout_seconds = _bounded_float(
        config,
        "request_timeout_seconds",
        default=180.0,
        minimum=0.0,
        include_minimum=False,
    )
    max_validation_attempts = config.get("max_response_validation_attempts", 3)
    if type(max_validation_attempts) is not int or max_validation_attempts <= 0:
        raise ValueError("max_response_validation_attempts must be positive")
    rewrite_existing_accepted_only = (
        _optional_bool(config, "rewrite_existing_accepted_only") or False
    )
    retry_config = _optional_mapping(config, "json_retry")
    _reject_unknown_fields(
        retry_config,
        {"max_attempts", "initial_delay_seconds", "backoff_multiplier"},
    )
    retry_defaults = VLMJsonRetryPolicy()
    retry_policy = VLMJsonRetryPolicy(
        max_attempts=_retry_int(
            retry_config,
            "max_attempts",
            retry_defaults.max_attempts,
        ),
        initial_delay_seconds=_retry_float(
            retry_config,
            "initial_delay_seconds",
            retry_defaults.initial_delay_seconds,
        ),
        backoff_multiplier=_retry_float(
            retry_config,
            "backoff_multiplier",
            retry_defaults.backoff_multiplier,
        ),
    )
    artifact_store = resources.artifact_store(
        Path(artifact_root),
        uri_prefix=_optional_string(config, "artifact_uri_prefix", "artifacts"),
        metadata=_optional_mapping(config, "artifact_metadata"),
    )
    return InterleaveReasoningTransform(
        provider=OpenAIJsonInterleaveReasoningProvider(
            artifact_store=artifact_store,
            vlm_config=load_write_vlm_config(),
            model=model,
            temperature=temperature,
            request_timeout_seconds=request_timeout_seconds,
            max_response_validation_attempts=max_validation_attempts,
            retry_policy=retry_policy,
        ),
        rewrite_existing_accepted_only=rewrite_existing_accepted_only,
        config={
            "schema_version": INTERLEAVE_REASONING_SCHEMA,
            "execution": "concurrent_per_reader_batch_sequential_within_record",
            "materialization": "accepted_text_image_interleave_only",
            "rewrite_existing_accepted_only": rewrite_existing_accepted_only,
        },
    )


def _resolve_target_view_transform(
    config: Mapping[str, object],
    resources: SpatialInterleaveRuntimeResources,
) -> TargetViewSynthesisTransform:
    """Instantiate the complete target-view state machine on demand."""

    algorithm_fields = {
        "entry_filter",
        "key_objects",
        "planner",
        "orientation",
        "scene_evidence",
        "candidate",
        "generation",
        "verification",
    }
    _reject_unknown_fields(
        config,
        {
            "artifact_root",
            "artifact_uri_prefix",
            "artifact_metadata",
            "vggt",
            "sam2",
            "orient_anything",
            "worldstereo",
            "qwen_image",
            *algorithm_fields,
        },
    )
    algorithm_config = {
        key: value for key, value in config.items() if key in algorithm_fields
    }
    target_view_config = TargetViewConfig.from_mapping(algorithm_config)
    artifact_root = config.get("artifact_root")
    if not isinstance(artifact_root, str) or not artifact_root:
        raise ValueError(
            "generate_target_view requires transform config with non-empty "
            "artifact_root"
        )

    from data.target_view.assembly import (  # noqa: PLC0415
        TargetViewAssemblyConfig,
        build_target_view_engine,
    )
    from provider.orient_anything import OrientAnythingConfig  # noqa: PLC0415
    from provider.qwen_image import QwenImageConfig  # noqa: PLC0415
    from provider.sam2 import SAM2Config  # noqa: PLC0415
    from provider.vggt import VGGTConfig  # noqa: PLC0415
    from provider.worldstereo import WorldStereoConfig  # noqa: PLC0415

    vggt_config = VGGTConfig.from_mapping(_optional_mapping(config, "vggt"))
    worldstereo_config = WorldStereoConfig.from_mapping(
        _optional_mapping(config, "worldstereo")
    )
    qwen_image_config = QwenImageConfig.from_mapping(
        _optional_mapping(config, "qwen_image")
    )
    sam2_config = SAM2Config.from_mapping(_optional_mapping(config, "sam2"))
    orient_anything_config = OrientAnythingConfig.from_mapping(
        _optional_mapping(config, "orient_anything")
    )
    assembly_config = TargetViewAssemblyConfig(
        artifact_root=Path(artifact_root),
        artifact_uri_prefix=_optional_string(
            config,
            "artifact_uri_prefix",
            "artifacts",
        ),
        artifact_metadata=_optional_mapping(config, "artifact_metadata"),
        algorithm=target_view_config,
        vggt=vggt_config,
        sam2=sam2_config,
        orient_anything=orient_anything_config,
        worldstereo=worldstereo_config,
        qwen_image=qwen_image_config,
    )
    return TargetViewSynthesisTransform(
        engine=build_target_view_engine(
            assembly_config,
            artifact_store=resources.artifact_store(
                assembly_config.artifact_root,
                uri_prefix=assembly_config.artifact_uri_prefix,
                metadata=assembly_config.artifact_metadata,
            ),
            vggt_reconstructor=resources.vggt(vggt_config),
            sam2_segmenter=resources.sam2(assembly_config.sam2),
            orientation_estimator=resources.orient_anything(
                assembly_config.orient_anything
            ),
            worldstereo_renderer=resources.worldstereo(worldstereo_config),
            qwen_image_completer=resources.qwen_image(qwen_image_config),
        ),
        config=target_view_config,
    )


def _resolve_static_scene_compatibility_transform(
    config: Mapping[str, object],
) -> Transform:
    """Instantiate the answer-free static-scene VLM task gate."""

    _reject_unknown_fields(
        config,
        {"enabled", "model", "request_timeout_seconds", "temperature"},
    )
    enabled = _optional_bool(config, "enabled")
    enabled = True if enabled is None else enabled
    if not enabled:
        unused = sorted(set(config) - {"enabled"})
        if unused:
            raise ValueError(
                "disabled static-scene transform accepts only the enabled field; "
                f"unused fields: {unused!r}"
            )
        return StaticSceneCompatibilityTransform(enabled=False)
    model = config.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise TypeError("model must be a non-empty string when provided")
    temperature = config.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, int | float):
        raise TypeError("temperature must be a number")
    temperature = float(temperature)
    if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
        raise ValueError("temperature must be finite and between 0 and 2")
    request_timeout_seconds = config.get("request_timeout_seconds", 120.0)
    if isinstance(request_timeout_seconds, bool) or not isinstance(
        request_timeout_seconds,
        int | float,
    ):
        raise TypeError("request_timeout_seconds must be a number")
    request_timeout_seconds = float(request_timeout_seconds)
    if not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0.0:
        raise ValueError("request_timeout_seconds must be finite and positive")
    return StaticSceneCompatibilityTransform(
        provider=OpenAIJsonStaticSceneCompatibilityProvider(
            vlm_config=load_planner_vlm_config(),
            model=model,
            temperature=temperature,
            request_timeout_seconds=request_timeout_seconds,
        ),
        enabled=True,
    )


def _resolve_combine_bev_transform(
    name: str,
    config: Mapping[str, object],
    resources: SpatialInterleaveRuntimeResources,
) -> Transform:
    """Instantiate the production Combine-BEV provider bundle on demand."""

    artifact_root = config.get("artifact_root")
    if not isinstance(artifact_root, str) or not artifact_root:
        raise ValueError(
            f"{name} requires transform config with non-empty artifact_root"
        )

    from data.combine_bev.assembly import (  # noqa: PLC0415
        CombineBevProviderConfig,
        build_combine_bev_providers,
    )
    from data.combine_bev.factory import resolve_transform as resolve_combine  # noqa: PLC0415

    from provider.qwen_image import QwenImageConfig  # noqa: PLC0415
    from provider.vggt import VGGTConfig  # noqa: PLC0415
    from provider.worldstereo import WorldStereoConfig  # noqa: PLC0415

    vggt_config = VGGTConfig.from_mapping(_optional_mapping(config, "vggt"))
    qwen_image_config = QwenImageConfig.from_mapping(
        _optional_mapping(config, "qwen_image")
    )
    worldstereo_config = WorldStereoConfig.from_mapping(
        _optional_mapping(config, "worldstereo")
    )
    worldstereo_fallback = _optional_bool(config, "worldstereo_fallback")
    provider_config = CombineBevProviderConfig(
        artifact_root=Path(artifact_root),
        artifact_uri_prefix=_optional_string(
            config, "artifact_uri_prefix", "artifacts"
        ),
        artifact_metadata=_optional_mapping(config, "artifact_metadata"),
        vggt=vggt_config,
        qwen_image=qwen_image_config,
        worldstereo=worldstereo_config,
        worldstereo_fallback=(
            True if worldstereo_fallback is None else worldstereo_fallback
        ),
        loop=_loop_config(config),
    )
    providers = build_combine_bev_providers(
        provider_config,
        vggt_reconstructor=resources.vggt(vggt_config),
        qwen_image_completer=resources.qwen_image(qwen_image_config),
        worldstereo_renderer=resources.worldstereo(worldstereo_config),
        artifact_store=resources.artifact_store(
            provider_config.artifact_root,
            uri_prefix=provider_config.artifact_uri_prefix,
            metadata=provider_config.artifact_metadata,
        ),
    )
    return resolve_combine(name, config, providers)


def _loop_config(config: Mapping[str, object]):
    """Parse loop limits from transform config while keeping defaults local."""

    from data.combine_bev.engine.loop import BevTrajectoryLoopConfig  # noqa: PLC0415

    loop = config.get("loop", {})
    if loop is None:
        loop = {}
    if not isinstance(loop, Mapping):
        raise TypeError("loop config must be a JSON object")
    max_steps = _optional_int(config, "max_planner_steps")
    if max_steps is None:
        max_steps = _optional_int(loop, "max_planner_steps")
    max_attempts = _optional_int(config, "max_generation_attempts_per_selection")
    if max_attempts is None:
        max_attempts = _optional_int(loop, "max_generation_attempts_per_selection")
    stop_on_failure = _optional_bool(config, "stop_verifiers_on_first_failure")
    if stop_on_failure is None:
        stop_on_failure = _optional_bool(loop, "stop_verifiers_on_first_failure")
    defaults = BevTrajectoryLoopConfig()
    return BevTrajectoryLoopConfig(
        max_planner_steps=max_steps or defaults.max_planner_steps,
        max_generation_attempts_per_selection=(
            max_attempts or defaults.max_generation_attempts_per_selection
        ),
        stop_verifiers_on_first_failure=(
            defaults.stop_verifiers_on_first_failure
            if stop_on_failure is None
            else stop_on_failure
        ),
    )


def _optional_string(
    config: Mapping[str, object],
    key: str,
    default: str,
) -> str:
    """Read one optional string config value."""

    value = config.get(key, default)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{key} must be a non-empty string")
    return value


def _optional_mapping(
    config: Mapping[str, object],
    key: str,
) -> Mapping[str, object]:
    """Read one optional mapping config value."""

    value = config.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a JSON object")
    return value


def _optional_int(config: Mapping[str, object], key: str) -> int | None:
    """Read one optional integer config value without accepting booleans."""

    value = config.get(key)
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(f"{key} must be an integer")
    return value


def _optional_bool(config: Mapping[str, object], key: str) -> bool | None:
    """Read one optional boolean config value."""

    value = config.get(key)
    if value is None:
        return None
    if type(value) is not bool:
        raise TypeError(f"{key} must be a boolean")
    return value


def _bounded_float(
    config: Mapping[str, object],
    key: str,
    *,
    default: float,
    minimum: float,
    maximum: float | None = None,
    include_minimum: bool = True,
) -> float:
    """Read one finite numeric value inside a configured interval."""

    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{key} must be a number")
    parsed = float(value)
    minimum_valid = parsed >= minimum if include_minimum else parsed > minimum
    if not math.isfinite(parsed) or not minimum_valid:
        qualifier = "at least" if include_minimum else "greater than"
        raise ValueError(f"{key} must be finite and {qualifier} {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{key} must be at most {maximum}")
    return parsed


def _retry_int(config: Mapping[str, object], key: str, default: int) -> int:
    """Read one retry integer without accepting booleans."""

    value = config.get(key, default)
    if type(value) is not int:
        raise TypeError(f"json_retry.{key} must be an integer")
    return value


def _retry_float(config: Mapping[str, object], key: str, default: float) -> float:
    """Read one retry number without accepting booleans."""

    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"json_retry.{key} must be a number")
    return float(value)


def _reject_unknown_fields(
    config: Mapping[str, object],
    allowed: set[str],
) -> None:
    """Reject transform configuration fields without defined semantics."""

    if not all(isinstance(key, str) for key in config):
        raise TypeError("transform config keys must be strings")
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown transform config fields: {unknown!r}")
