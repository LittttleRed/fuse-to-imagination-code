"""Source-camera ray-angle verifier for generated Combine-BEV helper images."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw

from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import (
    ImagePoolEntry,
    VerifierComponent,
    VerifierSummary,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.vggt_utils import as_numpy_array, estimate_scene_scale
from data.combine_bev.prompts.builders import build_object_correspondence_prompt
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.async_cpu import run_cpu_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.json import canonical_json_text
from data.utils.provider_failure import invalid_provider_response_schema
from data.utils.vision import load_image
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    image_data_url,
    invoke_vlm_json_async,
    multimodal_message,
    text_message,
    vlm_json_request_options,
)


NormalizedPoint = tuple[int, int]
ImageSize = tuple[int, int]
VLMJsonInvoker = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]
_POINT_COLORS: tuple[tuple[int, int, int], ...] = (
    (230, 25, 75),
    (0, 130, 200),
    (60, 180, 75),
    (245, 130, 48),
)


class VGGTReconstructionLike(Protocol):
    """Raw VGGT fields needed for point backprojection and source cameras."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    transform_info: object


@dataclass(frozen=True)
class CrossImageObjectPointMatch:
    """One VLM-proposed center-point pair for a physical object instance."""

    object_name: str
    source_image_id: int
    source_point_xy: NormalizedPoint
    helper_image_id: int
    helper_point_xy: NormalizedPoint | None
    status: str
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate object identity, local image ids, points, and status."""

        object_name = self.object_name.strip()
        if not object_name:
            raise ValueError("object_name must not be empty")
        if self.source_image_id <= 0 or self.helper_image_id <= 0:
            raise ValueError("object point image ids must be positive")
        source_point = _validate_normalized_point(
            self.source_point_xy,
            field_name="source_point_xy",
        )
        helper_point = (
            _validate_normalized_point(
                self.helper_point_xy,
                field_name="helper_point_xy",
            )
            if self.helper_point_xy is not None
            else None
        )
        status = self.status.strip().lower()
        if status not in {"matched", "not_found"}:
            raise ValueError(f"unsupported object point status: {self.status}")
        if status == "matched" and helper_point is None:
            raise ValueError("matched object points require helper_point_xy")
        if status == "not_found":
            helper_point = None
        object.__setattr__(self, "object_name", object_name)
        object.__setattr__(self, "source_point_xy", source_point)
        object.__setattr__(self, "helper_point_xy", helper_point)
        object.__setattr__(self, "status", status)
        object.__setattr__(
            self,
            "reason",
            self.reason.strip()
            if isinstance(self.reason, str) and self.reason.strip()
            else None,
        )

    @property
    def source_view_index(self) -> int:
        """Return the zero-based selected-parent view index."""

        return self.source_image_id - 1

    @property
    def helper_view_index(self) -> int:
        """Return the zero-based helper view index."""

        return self.helper_image_id - 1

    def to_dict(self) -> dict[str, object]:
        """Return portable point-pair metadata."""

        return {
            "object_name": self.object_name,
            "source_image_id": self.source_image_id,
            "source_view_index": self.source_view_index,
            "source_point_xy": list(self.source_point_xy),
            "helper_image_id": self.helper_image_id,
            "helper_view_index": self.helper_view_index,
            "helper_point_xy": (
                list(self.helper_point_xy) if self.helper_point_xy is not None else None
            ),
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ObjectGeometryVerifierConfig:
    """Ray-angle threshold, point sampling, and prompt settings for Stage5."""

    ray_angle_threshold_degrees: float = 45.0
    near_ray_angle_threshold_degrees: float = 75.0
    near_camera_distance_ratio: float = 0.05
    far_camera_distance_ratio: float = 0.25
    point_fallback_radius: int = 3
    max_objects: int = 4
    object_prompt_template: Path | None = None

    def __post_init__(self) -> None:
        """Validate Stage5 source-camera ray-angle settings."""

        if (
            isinstance(self.ray_angle_threshold_degrees, bool)
            or not isinstance(self.ray_angle_threshold_degrees, int | float)
            or not math.isfinite(self.ray_angle_threshold_degrees)
            or not 0.0 < self.ray_angle_threshold_degrees <= 180.0
        ):
            raise ValueError("ray_angle_threshold_degrees must be in (0, 180]")
        object.__setattr__(
            self,
            "ray_angle_threshold_degrees",
            float(self.ray_angle_threshold_degrees),
        )
        if (
            isinstance(self.near_ray_angle_threshold_degrees, bool)
            or not isinstance(
                self.near_ray_angle_threshold_degrees,
                int | float,
            )
            or not math.isfinite(self.near_ray_angle_threshold_degrees)
            or not (
                self.ray_angle_threshold_degrees
                <= self.near_ray_angle_threshold_degrees
                <= 180.0
            )
        ):
            raise ValueError(
                "near_ray_angle_threshold_degrees must be in "
                "[ray_angle_threshold_degrees, 180]"
            )
        object.__setattr__(
            self,
            "near_ray_angle_threshold_degrees",
            float(self.near_ray_angle_threshold_degrees),
        )
        for field_name in (
            "near_camera_distance_ratio",
            "far_camera_distance_ratio",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{field_name} must be finite and non-negative")
            object.__setattr__(self, field_name, float(value))
        if self.near_camera_distance_ratio >= self.far_camera_distance_ratio:
            raise ValueError(
                "near_camera_distance_ratio must be smaller than "
                "far_camera_distance_ratio"
            )
        if (
            not isinstance(self.point_fallback_radius, int)
            or isinstance(self.point_fallback_radius, bool)
            or self.point_fallback_radius < 0
        ):
            raise ValueError("point_fallback_radius must be non-negative")
        if (
            not isinstance(self.max_objects, int)
            or isinstance(self.max_objects, bool)
            or self.max_objects <= 0
        ):
            raise ValueError("max_objects must be positive")
        if self.object_prompt_template is not None:
            object.__setattr__(
                self,
                "object_prompt_template",
                Path(self.object_prompt_template),
            )

    def to_dict(self) -> dict[str, object]:
        """Return portable verifier configuration."""

        return {
            "ray_angle_threshold_degrees": float(self.ray_angle_threshold_degrees),
            "near_ray_angle_threshold_degrees": (self.near_ray_angle_threshold_degrees),
            "near_camera_distance_ratio": self.near_camera_distance_ratio,
            "far_camera_distance_ratio": self.far_camera_distance_ratio,
            "point_fallback_radius": self.point_fallback_radius,
            "max_objects": self.max_objects,
            "object_prompt_template": (
                str(self.object_prompt_template)
                if self.object_prompt_template is not None
                else None
            ),
        }


@dataclass(frozen=True)
class ObjectGeometryVerifier:
    """Verify object locations using VLM center points and cached VGGT points."""

    reconstruction_cache: AttemptReconstructionCache
    artifact_store: LocalArtifactStore
    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    temperature: float = 0.0
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    config: ObjectGeometryVerifierConfig = field(
        default_factory=ObjectGeometryVerifierConfig
    )
    name: str = "object_geometry"
    version: str = "v5"

    def __post_init__(self) -> None:
        """Reject hidden provider configuration on the real VLM path."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")

    def build_config(self) -> dict[str, object]:
        """Return effective verifier configuration for build identity."""

        return {
            "vlm_role": "write",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": self.temperature,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "config": self.config.to_dict(),
            "reconstruction_cache": self.reconstruction_cache.to_dict(),
            "custom_vlm_invoker": self.invoke_json is not None,
            "artifact_store": self.artifact_store.to_dict(),
        }

    def clear_record(self, record_id: str) -> None:
        """Release incomplete Stage4 reconstruction handoffs for one record."""

        self.reconstruction_cache.clear_record(record_id)

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        geometry_guide: ArtifactRef,
        generated_image: ArtifactRef,
        attempt_index: int,
    ) -> VerifierSummary:
        """Run strict object point matching and cached VGGT backprojection."""

        selected_entries = _selected_entries(context.image_pool, selected_image_ids)
        selected_sources = tuple(
            _image_source(record, entry, self.artifact_store)
            for entry in selected_entries
        )
        helper_source = self.artifact_store.path_for(generated_image)
        helper_image_id = len(selected_sources) + 1
        prompt = build_object_correspondence_prompt(
            manifest=manifest,
            selected_image_count=len(selected_sources),
            helper_image_id=helper_image_id,
            max_objects=self.config.max_objects,
            template_path=self.config.object_prompt_template,
        )
        messages = self._object_correspondence_messages(
            record=record,
            selected_entries=selected_entries,
            selected_sources=selected_sources,
            helper_source=helper_source,
            helper_artifact=generated_image,
            prompt=prompt,
        )
        for response_attempt in range(1, self.retry_policy.max_attempts + 1):
            vlm_payload = dict(await self._invoke_object_correspondence(messages))
            try:
                matches = parse_object_matches_payload(
                    vlm_payload,
                    selected_image_count=len(selected_sources),
                    helper_image_id=helper_image_id,
                    max_objects=self.config.max_objects,
                )
                break
            except (TypeError, ValueError) as error:
                if response_attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=(
                            self.vlm_config.provider
                            if self.vlm_config is not None
                            else self.name
                        ),
                        operation="combine_bev.verify_object_geometry",
                        attempts=response_attempt,
                    ) from error
                messages.extend(
                    (
                        text_message("assistant", canonical_json_text(vlm_payload)),
                        text_message(
                            "user",
                            canonical_json_text(
                                {
                                    "event": "object_correspondence_response_rejected",
                                    "validation_error": str(error),
                                    "instruction": (
                                        "Return only a JSON object matching the exact "
                                        "object correspondence schema in the prompt."
                                    ),
                                }
                            ),
                        ),
                    )
                )
        else:
            raise AssertionError(
                "object correspondence validation retry loop ended unexpectedly"
            )
        if not matches:
            self.reconstruction_cache.discard_verification(
                record_id=record.record_id,
                attempt_index=attempt_index,
            )
            return self._no_matches_summary(
                record=record,
                selected_image_ids=selected_image_ids,
                selected_source_count=len(selected_sources),
                generated_image=generated_image,
                geometry_guide=geometry_guide,
                helper_image_id=helper_image_id,
                prompt=prompt,
                vlm_payload=vlm_payload,
                attempt_index=attempt_index,
            )

        cached = self.reconstruction_cache.take_verification(
            record_id=record.record_id,
            attempt_index=attempt_index,
            selected_image_ids=selected_image_ids,
        )
        return await run_cpu_bound(
            self._evaluate_matches,
            record,
            matches,
            selected_image_ids,
            selected_sources,
            helper_source,
            cached.reconstruction,
            generated_image,
            geometry_guide,
            helper_image_id,
            prompt,
            vlm_payload,
            attempt_index,
            task_name="combine_bev.verify_object_geometry",
        )

    def _evaluate_matches(
        self,
        record: ProcessedRecord,
        matches: Sequence[CrossImageObjectPointMatch],
        selected_image_ids: tuple[str, ...],
        selected_sources: tuple[Path | bytes, ...],
        helper_source: Path,
        reconstruction: VGGTReconstructionLike,
        generated_image: ArtifactRef,
        geometry_guide: ArtifactRef,
        helper_image_id: int,
        prompt: str,
        vlm_payload: Mapping[str, object],
        attempt_index: int,
    ) -> VerifierSummary:
        """Evaluate matched points without blocking the async scheduler."""

        scene_scale = estimate_scene_scale(
            _parent_reconstruction_points(
                reconstruction,
                num_parent_views=len(selected_sources),
            )
        )
        source_sizes = tuple(_image_size(source) for source in selected_sources)
        helper_size = _image_size(helper_source)
        object_results = tuple(
            self._evaluate_match(
                record=record,
                object_index=object_index,
                match=match,
                selected_sources=selected_sources,
                source_sizes=source_sizes,
                helper_source=helper_source,
                helper_size=helper_size,
                reconstruction=reconstruction,
                scene_scale=scene_scale,
                attempt_index=attempt_index,
            )
            for object_index, match in enumerate(matches, start=1)
        )
        complete_metrics = tuple(
            item["metrics"]["geometry"]["source_camera_ray_angle"]
            for item in object_results
            if item.get("status") == "complete"
        )
        complete_angles = tuple(
            float(metric["angle_degrees"]) for metric in complete_metrics
        )
        complete_threshold_ratios = tuple(
            float(metric["angle_to_effective_threshold_ratio"])
            for metric in complete_metrics
        )
        complete_threshold_excesses = tuple(
            float(metric["threshold_excess_degrees"]) for metric in complete_metrics
        )
        incomplete_objects = tuple(
            item for item in object_results if item.get("status") != "complete"
        )
        max_angle = max(complete_angles) if complete_angles else None
        max_threshold_ratio = (
            max(complete_threshold_ratios) if complete_threshold_ratios else None
        )
        max_threshold_excess = (
            max(complete_threshold_excesses) if complete_threshold_excesses else None
        )
        failure_reason = _object_failure_reason(
            has_matches=True,
            complete_threshold_ratios=complete_threshold_ratios,
            incomplete_objects=incomplete_objects,
            max_threshold_ratio=max_threshold_ratio,
        )
        components = _object_verifier_components(
            num_matches=len(matches),
            num_complete_objects=len(complete_angles),
            num_incomplete_objects=len(incomplete_objects),
            max_angle=max_angle,
            max_threshold_ratio=max_threshold_ratio,
            max_threshold_excess=max_threshold_excess,
            failure_reason=failure_reason,
        )
        sidecar = self._persist_verification_sidecar(
            record=record,
            selected_image_ids=selected_image_ids,
            selected_source_count=len(selected_sources),
            generated_image=generated_image,
            geometry_guide=geometry_guide,
            helper_image_id=helper_image_id,
            prompt=prompt,
            vlm_payload=vlm_payload,
            reconstruction_used=True,
            scene_scale=scene_scale,
            object_results=object_results,
            components=components,
            passed=failure_reason is None,
            attempt_index=attempt_index,
            failure_reason=failure_reason,
        )
        return VerifierSummary(
            verifier_name=self.name,
            passed=failure_reason is None,
            metrics={
                **_summary_metric_base(self.config),
                "max_source_camera_ray_angle_degrees": max_angle,
                "max_angle_to_effective_threshold_ratio": max_threshold_ratio,
                "max_threshold_excess_degrees": max_threshold_excess,
                "scene_scale": scene_scale,
                "num_objects": len(matches),
                "num_complete_objects": len(complete_angles),
                "num_not_found_objects": sum(
                    item.get("status") == "not_found" for item in object_results
                ),
                "num_failed_objects": sum(
                    item.get("status") == "failed" for item in object_results
                ),
                "num_incomplete_objects": len(incomplete_objects),
                "failure_reason": failure_reason,
            },
            artifact=sidecar,
            components=components,
        )

    def _object_correspondence_messages(
        self,
        *,
        record: ProcessedRecord,
        selected_entries: Sequence[ImagePoolEntry],
        selected_sources: Sequence[Path | bytes],
        helper_source: Path,
        helper_artifact: ArtifactRef,
        prompt: str,
    ) -> list[ChatMessage]:
        """Build the image-grounded object-correspondence request."""

        image_urls = [
            _vlm_image_url(record, entry, source, self.artifact_store)
            for entry, source in zip(selected_entries, selected_sources, strict=True)
        ]
        image_urls.append(image_data_url(helper_source, helper_artifact.artifact_type))
        return [multimodal_message("user", text=prompt, image_urls=image_urls)]

    async def _invoke_object_correspondence(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Ask the VLM for center-point pairs in raw parents and helper."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.temperature,
            retry_policy=self.retry_policy,
            vlm_role="write",
        )

    def _evaluate_match(
        self,
        *,
        record: ProcessedRecord,
        object_index: int,
        match: CrossImageObjectPointMatch,
        selected_sources: Sequence[Path | bytes],
        source_sizes: Sequence[ImageSize],
        helper_source: Path,
        helper_size: ImageSize,
        reconstruction: VGGTReconstructionLike,
        scene_scale: float,
        attempt_index: int,
    ) -> dict[str, object]:
        """Evaluate one object pair and record sampling diagnostics."""

        artifacts = self._persist_point_artifacts(
            record=record,
            object_index=object_index,
            match=match,
            source_source=selected_sources[match.source_view_index],
            helper_source=helper_source,
            attempt_index=attempt_index,
        )
        base_payload: dict[str, object] = {
            "object_index": object_index,
            "object_name": match.object_name,
            "pair": match.to_dict(),
            "artifacts": {key: value.to_dict() for key, value in artifacts.items()},
        }
        if match.status != "matched" or match.helper_point_xy is None:
            return {
                **base_payload,
                "status": "not_found",
                "reason": match.reason or "helper_object_not_found",
                "metrics": _skipped_center_point_metrics("helper_object_not_found"),
            }

        try:
            source_sample = sample_world_point(
                reconstruction,
                view_index=match.source_view_index,
                image_size=source_sizes[match.source_view_index],
                point_xy=match.source_point_xy,
                fallback_radius=self.config.point_fallback_radius,
            )
            helper_sample = sample_world_point(
                reconstruction,
                view_index=match.helper_view_index,
                image_size=helper_size,
                point_xy=match.helper_point_xy,
                fallback_radius=self.config.point_fallback_radius,
            )
            source_world = np.asarray(source_sample["world_point"], dtype=np.float32)
            helper_world = np.asarray(helper_sample["world_point"], dtype=np.float32)
            source_camera_center = source_camera_center_world(
                reconstruction,
                view_index=match.source_view_index,
            )
            source_ray = source_world - source_camera_center
            helper_ray = helper_world - source_camera_center
            angle_degrees = ray_angle_degrees(source_ray, helper_ray)
            source_camera_distance = float(np.linalg.norm(source_ray))
            source_camera_distance_ratio = source_camera_distance / max(
                scene_scale,
                1e-6,
            )
            effective_threshold = effective_ray_angle_threshold_degrees(
                source_camera_distance_ratio,
                base_threshold_degrees=self.config.ray_angle_threshold_degrees,
                near_threshold_degrees=(self.config.near_ray_angle_threshold_degrees),
                near_distance_ratio=self.config.near_camera_distance_ratio,
                far_distance_ratio=self.config.far_camera_distance_ratio,
            )
        except (IndexError, RuntimeError, TypeError, ValueError) as error:
            reason = f"{type(error).__name__}: {error}"
            return {
                **base_payload,
                "status": "failed",
                "reason": reason,
                "metrics": _skipped_center_point_metrics(reason),
            }

        metric = {
            "status": "complete",
            "method": "source_camera_to_point_pair_ray_angle",
            "angle_degrees": angle_degrees,
            "effective_threshold_degrees": effective_threshold,
            "angle_to_effective_threshold_ratio": (angle_degrees / effective_threshold),
            "threshold_excess_degrees": angle_degrees - effective_threshold,
            "threshold_policy": "linear_near_camera_relaxation",
            "source_camera_distance": source_camera_distance,
            "source_camera_distance_ratio": source_camera_distance_ratio,
            "scene_scale": scene_scale,
            "source_camera_view_index": match.source_view_index,
            "source_camera_center_world": source_camera_center.tolist(),
            "source_ray_world": source_ray.tolist(),
            "helper_ray_world": helper_ray.tolist(),
            "source": source_sample,
            "helper": helper_sample,
        }
        return {
            **base_payload,
            "status": "complete",
            "metrics": {
                "visibility": {
                    "status": "complete",
                    "pair_status": "matched",
                    "helper_recognized": True,
                },
                "geometry": {"source_camera_ray_angle": metric},
            },
        }

    def _persist_point_artifacts(
        self,
        *,
        record: ProcessedRecord,
        object_index: int,
        match: CrossImageObjectPointMatch,
        source_source: Path | bytes,
        helper_source: Path,
        attempt_index: int,
    ) -> dict[str, ArtifactRef]:
        """Persist one side-by-side source/helper point overlay for review."""

        artifact_name = (
            f"object-geometry-{attempt_index:04d}-{object_index:04d}-point-pair"
        )
        metadata = {
            "provider": self.name,
            "version": self.version,
            "attempt_index": attempt_index,
            "object_index": object_index,
            "object_name": match.object_name,
        }
        color = _POINT_COLORS[(object_index - 1) % len(_POINT_COLORS)]
        record_artifacts = self.artifact_store.scoped(record.id)
        return {
            "point_pair_overlay": record_artifacts.put_pil_image(
                artifact_name,
                _point_pair_overlay(
                    source_source=source_source,
                    source_point_xy=match.source_point_xy,
                    source_image_id=match.source_image_id,
                    helper_source=helper_source,
                    helper_point_xy=match.helper_point_xy,
                    helper_image_id=match.helper_image_id,
                    color=color,
                ),
                artifact_type="image/png",
                suffix=".png",
                metadata=metadata,
            )
        }

    def _no_matches_summary(
        self,
        *,
        record: ProcessedRecord,
        selected_image_ids: Sequence[str],
        selected_source_count: int,
        generated_image: ArtifactRef,
        geometry_guide: ArtifactRef,
        helper_image_id: int,
        prompt: str,
        vlm_payload: Mapping[str, object],
        attempt_index: int,
    ) -> VerifierSummary:
        """Build the strict rejection for a valid empty VLM response."""

        components = _object_verifier_components(
            num_matches=0,
            num_complete_objects=0,
            num_incomplete_objects=0,
            max_angle=None,
            max_threshold_ratio=None,
            max_threshold_excess=None,
            failure_reason="no_object_matches",
        )
        sidecar = self._persist_verification_sidecar(
            record=record,
            selected_image_ids=selected_image_ids,
            selected_source_count=selected_source_count,
            generated_image=generated_image,
            geometry_guide=geometry_guide,
            helper_image_id=helper_image_id,
            prompt=prompt,
            vlm_payload=vlm_payload,
            reconstruction_used=False,
            scene_scale=None,
            object_results=(),
            components=components,
            passed=False,
            attempt_index=attempt_index,
            failure_reason="no_object_matches",
        )
        return VerifierSummary(
            verifier_name=self.name,
            passed=False,
            metrics={
                **_summary_metric_base(self.config),
                "max_source_camera_ray_angle_degrees": None,
                "max_angle_to_effective_threshold_ratio": None,
                "max_threshold_excess_degrees": None,
                "scene_scale": None,
                "num_objects": 0,
                "num_complete_objects": 0,
                "num_not_found_objects": 0,
                "num_failed_objects": 0,
                "num_incomplete_objects": 0,
                "reconstruction_skipped_reason": "no_object_matches",
                "failure_reason": "no_object_matches",
            },
            artifact=sidecar,
            components=components,
        )

    def _persist_verification_sidecar(
        self,
        *,
        record: ProcessedRecord,
        selected_image_ids: Sequence[str],
        selected_source_count: int,
        generated_image: ArtifactRef,
        geometry_guide: ArtifactRef,
        helper_image_id: int,
        prompt: str,
        vlm_payload: Mapping[str, object],
        reconstruction_used: bool,
        scene_scale: float | None,
        object_results: Sequence[Mapping[str, object]],
        components: Sequence[VerifierComponent],
        passed: bool,
        attempt_index: int,
        failure_reason: str | None,
    ) -> ArtifactRef:
        """Persist complete Stage5 inputs, outputs, and strict decision."""

        return self.artifact_store.scoped(record.id).put_json(
            f"object-geometry-{attempt_index:04d}",
            {
                "schema_version": "combine_bev/object_geometry_verifier/v5",
                "record_id": record.record_id,
                "selected_image_ids": list(selected_image_ids),
                "local_selected_image_ids": list(range(1, selected_source_count + 1)),
                "helper_image_id": helper_image_id,
                "point_coordinate_mode": "discrete_normalized_1000",
                "generated_image": generated_image.to_dict(),
                "geometry_guide": geometry_guide.to_dict(),
                "reconstruction_source": (
                    "reused_vggt_confidence_parent_helper_cache"
                    if reconstruction_used
                    else None
                ),
                "scene_scale": scene_scale,
                "config": self.config.to_dict(),
                "prompt": prompt,
                "vlm_response": dict(vlm_payload),
                "objects": list(object_results),
                "components": [component.to_dict() for component in components],
                "failure_reason": failure_reason,
                "passed": passed,
            },
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "object-geometry-verifier+json"
            ),
            metadata={
                "provider": self.name,
                "version": self.version,
                "attempt_index": attempt_index,
            },
        )


def parse_object_matches_payload(
    payload: Mapping[str, object],
    *,
    selected_image_count: int,
    helper_image_id: int,
    max_objects: int = 4,
) -> tuple[CrossImageObjectPointMatch, ...]:
    """Strictly parse normalized center-point correspondences from VLM JSON."""

    if selected_image_count < 2:
        raise ValueError("selected_image_count must be at least two")
    if helper_image_id != selected_image_count + 1:
        raise ValueError("helper_image_id must follow selected parent ids")
    if (
        not isinstance(max_objects, int)
        or isinstance(max_objects, bool)
        or max_objects <= 0
    ):
        raise ValueError("max_objects must be positive")
    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, list):
        raise ValueError("object correspondence payload requires objects array")
    if len(raw_objects) > max_objects:
        raise ValueError(
            f"object correspondence may contain at most {max_objects} objects"
        )

    matches: list[CrossImageObjectPointMatch] = []
    seen: set[tuple[int, str]] = set()
    for index, item in enumerate(raw_objects, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"objects[{index}] must be a JSON object")
        object_name = item.get("object_name")
        if not isinstance(object_name, str) or not object_name.strip():
            raise ValueError(f"objects[{index}].object_name must not be empty")
        source_image_id = _required_json_int(
            item.get("source_image_id"),
            field_name=f"objects[{index}].source_image_id",
        )
        if not 1 <= source_image_id <= selected_image_count:
            raise ValueError(f"objects[{index}].source_image_id is out of range")
        parsed_helper_id = _required_json_int(
            item.get("helper_image_id"),
            field_name=f"objects[{index}].helper_image_id",
        )
        if parsed_helper_id != helper_image_id:
            raise ValueError(
                f"objects[{index}].helper_image_id must be {helper_image_id}"
            )
        source_point = _parse_normalized_point(
            item.get("source_point_xy"),
            field_name=f"objects[{index}].source_point_xy",
        )
        helper_value = item.get("helper_point_xy")
        helper_point = (
            _parse_normalized_point(
                helper_value,
                field_name=f"objects[{index}].helper_point_xy",
            )
            if helper_value is not None
            else None
        )
        status_value = item.get("status")
        if not isinstance(status_value, str):
            raise ValueError(f"objects[{index}].status must be a string")
        status = status_value.strip().lower()
        if status not in {"matched", "not_found"}:
            raise ValueError(f"objects[{index}].status must be matched or not_found")
        if status == "matched" and helper_point is None:
            raise ValueError(f"objects[{index}] is matched but has no helper point")
        if status == "not_found":
            helper_point = None
        reason_value = item.get("reason")
        if reason_value is not None and not isinstance(reason_value, str):
            raise ValueError(f"objects[{index}].reason must be a string or null")

        match = CrossImageObjectPointMatch(
            object_name=object_name,
            source_image_id=source_image_id,
            source_point_xy=source_point,
            helper_image_id=helper_image_id,
            helper_point_xy=helper_point,
            status=status,
            reason=reason_value,
        )
        duplicate_key = (source_image_id, match.object_name.casefold())
        if duplicate_key in seen:
            continue
        seen.add(duplicate_key)
        matches.append(match)
    return tuple(matches)


def sample_world_point(
    reconstruction: VGGTReconstructionLike,
    *,
    view_index: int,
    image_size: ImageSize,
    point_xy: NormalizedPoint,
    fallback_radius: int = 3,
) -> dict[str, object]:
    """Backproject one normalized image point with local valid-point fallback."""

    if isinstance(fallback_radius, bool) or fallback_radius < 0:
        raise ValueError("fallback_radius must be non-negative")
    normalized_point = _validate_normalized_point(point_xy, field_name="point_xy")
    world_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != world_points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points spatial shape")
    if view_index < 0 or view_index >= world_points.shape[0]:
        raise IndexError(f"view index out of range: {view_index}")

    original_x, original_y = _point_to_original_pixel(normalized_point, image_size)
    transform_info = _view_transform_info(reconstruction.transform_info, view_index)
    processed_x, processed_y = original_to_processed_point(
        (original_x, original_y),
        image_size=image_size,
        transform_info=transform_info,
    )
    points_map = world_points[view_index]
    confidence_map = confidence[view_index]
    height, width = points_map.shape[:2]
    center_x = int(round(processed_x))
    center_y = int(round(processed_y))

    candidates: list[tuple[float, float, int, int]] = []
    for y in range(
        max(0, center_y - fallback_radius),
        min(height, center_y + fallback_radius + 1),
    ):
        for x in range(
            max(0, center_x - fallback_radius),
            min(width, center_x + fallback_radius + 1),
        ):
            world_point = points_map[y, x]
            world_confidence = float(confidence_map[y, x])
            if (
                not np.isfinite(world_point).all()
                or not math.isfinite(world_confidence)
                or world_confidence <= 1e-5
            ):
                continue
            distance_sq = (float(x) - processed_x) ** 2 + (float(y) - processed_y) ** 2
            candidates.append((distance_sq, -world_confidence, x, y))
    if not candidates:
        raise RuntimeError(
            f"no valid VGGT world point near normalized point {normalized_point}"
        )

    _, _, sampled_x, sampled_y = min(candidates)
    return {
        "normalized_point_xy_1000": list(normalized_point),
        "original_image_size": list(image_size),
        "original_pixel_xy": [original_x, original_y],
        "processed_pixel_xy": [sampled_x, sampled_y],
        "processed_pixel_xy_unrounded": [processed_x, processed_y],
        "sampling_mode": (
            "direct"
            if (sampled_x, sampled_y) == (center_x, center_y)
            else "local_fallback"
        ),
        "world_point": [float(value) for value in points_map[sampled_y, sampled_x]],
        "world_confidence": float(confidence_map[sampled_y, sampled_x]),
    }


def source_camera_center_world(
    reconstruction: VGGTReconstructionLike,
    *,
    view_index: int,
) -> np.ndarray:
    """Return one source camera center in the reconstruction world frame."""

    extrinsics = as_numpy_array(reconstruction.extrinsic, dtype=np.float64)
    if extrinsics.ndim != 3 or extrinsics.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError("extrinsic must have shape [views, 3, 4] or [views, 4, 4]")
    if view_index < 0 or view_index >= extrinsics.shape[0]:
        raise IndexError(f"camera view index out of range: {view_index}")
    world_to_camera = np.eye(4, dtype=np.float64)
    world_to_camera[:3, :4] = extrinsics[view_index, :3, :4]
    if not np.isfinite(world_to_camera).all():
        raise ValueError("source camera extrinsic must be finite")
    try:
        camera_to_world = np.linalg.inv(world_to_camera)
    except np.linalg.LinAlgError as error:
        raise ValueError("source camera extrinsic must be invertible") from error
    return camera_to_world[:3, 3].astype(np.float32)


def ray_angle_degrees(first_ray: np.ndarray, second_ray: np.ndarray) -> float:
    """Return the smaller angle between two finite nonzero world-space rays."""

    first = np.asarray(first_ray, dtype=np.float64)
    second = np.asarray(second_ray, dtype=np.float64)
    if first.shape != (3,) or second.shape != (3,):
        raise ValueError("ray vectors must have shape [3]")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("ray vectors must be finite")
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm <= 1e-8 or second_norm <= 1e-8:
        raise ValueError("ray vectors must be nonzero")
    cosine = float(np.dot(first, second) / (first_norm * second_norm))
    return float(math.degrees(math.acos(min(1.0, max(-1.0, cosine)))))


def effective_ray_angle_threshold_degrees(
    source_camera_distance_ratio: float,
    *,
    base_threshold_degrees: float = 45.0,
    near_threshold_degrees: float = 75.0,
    near_distance_ratio: float = 0.05,
    far_distance_ratio: float = 0.25,
) -> float:
    """Linearly relax the ray-angle threshold for near-camera source points."""

    values = (
        source_camera_distance_ratio,
        base_threshold_degrees,
        near_threshold_degrees,
        near_distance_ratio,
        far_distance_ratio,
    )
    if any(not math.isfinite(value) for value in values):
        raise ValueError("adaptive ray-angle threshold inputs must be finite")
    if source_camera_distance_ratio < 0.0:
        raise ValueError("source_camera_distance_ratio must be non-negative")
    if not 0.0 < base_threshold_degrees <= near_threshold_degrees <= 180.0:
        raise ValueError("ray-angle thresholds must satisfy 0 < base <= near <= 180")
    if near_distance_ratio < 0.0 or near_distance_ratio >= far_distance_ratio:
        raise ValueError(
            "distance ratios must satisfy 0 <= near_distance_ratio < far_distance_ratio"
        )
    near_weight = min(
        1.0,
        max(
            0.0,
            (far_distance_ratio - source_camera_distance_ratio)
            / (far_distance_ratio - near_distance_ratio),
        ),
    )
    return (
        base_threshold_degrees
        + (near_threshold_degrees - base_threshold_degrees) * near_weight
    )


def original_to_processed_point(
    point_xy: tuple[float, float],
    *,
    image_size: ImageSize,
    transform_info: Mapping[str, object],
) -> tuple[float, float]:
    """Apply VGGT resize, crop, and padding transforms to one pixel point."""

    original_shape = _shape_pair(transform_info.get("original_shape"), "original_shape")
    if original_shape != image_size:
        raise ValueError("VGGT original_shape does not match input image size")
    resized_width, resized_height = _shape_pair(
        transform_info.get("preprocessed_shape"),
        "preprocessed_shape",
    )
    original_width, original_height = original_shape
    x = float(point_xy[0]) * float(resized_width) / float(original_width)
    y = float(point_xy[1]) * float(resized_height) / float(original_height)

    crop_box = _optional_box(transform_info.get("crop_box"), "crop_box")
    if crop_box is not None:
        x -= float(crop_box[0])
        y -= float(crop_box[1])
    pad_box = _optional_box(transform_info.get("pad_box"), "pad_box")
    if pad_box is not None:
        x += float(pad_box[0])
        y += float(pad_box[2])
    multi_padding = _optional_box(
        transform_info.get("multi_image_padding"),
        "multi_image_padding",
    )
    if multi_padding is not None:
        x += float(multi_padding[0])
        y += float(multi_padding[2])
    return x, y


def _object_verifier_components(
    *,
    num_matches: int,
    num_complete_objects: int,
    num_incomplete_objects: int,
    max_angle: float | None,
    max_threshold_ratio: float | None,
    max_threshold_excess: float | None,
    failure_reason: str | None,
) -> tuple[VerifierComponent, ...]:
    """Build structured correspondence and geometry signals."""

    correspondence_passed = num_matches > 0 and num_incomplete_objects == 0
    return (
        VerifierComponent(
            name="object_correspondence",
            signal_class="judge",
            passed=correspondence_passed,
            score=float(num_matches),
            threshold=1.0,
            diagnostics={
                "num_objects": num_matches,
                "num_incomplete_objects": num_incomplete_objects,
                "failure_reason": failure_reason,
            },
            uncertainty={"source": "vlm_center_point_correspondence"},
        ),
        VerifierComponent(
            name="object_source_camera_ray_angle",
            signal_class="estimated",
            passed=failure_reason is None,
            score=max_threshold_ratio,
            threshold=1.0,
            diagnostics={
                "selection_metric": _selection_metric(),
                "max_source_camera_ray_angle_degrees": max_angle,
                "max_threshold_excess_degrees": max_threshold_excess,
                "num_complete_objects": num_complete_objects,
                "num_incomplete_objects": num_incomplete_objects,
                "failure_reason": failure_reason,
            },
            uncertainty={
                "camera": "source_parent_view_camera",
                "source": "vggt_camera_and_world_points_at_vlm_center_points",
                "threshold_policy": "linear_near_camera_relaxation",
            },
        ),
    )


def _summary_metric_base(
    config: ObjectGeometryVerifierConfig,
) -> dict[str, object]:
    """Return metric fields shared by Stage5 verifier summaries."""

    return {
        "selection_metric": _selection_metric(),
        "ray_angle_threshold_ratio": 1.0,
        "ray_angle_threshold_policy": {
            "type": "linear_by_source_camera_distance_ratio",
            "far_threshold_degrees": config.ray_angle_threshold_degrees,
            "near_threshold_degrees": config.near_ray_angle_threshold_degrees,
            "near_distance_ratio": config.near_camera_distance_ratio,
            "far_distance_ratio": config.far_camera_distance_ratio,
        },
    }


def _selection_metric() -> str:
    """Return the Stage6 source-camera ray-angle acceptance metric path."""

    return (
        "max(objects[*].metrics.geometry.source_camera_ray_angle."
        "angle_to_effective_threshold_ratio)"
    )


def _object_failure_reason(
    *,
    has_matches: bool,
    complete_threshold_ratios: Sequence[float],
    incomplete_objects: Sequence[Mapping[str, object]],
    max_threshold_ratio: float | None,
) -> str | None:
    """Return the strict Combine-BEV Stage5 rejection reason."""

    if not has_matches:
        return "no_object_matches"
    if incomplete_objects:
        return "incomplete_object_correspondence"
    if not complete_threshold_ratios:
        return "no_complete_objects"
    if max_threshold_ratio is not None and max_threshold_ratio > 1.0:
        return "source_camera_ray_angle_exceeded"
    return None


def _parent_reconstruction_points(
    reconstruction: VGGTReconstructionLike,
    *,
    num_parent_views: int,
) -> np.ndarray:
    """Return finite positive-confidence parent points for scene scale."""

    world_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != world_points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points spatial shape")
    if num_parent_views < 2 or world_points.shape[0] != num_parent_views + 1:
        raise ValueError(
            "Stage4 reconstruction must contain parents followed by helper"
        )
    points = world_points[:num_parent_views].reshape(-1, 3)
    values = confidence[:num_parent_views].reshape(-1)
    keep = np.isfinite(points).all(axis=1)
    keep &= np.isfinite(values) & (values > 1e-5)
    return points[keep]


def _parse_normalized_point(value: object, *, field_name: str) -> NormalizedPoint:
    """Parse one numeric normalized point and round it to discrete coordinates."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError(f"{field_name} must be [x, y]")
    if len(value) != 2:
        raise ValueError(f"{field_name} must contain two coordinates")
    if any(isinstance(item, bool) for item in value):
        raise ValueError(f"{field_name} coordinates must be numeric")
    try:
        coordinates = tuple(float(item) for item in value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} coordinates must be numeric") from error
    if not all(math.isfinite(item) and 0.0 <= item <= 1000.0 for item in coordinates):
        raise ValueError(f"{field_name} coordinates must be in [0, 1000]")
    return int(round(coordinates[0])), int(round(coordinates[1]))


def _validate_normalized_point(
    value: Sequence[int],
    *,
    field_name: str,
) -> NormalizedPoint:
    """Validate a previously parsed discrete normalized point."""

    point = _parse_normalized_point(value, field_name=field_name)
    if any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise ValueError(f"{field_name} must contain discrete integer coordinates")
    return point


def _required_json_int(value: object, *, field_name: str) -> int:
    """Return one strict JSON integer field."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    return value


def _point_to_original_pixel(
    point_xy: NormalizedPoint,
    image_size: ImageSize,
) -> tuple[float, float]:
    """Map a normalized point to original image pixel coordinates."""

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    return (
        float(point_xy[0]) * float(max(width - 1, 0)) / 1000.0,
        float(point_xy[1]) * float(max(height - 1, 0)) / 1000.0,
    )


def _point_overlay(
    image_source: Path | bytes,
    point_xy: NormalizedPoint,
    *,
    color: tuple[int, int, int],
) -> Image.Image:
    """Render one normalized center point over its raw image."""

    image = load_image(image_source).convert("RGB")
    x, y = _point_to_original_pixel(point_xy, image.size)
    radius = max(3, int(round(min(image.size) * 0.009)))
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
        fill=(255, 255, 255),
    )
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=color,
        outline=(0, 0, 0),
        width=max(1, radius // 3),
    )
    return image


def _point_pair_overlay(
    *,
    source_source: Path | bytes,
    source_point_xy: NormalizedPoint,
    source_image_id: int,
    helper_source: Path | bytes,
    helper_point_xy: NormalizedPoint | None,
    helper_image_id: int,
    color: tuple[int, int, int],
) -> Image.Image:
    """Render source and helper point evidence in one labeled comparison image."""

    source = _point_overlay(source_source, source_point_xy, color=color)
    helper = (
        _point_overlay(helper_source, helper_point_xy, color=color)
        if helper_point_xy is not None
        else load_image(helper_source).convert("RGB")
    )
    header_height = 32
    panel_gap = 8
    panel_width = max(source.width, helper.width)
    image_height = max(source.height, helper.height)
    comparison = Image.new(
        "RGB",
        (panel_width * 2 + panel_gap, header_height + image_height),
        (235, 235, 235),
    )
    source_x = (panel_width - source.width) // 2
    helper_panel_x = panel_width + panel_gap
    helper_x = helper_panel_x + (panel_width - helper.width) // 2
    comparison.paste(source, (source_x, header_height))
    comparison.paste(helper, (helper_x, header_height))

    draw = ImageDraw.Draw(comparison)
    draw.rectangle((0, 0, panel_width - 1, header_height - 1), fill=(32, 32, 32))
    draw.rectangle(
        (
            helper_panel_x,
            0,
            helper_panel_x + panel_width - 1,
            header_height - 1,
        ),
        fill=(32, 32, 32),
    )
    draw.text(
        (8, 10),
        f"SOURCE IMAGE {source_image_id}",
        fill=(255, 255, 255),
    )
    helper_label = f"HELPER IMAGE {helper_image_id}"
    if helper_point_xy is None:
        helper_label += " - OBJECT NOT FOUND"
    draw.text(
        (helper_panel_x + 8, 10),
        helper_label,
        fill=(255, 255, 255),
    )
    return comparison


def _image_size(source: Path | bytes) -> ImageSize:
    """Return one raw image's `(width, height)`."""

    return load_image(source).size


def _shape_pair(value: object, field_name: str) -> tuple[int, int]:
    """Parse one positive width-height pair from VGGT transform metadata."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError(f"transform_info requires {field_name}")
    if len(value) != 2:
        raise ValueError(f"{field_name} must contain width and height")
    width, height = (int(item) for item in value)
    if width <= 0 or height <= 0:
        raise ValueError(f"{field_name} must be positive")
    return width, height


def _optional_box(value: object, field_name: str) -> tuple[int, int, int, int] | None:
    """Parse an optional four-value VGGT crop or padding box."""

    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError(f"{field_name} must contain four values")
    if len(value) != 4:
        raise ValueError(f"{field_name} must contain four values")
    return tuple(int(item) for item in value)


def _view_transform_info(
    transform_info: object,
    view_index: int,
) -> Mapping[str, object]:
    """Return one VGGT transform-info mapping."""

    if not isinstance(transform_info, Sequence):
        raise ValueError("transform_info must be a sequence")
    if view_index < 0 or view_index >= len(transform_info):
        raise IndexError(f"transform_info view index out of range: {view_index}")
    item = transform_info[view_index]
    if not isinstance(item, Mapping):
        raise ValueError("transform_info entries must be JSON objects")
    return item


def _skipped_center_point_metrics(reason: str) -> dict[str, object]:
    """Return skipped visibility and center-point metric structures."""

    return {
        "visibility": {
            "status": "complete",
            "pair_status": "not_found"
            if reason == "helper_object_not_found"
            else "failed",
            "helper_recognized": False,
        },
        "geometry": {
            "source_camera_ray_angle": {
                "status": "skipped",
                "reason": reason,
            }
        },
    }


def _selected_entries(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> tuple[ImagePoolEntry, ...]:
    """Resolve selected image-pool entries in planner order."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    entries: list[ImagePoolEntry] = []
    for image_id in selected_image_ids:
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is unknown: {image_id}")
        entries.append(entry)
    return tuple(entries)


def _image_source(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    artifact_store: LocalArtifactStore,
) -> Path | bytes:
    """Resolve one pool entry into a local model-readable image source."""

    if entry.kind == "source":
        return _media_payload(_media_by_id(record, entry.media_id))
    if entry.artifact is None:
        raise ValueError("generated image entries require artifacts")
    return artifact_store.path_for(entry.artifact)


def _vlm_image_url(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    source: Path | bytes,
    artifact_store: LocalArtifactStore,
) -> str:
    """Resolve one pool entry into a VLM image data URL."""

    if entry.kind == "source":
        media = _media_by_id(record, entry.media_id)
        return image_data_url(source, media.mime_type)
    if entry.artifact is None:
        raise ValueError("generated image entries require artifacts")
    return image_data_url(
        artifact_store.path_for(entry.artifact),
        entry.artifact.artifact_type,
    )


def _media_by_id(record: ProcessedRecord, media_id: str | None) -> MediaInput:
    """Return one media payload by id."""

    if media_id is None:
        raise ValueError("source image entries require media_id")
    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _media_payload(media: MediaInput) -> Path | bytes:
    """Return one local model-readable media payload."""

    if isinstance(media.payload, Path | bytes):
        return media.payload
    raise TypeError("media payload must be pathlib.Path or bytes")
