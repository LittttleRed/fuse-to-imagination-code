"""VGGT confidence and target-view verifier for Combine-BEV helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    ImagePoolEntry,
    VerifierComponent,
    VerifierSummary,
)
from data.combine_bev.engine.fusion_camera import compare_helper_camera_rotation
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.pool_overlap import (
    FusionPoolOverlapConfig,
    compute_fusion_pool_overlap,
)
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.vggt_utils import (
    as_numpy_array,
    background_keep_mask,
    summarize_values,
    vggt_view_colors,
)
from data.combine_bev.engine.vggt_execution import run_vggt_reconstruction
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.async_cpu import run_cpu_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


class VGGTReconstructionLike(Protocol):
    """Raw VGGT fields needed by confidence verification."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    image_tensor: object


class VGGTReconstructorLike(Protocol):
    """Minimal local VGGT reconstructor protocol."""

    name: str

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> VGGTReconstructionLike:
        """Run one ordered multi-view VGGT reconstruction."""


@dataclass(frozen=True)
class VGGTConfidenceVerifierConfig:
    """Thresholds for Stage4 helper confidence and target-view acceptance."""

    confidence_gate_enabled: bool = True
    p99_threshold: float = 1.01
    confidence_max_parent_images: int = 3
    camera_forward_threshold_degrees: float = 60.0
    mask_white_background: bool = True
    mask_black_background: bool = True
    pool_overlap: FusionPoolOverlapConfig = FusionPoolOverlapConfig()

    def __post_init__(self) -> None:
        """Validate verifier configuration."""

        if not isinstance(self.confidence_gate_enabled, bool):
            raise TypeError("confidence_gate_enabled must be a boolean")
        if (
            not isinstance(self.p99_threshold, int | float)
            or not math.isfinite(self.p99_threshold)
            or self.p99_threshold <= 0.0
        ):
            raise ValueError("p99_threshold must be positive")
        if (
            not isinstance(self.confidence_max_parent_images, int)
            or isinstance(self.confidence_max_parent_images, bool)
            or self.confidence_max_parent_images <= 0
        ):
            raise ValueError("confidence_max_parent_images must be positive")
        if (
            not isinstance(self.camera_forward_threshold_degrees, int | float)
            or not math.isfinite(self.camera_forward_threshold_degrees)
            or self.camera_forward_threshold_degrees <= 0.0
        ):
            raise ValueError("camera_forward_threshold_degrees must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return portable verifier config metadata."""

        return {
            "confidence_gate_enabled": self.confidence_gate_enabled,
            "p99_threshold": self.p99_threshold,
            "confidence_max_parent_images": self.confidence_max_parent_images,
            "camera_forward_threshold_degrees": (self.camera_forward_threshold_degrees),
            "mask_white_background": self.mask_white_background,
            "mask_black_background": self.mask_black_background,
            "pool_overlap": self.pool_overlap.to_dict(),
        }


@dataclass(frozen=True)
class VGGTConfidenceVerifier:
    """Verify helper confidence and alignment with the requested guide view."""

    reconstructor: VGGTReconstructorLike
    artifact_store: LocalArtifactStore
    reconstruction_cache: AttemptReconstructionCache
    config: VGGTConfidenceVerifierConfig = VGGTConfidenceVerifierConfig()
    name: str = "vggt_confidence"
    version: str = "v4"

    def build_config(self) -> dict[str, object]:
        """Return effective verifier configuration for build identity."""

        return {
            "config": self.config.to_dict(),
            "reconstructor": provider_identity(self.reconstructor),
            "reconstruction_cache": self.reconstruction_cache.to_dict(),
            "artifact_store": self.artifact_store.to_dict(),
        }

    def preflight(self) -> None:
        """Validate the shared VGGT runtime without loading model weights."""

        preflight = getattr(self.reconstructor, "preflight", None)
        if preflight is not None:
            if not callable(preflight):
                raise TypeError("reconstructor.preflight must be callable")
            if preflight() is not None:
                raise TypeError("reconstructor.preflight must return None")

    def clear_record(self, record_id: str) -> None:
        """Release incomplete reconstruction handoffs for one record."""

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
        """Run selected-images-plus-helper VGGT and return a pass/fail summary."""

        image_sources = [
            *_selected_image_sources(
                record,
                context.image_pool,
                selected_image_ids,
                self.artifact_store,
            ),
            self.artifact_store.path_for(generated_image),
        ]
        reconstruction = await run_vggt_reconstruction(
            self.reconstructor,
            tuple(image_sources),
        )
        cached_pool = self.reconstruction_cache.take(
            record_id=record.record_id,
            attempt_index=attempt_index,
        )
        summary, retain_reconstruction = await run_cpu_bound(
            self._evaluate_reconstruction,
            record,
            context,
            selected_image_ids,
            geometry_guide,
            generated_image,
            attempt_index,
            reconstruction,
            cached_pool.reconstruction,
            cached_pool.ordered_image_ids,
            task_name="combine_bev.verify_vggt_confidence",
        )
        if retain_reconstruction:
            self.reconstruction_cache.put_verification(
                record_id=record.record_id,
                attempt_index=attempt_index,
                selected_image_ids=selected_image_ids,
                reconstruction=reconstruction,
            )
        return summary

    def _evaluate_reconstruction(
        self,
        record: ProcessedRecord,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        geometry_guide: ArtifactRef,
        generated_image: ArtifactRef,
        attempt_index: int,
        reconstruction: VGGTReconstructionLike,
        pool_reconstruction: object,
        ordered_pool_image_ids: tuple[str, ...],
    ) -> tuple[VerifierSummary, bool]:
        """Evaluate one reconstruction without blocking the async scheduler."""

        helper_view_index = len(selected_image_ids)
        metrics = _helper_confidence_metrics(
            reconstruction,
            helper_view_index=helper_view_index,
            config=self.config,
        )
        p99_value = float(metrics["world_points_bg_filtered"]["helper"]["p99"])
        parent_image_count = len(selected_image_ids)
        confidence_gate_applied = (
            self.config.confidence_gate_enabled
            and parent_image_count <= self.config.confidence_max_parent_images
        )
        confidence_observed_threshold_passed = p99_value > self.config.p99_threshold
        confidence_passed = (
            confidence_observed_threshold_passed if confidence_gate_applied else True
        )
        if confidence_gate_applied:
            confidence_skip_reason = None
        elif not self.config.confidence_gate_enabled:
            confidence_skip_reason = (
                "confidence_gate_disabled_high_false_rejection_rate"
            )
        else:
            confidence_skip_reason = "parent_image_count_exceeds_confidence_limit"
        camera_rotation = _camera_rotation_diagnostic(
            pool_reconstruction=pool_reconstruction,
            stage4_reconstruction=reconstruction,
            ordered_pool_image_ids=ordered_pool_image_ids,
            selected_image_ids=selected_image_ids,
            helper_view_index=helper_view_index,
            geometry_guide=geometry_guide,
        )
        camera_forward_error = _finite_float(
            camera_rotation.get("forward_error_degrees")
        )
        camera_forward_failed = (
            camera_forward_error is not None
            and camera_forward_error > self.config.camera_forward_threshold_degrees
        )
        camera_forward_passed = (
            None if camera_forward_error is None else not camera_forward_failed
        )
        passed = confidence_passed and not camera_forward_failed
        pool_overlap: FusionPoolOverlapEvidence | None = None
        pool_overlap_diagnostics: Mapping[str, object] | None = None
        if passed:
            pool_overlap, pool_overlap_diagnostics = compute_fusion_pool_overlap(
                stage4_reconstruction=reconstruction,
                pool_reconstruction=pool_reconstruction,
                selected_image_ids=selected_image_ids,
                ordered_pool_image_ids=ordered_pool_image_ids,
                image_pool=context.image_pool,
                config=self.config.pool_overlap,
            )
        confidence_component = _confidence_component(
            passed=confidence_passed,
            p99_value=p99_value,
            threshold=self.config.p99_threshold,
            metrics=metrics,
            gate_applied=confidence_gate_applied,
            observed_threshold_passed=confidence_observed_threshold_passed,
            parent_image_count=parent_image_count,
            max_parent_images=self.config.confidence_max_parent_images,
            skip_reason=confidence_skip_reason,
        )
        camera_component = _camera_forward_component(
            passed=not camera_forward_failed,
            forward_error_degrees=camera_forward_error,
            threshold_degrees=self.config.camera_forward_threshold_degrees,
            diagnostics=camera_rotation,
        )
        planner_evidence = pool_overlap.to_dict() if pool_overlap is not None else None
        artifact = self.artifact_store.scoped(record.id).put_json(
            f"vggt-confidence-{attempt_index:04d}",
            {
                "schema_version": "combine_bev/vggt_confidence_verifier/v4",
                "record_id": record.record_id,
                "selected_image_ids": list(selected_image_ids),
                "helper_view_index": helper_view_index,
                "generated_image": generated_image.to_dict(),
                "geometry_guide": geometry_guide.to_dict(),
                "reconstructor": self.reconstructor.name,
                "config": self.config.to_dict(),
                "passed": passed,
                "selection_metric": "conf.world_points_bg_filtered.helper.p99",
                "acceptance_rule": (
                    "camera_forward_error_degrees <= "
                    "camera_forward_threshold_degrees; confidence gate disabled"
                    if not self.config.confidence_gate_enabled
                    else (
                        "(parent_image_count > confidence_max_parent_images or "
                        "p99 > p99_threshold) and camera_forward_error_degrees <= "
                        "camera_forward_threshold_degrees"
                    )
                ),
                "metrics": metrics,
                "confidence": {
                    "value": p99_value,
                    "threshold": self.config.p99_threshold,
                    "rule": "value > threshold",
                    "passed": confidence_passed,
                    "observed_threshold_passed": (confidence_observed_threshold_passed),
                    "gate_enabled": self.config.confidence_gate_enabled,
                    "gate_applied": confidence_gate_applied,
                    "parent_image_count": parent_image_count,
                    "max_parent_images": self.config.confidence_max_parent_images,
                    "skip_reason": confidence_skip_reason,
                },
                "camera_rotation": camera_rotation,
                "camera_forward": {
                    "value": camera_forward_error,
                    "threshold": self.config.camera_forward_threshold_degrees,
                    "rule": "value <= threshold",
                    "passed": camera_forward_passed,
                    "missing_policy": "pass",
                },
                "pool_overlap": pool_overlap_diagnostics,
                "planner_evidence": planner_evidence,
                "components": [
                    confidence_component.to_dict(),
                    camera_component.to_dict(),
                ],
            },
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "vggt-confidence-verifier+json"
            ),
            metadata={
                "provider": self.name,
                "version": self.version,
                "attempt_index": attempt_index,
            },
        )
        return (
            VerifierSummary(
                verifier_name=self.name,
                passed=passed,
                metrics={
                    "selection_metric": "conf.world_points_bg_filtered.helper.p99",
                    "p99_threshold": self.config.p99_threshold,
                    "p99": p99_value,
                    "count": metrics["world_points_bg_filtered"]["helper"]["count"],
                    "confidence_passed": confidence_passed,
                    "confidence_observed_threshold_passed": (
                        confidence_observed_threshold_passed
                    ),
                    "confidence_gate_enabled": self.config.confidence_gate_enabled,
                    "confidence_gate_applied": confidence_gate_applied,
                    "confidence_skip_reason": confidence_skip_reason,
                    "parent_image_count": parent_image_count,
                    "confidence_max_parent_images": (
                        self.config.confidence_max_parent_images
                    ),
                    "camera_forward_error_degrees": camera_forward_error,
                    "camera_forward_threshold_degrees": (
                        self.config.camera_forward_threshold_degrees
                    ),
                    "camera_forward_passed": camera_forward_passed,
                    "camera_rotation": camera_rotation,
                    "pool_overlap": planner_evidence,
                },
                artifact=artifact,
                components=(confidence_component, camera_component),
                pool_overlap=pool_overlap,
            ),
            passed,
        )


def _helper_confidence_metrics(
    reconstruction: VGGTReconstructionLike,
    *,
    helper_view_index: int,
    config: VGGTConfidenceVerifierConfig,
) -> dict[str, object]:
    """Compute the migrated helper-only world-points confidence metrics."""

    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if confidence.ndim < 3:
        raise ValueError("world_points_conf must have shape [views, height, width]")
    if helper_view_index < 0 or helper_view_index >= confidence.shape[0]:
        raise IndexError(f"helper view index out of range: {helper_view_index}")

    helper_confidence = confidence[helper_view_index]
    helper_colors = vggt_view_colors(reconstruction.image_tensor, helper_view_index)
    if helper_colors.shape[:2] != helper_confidence.shape:
        raise ValueError("image_tensor spatial shape must match world_points_conf")

    valid_mask = np.isfinite(helper_confidence) & (helper_confidence > 1e-5)
    valid_mask &= background_keep_mask(
        helper_colors,
        mask_white_background=config.mask_white_background,
        mask_black_background=config.mask_black_background,
    )
    filtered_confidence = helper_confidence[valid_mask]
    return {
        "status": "complete",
        "selection_metric": "conf.world_points_bg_filtered.helper.p99",
        "world_points_bg_filtered": {
            "filter": {
                "mask_white_background": config.mask_white_background,
                "mask_black_background": config.mask_black_background,
            },
            "helper": summarize_values(filtered_confidence),
        },
    }


def _confidence_component(
    *,
    passed: bool,
    p99_value: float,
    threshold: float,
    metrics: Mapping[str, object],
    gate_applied: bool,
    observed_threshold_passed: bool,
    parent_image_count: int,
    max_parent_images: int,
    skip_reason: str | None,
) -> VerifierComponent:
    """Build the structured VGGT confidence verifier signal."""

    helper_metrics = metrics["world_points_bg_filtered"]["helper"]
    filter_metrics = metrics["world_points_bg_filtered"]["filter"]
    if not isinstance(helper_metrics, Mapping):
        raise TypeError("helper confidence metrics must be a JSON object")
    if not isinstance(filter_metrics, Mapping):
        raise TypeError("confidence filter metrics must be a JSON object")
    return VerifierComponent(
        name="helper_world_points_confidence",
        signal_class="estimated",
        passed=passed,
        score=p99_value,
        threshold=threshold if gate_applied else None,
        diagnostics={
            "selection_metric": "conf.world_points_bg_filtered.helper.p99",
            "count": helper_metrics.get("count", 0),
            "gate_applied": gate_applied,
            "observed_threshold_passed": observed_threshold_passed,
            "parent_image_count": parent_image_count,
            "max_parent_images": max_parent_images,
            "skip_reason": skip_reason,
        },
        uncertainty={
            "filter": filter_metrics,
            "percentiles": {
                "p90": helper_metrics.get("p90", 0.0),
                "p95": helper_metrics.get("p95", 0.0),
                "p97": helper_metrics.get("p97", 0.0),
                "p99": helper_metrics.get("p99", 0.0),
            },
        },
    )


def _camera_rotation_diagnostic(
    *,
    pool_reconstruction: object,
    stage4_reconstruction: object,
    ordered_pool_image_ids: Sequence[str],
    selected_image_ids: Sequence[str],
    helper_view_index: int,
    geometry_guide: ArtifactRef,
) -> dict[str, object]:
    """Compare the Stage4 helper camera with the persisted guide target view."""

    try:
        camera_average = geometry_guide.metadata.get("camera_average")
        if not isinstance(camera_average, Mapping):
            raise ValueError("geometry guide is missing camera_average metadata")
        target_camera = camera_average.get("target_render_camera")
        if not isinstance(target_camera, Mapping):
            raise ValueError("geometry guide is missing target_render_camera metadata")
        target_rotation = target_camera.get("camera_to_world_rotation")
        if target_rotation is None:
            raise ValueError("geometry guide is missing target camera rotation")

        pool_index_by_id = {
            image_id: index for index, image_id in enumerate(ordered_pool_image_ids)
        }
        missing_ids = [
            image_id
            for image_id in selected_image_ids
            if image_id not in pool_index_by_id
        ]
        if missing_ids:
            raise ValueError(
                f"selected images are missing from pool reconstruction: {missing_ids}"
            )
        alignment_pairs = [
            (pool_index_by_id[image_id], stage4_index)
            for stage4_index, image_id in enumerate(selected_image_ids)
        ]
        metric = compare_helper_camera_rotation(
            reference_extrinsics=getattr(pool_reconstruction, "extrinsic"),
            augmented_extrinsics=getattr(stage4_reconstruction, "extrinsic"),
            target_camera_to_world_rotation=target_rotation,
            alignment_view_index_pairs=alignment_pairs,
            helper_view_index=helper_view_index,
        )
        return {
            "status": "complete",
            "definition": (
                "Align the parent-plus-helper Stage4 VGGT frame to the selected-set "
                "VGGT frame with parent cameras, then compare the helper forward "
                "direction against the point-cloud guide target camera."
            ),
            "target_camera_source": (
                "geometry_guide.camera_average.target_render_camera"
            ),
            "alignment_policy": "selected_image_id_mapping",
            **metric,
        }
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
    ) as error:
        return {
            "status": "failed",
            "reason": str(error),
        }


def _camera_forward_component(
    *,
    passed: bool,
    forward_error_degrees: float | None,
    threshold_degrees: float,
    diagnostics: Mapping[str, object],
) -> VerifierComponent:
    """Build the target-camera forward-direction verifier signal."""

    uncertainty: dict[str, object]
    if forward_error_degrees is None:
        uncertainty = {
            "status": "unavailable",
            "reason": diagnostics.get("reason", "camera diagnostic unavailable"),
            "missing_policy": "pass",
        }
    else:
        uncertainty = {
            "status": "estimated_vggt",
            "missing_policy": "pass",
        }
    return VerifierComponent(
        name="target_camera_forward_consistency",
        signal_class="estimated",
        passed=passed,
        score=forward_error_degrees,
        threshold=threshold_degrees,
        diagnostics=diagnostics,
        uncertainty=uncertainty,
    )


def _finite_float(value: object) -> float | None:
    """Return one finite float or None for unavailable diagnostics."""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _selected_image_sources(
    record: ProcessedRecord,
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
    artifact_store: LocalArtifactStore,
) -> tuple[Path | bytes, ...]:
    """Resolve selected image-pool entries for local VGGT verification."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    sources: list[Path | bytes] = []
    for image_id in selected_image_ids:
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is unknown: {image_id}")
        sources.append(_image_source(record, entry, artifact_store))
    return tuple(sources)


def _image_source(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    artifact_store: LocalArtifactStore,
) -> Path | bytes:
    """Resolve one source or generated image-pool entry."""

    if entry.kind == "source":
        return _media_payload(_media_by_id(record, entry.media_id))
    if entry.artifact is None:
        raise ValueError("generated image entries require artifacts")
    return artifact_store.path_for(entry.artifact)


def _media_by_id(record: ProcessedRecord, media_id: str | None) -> MediaInput:
    """Return one record media item by id."""

    if media_id is None:
        raise ValueError("source image entries require media_id")
    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _media_payload(media: MediaInput) -> Path | bytes:
    """Return one local VGGT-readable media payload."""

    if isinstance(media.payload, Path | bytes):
        return media.payload
    raise TypeError("media payload must be pathlib.Path or bytes")
