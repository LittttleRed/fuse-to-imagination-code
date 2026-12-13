"""Camera-adherence verification using one dense reconstruction backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO

import numpy as np

from data.combine_bev.engine.fusion_camera import (
    compare_helper_camera_rotation,
    world_to_camera_matrix,
)
from data.combine_bev.engine.vggt_utils import (
    background_keep_mask,
    summarize_values,
    vggt_view_colors,
)
from data.pipeline.record import ProcessedRecord
from data.target_view.contracts.config import TargetViewVerificationConfig
from data.target_view.contracts.generation import TargetViewGenerationResult
from data.target_view.contracts.verification import (
    TargetViewCameraVerification,
    TargetViewReconstructabilityDiagnostic,
    TargetViewVerificationResult,
    TargetViewVerificationStatus,
)
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.reconstruction import (
    TargetViewSceneReconstructor,
    as_numpy_array,
    validate_target_view_reconstruction,
)
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.utils.async_cpu import run_cpu_bound
from data.utils.artifact_store import (
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    LocalArtifactStore,
    ScopedArtifactStore,
)
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.json import canonical_json_bytes, normalize_json
from data.utils.path import validate_path_segment
from data.utils.reconstruction import run_serialized_reconstruction


@dataclass(frozen=True)
class DenseReconstructionTargetViewVerifier:
    """Verify a generated camera pose against one immutable target-view scene."""

    reconstructor: TargetViewSceneReconstructor
    artifact_store: LocalArtifactStore
    config: TargetViewVerificationConfig = field(
        default_factory=TargetViewVerificationConfig
    )
    name: str = "dense_reconstruction_target_view_verifier"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate provider identity, artifact ownership, and verifier policy."""

        component_identity(self.reconstructor, label="reconstructor")
        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.config, TargetViewVerificationConfig):
            raise TypeError("config must be TargetViewVerificationConfig")
        validate_path_segment(self.name, "name")
        validate_path_segment(self.version, "version")

    def build_config(self) -> dict[str, object]:
        """Return the complete camera-pose verifier build identity."""

        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "reconstructor": component_identity(
                self.reconstructor,
                label="reconstructor",
            ),
            "artifact_store": self.artifact_store.to_dict(),
            "joint_reconstruction_order": (
                "frozen_source_and_accepted_bev_references_then_generated_candidate"
            ),
            "frame_alignment": "all_shared_reference_camera_rotations",
            "hard_gate": (
                "full_rotation_error_degrees <= threshold and "
                "position_error_scene_ratio < position_threshold_scene_ratio"
            ),
            "confidence_policy": "record_diagnostic_without_gate",
        }

    async def verify(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        generation: TargetViewGenerationResult,
    ) -> TargetViewVerificationResult:
        """Reconstruct references plus candidate and verify rotation and position."""

        _validate_inputs(record, scene, candidate, generation)
        generated_path = self.artifact_store.path_for(generation.generated_image)
        image_sources = (
            *(image.payload for image in scene.scene_images),
            generated_path,
        )
        reconstruction = await run_serialized_reconstruction(
            self.reconstructor,
            image_sources,
        )
        validate_target_view_reconstruction(
            reconstruction,
            expected_view_count=len(image_sources),
        )
        return await run_cpu_bound(
            self._evaluate_reconstruction,
            record,
            scene,
            candidate,
            generation,
            reconstruction,
            task_name="target_view.verify_candidate",
        )

    def _evaluate_reconstruction(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        generation: TargetViewGenerationResult,
        reconstruction: object,
    ) -> TargetViewVerificationResult:
        """Evaluate and persist one reconstruction outside the event loop."""

        scope = self.artifact_store.scoped(record.id)
        reconstruction_artifact = _persist_verification_reconstruction(
            scope,
            scene=scene,
            generation=generation,
            reconstruction=reconstruction,
            component_name=self.name,
            component_version=self.version,
        )
        generated_view_index = len(scene.scene_images)
        reconstructability = _reconstructability_diagnostic(
            reconstruction,
            generated_view_index=generated_view_index,
        )
        camera = _camera_verification(
            scene,
            candidate,
            reconstruction,
            generated_view_index=generated_view_index,
            threshold_degrees=(self.config.camera_full_rotation_threshold_degrees),
            position_threshold_scene_ratio=(
                self.config.camera_position_threshold_scene_ratio
            ),
        )
        status, reason = _terminal_status(camera)
        payload = {
            "schema_version": "target_view/verification/v1",
            "status": status,
            "reason": reason,
            "passed": status == "accepted",
            "candidate_id": candidate.candidate_id,
            "attempt_index": generation.attempt_index,
            "generation_artifact": generation.manifest_artifact.to_dict(),
            "acceptance_policy": "camera_rotation_and_position",
            "camera": camera.to_dict(),
            "reconstructability": reconstructability.to_dict(),
            "reconstruction_artifact": reconstruction_artifact.to_dict(),
        }
        verification_artifact = scope.put_json(
            (
                f"{candidate.candidate_id}-generation-"
                f"{generation.attempt_index:02d}-verification"
            ),
            payload,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning.target-verification+json"
            ),
            metadata={
                "component": self.name,
                "version": self.version,
                "candidate_id": candidate.candidate_id,
                "attempt_index": generation.attempt_index,
            },
        )
        return TargetViewVerificationResult(
            status=status,
            reason=reason,
            candidate_id=candidate.candidate_id,
            attempt_index=generation.attempt_index,
            generation=generation,
            camera=camera,
            reconstructability=reconstructability,
            reconstruction_artifact=reconstruction_artifact,
            verification_artifact=verification_artifact,
        )


def _validate_inputs(
    record: ProcessedRecord,
    scene: FrozenTargetViewScene,
    candidate: PreparedTargetViewCandidate,
    generation: TargetViewGenerationResult,
) -> None:
    """Require one exact record, frozen scene, candidate, and generation chain."""

    if not isinstance(record, ProcessedRecord):
        raise TypeError("record must be ProcessedRecord")
    if not isinstance(scene, FrozenTargetViewScene):
        raise TypeError("scene must be FrozenTargetViewScene")
    if not isinstance(candidate, PreparedTargetViewCandidate):
        raise TypeError("candidate must be PreparedTargetViewCandidate")
    if not isinstance(generation, TargetViewGenerationResult):
        raise TypeError("generation must be TargetViewGenerationResult")
    if candidate.precheck.status != "passed":
        raise ValueError("cannot verify a candidate that failed precheck")
    if generation.candidate_id != candidate.candidate_id:
        raise ValueError("generation must match the candidate")
    if generation.requested_camera != candidate.camera:
        raise ValueError("generation must use the candidate's requested camera")
    if candidate.camera.reconstruction_id != scene.evidence.reconstruction_id:
        raise ValueError("candidate must use the frozen scene reconstruction")
    if candidate.camera.coordinate_frame_id != scene.evidence.coordinate_frame.frame_id:
        raise ValueError("candidate must use the frozen planner frame")


def _camera_verification(
    scene: FrozenTargetViewScene,
    candidate: PreparedTargetViewCandidate,
    reconstruction: object,
    *,
    generated_view_index: int,
    threshold_degrees: float,
    position_threshold_scene_ratio: float,
) -> TargetViewCameraVerification:
    """Align joint reconstruction to the frozen VGGT frame and compare pose."""

    try:
        metric = compare_helper_camera_rotation(
            reference_extrinsics=scene.reconstruction.extrinsic,
            augmented_extrinsics=getattr(reconstruction, "extrinsic"),
            target_camera_to_world_rotation=_target_camera_rotation(candidate),
            alignment_view_index_pairs=tuple(
                (index, index) for index in range(len(scene.scene_images))
            ),
            helper_view_index=generated_view_index,
        )
        rotation_error = float(metric["rotation_error_degrees"])
        forward_error = float(metric["forward_error_degrees"])
        up_error = float(metric["up_error_degrees"])
        if not all(
            np.isfinite(value) for value in (rotation_error, forward_error, up_error)
        ):
            raise ValueError("camera alignment returned non-finite angle metrics")
        position_error, position_diagnostics = _position_error_scene_ratio(
            scene,
            candidate,
            reconstruction,
            generated_view_index=generated_view_index,
            augmented_to_reference_rotation=np.asarray(
                metric["augmented_to_reference_rotation"], dtype=np.float64
            ),
        )
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        return TargetViewCameraVerification(
            status="unsupported",
            threshold_degrees=threshold_degrees,
            position_threshold_scene_ratio=position_threshold_scene_ratio,
            passed=None,
            reason=f"camera_alignment_unavailable: {exc}",
            diagnostics={
                "error_type": type(exc).__name__,
                "num_shared_reference_views": len(scene.scene_images),
            },
        )
    return TargetViewCameraVerification(
        status="complete",
        threshold_degrees=threshold_degrees,
        position_threshold_scene_ratio=position_threshold_scene_ratio,
        passed=(
            rotation_error <= threshold_degrees
            and position_error < position_threshold_scene_ratio
        ),
        rotation_error_degrees=rotation_error,
        forward_error_degrees=forward_error,
        up_error_degrees=up_error,
        position_error_scene_ratio=position_error,
        diagnostics={
            "definition": (
                "Align the joint reconstruction to the frozen target-view frame "
                "with shared reference cameras and point correspondences, then "
                "compare generated and requested camera poses."
            ),
            **metric,
            **position_diagnostics,
        },
    )


def _position_error_scene_ratio(
    scene: FrozenTargetViewScene,
    candidate: PreparedTargetViewCandidate,
    reconstruction: object,
    *,
    generated_view_index: int,
    augmented_to_reference_rotation: np.ndarray,
) -> tuple[float, dict[str, object]]:
    """Align VGGT scale and origin using shared-image point correspondences."""

    reference_points = as_numpy_array(scene.reconstruction.world_points, dtype=np.float32)
    augmented_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    reference_conf = as_numpy_array(
        scene.reconstruction.world_points_conf, dtype=np.float32
    )
    augmented_conf = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    reference_samples: list[np.ndarray] = []
    augmented_samples: list[np.ndarray] = []
    for view_index in range(len(scene.scene_images)):
        reference_view = reference_points[view_index].reshape(-1, 3)
        augmented_view = augmented_points[view_index].reshape(-1, 3)
        if reference_view.shape != augmented_view.shape:
            raise ValueError("shared VGGT point maps have different shapes")
        indices = np.linspace(
            0,
            reference_view.shape[0] - 1,
            min(reference_view.shape[0], 4096),
            dtype=np.intp,
        )
        reference_sample = reference_view[indices]
        augmented_sample = augmented_view[indices]
        reference_values = reference_conf[view_index].reshape(-1)[indices]
        augmented_values = augmented_conf[view_index].reshape(-1)[indices]
        valid = (
            np.isfinite(reference_sample).all(axis=1)
            & np.isfinite(augmented_sample).all(axis=1)
            & np.isfinite(reference_values)
            & np.isfinite(augmented_values)
            & (reference_values > 1e-5)
            & (augmented_values > 1e-5)
        )
        if np.any(valid):
            reference_samples.append(reference_sample[valid])
            augmented_samples.append(augmented_sample[valid])
    if not reference_samples:
        raise ValueError("no valid shared VGGT point correspondences")
    reference = np.concatenate(reference_samples).astype(np.float64, copy=False)
    augmented = np.concatenate(augmented_samples).astype(np.float64, copy=False)
    if reference.shape[0] < 3:
        raise ValueError("fewer than three shared VGGT point correspondences")
    rotation = augmented_to_reference_rotation
    rotated_augmented = augmented @ rotation.T
    reference_radius = np.linalg.norm(reference - np.median(reference, axis=0), axis=1)
    augmented_radius = np.linalg.norm(
        rotated_augmented - np.median(rotated_augmented, axis=0), axis=1
    )
    spread_floor = max(float(np.percentile(augmented_radius, 75)) * 1e-3, 1e-8)
    informative = (augmented_radius > spread_floor) & (reference_radius > 1e-8)
    if np.count_nonzero(informative) < 3:
        raise ValueError("shared VGGT points cannot determine similarity scale")
    scale = float(np.median(reference_radius[informative] / augmented_radius[informative]))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("shared VGGT similarity scale is invalid")
    translation = np.median(reference - scale * rotated_augmented, axis=0)
    helper_extrinsic = world_to_camera_matrix(
        reconstruction.extrinsic, generated_view_index
    )
    helper_center = np.linalg.inv(helper_extrinsic)[:3, 3].astype(np.float64)
    estimated_center = scale * (rotation @ helper_center) + translation
    target_center = np.asarray(candidate.camera.position_world, dtype=np.float64)
    scene_scale = scene.evidence.coordinate_frame.scene_scale
    error = float(np.linalg.norm(estimated_center - target_center) / scene_scale)
    if not np.isfinite(error):
        raise ValueError("aligned VGGT camera position error is non-finite")
    return error, {
        "position_alignment_method": "shared_point_similarity_after_camera_rotation",
        "position_alignment_correspondences": int(reference.shape[0]),
        "position_alignment_scale": scale,
        "position_alignment_translation": translation.tolist(),
        "position_scene_scale": scene_scale,
        "estimated_helper_center_aligned": estimated_center.tolist(),
        "target_center": target_center.tolist(),
    }


def _target_camera_rotation(
    candidate: PreparedTargetViewCandidate,
) -> np.ndarray:
    """Return requested camera-to-world axes as x-right, y-down, and forward."""

    camera = candidate.camera
    forward = _normalize(
        np.asarray(camera.forward_world, dtype=np.float64),
        np.array((0.0, 0.0, 1.0), dtype=np.float64),
    )
    world_up = _normalize(
        np.asarray(camera.up_hint_world, dtype=np.float64),
        np.array((0.0, -1.0, 0.0), dtype=np.float64),
    )
    y_down = -world_up
    x_right = _normalize(
        np.cross(y_down, forward),
        np.array((1.0, 0.0, 0.0), dtype=np.float64),
    )
    y_down = _normalize(np.cross(forward, x_right), y_down)
    return np.stack((x_right, y_down, forward), axis=1).astype(
        np.float32,
        copy=False,
    )


def _reconstructability_diagnostic(
    reconstruction: object,
    *,
    generated_view_index: int,
) -> TargetViewReconstructabilityDiagnostic:
    """Summarize generated-view confidence after fixed background filtering."""

    confidence = as_numpy_array(
        getattr(reconstruction, "world_points_conf"),
        dtype=np.float32,
    )
    if confidence.ndim == 4 and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]
    if confidence.ndim != 3 or generated_view_index >= confidence.shape[0]:
        raise ValueError("world_points_conf must have shape [views, height, width]")
    colors = vggt_view_colors(
        getattr(reconstruction, "image_tensor"),
        generated_view_index,
    )
    generated_confidence = confidence[generated_view_index]
    if colors.shape[:2] != generated_confidence.shape:
        raise ValueError("generated confidence and image tensor must align")
    keep = np.isfinite(generated_confidence) & (generated_confidence > 1e-5)
    keep &= background_keep_mask(colors)
    summary = summarize_values(generated_confidence[keep])
    summary.update(
        {
            "confidence_validity_threshold": 1e-5,
            "black_background_sum_threshold": 16,
            "white_background_channel_threshold": 240,
        }
    )
    return TargetViewReconstructabilityDiagnostic(
        generated_view_index=generated_view_index,
        summary=summary,
    )


def _persist_verification_reconstruction(
    scope: ScopedArtifactStore,
    *,
    scene: FrozenTargetViewScene,
    generation: TargetViewGenerationResult,
    reconstruction: object,
    component_name: str,
    component_version: str,
) -> ArtifactRef:
    """Persist the complete references-plus-generated reconstruction."""

    bundle_name = (
        f"{generation.candidate_id}-generation-"
        f"{generation.attempt_index:02d}-verification-reconstruction"
    )
    metadata = {
        "component": component_name,
        "version": component_version,
        "candidate_id": generation.candidate_id,
        "attempt_index": generation.attempt_index,
    }
    files: dict[str, object] = {}
    for name in (
        "world_points",
        "world_points_conf",
        "extrinsic",
        "intrinsic",
        "image_tensor",
        "depth",
        "depth_conf",
    ):
        array = as_numpy_array(getattr(reconstruction, name))
        artifact = scope.put_bundle_file(
            bundle_name,
            f"{name}.npy",
            _npy_bytes(array),
            artifact_type="application/x-npy",
            metadata=metadata,
            retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
        )
        files[name] = {
            "artifact": artifact.to_dict(),
            "shape": [int(value) for value in array.shape],
            "dtype": str(array.dtype),
        }
    transform_info = normalize_json(getattr(reconstruction, "transform_info"))
    transform_artifact = scope.put_bundle_file(
        bundle_name,
        "transform-info.json",
        canonical_json_bytes(transform_info),
        artifact_type="application/json",
        metadata=metadata,
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )
    return scope.put_json(
        f"{bundle_name}-manifest",
        {
            "schema_version": "target_view/verification_reconstruction/v1",
            "candidate_id": generation.candidate_id,
            "attempt_index": generation.attempt_index,
            "input_order": [
                *(image.to_provenance() for image in scene.scene_images),
                {
                    "image_id": generation.candidate_id,
                    "kind": "generated_target_view_candidate",
                    "reconstruction_view_index": len(scene.scene_images),
                    "artifact": generation.generated_image.to_dict(),
                },
            ],
            "shared_reference_count": len(scene.scene_images),
            "generated_view_index": len(scene.scene_images),
            "files": files,
            "transform_info": transform_artifact.to_dict(),
        },
        artifact_type=(
            "application/vnd.unified-spatial-reasoning."
            "target-verification-reconstruction+json"
        ),
        metadata=metadata,
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )


def _terminal_status(
    camera: TargetViewCameraVerification,
) -> tuple[TargetViewVerificationStatus, str]:
    """Return the candidate status and reason from both camera-pose gates."""

    if camera.status == "unsupported":
        return "unsupported", "target_view_camera_localization_unavailable"
    if camera.passed:
        return "accepted", "target_view_camera_verified"
    if camera.rotation_error_degrees > camera.threshold_degrees:
        return "rejected", "target_view_camera_rotation_exceeded"
    return "rejected", "target_view_camera_position_exceeded"


def _normalize(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Normalize one vector with a deterministic nonzero fallback."""

    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-8:
        return fallback.astype(np.float64, copy=False)
    return vector / norm


def _npy_bytes(array: np.ndarray) -> bytes:
    """Encode one NumPy array without temporary files."""

    buffer = BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()
