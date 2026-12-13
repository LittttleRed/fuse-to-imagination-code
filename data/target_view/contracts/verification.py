"""Typed camera-verification results for generated target-view candidates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from data.target_view.contracts.generation import TargetViewGenerationResult
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


TargetViewCameraVerificationStatus = Literal["complete", "unsupported"]
TargetViewVerificationStatus = Literal["accepted", "rejected", "unsupported"]


@dataclass(frozen=True)
class TargetViewCameraVerification:
    """Camera localization metric after shared-reference frame alignment."""

    status: TargetViewCameraVerificationStatus
    threshold_degrees: float
    passed: bool | None
    rotation_error_degrees: float | None = None
    forward_error_degrees: float | None = None
    up_error_degrees: float | None = None
    position_error_scene_ratio: float | None = None
    position_threshold_scene_ratio: float = 0.1
    reason: str | None = None
    diagnostics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate complete and unsupported camera-verification variants."""

        threshold = _finite_positive(
            self.threshold_degrees,
            "threshold_degrees",
        )
        if threshold > 180.0:
            raise ValueError("threshold_degrees must not exceed 180")
        position_threshold = _finite_positive(
            self.position_threshold_scene_ratio,
            "position_threshold_scene_ratio",
        )
        diagnostics = freeze_json(self.diagnostics or {})
        if not isinstance(diagnostics, Mapping):
            raise TypeError("diagnostics must be a JSON object")
        metrics = (
            self.rotation_error_degrees,
            self.forward_error_degrees,
            self.up_error_degrees,
            self.position_error_scene_ratio,
        )
        if self.status == "complete":
            if self.reason is not None:
                raise ValueError("complete camera verification cannot have a reason")
            if self.passed is None or type(self.passed) is not bool:
                raise TypeError("complete camera verification requires passed")
            normalized_metrics = tuple(
                _finite_non_negative(value, name)
                for value, name in zip(
                    metrics,
                    (
                        "rotation_error_degrees",
                        "forward_error_degrees",
                        "up_error_degrees",
                        "position_error_scene_ratio",
                    ),
                    strict=True,
                )
            )
            expected_passed = (
                normalized_metrics[0] <= threshold
                and normalized_metrics[3] < position_threshold
            )
            if self.passed != expected_passed:
                raise ValueError("camera passed must satisfy rotation and position gates")
            object.__setattr__(
                self,
                "rotation_error_degrees",
                normalized_metrics[0],
            )
            object.__setattr__(
                self,
                "forward_error_degrees",
                normalized_metrics[1],
            )
            object.__setattr__(self, "up_error_degrees", normalized_metrics[2])
            object.__setattr__(
                self, "position_error_scene_ratio", normalized_metrics[3]
            )
        elif self.status == "unsupported":
            if self.passed is not None or any(value is not None for value in metrics):
                raise ValueError(
                    "unsupported camera verification cannot contain metrics"
                )
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("unsupported camera verification requires a reason")
        else:
            raise ValueError(f"unsupported camera verification status: {self.status}")
        object.__setattr__(self, "threshold_degrees", threshold)
        object.__setattr__(self, "position_threshold_scene_ratio", position_threshold)
        object.__setattr__(self, "diagnostics", diagnostics)

    def to_dict(self) -> dict[str, object]:
        """Return both camera-pose gates and secondary diagnostics."""

        return {
            "status": self.status,
            "signal_class": "estimated",
            "metric": "full_rotation_error_degrees",
            "value": self.rotation_error_degrees,
            "threshold": self.threshold_degrees,
            "rule": "value <= threshold",
            "position_error_scene_ratio": self.position_error_scene_ratio,
            "position_threshold_scene_ratio": self.position_threshold_scene_ratio,
            "position_rule": "position_error_scene_ratio < position_threshold_scene_ratio",
            "passed": self.passed,
            "missing_policy": "unsupported",
            "reason": self.reason,
            "diagnostics": {
                "forward_error_degrees": self.forward_error_degrees,
                "up_error_degrees": self.up_error_degrees,
                **normalize_json(self.diagnostics),
            },
        }


@dataclass(frozen=True)
class TargetViewReconstructabilityDiagnostic:
    """Observed generated-view reconstruction confidence without a hard gate."""

    generated_view_index: int
    summary: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate generated-view identity and freeze confidence statistics."""

        if type(self.generated_view_index) is not int or self.generated_view_index < 0:
            raise ValueError("generated_view_index must be a non-negative integer")
        summary = freeze_json(self.summary)
        if not isinstance(summary, Mapping):
            raise TypeError("summary must be a JSON object")
        count = summary.get("count")
        if type(count) is not int or count < 0:
            raise ValueError("confidence summary requires a non-negative count")
        object.__setattr__(self, "summary", summary)

    def to_dict(self) -> dict[str, object]:
        """Return a confidence diagnostic with the hard gate explicitly disabled."""

        return {
            "status": "observed",
            "component": "reconstructability_confidence",
            "signal_class": "estimated",
            "generated_view_index": self.generated_view_index,
            "summary": normalize_json(self.summary),
            "gate_applied": False,
            "passed": None,
            "reason": "confidence_gate_removed_high_false_rejection_rate",
        }


@dataclass(frozen=True)
class TargetViewVerificationResult:
    """One terminal camera-verification outcome for a generated candidate."""

    status: TargetViewVerificationStatus
    reason: str
    candidate_id: str
    attempt_index: int
    generation: TargetViewGenerationResult
    camera: TargetViewCameraVerification
    reconstructability: TargetViewReconstructabilityDiagnostic
    reconstruction_artifact: ArtifactRef
    verification_artifact: ArtifactRef

    def __post_init__(self) -> None:
        """Validate status derivation and all generation/reconstruction bindings."""

        if self.status not in {"accepted", "rejected", "unsupported"}:
            raise ValueError(f"unsupported verification status: {self.status}")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("verification reason must be a non-empty string")
        validate_path_segment(self.candidate_id, "candidate_id")
        if type(self.attempt_index) is not int or self.attempt_index <= 0:
            raise ValueError("attempt_index must be a positive integer")
        if not isinstance(self.generation, TargetViewGenerationResult):
            raise TypeError("generation must be TargetViewGenerationResult")
        if (
            self.generation.candidate_id != self.candidate_id
            or self.generation.attempt_index != self.attempt_index
        ):
            raise ValueError("verification must match the exact generation attempt")
        if not isinstance(self.camera, TargetViewCameraVerification):
            raise TypeError("camera must be TargetViewCameraVerification")
        if not isinstance(
            self.reconstructability,
            TargetViewReconstructabilityDiagnostic,
        ):
            raise TypeError(
                "reconstructability must be TargetViewReconstructabilityDiagnostic"
            )
        expected_status, expected_reason = _terminal_policy(self.camera)
        if self.status != expected_status or self.reason != expected_reason:
            raise ValueError("verification status must derive from the camera gate")
        for artifact, name in (
            (self.reconstruction_artifact, "reconstruction_artifact"),
            (self.verification_artifact, "verification_artifact"),
        ):
            if not isinstance(artifact, ArtifactRef):
                raise TypeError(f"{name} must be ArtifactRef")
            if not artifact.artifact_type.startswith("application/"):
                raise ValueError(f"{name} must be an application artifact")

    @property
    def passed(self) -> bool:
        """Return whether both camera-pose hard gates accepted the candidate."""

        return self.status == "accepted"

    def to_dict(self) -> dict[str, object]:
        """Return the complete verification sidecar representation."""

        return {
            "schema_version": "target_view/verification/v1",
            "status": self.status,
            "reason": self.reason,
            "passed": self.passed,
            "candidate_id": self.candidate_id,
            "attempt_index": self.attempt_index,
            "generation_artifact": self.generation.manifest_artifact.to_dict(),
            "acceptance_policy": "camera_rotation_and_position",
            "camera": self.camera.to_dict(),
            "reconstructability": self.reconstructability.to_dict(),
            "reconstruction_artifact": self.reconstruction_artifact.to_dict(),
            "verification_artifact": self.verification_artifact.to_dict(),
        }


def _terminal_policy(
    camera: TargetViewCameraVerification,
) -> tuple[TargetViewVerificationStatus, str]:
    """Derive the terminal candidate status from both camera-pose gates."""

    if camera.status == "unsupported":
        return "unsupported", "target_view_camera_localization_unavailable"
    if camera.passed:
        return "accepted", "target_view_camera_verified"
    if camera.rotation_error_degrees > camera.threshold_degrees:
        return "rejected", "target_view_camera_rotation_exceeded"
    return "rejected", "target_view_camera_position_exceeded"


def _finite_positive(value: object, name: str) -> float:
    """Return one finite positive float."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def _finite_non_negative(value: object, name: str) -> float:
    """Return one finite non-negative float."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return normalized
