"""Portable contract for one local WorldStereo target-view attempt."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from data.target_view.contracts.candidate import TargetViewResolvedCamera
from data.utils.artifacts import ArtifactRef
from data.utils.digest import validate_sha256_digest
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


@dataclass(frozen=True)
class TargetViewGenerationResult:
    """One candidate with only durable training and review artifacts."""

    candidate_id: str
    attempt_index: int
    requested_camera: TargetViewResolvedCamera
    prompt_version: str
    prompt_sha256: str
    provider_identity: Mapping[str, object]
    generated_image: ArtifactRef
    worldstereo_video_artifact: ArtifactRef
    qwen_generated_raw_artifact: ArtifactRef | None
    source_observable_mask_artifact: ArtifactRef
    source_support_field_artifact: ArtifactRef
    manifest_artifact: ArtifactRef

    def __post_init__(self) -> None:
        """Validate candidate binding and durable artifact roles."""

        validate_path_segment(self.candidate_id, "candidate_id")
        if type(self.attempt_index) is not int or self.attempt_index <= 0:
            raise ValueError("attempt_index must be a positive integer")
        if not isinstance(self.requested_camera, TargetViewResolvedCamera):
            raise TypeError("requested_camera must be TargetViewResolvedCamera")
        if self.requested_camera.candidate_id != self.candidate_id:
            raise ValueError("requested camera must match candidate_id")
        if not isinstance(self.prompt_version, str) or not self.prompt_version:
            raise ValueError("prompt_version must be a non-empty string")
        validate_sha256_digest(self.prompt_sha256, "prompt_sha256")
        provider_identity = freeze_json(self.provider_identity)
        if not isinstance(provider_identity, Mapping):
            raise TypeError("provider_identity must be a JSON object")
        artifact_expectations = (
            (self.generated_image, "generated_image", "image/"),
            (
                self.worldstereo_video_artifact,
                "worldstereo_video_artifact",
                "video/",
            ),
            (
                self.source_observable_mask_artifact,
                "source_observable_mask_artifact",
                "image/png",
            ),
            (
                self.source_support_field_artifact,
                "source_support_field_artifact",
                "application/",
            ),
            (self.manifest_artifact, "manifest_artifact", "application/"),
        )
        for artifact, name, expected_prefix in artifact_expectations:
            if not isinstance(artifact, ArtifactRef):
                raise TypeError(f"{name} must be ArtifactRef")
            if not artifact.artifact_type.startswith(expected_prefix):
                raise ValueError(f"{name} has an unexpected artifact type")
        if self.qwen_generated_raw_artifact is not None and (
            not isinstance(self.qwen_generated_raw_artifact, ArtifactRef)
            or not self.qwen_generated_raw_artifact.artifact_type.startswith("image/")
        ):
            raise ValueError("qwen_generated_raw_artifact must be an image or None")
        object.__setattr__(self, "provider_identity", provider_identity)

    def to_dict(self) -> dict[str, object]:
        """Return the compact generation attempt representation."""

        return {
            "schema_version": "target_view/generation/v10",
            "status": "complete",
            "candidate_id": self.candidate_id,
            "attempt_index": self.attempt_index,
            "requested_camera": self.requested_camera.to_dict(),
            "prompt": {
                "version": self.prompt_version,
                "sha256": self.prompt_sha256,
            },
            "provider": normalize_json(self.provider_identity),
            "artifacts": {
                "generated_image": self.generated_image.to_dict(),
                "worldstereo_video": self.worldstereo_video_artifact.to_dict(),
                "qwen_generated_raw": (
                    self.qwen_generated_raw_artifact.to_dict()
                    if self.qwen_generated_raw_artifact is not None
                    else None
                ),
                "source_observable_mask": (
                    self.source_observable_mask_artifact.to_dict()
                ),
                "source_support_field": self.source_support_field_artifact.to_dict(),
                "manifest": self.manifest_artifact.to_dict(),
            },
        }
