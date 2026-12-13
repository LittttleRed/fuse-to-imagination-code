"""Portable Combine-BEV trajectory state records."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.key_objects import (
    PlannerKeyObject,
    validate_key_object_coverage,
)
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


ImageKind = Literal["source", "generated"]
AttemptStatus = Literal["accepted", "rejected", "abstained"]
TrajectoryStatus = Literal["accepted", "abstained", "stopped"]
PoolOverlapImageKind = Literal["original", "fusion"]
PoolOverlapRole = Literal["parent", "fusion"]
POOL_OVERLAP_DESCRIPTION = (
    "3D overlap between the new fusion and every parent plus every other active fusion."
)


@dataclass(frozen=True)
class FusionPoolOverlapItem:
    """One helper-to-pool overlap measurement exposed to the planner."""

    image_id: str
    kind: PoolOverlapImageKind
    roles: tuple[PoolOverlapRole, ...]
    overlap_score: float

    def __post_init__(self) -> None:
        """Validate target identity, planner roles, and overlap range."""

        validate_path_segment(self.image_id, "pool_overlap.image_id")
        if self.kind not in {"original", "fusion"}:
            raise ValueError(f"unsupported pool-overlap image kind: {self.kind}")
        if not self.roles or len(set(self.roles)) != len(self.roles):
            raise ValueError("pool-overlap roles must be non-empty and unique")
        if any(role not in {"parent", "fusion"} for role in self.roles):
            raise ValueError(f"unsupported pool-overlap roles: {self.roles}")
        if not isinstance(self.overlap_score, int | float) or not math.isfinite(
            float(self.overlap_score)
        ):
            raise ValueError("pool-overlap score must be finite")
        if not 0 <= float(self.overlap_score) <= 1:
            raise ValueError("pool-overlap score must be in [0, 1]")

    def to_dict(self) -> dict[str, object]:
        """Return the Stage6 planner-event representation."""

        return {
            "image_id": self.image_id,
            "kind": self.kind,
            "roles": list(self.roles),
            "overlap_score": _three_significant_digits(self.overlap_score),
        }


@dataclass(frozen=True)
class FusionPoolOverlapEvidence:
    """Pool-overlap evidence attached to one accepted fusion image."""

    distance_threshold_ratio: float
    items: tuple[FusionPoolOverlapItem, ...]

    def __post_init__(self) -> None:
        """Validate threshold and unique comparison targets."""

        if not isinstance(
            self.distance_threshold_ratio, int | float
        ) or not math.isfinite(float(self.distance_threshold_ratio)):
            raise ValueError("pool-overlap distance_threshold_ratio must be finite")
        if not 0 < float(self.distance_threshold_ratio) <= 1:
            raise ValueError("pool-overlap distance_threshold_ratio must be in (0, 1]")
        if not self.items:
            raise ValueError("pool-overlap evidence requires comparison items")
        image_ids = [item.image_id for item in self.items]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("pool-overlap image ids must be unique")

    def to_dict(self) -> dict[str, object]:
        """Return the Stage6 planner-event representation."""

        return {
            "description": POOL_OVERLAP_DESCRIPTION,
            "distance_threshold_ratio": _three_significant_digits(
                self.distance_threshold_ratio
            ),
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class ImagePoolEntry:
    """One image currently known to a Combine-BEV planning loop."""

    image_id: str
    kind: ImageKind
    source_image_ids: tuple[str, ...]
    parent_image_ids: tuple[str, ...] = ()
    media_id: str | None = None
    artifact: ArtifactRef | None = None
    overlap_with_pool_images: FusionPoolOverlapEvidence | None = None

    def __post_init__(self) -> None:
        """Validate image identity, lineage, and payload reference shape."""

        validate_path_segment(self.image_id, "image_id")
        if self.kind not in {"source", "generated"}:
            raise ValueError(f"unsupported image kind: {self.kind}")
        if not self.source_image_ids:
            raise ValueError("source_image_ids must not be empty")
        for source_image_id in self.source_image_ids:
            validate_path_segment(source_image_id, "source_image_id")
        if len(set(self.source_image_ids)) != len(self.source_image_ids):
            raise ValueError("source_image_ids must be unique")
        for parent_image_id in self.parent_image_ids:
            validate_path_segment(parent_image_id, "parent_image_id")
        if len(set(self.parent_image_ids)) != len(self.parent_image_ids):
            raise ValueError("parent_image_ids must be unique")

        if self.kind == "source":
            if self.parent_image_ids:
                raise ValueError("source image entries must not have parent_image_ids")
            if self.media_id is None:
                raise ValueError("source image entries require media_id")
            validate_path_segment(self.media_id, "media_id")
            if self.artifact is not None:
                raise ValueError("source image entries must not use artifact")
            if self.overlap_with_pool_images is not None:
                raise ValueError("source image entries must not use pool overlap")
        else:
            if len(self.parent_image_ids) < 2:
                raise ValueError("generated image entries require at least two parents")
            if self.artifact is None:
                raise ValueError("generated image entries require artifact")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        value: dict[str, object] = {
            "image_id": self.image_id,
            "kind": self.kind,
            "source_image_ids": list(self.source_image_ids),
            "parent_image_ids": list(self.parent_image_ids),
        }
        if self.media_id is not None:
            value["media_id"] = self.media_id
        if self.artifact is not None:
            value["artifact"] = self.artifact.to_dict()
        if self.overlap_with_pool_images is not None:
            value["overlap_with_pool_images"] = self.overlap_with_pool_images.to_dict()
        return value


@dataclass(frozen=True)
class VerifierComponent:
    """One structured verifier signal used for attribution and thresholding."""

    name: str
    signal_class: str
    passed: bool
    score: float | None = None
    threshold: float | None = None
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    uncertainty: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate component identity and freeze portable JSON payloads."""

        if not self.name:
            raise ValueError("verifier component name must not be empty")
        if not self.signal_class:
            raise ValueError("verifier component signal_class must not be empty")
        _validate_optional_finite(self.score, "verifier component score")
        _validate_optional_finite(self.threshold, "verifier component threshold")
        diagnostics = normalize_json(self.diagnostics)
        if not isinstance(diagnostics, Mapping):
            raise TypeError("verifier component diagnostics must be a JSON object")
        uncertainty = normalize_json(self.uncertainty)
        if not isinstance(uncertainty, Mapping):
            raise TypeError("verifier component uncertainty must be a JSON object")
        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "uncertainty", uncertainty)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        value: dict[str, object] = {
            "name": self.name,
            "signal_class": self.signal_class,
            "passed": self.passed,
            "diagnostics": normalize_json(self.diagnostics),
            "uncertainty": normalize_json(self.uncertainty),
        }
        if self.score is not None:
            value["score"] = self.score
        if self.threshold is not None:
            value["threshold"] = self.threshold
        return value


@dataclass(frozen=True)
class VerifierSummary:
    """Compact summary of one verifier component for a generation attempt."""

    verifier_name: str
    passed: bool
    metrics: Mapping[str, object] = field(default_factory=dict)
    artifact: ArtifactRef | None = None
    components: tuple[VerifierComponent, ...] = ()
    pool_overlap: FusionPoolOverlapEvidence | None = None

    def __post_init__(self) -> None:
        """Validate verifier identity and freeze metric metadata."""

        if not self.verifier_name:
            raise ValueError("verifier_name must not be empty")
        metrics = normalize_json(self.metrics)
        if not isinstance(metrics, Mapping):
            raise TypeError("verifier metrics must be a JSON object")
        if self.pool_overlap is not None and not self.passed:
            raise ValueError("failed verifier summaries must not expose pool overlap")
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "components", tuple(self.components))

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        value: dict[str, object] = {
            "verifier_name": self.verifier_name,
            "passed": self.passed,
            "metrics": normalize_json(self.metrics),
            "components": [component.to_dict() for component in self.components],
        }
        if self.artifact is not None:
            value["artifact"] = self.artifact.to_dict()
        if self.pool_overlap is not None:
            value["pool_overlap"] = self.pool_overlap.to_dict()
        return value


@dataclass(frozen=True)
class GenerationAttempt:
    """One generated helper candidate and its verifier outcome."""

    attempt_id: str
    selected_image_ids: tuple[str, ...]
    key_objects: tuple[PlannerKeyObject, ...]
    status: AttemptStatus
    generated_image: ArtifactRef
    verifier_summaries: tuple[VerifierSummary, ...]
    guide_artifacts: GeometryGuideArtifacts | None
    reason: str | None = None

    def __post_init__(self) -> None:
        """Validate selected images and terminal attempt status."""

        validate_path_segment(self.attempt_id, "attempt_id")
        if len(self.selected_image_ids) < 2:
            raise ValueError("generation attempts require at least two selected images")
        for image_id in self.selected_image_ids:
            validate_path_segment(image_id, "selected_image_id")
        validate_key_object_coverage(self.key_objects, self.selected_image_ids)
        if self.guide_artifacts is not None and len(
            self.guide_artifacts.annotated_selected_images
        ) != len(self.selected_image_ids):
            raise ValueError(
                "annotated selected images must align with selected_image_ids"
            )
        if self.status not in {"accepted", "rejected", "abstained"}:
            raise ValueError(f"unsupported attempt status: {self.status}")
        if self.status != "accepted" and not self.reason:
            raise ValueError("non-accepted attempts require a reason")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        value: dict[str, object] = {
            "attempt_id": self.attempt_id,
            "selected_image_ids": list(self.selected_image_ids),
            "key_objects": [key_object.to_dict() for key_object in self.key_objects],
            "status": self.status,
            "generated_image": self.generated_image.to_dict(),
            "verifier_summaries": [
                verifier.to_dict() for verifier in self.verifier_summaries
            ],
        }
        if self.guide_artifacts is not None:
            value.update(self.guide_artifacts.to_dict())
        if self.reason is not None:
            value["reason"] = self.reason
        return value


@dataclass(frozen=True)
class VisualTrajectoryState:
    """Final per-record state emitted by the Combine-BEV visual loop."""

    status: TrajectoryStatus
    image_pool: tuple[ImagePoolEntry, ...]
    attempts: tuple[GenerationAttempt, ...]
    stop_reason: str
    failure: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate trajectory status and image-pool identity."""

        if self.status not in {"accepted", "abstained", "stopped"}:
            raise ValueError(f"unsupported trajectory status: {self.status}")
        if not self.stop_reason:
            raise ValueError("stop_reason must not be empty")
        image_ids = [entry.image_id for entry in self.image_pool]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("image_pool image_id values must be unique")
        failure = freeze_json(self.failure)
        if not isinstance(failure, Mapping):
            raise TypeError("failure must be a JSON object")
        object.__setattr__(self, "failure", failure)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        value: dict[str, object] = {
            "status": self.status,
            "image_pool": [entry.to_dict() for entry in self.image_pool],
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "stop_reason": self.stop_reason,
        }
        if self.failure:
            value["failure"] = normalize_json(self.failure)
        return value


def _validate_optional_finite(value: float | None, name: str) -> None:
    """Validate one optional numeric value."""

    if value is None:
        return
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite when provided")


def _three_significant_digits(value: float) -> float:
    """Round one portable evidence value to three significant digits."""

    return float(f"{float(value):.3g}")
