"""Estimated VGGT evidence schemas for Combine-BEV transforms."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


OverlapStatus = Literal[
    "kept",
    "kept_top_rank_fallback",
    "filtered_low_overlap",
]
OverlapRetentionReason = Literal[
    "retain_all_small_view_set",
    "above_overlap_threshold",
    "top_rank_fallback",
    "below_overlap_threshold",
]
ESTIMATED_EVIDENCE_SCHEMA = "combine_bev/estimated_evidence/v3"
GLOBAL_GEOMETRY_VIEW_ROLE = "global_3d_geometry_reference_only"


@dataclass(frozen=True)
class VGGTViewEvidence:
    """Per-source-image point-cloud summary from a VGGT reconstruction."""

    image_id: str
    view_index: int
    num_points: int
    conf_threshold: float
    confidence_summary: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate view identity and numeric summaries."""

        validate_path_segment(self.image_id, "image_id")
        if self.view_index < 0:
            raise ValueError("view_index must be non-negative")
        if self.num_points < 0:
            raise ValueError("num_points must be non-negative")
        _validate_finite_non_negative(self.conf_threshold, "conf_threshold")
        confidence_summary = freeze_json(self.confidence_summary)
        if not isinstance(confidence_summary, Mapping):
            raise TypeError("confidence_summary must be a JSON object")
        object.__setattr__(self, "confidence_summary", confidence_summary)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "image_id": self.image_id,
            "view_index": self.view_index,
            "num_points": self.num_points,
            "conf_threshold": self.conf_threshold,
            "confidence_summary": normalize_json(self.confidence_summary),
        }


@dataclass(frozen=True)
class VGGTOverlapPair:
    """Pairwise 3D overlap estimate between two source images."""

    image_ids: tuple[str, str]
    score: float
    left_overlap_rate: float
    right_overlap_rate: float
    distance_threshold: float
    rank: int
    status: OverlapStatus = "kept"
    retention_reason: OverlapRetentionReason = "above_overlap_threshold"

    def __post_init__(self) -> None:
        """Validate pair identity, score range, and rank."""

        if len(self.image_ids) != 2:
            raise ValueError("image_ids must contain exactly two ids")
        left_id, right_id = self.image_ids
        validate_path_segment(left_id, "left_image_id")
        validate_path_segment(right_id, "right_image_id")
        if left_id == right_id:
            raise ValueError("overlap pair image ids must be distinct")
        _validate_probability(self.score, "score")
        _validate_probability(self.left_overlap_rate, "left_overlap_rate")
        _validate_probability(self.right_overlap_rate, "right_overlap_rate")
        _validate_finite_positive(self.distance_threshold, "distance_threshold")
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        if self.status not in {
            "kept",
            "kept_top_rank_fallback",
            "filtered_low_overlap",
        }:
            raise ValueError(f"unsupported overlap status: {self.status}")
        expected_statuses = {
            "retain_all_small_view_set": "kept",
            "above_overlap_threshold": "kept",
            "top_rank_fallback": "kept_top_rank_fallback",
            "below_overlap_threshold": "filtered_low_overlap",
        }
        expected_status = expected_statuses.get(self.retention_reason)
        if expected_status is None:
            raise ValueError(
                f"unsupported overlap retention reason: {self.retention_reason}"
            )
        if self.status != expected_status:
            raise ValueError(
                "overlap status does not match retention reason: "
                f"{self.status} != {self.retention_reason}"
            )

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "image_ids": list(self.image_ids),
            "rank": self.rank,
            "score": self.score,
            "status": self.status,
            "retention_reason": self.retention_reason,
            "metrics": {
                "left_overlap_rate": self.left_overlap_rate,
                "right_overlap_rate": self.right_overlap_rate,
                "distance_threshold": self.distance_threshold,
            },
        }


@dataclass(frozen=True)
class VGGTGlobalGeometryView:
    """One non-selectable global point-cloud view attached to the planner."""

    view_id: str
    source_image_ids: tuple[str, ...]
    center: tuple[float, float, float]
    forward: tuple[float, float, float]
    y_down: tuple[float, float, float]
    artifact: ArtifactRef

    def __post_init__(self) -> None:
        """Validate virtual-camera provenance and image artifact identity."""

        validate_path_segment(self.view_id, "view_id")
        if not self.source_image_ids:
            raise ValueError("global geometry view requires source_image_ids")
        if len(self.source_image_ids) != len(set(self.source_image_ids)):
            raise ValueError("global geometry view source_image_ids must be unique")
        for image_id in self.source_image_ids:
            validate_path_segment(image_id, "source_image_id")
        _validate_vector3(self.center, "center", require_nonzero=False)
        _validate_vector3(self.forward, "forward", require_nonzero=True)
        _validate_vector3(self.y_down, "y_down", require_nonzero=True)
        if self.artifact.artifact_type != "image/png":
            raise ValueError("global geometry view artifact must be image/png")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "view_id": self.view_id,
            "source_image_ids": list(self.source_image_ids),
            "role": GLOBAL_GEOMETRY_VIEW_ROLE,
            "virtual_camera": {
                "center": list(self.center),
                "forward": list(self.forward),
                "y_down": list(self.y_down),
            },
            "artifact": self.artifact.to_dict(),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> VGGTGlobalGeometryView:
        """Parse one global geometry view from estimated-evidence metadata."""

        role = payload.get("role")
        if role != GLOBAL_GEOMETRY_VIEW_ROLE:
            raise ValueError(
                f"global geometry view role must be {GLOBAL_GEOMETRY_VIEW_ROLE}"
            )
        source_image_ids = _string_tuple(
            payload.get("source_image_ids"), "source_image_ids"
        )
        virtual_camera = payload.get("virtual_camera")
        if not isinstance(virtual_camera, Mapping):
            raise TypeError("global geometry view virtual_camera must be a JSON object")
        artifact = payload.get("artifact")
        if not isinstance(artifact, Mapping):
            raise TypeError("global geometry view artifact must be a JSON object")
        return cls(
            view_id=_required_string(payload, "view_id"),
            source_image_ids=source_image_ids,
            center=_vector3(virtual_camera.get("center"), "center"),
            forward=_vector3(virtual_camera.get("forward"), "forward"),
            y_down=_vector3(virtual_camera.get("y_down"), "y_down"),
            artifact=ArtifactRef.from_mapping(artifact),
        )


@dataclass(frozen=True)
class VGGTEstimatedEvidence:
    """Frozen VGGT evidence consumed by the BEV trajectory planner."""

    reconstruction_bundle: ArtifactRef
    scene_scale: float
    views: tuple[VGGTViewEvidence, ...]
    overlap_pairs: tuple[VGGTOverlapPair, ...]
    global_geometry_views: tuple[VGGTGlobalGeometryView, ...]
    camera_context: Mapping[str, object] = field(default_factory=dict)
    method: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate reconstruction evidence and freeze method metadata."""

        _validate_finite_positive(self.scene_scale, "scene_scale")
        if len(self.views) < 2:
            raise ValueError("VGGT evidence requires at least two views")
        view_ids = [view.image_id for view in self.views]
        if len(view_ids) != len(set(view_ids)):
            raise ValueError("view image ids must be unique")
        available_ids = set(view_ids)
        for pair in self.overlap_pairs:
            missing = set(pair.image_ids) - available_ids
            if missing:
                raise ValueError(
                    f"overlap pair references unknown image ids: {sorted(missing)}"
                )
        if len(self.global_geometry_views) > 3:
            raise ValueError("global_geometry_views must contain at most three views")
        geometry_view_ids = [view.view_id for view in self.global_geometry_views]
        if len(geometry_view_ids) != len(set(geometry_view_ids)):
            raise ValueError("global geometry view ids must be unique")
        if set(geometry_view_ids) & available_ids:
            raise ValueError(
                "global geometry view ids must not be selectable image ids"
            )
        artifact_uris = [view.artifact.uri for view in self.global_geometry_views]
        if len(artifact_uris) != len(set(artifact_uris)):
            raise ValueError("global geometry view artifacts must be unique")
        covered_source_ids = [
            image_id
            for geometry_view in self.global_geometry_views
            for image_id in geometry_view.source_image_ids
        ]
        if len(covered_source_ids) != len(set(covered_source_ids)):
            raise ValueError("global geometry views must not repeat source image ids")
        if self.global_geometry_views and set(covered_source_ids) != available_ids:
            raise ValueError(
                "global geometry views must partition all evidence source image ids"
            )
        camera_context = freeze_json(self.camera_context)
        if not isinstance(camera_context, Mapping):
            raise TypeError("camera_context must be a JSON object")
        method = freeze_json(self.method)
        if not isinstance(method, Mapping):
            raise TypeError("method must be a JSON object")
        object.__setattr__(self, "camera_context", camera_context)
        object.__setattr__(self, "method", method)

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "schema_version": ESTIMATED_EVIDENCE_SCHEMA,
            "reconstruction_bundle": self.reconstruction_bundle.to_dict(),
            "scene_scale": self.scene_scale,
            "views": [view.to_dict() for view in self.views],
            "overlap_pairs": [pair.to_dict() for pair in self.overlap_pairs],
            "global_geometry_views": [
                view.to_dict() for view in self.global_geometry_views
            ],
            "camera_context": normalize_json(self.camera_context),
            "method": normalize_json(self.method),
        }


def _validate_probability(value: float, name: str) -> None:
    """Validate one finite inclusive probability value."""

    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    if float(value) < 0.0 or float(value) > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


def _validate_finite_positive(value: float, name: str) -> None:
    """Validate one finite strictly positive numeric value."""

    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be positive")


def _validate_finite_non_negative(value: float, name: str) -> None:
    """Validate one finite non-negative numeric value."""

    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    if float(value) < 0.0:
        raise ValueError(f"{name} must be non-negative")


def _validate_vector3(
    value: Sequence[float],
    name: str,
    *,
    require_nonzero: bool,
) -> None:
    """Validate one finite three-dimensional vector."""

    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    numeric = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in numeric):
        raise ValueError(f"{name} values must be finite")
    if require_nonzero and not any(abs(item) > 1e-8 for item in numeric):
        raise ValueError(f"{name} must be non-zero")


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string field."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"global geometry view requires non-empty {key}")
    return value


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    """Parse one JSON string array as a tuple."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{name} must be a JSON array")
    parsed = tuple(value)
    if not all(isinstance(item, str) and item for item in parsed):
        raise ValueError(f"{name} must contain non-empty strings")
    return tuple(str(item) for item in parsed)


def _vector3(value: object, name: str) -> tuple[float, float, float]:
    """Parse one JSON numeric vector with exactly three values."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{name} must be a JSON array")
    parsed = tuple(value)
    if len(parsed) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    if not all(isinstance(item, int | float) for item in parsed):
        raise TypeError(f"{name} must contain numeric values")
    return (float(parsed[0]), float(parsed[1]), float(parsed[2]))
