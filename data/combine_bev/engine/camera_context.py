"""Frozen source-camera context for hard-case Combine-BEV planning."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from data.target_view.contracts.config import TargetViewSceneEvidenceConfig
from data.target_view.contracts.evidence import TargetViewCoordinateFrame, Vector3
from data.target_view.engine.coordinate_frame import (
    build_target_view_coordinate_frame,
    world_to_planner_direction,
    world_to_planner_position,
)
from data.target_view.engine.reconstruction import (
    estimate_target_view_scene_scale,
    extract_source_camera_geometries,
    extract_target_view_scene_points,
)
from data.utils.json import normalize_json


CAMERA_CONTEXT_SCHEMA = "combine_bev/hard_case_camera_context/v1"


@dataclass(frozen=True)
class PlannerCameraPose:
    """One source camera in the frozen, scene-scale-normalized frame."""

    image_id: str
    position: Vector3
    forward: Vector3

    def __post_init__(self) -> None:
        """Validate finite coordinates and normalize the forward vector."""

        if not self.image_id:
            raise ValueError("image_id must not be empty")
        position = _finite_vector(self.position, "position")
        forward = np.asarray(_finite_vector(self.forward, "forward"), dtype=np.float64)
        norm = float(np.linalg.norm(forward))
        if norm <= 1e-8:
            raise ValueError("forward must not be zero")
        object.__setattr__(self, "position", position)
        object.__setattr__(
            self,
            "forward",
            tuple(float(value / norm) for value in forward),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the compact planner-facing camera representation."""

        return {
            "image_id": self.image_id,
            "position_xyz": _xyz_dict(self.position),
            "forward_xyz": _xyz_dict(self.forward),
        }


@dataclass(frozen=True)
class FrozenSourceCameraContext:
    """Source-only scene frame persisted between the VGGT and planning transforms."""

    coordinate_frame: TargetViewCoordinateFrame
    source_cameras: tuple[PlannerCameraPose, ...]
    point_filter_summary: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate ordered cameras and portable filter metadata."""

        if len(self.source_cameras) < 2:
            raise ValueError("source camera context requires at least two cameras")
        camera_ids = tuple(camera.image_id for camera in self.source_cameras)
        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("source camera IDs must be unique")
        normalized = normalize_json(self.point_filter_summary)
        if not isinstance(normalized, Mapping):
            raise TypeError("point_filter_summary must be a JSON object")
        object.__setattr__(self, "point_filter_summary", normalized)

    @property
    def source_image_ids(self) -> tuple[str, ...]:
        """Return source IDs in reconstruction order."""

        return tuple(camera.image_id for camera in self.source_cameras)

    def to_dict(self) -> dict[str, object]:
        """Return the portable evidence payload shown to the hard-case planner."""

        return {
            "schema_version": CAMERA_CONTEXT_SCHEMA,
            "scene": {
                "coordinate_frame_id": self.coordinate_frame.frame_id,
                "reference_policy": "frozen_initial_original_image_vggt_reconstruction",
                "scene_scale": _rounded(self.coordinate_frame.scene_scale),
                "scene_scale_definition": (
                    "P5-P95 bounding-box diagonal of the filtered initial point cloud"
                ),
                "scene_scale_units": "VGGT world units, valid only inside this record",
                "position_units": "scene_scale_normalized",
                "axis_semantics": {
                    "+Y": "world_down",
                    "-Y": "world_up",
                    "X_Z": "horizontal_plane",
                },
            },
            "images": [camera.to_dict() for camera in self.source_cameras],
            "point_filter_summary": normalize_json(self.point_filter_summary),
        }


def build_frozen_source_camera_context(
    reconstruction: object,
    *,
    source_image_ids: Sequence[str],
    config: TargetViewSceneEvidenceConfig | None = None,
) -> FrozenSourceCameraContext:
    """Derive one frozen planner frame from the initial source-only VGGT run."""

    image_ids = _image_ids(source_image_ids)
    evidence_config = config or TargetViewSceneEvidenceConfig()
    scene_points, _, _, point_summary = extract_target_view_scene_points(
        reconstruction,
        config=evidence_config,
    )
    scene_scale = estimate_target_view_scene_scale(scene_points)
    source_cameras = extract_source_camera_geometries(
        reconstruction,
        source_image_ids=image_ids,
    )
    frame = build_target_view_coordinate_frame(
        scene_points=scene_points,
        source_cameras=source_cameras,
        scene_scale=scene_scale,
        reconstruction_id=_reference_id(
            reconstruction,
            image_ids=image_ids,
            scene_scale=scene_scale,
        ),
    )
    cameras = tuple(
        PlannerCameraPose(
            image_id=camera.source_image_id,
            position=world_to_planner_position(camera.center, frame),
            forward=world_to_planner_direction(camera.forward, frame),
        )
        for camera in source_cameras
    )
    return FrozenSourceCameraContext(
        coordinate_frame=frame,
        source_cameras=cameras,
        point_filter_summary=point_summary,
    )


def validate_camera_context_payload(
    payload: Mapping[str, object],
    *,
    source_image_ids: Sequence[str],
) -> dict[str, object]:
    """Validate and normalize persisted camera context before a VLM request."""

    normalized = normalize_json(payload)
    if not isinstance(normalized, Mapping):
        raise TypeError("camera context must be a JSON object")
    if normalized.get("schema_version") != CAMERA_CONTEXT_SCHEMA:
        raise ValueError(f"camera context schema must be {CAMERA_CONTEXT_SCHEMA}")
    scene = normalized.get("scene")
    images = normalized.get("images")
    if not isinstance(scene, Mapping):
        raise TypeError("camera context scene must be a JSON object")
    if not isinstance(images, Sequence) or isinstance(images, str | bytes | bytearray):
        raise TypeError("camera context images must be a JSON array")
    expected_ids = _image_ids(source_image_ids)
    actual_ids: list[str] = []
    for index, item in enumerate(images):
        if not isinstance(item, Mapping):
            raise TypeError(f"camera context images[{index}] must be a JSON object")
        image_id = str(item.get("image_id", "")).strip()
        if not image_id:
            raise ValueError(f"camera context images[{index}].image_id is required")
        actual_ids.append(image_id)
        _xyz_vector(item.get("position_xyz"), "position_xyz", require_nonzero=False)
        _xyz_vector(item.get("forward_xyz"), "forward_xyz", require_nonzero=True)
    if tuple(actual_ids) != expected_ids:
        raise ValueError("camera context image order must match source image order")
    scene_scale = scene.get("scene_scale")
    if isinstance(scene_scale, bool) or not isinstance(scene_scale, int | float):
        raise TypeError("camera context scene_scale must be numeric")
    if not math.isfinite(float(scene_scale)) or float(scene_scale) <= 0.0:
        raise ValueError("camera context scene_scale must be finite and positive")
    return dict(normalized)


def _reference_id(
    reconstruction: object,
    *,
    image_ids: Sequence[str],
    scene_scale: float,
) -> str:
    """Build a stable identity without hashing dense point maps."""

    extrinsic = getattr(reconstruction, "extrinsic", None)
    if extrinsic is None:
        raise ValueError("VGGT reconstruction requires extrinsic cameras")
    digest = hashlib.sha256()
    digest.update("\0".join(image_ids).encode("utf-8"))
    digest.update(np.ascontiguousarray(_as_numpy(extrinsic)).tobytes())
    digest.update(np.float64(scene_scale).tobytes())
    return f"combine-bev-camera-reference-{digest.hexdigest()[:24]}"


def _image_ids(values: Sequence[str]) -> tuple[str, ...]:
    """Normalize one ordered source-image ID sequence."""

    image_ids = tuple(str(value).strip() for value in values)
    if len(image_ids) < 2 or any(not image_id for image_id in image_ids):
        raise ValueError("source_image_ids must contain at least two non-empty IDs")
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("source_image_ids must be unique")
    return image_ids


def _finite_vector(value: Sequence[float], name: str) -> Vector3:
    """Normalize one finite three-vector."""

    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite three-vector")
    return tuple(float(item) for item in array)


def _xyz_vector(value: object, name: str, *, require_nonzero: bool) -> Vector3:
    """Read one named xyz mapping from persisted JSON."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    vector = _finite_vector(
        (value.get("x"), value.get("y"), value.get("z")),
        name,
    )
    if require_nonzero and float(np.linalg.norm(vector)) <= 1e-8:
        raise ValueError(f"{name} must not be zero")
    return vector


def _xyz_dict(vector: Sequence[float]) -> dict[str, float]:
    """Return one rounded named-coordinate mapping."""

    x, y, z = vector
    return {"x": _rounded(x), "y": _rounded(y), "z": _rounded(z)}


def _rounded(value: float) -> float:
    """Bound prompt noise while preserving camera geometry precision."""

    return round(float(value), 6)


def _as_numpy(value: object) -> np.ndarray:
    """Convert tensor-like camera arrays to CPU NumPy."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16":
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)
