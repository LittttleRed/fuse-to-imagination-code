"""Dense reconstruction extraction and persistence for target-view scenes."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from data.pipeline.record import ProcessedRecord
from data.target_view.contracts.config import TargetViewSceneEvidenceConfig
from data.target_view.contracts.evidence import Matrix3, Vector3
from data.target_view.engine.coordinate_frame import SourceCameraGeometry
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifact_store import (
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    ScopedArtifactStore,
)
from data.utils.async_cpu import native_cpu_workers
from data.utils.artifacts import ArtifactRef
from data.utils.json import canonical_json_bytes, normalize_json


class TargetViewSceneReconstruction(Protocol):
    """Structural dense result required throughout target-view planning."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: object


class TargetViewSceneReconstructor(Protocol):
    """Minimal serialized local reconstruction capability."""

    name: str

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> TargetViewSceneReconstruction:
        """Reconstruct one ordered source-plus-helper image sequence."""


def extract_target_view_scene_points(
    reconstruction: TargetViewSceneReconstruction,
    *,
    config: TargetViewSceneEvidenceConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Apply Stage7 confidence, background, and kNN density filters."""

    points = as_numpy_array(reconstruction.world_points, dtype=np.float32).reshape(
        -1, 3
    )
    confidence = as_numpy_array(
        reconstruction.world_points_conf,
        dtype=np.float32,
    ).reshape(-1)
    colors = _image_tensor_colors(reconstruction.image_tensor).reshape(-1, 3)
    if points.shape[0] != confidence.shape[0] or points.shape[0] != colors.shape[0]:
        raise ValueError(
            "reconstruction points, confidence, and images must share pixel count"
        )
    finite_valid = (
        np.isfinite(points).all(axis=1) & np.isfinite(confidence) & (confidence > 1e-5)
    )
    confidence_threshold = (
        float(np.percentile(confidence[finite_valid], config.confidence_percentile))
        if np.any(finite_valid) and config.confidence_percentile > 0.0
        else 0.0
    )
    keep = finite_valid & (confidence >= confidence_threshold)
    keep &= colors.sum(axis=1) >= 16
    keep &= ~((colors > 240).all(axis=1))
    points = points[keep]
    colors = colors[keep]
    confidence = confidence[keep]
    pre_density_count = int(points.shape[0])
    points, colors, confidence = _density_filter(
        points,
        colors,
        confidence,
        keep_ratio=config.density_keep_ratio,
        knn_k=config.density_knn_k,
    )
    summary = {
        "confidence_validity_threshold": 1e-5,
        "confidence_percentile": config.confidence_percentile,
        "confidence_percentile_threshold": confidence_threshold,
        "black_background_sum_threshold": 16,
        "white_background_channel_threshold": 240,
        "pre_density_point_count": pre_density_count,
        "density_keep_ratio": config.density_keep_ratio,
        "density_knn_k": config.density_knn_k,
        "count": int(confidence.shape[0]),
        "mean": float(np.mean(confidence)) if confidence.size else 0.0,
        "p95": float(np.percentile(confidence, 95.0)) if confidence.size else 0.0,
    }
    return points, colors, confidence, summary


def extract_source_camera_geometries(
    reconstruction: TargetViewSceneReconstruction,
    *,
    source_image_ids: Sequence[str],
) -> tuple[SourceCameraGeometry, ...]:
    """Extract source-only cameras while retaining reconstruction view indices."""

    extrinsic = as_numpy_array(reconstruction.extrinsic, dtype=np.float64)
    intrinsic = as_numpy_array(reconstruction.intrinsic, dtype=np.float64)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float64)
    if extrinsic.ndim != 3 or extrinsic.shape[1:] != (4, 4):
        raise ValueError("reconstruction extrinsic must have shape [views, 4, 4]")
    if intrinsic.ndim != 3 or intrinsic.shape[1:] != (3, 3):
        raise ValueError("reconstruction intrinsic must have shape [views, 3, 3]")
    if extrinsic.shape[0] < len(source_image_ids):
        raise ValueError(
            "reconstruction camera count is smaller than source image count"
        )
    cameras: list[SourceCameraGeometry] = []
    for view_index, image_id in enumerate(source_image_ids):
        pose = np.linalg.inv(extrinsic[view_index])
        view_confidence = confidence[view_index].reshape(-1)
        finite_confidence = view_confidence[
            np.isfinite(view_confidence) & (view_confidence > 1e-5)
        ]
        cameras.append(
            SourceCameraGeometry(
                source_image_id=image_id,
                source_view_index=view_index,
                center=_vector_tuple(pose[:3, 3]),
                forward=_unit_vector_tuple(pose[:3, 2], (0.0, 0.0, 1.0)),
                x_right=_unit_vector_tuple(pose[:3, 0], (1.0, 0.0, 0.0)),
                y_down=_unit_vector_tuple(pose[:3, 1], (0.0, 1.0, 0.0)),
                intrinsic=_matrix_tuple(intrinsic[view_index]),
                world_confidence_mean=(
                    float(np.mean(finite_confidence)) if finite_confidence.size else 0.0
                ),
                world_confidence_p95=(
                    float(np.percentile(finite_confidence, 95.0))
                    if finite_confidence.size
                    else 0.0
                ),
            )
        )
    return tuple(cameras)


def estimate_target_view_scene_scale(points: np.ndarray) -> float:
    """Return the Stage7 robust P5-P95 bounding-box diagonal."""

    point_array = np.asarray(points, dtype=np.float32)
    if point_array.ndim != 2 or point_array.shape[1] != 3 or not point_array.size:
        raise ValueError("scene scale requires non-empty [points, 3] geometry")
    lower = np.percentile(point_array, 5.0, axis=0)
    upper = np.percentile(point_array, 95.0, axis=0)
    return max(float(np.linalg.norm(upper - lower)), 1e-6)


def validate_target_view_reconstruction(
    reconstruction: TargetViewSceneReconstruction,
    *,
    expected_view_count: int,
) -> None:
    """Require all view-indexed reconstruction outputs to match scene inputs."""

    arrays = {
        "world_points": as_numpy_array(reconstruction.world_points),
        "world_points_conf": as_numpy_array(reconstruction.world_points_conf),
        "extrinsic": as_numpy_array(reconstruction.extrinsic),
        "intrinsic": as_numpy_array(reconstruction.intrinsic),
        "image_tensor": as_numpy_array(reconstruction.image_tensor),
        "depth": as_numpy_array(reconstruction.depth),
        "depth_conf": as_numpy_array(reconstruction.depth_conf),
    }
    for name, value in arrays.items():
        array = value
        if array.ndim == 0 or array.shape[0] != expected_view_count:
            raise ValueError(f"reconstruction {name} view count does not match inputs")
    if not isinstance(reconstruction.transform_info, Sequence):
        raise TypeError("reconstruction transform_info must be an array")
    if len(reconstruction.transform_info) != expected_view_count:
        raise ValueError(
            "reconstruction transform_info view count does not match inputs"
        )


def export_target_view_reconstruction_bundle(
    *,
    artifact_store: ScopedArtifactStore,
    record: ProcessedRecord,
    scene_images: Sequence[TargetViewSceneImage],
    reconstruction: TargetViewSceneReconstruction,
    component_name: str,
    component_version: str,
) -> tuple[ArtifactRef, ArtifactRef]:
    """Persist one durable receipt and one transient runtime reconstruction."""

    bundle_name = "target-scene-reconstruction"
    metadata = {
        "component": component_name,
        "version": component_version,
        "record_id": record.record_id,
    }
    arrays = {
        "world_points": as_numpy_array(reconstruction.world_points),
        "world_points_conf": as_numpy_array(reconstruction.world_points_conf),
        "extrinsic": as_numpy_array(reconstruction.extrinsic),
        "intrinsic": as_numpy_array(reconstruction.intrinsic),
        "image_tensor": as_numpy_array(reconstruction.image_tensor),
        "depth": as_numpy_array(reconstruction.depth),
        "depth_conf": as_numpy_array(reconstruction.depth_conf),
    }
    array_descriptors: dict[str, object] = {}
    for name, value in arrays.items():
        array = value
        array_descriptors[name] = {
            "sha256": _array_sha256(array),
            "nbytes": int(array.nbytes),
            "shape": [int(dimension) for dimension in array.shape],
            "dtype": str(array.dtype),
        }
    transform_info = normalize_json(reconstruction.transform_info)
    pointcloud_view_indices = target_view_pointcloud_view_indices(scene_images)
    manifest = {
        "schema_version": "target_view/reconstruction_receipt/v3",
        "record_id": record.record_id,
        "materialization": "omitted_recomputable",
        "pointcloud_source_policy": (
            "all_accepted_bev_helpers_plus_sources_not_covered_by_helpers"
        ),
        "pointcloud_view_indices": list(pointcloud_view_indices),
        "pointcloud_image_order": [
            scene_images[index].image_id for index in pointcloud_view_indices
        ],
        "image_order": [image.image_id for image in scene_images],
        "num_source_views": sum(image.kind == "source" for image in scene_images),
        "num_accepted_bev_helper_views": sum(
            image.kind == "accepted_bev_helper" for image in scene_images
        ),
        "inputs": [image.to_provenance() for image in scene_images],
        "arrays": array_descriptors,
        "transform_info": transform_info,
    }
    receipt_artifact = artifact_store.put_json(
        f"{bundle_name}-receipt",
        manifest,
        artifact_type=(
            "application/vnd.unified-spatial-reasoning."
            "target-reconstruction-receipt+json"
        ),
        metadata=metadata,
    )
    files: dict[str, object] = {}
    for name, value in arrays.items():
        array = value
        artifact = artifact_store.put_bundle_file(
            bundle_name,
            f"{name}.npy",
            _npy_bytes(array),
            artifact_type="application/x-npy",
            metadata=metadata,
            retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
        )
        files[name] = {
            "path": f"{name}.npy",
            "artifact": artifact.to_dict(),
            "shape": [int(dimension) for dimension in array.shape],
            "dtype": str(array.dtype),
        }
    transform_artifact = artifact_store.put_bundle_file(
        bundle_name,
        "transform-info.json",
        canonical_json_bytes(transform_info),
        artifact_type="application/json",
        metadata=metadata,
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )
    files["transform_info"] = {
        "path": "transform-info.json",
        "artifact": transform_artifact.to_dict(),
    }
    runtime_manifest = {
        "schema_version": "target_view/reconstruction_bundle/v3",
        "record_id": record.record_id,
        "pointcloud_source_policy": manifest["pointcloud_source_policy"],
        "pointcloud_view_indices": manifest["pointcloud_view_indices"],
        "pointcloud_image_order": manifest["pointcloud_image_order"],
        "image_order": manifest["image_order"],
        "num_source_views": manifest["num_source_views"],
        "num_accepted_bev_helper_views": manifest["num_accepted_bev_helper_views"],
        "inputs": manifest["inputs"],
        "files": files,
    }
    bundle_manifest_artifact = artifact_store.put_bundle_file(
        bundle_name,
        "manifest.json",
        canonical_json_bytes(runtime_manifest),
        artifact_type=(
            "application/vnd.unified-spatial-reasoning."
            "target-reconstruction-bundle+json"
        ),
        metadata=metadata,
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )
    return receipt_artifact, bundle_manifest_artifact


def target_view_pointcloud_view_indices(
    scene_images: Sequence[TargetViewSceneImage],
) -> tuple[int, ...]:
    """Select helper views plus source views not represented by any helper."""

    if not scene_images:
        raise ValueError("point-cloud view selection requires scene images")
    helper_indices = tuple(
        index
        for index, image in enumerate(scene_images)
        if image.kind == "accepted_bev_helper"
    )
    helper_covered_sources = {
        source_image_id
        for index in helper_indices
        for source_image_id in scene_images[index].covered_source_image_ids
    }
    uncovered_source_indices = tuple(
        index
        for index, image in enumerate(scene_images)
        if image.kind == "source" and image.image_id not in helper_covered_sources
    )
    selected = (*helper_indices, *uncovered_source_indices)
    if not selected:
        raise ValueError("point-cloud view selection produced no views")
    return selected


def as_numpy_array(value: object, dtype: object | None = None) -> np.ndarray:
    """Detach tensor-like values as CPU NumPy arrays."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16":
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _density_filter(
    points: np.ndarray,
    colors: np.ndarray,
    confidence: np.ndarray,
    *,
    keep_ratio: float,
    knn_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the densest Stage7 point fraction by local kNN distance."""

    if points.shape[0] <= 1:
        return points, colors, confidence
    keep_count = max(1, int(math.ceil(points.shape[0] * keep_ratio)))
    if keep_count >= points.shape[0]:
        return points, colors, confidence
    k = min(max(2, knn_k + 1), points.shape[0])
    tree = cKDTree(points)
    try:
        distances, _ = tree.query(points, k=k, workers=native_cpu_workers())
    except TypeError:
        distances, _ = tree.query(points, k=k)
    local_distance = distances[:, 1] if k == 2 else np.mean(distances[:, 1:], axis=1)
    keep_indices = np.argpartition(local_distance, keep_count - 1)[:keep_count]
    return points[keep_indices], colors[keep_indices], confidence[keep_indices]


def _image_tensor_colors(image_tensor: object) -> np.ndarray:
    """Convert reconstruction input images to clipped uint8 RGB arrays."""

    images = as_numpy_array(image_tensor)
    if images.ndim != 4:
        raise ValueError("reconstruction image_tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    elif images.shape[-1] != 3:
        raise ValueError("reconstruction image_tensor must contain RGB channels")
    return (images * 255.0).clip(0.0, 255.0).astype(np.uint8)


def _array_sha256(value: np.ndarray) -> str:
    """Hash one array's canonical C-order bytes without an encoded copy."""

    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def _npy_bytes(value: np.ndarray) -> bytes:
    """Encode one array as a portable non-pickled NPY payload."""

    stream = BytesIO()
    np.save(stream, value, allow_pickle=False)
    return stream.getvalue()


def _vector_tuple(value: object) -> Vector3:
    """Return one finite plain three-vector."""

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("vector must contain three finite values")
    return float(vector[0]), float(vector[1]), float(vector[2])


def _unit_vector_tuple(value: object, fallback: Vector3) -> Vector3:
    """Normalize one vector with a deterministic camera-axis fallback."""

    vector = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        vector = np.asarray(fallback, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
    return _vector_tuple(vector / norm)


def _matrix_tuple(value: object) -> Matrix3:
    """Return one finite 3x3 plain matrix."""

    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsic must be a finite 3x3 matrix")
    return (
        _vector_tuple(matrix[0]),
        _vector_tuple(matrix[1]),
        _vector_tuple(matrix[2]),
    )
