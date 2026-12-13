"""Recursive virtual-camera resolution for multi-round Combine-BEV fusion."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from data.combine_bev.contracts.state import ImagePoolEntry
from data.combine_bev.engine.vggt_utils import as_numpy_array


def resolve_recursive_camera_matrices(
    *,
    selected_image_ids: Sequence[str],
    image_pool: Sequence[ImagePoolEntry],
    ordered_pool_image_ids: Sequence[str],
    reconstruction: object,
) -> tuple[list[np.ndarray], list[dict[str, object]]]:
    """Resolve source cameras through recursive fusion-node parent averages."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    ordered_index_by_id = {
        image_id: index for index, image_id in enumerate(ordered_pool_image_ids)
    }
    visiting: set[str] = set()
    cache: dict[str, tuple[np.ndarray, dict[str, object]]] = {}

    def visit(image_id: str) -> tuple[np.ndarray, dict[str, object]]:
        """Resolve one pool node and retain its recursive lineage trace."""

        cached = cache.get(image_id)
        if cached is not None:
            return cached
        if image_id in visiting:
            raise RuntimeError(f"cycle detected in image lineage at {image_id}")
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise RuntimeError(f"image lineage references unknown image id: {image_id}")
        if entry.kind == "source":
            view_index = ordered_index_by_id.get(image_id)
            if view_index is None:
                raise RuntimeError(
                    f"source image is not present in the active pool: {image_id}"
                )
            result = (
                world_to_camera_matrix(
                    getattr(reconstruction, "extrinsic"),
                    view_index,
                ),
                {
                    "image_id": image_id,
                    "kind": "original",
                    "view_index": view_index,
                },
            )
            cache[image_id] = result
            return result
        if not entry.parent_image_ids:
            raise RuntimeError(f"generated image has no parent ids: {image_id}")

        visiting.add(image_id)
        try:
            parent_results = [visit(parent_id) for parent_id in entry.parent_image_ids]
        finally:
            visiting.remove(image_id)
        result = (
            average_world_to_camera([matrix for matrix, _ in parent_results]),
            {
                "image_id": image_id,
                "kind": "fusion",
                "parent_ids": list(entry.parent_image_ids),
                "parents": [trace for _, trace in parent_results],
            },
        )
        cache[image_id] = result
        return result

    selected_results = [visit(image_id) for image_id in selected_image_ids]
    return (
        [matrix for matrix, _ in selected_results],
        [trace for _, trace in selected_results],
    )


def world_to_camera_matrix(extrinsic: object, view_index: int) -> np.ndarray:
    """Return one homogeneous world-to-camera matrix from VGGT extrinsics."""

    matrices = as_numpy_array(extrinsic, dtype=np.float32)
    if matrices.ndim != 3 or matrices.shape[0] <= view_index:
        raise ValueError("extrinsic must have shape [views, 4, 4] or [views, 3, 4]")
    matrix = matrices[view_index]
    if matrix.shape == (4, 4):
        return matrix.astype(np.float32, copy=False)
    if matrix.shape == (3, 4):
        homogeneous = np.eye(4, dtype=np.float32)
        homogeneous[:3, :4] = matrix
        return homogeneous
    raise ValueError("extrinsic matrices must have shape [4, 4] or [3, 4]")


def average_world_to_camera(
    world_to_camera_mats: Sequence[np.ndarray],
) -> np.ndarray:
    """Average camera centers and directions in world coordinates."""

    if not world_to_camera_mats:
        raise ValueError("world_to_camera_mats must not be empty")

    camera_to_world_mats = [
        np.linalg.inv(np.asarray(matrix, dtype=np.float32)).astype(
            np.float32,
            copy=False,
        )
        for matrix in world_to_camera_mats
    ]
    centers = np.stack([matrix[:3, 3] for matrix in camera_to_world_mats], axis=0)
    forwards = np.stack([matrix[:3, 2] for matrix in camera_to_world_mats], axis=0)
    ups = np.stack([matrix[:3, 1] for matrix in camera_to_world_mats], axis=0)

    center = np.mean(centers, axis=0).astype(np.float32, copy=False)
    forward = _normalize_vector(
        np.sum(forwards, axis=0),
        fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    up_hint = _normalize_vector(
        np.sum(ups, axis=0),
        fallback=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    right = _normalize_vector(
        np.cross(up_hint, forward),
        fallback=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    up = _normalize_vector(
        np.cross(forward, right),
        fallback=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )

    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[:3, 0] = right
    camera_to_world[:3, 1] = up
    camera_to_world[:3, 2] = forward
    camera_to_world[:3, 3] = center
    return np.linalg.inv(camera_to_world).astype(np.float32, copy=False)


def matplotlib_target_camera_rotation(
    *,
    world_to_camera: np.ndarray,
    elev_degrees: float,
    azim_degrees: float,
) -> np.ndarray:
    """Return the camera rotation represented by a Matplotlib 3D view."""

    average_camera_to_world = _camera_pose_from_extrinsic(world_to_camera)
    elev = np.radians(float(elev_degrees))
    azim = np.radians(float(azim_degrees))
    eye_direction = np.array(
        [
            np.cos(elev) * np.cos(azim),
            np.cos(elev) * np.sin(azim),
            np.sin(elev),
        ],
        dtype=np.float32,
    )
    local_forward = _normalize_vector(
        -eye_direction,
        fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    local_right = _normalize_vector(
        np.cross(
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            eye_direction,
        ),
        fallback=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    local_up = _normalize_vector(
        np.cross(eye_direction, local_right),
        fallback=np.array([0.0, -1.0, 0.0], dtype=np.float32),
    )
    local_camera_to_average = np.stack(
        [local_right, -local_up, local_forward],
        axis=1,
    )
    return _project_to_rotation(
        average_camera_to_world[:3, :3] @ local_camera_to_average
    )


def compare_helper_camera_rotation(
    *,
    reference_extrinsics: object,
    augmented_extrinsics: object,
    target_camera_to_world_rotation: object,
    alignment_view_index_pairs: Sequence[tuple[int, int]],
    helper_view_index: int,
) -> dict[str, object]:
    """Align two VGGT frames and compare a helper camera with the target view."""

    reference = as_numpy_array(reference_extrinsics, dtype=np.float32)
    augmented = as_numpy_array(augmented_extrinsics, dtype=np.float32)
    if reference.ndim != 3 or augmented.ndim != 3:
        raise ValueError("camera extrinsics must have shape [views, rows, columns]")
    valid_pairs = [
        (int(reference_index), int(augmented_index))
        for reference_index, augmented_index in alignment_view_index_pairs
        if 0 <= int(reference_index) < reference.shape[0]
        and 0 <= int(augmented_index) < augmented.shape[0]
    ]
    if not valid_pairs:
        raise ValueError("no valid camera alignment pairs were provided")
    if not 0 <= int(helper_view_index) < augmented.shape[0]:
        raise ValueError(f"invalid helper camera index: {helper_view_index}")

    rotation_sum = np.zeros((3, 3), dtype=np.float64)
    for reference_index, augmented_index in valid_pairs:
        reference_pose = _camera_pose_from_extrinsic(reference[reference_index])
        augmented_pose = _camera_pose_from_extrinsic(augmented[augmented_index])
        rotation_sum += reference_pose[:3, :3] @ augmented_pose[:3, :3].T
    augmented_to_reference = _project_to_rotation(rotation_sum)

    helper_pose = _camera_pose_from_extrinsic(augmented[int(helper_view_index)])
    helper_rotation = _project_to_rotation(
        augmented_to_reference @ helper_pose[:3, :3]
    )
    target_rotation = _project_to_rotation(
        np.asarray(target_camera_to_world_rotation, dtype=np.float32)
    )
    rotation_delta = helper_rotation @ target_rotation.T
    target_forward = target_rotation[:, 2]
    helper_forward = helper_rotation[:, 2]
    target_up = -target_rotation[:, 1]
    helper_up = -helper_rotation[:, 1]
    return {
        "num_alignment_source_views": len(valid_pairs),
        "alignment_view_index_pairs": [list(item) for item in valid_pairs],
        "helper_view_index": int(helper_view_index),
        "rotation_error_degrees": _rotation_angle_degrees(rotation_delta),
        "forward_error_degrees": _angle_degrees(helper_forward, target_forward),
        "up_error_degrees": _angle_degrees(helper_up, target_up),
        "target_forward": target_forward.tolist(),
        "estimated_helper_forward_aligned": helper_forward.tolist(),
        "target_up": target_up.tolist(),
        "estimated_helper_up_aligned": helper_up.tolist(),
        "augmented_to_reference_rotation": augmented_to_reference.tolist(),
    }


def _camera_pose_from_extrinsic(extrinsic: np.ndarray) -> np.ndarray:
    """Convert one world-to-camera extrinsic into a camera-to-world pose."""

    matrix = np.asarray(extrinsic, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.concatenate(
            [matrix, np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)],
            axis=0,
        )
    if matrix.shape != (4, 4):
        raise ValueError(f"expected a 3x4 or 4x4 camera extrinsic, got {matrix.shape}")
    return np.linalg.inv(matrix).astype(np.float32, copy=False)


def _project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    """Project one matrix to the closest proper 3D rotation."""

    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError("rotation matrix must be finite with shape [3, 3]")
    left, _, right_transposed = np.linalg.svd(value, full_matrices=False)
    rotation = left @ right_transposed
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_transposed
    return rotation.astype(np.float32, copy=False)


def _angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    """Return the stable unsigned angle between two vectors in degrees."""

    left_normalized = _normalize_vector(
        np.asarray(left, dtype=np.float64),
        fallback=np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ).astype(np.float64)
    right_normalized = _normalize_vector(
        np.asarray(right, dtype=np.float64),
        fallback=left_normalized,
    ).astype(np.float64)
    sine = float(np.linalg.norm(np.cross(left_normalized, right_normalized)))
    cosine = float(np.clip(np.dot(left_normalized, right_normalized), -1.0, 1.0))
    return float(np.degrees(np.arctan2(sine, cosine)))


def _rotation_angle_degrees(rotation: np.ndarray) -> float:
    """Return the geodesic angle of one proper rotation in degrees."""

    trace_value = float(np.trace(rotation))
    cosine = float(np.clip((trace_value - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _normalize_vector(vector: np.ndarray, *, fallback: np.ndarray) -> np.ndarray:
    """Normalize one vector or return a deterministic fallback."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-8:
        value = np.asarray(fallback, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(value))
    return (value / max(norm, 1e-8)).astype(np.float32, copy=False)
