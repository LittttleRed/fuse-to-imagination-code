"""Shared camera-axis geometry used by reconstruction-backed transforms."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


_PARALLEL_X_AXIS_THRESHOLD_DEGREES: float = 10.0


def estimate_world_y_down(
    camera_x_right: Sequence[Sequence[float]] | np.ndarray,
    camera_y_down: Sequence[Sequence[float]] | np.ndarray,
    *,
    confidence: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Estimate world-down as a robust common orthogonal of camera x axes."""

    x_axes = _unit_rows(camera_x_right, "camera_x_right")
    y_axes = _unit_rows(camera_y_down, "camera_y_down")
    if x_axes.shape != y_axes.shape:
        raise ValueError("camera x-right and y-down arrays must have matching shapes")
    if x_axes.shape[0] == 0:
        raise ValueError("world-down estimation requires at least one camera")

    y_reference = _sign_aligned_mean(y_axes)
    base_weights = _confidence_weights(confidence, x_axes.shape[0])
    weights = base_weights.copy()
    eigenvalues = np.zeros(3, dtype=np.float64)
    candidate = y_reference
    robust_cutoff = float(np.sin(np.deg2rad(15.0)))
    for _ in range(5):
        moment = np.einsum("i,ij,ik->jk", weights, x_axes, x_axes)
        eigenvalues, eigenvectors = np.linalg.eigh(moment)
        candidate = eigenvectors[:, 0]
        if float(np.dot(candidate, y_reference)) < 0.0:
            candidate = -candidate
        residual = np.abs(x_axes @ candidate)
        robust_weights = np.minimum(1.0, robust_cutoff / np.maximum(residual, 1e-8))
        weights = base_weights * robust_weights
        weight_sum = float(np.sum(weights))
        weights = base_weights if weight_sum <= 1e-8 else weights / weight_sum

    constraint_ratio = float(eigenvalues[1] / max(eigenvalues[2], 1e-8))
    max_pairwise_axis_angle = _maximum_pairwise_axis_angle_degrees(x_axes)
    fallback_reasons: list[str] = []
    if x_axes.shape[0] < 2:
        fallback_reasons.append("fewer_than_two_source_cameras")
    if max_pairwise_axis_angle < _PARALLEL_X_AXIS_THRESHOLD_DEGREES:
        fallback_reasons.append("camera_x_axes_nearly_parallel")
    if constraint_ratio < 1e-4:
        fallback_reasons.append("camera_x_constraint_rank_deficient")
    used_fallback = bool(fallback_reasons)
    y_axis = y_reference if used_fallback else _unit_vector(candidate, y_reference)
    residual_degrees = np.rad2deg(np.arcsin(np.clip(np.abs(x_axes @ y_axis), 0.0, 1.0)))
    return y_axis, {
        "method": (
            "sign_aligned_average_camera_y_down_fallback"
            if used_fallback
            else "robust_camera_x_common_orthogonal_axis"
        ),
        "num_source_cameras": int(x_axes.shape[0]),
        "camera_x_moment_eigenvalues_ascending": [
            float(value) for value in eigenvalues
        ],
        "constraint_ratio_middle_to_max": constraint_ratio,
        "camera_x_max_pairwise_axis_angle_degrees": max_pairwise_axis_angle,
        "camera_x_parallel_fallback_threshold_degrees": (
            _PARALLEL_X_AXIS_THRESHOLD_DEGREES
        ),
        "camera_x_orthogonality_residual_degrees": {
            "median": float(np.median(residual_degrees)),
            "p90": float(np.percentile(residual_degrees, 90.0)),
            "max": float(np.max(residual_degrees)),
        },
        "sign_reference": "sign-aligned average source-camera y-down axis",
        "fallback_used": used_fallback,
        "fallback_reasons": fallback_reasons,
    }


def _unit_rows(value: object, name: str) -> np.ndarray:
    """Validate and normalize one non-empty Nx3 vector array."""

    vectors = np.asarray(value, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"{name} must have shape [cameras, 3]")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-8):
        raise ValueError(f"{name} must not contain zero vectors")
    return vectors / norms[:, None]


def _sign_aligned_mean(vectors: np.ndarray) -> np.ndarray:
    """Return a unit mean after resolving per-vector sign ambiguity."""

    aligned = vectors.copy()
    reference = aligned[0]
    signs = np.where(aligned @ reference < 0.0, -1.0, 1.0)
    aligned *= signs[:, None]
    return _unit_vector(np.sum(aligned, axis=0), reference)


def _maximum_pairwise_axis_angle_degrees(vectors: np.ndarray) -> float:
    """Return the largest unsigned angle between normalized axis constraints."""

    if vectors.shape[0] < 2:
        return 0.0
    pairwise_cosines = np.abs(vectors @ vectors.T)
    left, right = np.triu_indices(vectors.shape[0], k=1)
    angles = np.rad2deg(np.arccos(np.clip(pairwise_cosines[left, right], 0.0, 1.0)))
    return float(np.max(angles))


def _confidence_weights(
    confidence: Sequence[float] | np.ndarray | None,
    count: int,
) -> np.ndarray:
    """Return normalized non-negative camera weights."""

    if confidence is None:
        weights = np.ones(count, dtype=np.float64)
    else:
        weights = np.asarray(confidence, dtype=np.float64)
        if weights.shape != (count,) or not np.isfinite(weights).all():
            raise ValueError("confidence must contain one finite value per camera")
        weights = np.maximum(weights, 0.0)
        if not np.any(weights > 0.0):
            weights = np.ones(count, dtype=np.float64)
    return weights / np.sum(weights)


def _unit_vector(value: object, fallback: object) -> np.ndarray:
    """Normalize one three-vector with a validated fallback."""

    vector = np.asarray(value, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if math.isfinite(norm) and norm > 1e-8:
        return vector / norm
    fallback_vector = np.asarray(fallback, dtype=np.float64).reshape(3)
    fallback_norm = float(np.linalg.norm(fallback_vector))
    if not math.isfinite(fallback_norm) or fallback_norm <= 1e-8:
        raise ValueError("normalization fallback must be finite and nonzero")
    return fallback_vector / fallback_norm
