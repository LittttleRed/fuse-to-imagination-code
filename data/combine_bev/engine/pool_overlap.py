"""Stage4 helper-to-pool overlap for subsequent Combine-BEV planning."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    FusionPoolOverlapItem,
    ImagePoolEntry,
)
from data.combine_bev.engine.vggt_utils import (
    as_numpy_array,
    background_keep_mask,
    estimate_scene_scale,
    summarize_values,
    vggt_view_colors,
)


class PoolOverlapReconstructionLike(Protocol):
    """VGGT fields required for camera-aligned per-view overlap."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    image_tensor: object


@dataclass(frozen=True)
class FusionPoolOverlapConfig:
    """Filtering and distance settings for planning-only pool overlap."""

    confidence_percentile: float = 70.0
    distance_threshold_ratio: float = 0.02
    max_points_per_view: int = 100_000
    mask_white_background: bool = True
    mask_black_background: bool = True

    def __post_init__(self) -> None:
        """Validate bounded overlap parameters."""

        if (
            not isinstance(self.confidence_percentile, int | float)
            or not math.isfinite(self.confidence_percentile)
            or not 0.0 <= self.confidence_percentile <= 100.0
        ):
            raise ValueError("confidence_percentile must be between 0 and 100")
        if (
            not isinstance(self.distance_threshold_ratio, int | float)
            or not math.isfinite(self.distance_threshold_ratio)
            or not 0.0 < self.distance_threshold_ratio <= 1.0
        ):
            raise ValueError("distance_threshold_ratio must be in (0, 1]")
        if self.max_points_per_view <= 0:
            raise ValueError("max_points_per_view must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return portable planning-overlap configuration."""

        return {
            "confidence_percentile": self.confidence_percentile,
            "distance_threshold_ratio": self.distance_threshold_ratio,
            "max_points_per_view": self.max_points_per_view,
            "mask_white_background": self.mask_white_background,
            "mask_black_background": self.mask_black_background,
        }


def compute_fusion_pool_overlap(
    *,
    stage4_reconstruction: PoolOverlapReconstructionLike,
    pool_reconstruction: PoolOverlapReconstructionLike,
    selected_image_ids: Sequence[str],
    ordered_pool_image_ids: Sequence[str],
    image_pool: Sequence[ImagePoolEntry],
    config: FusionPoolOverlapConfig,
) -> tuple[FusionPoolOverlapEvidence, dict[str, object]]:
    """Align the new helper to the Stage3 pool frame and measure overlap."""

    selected_ids = tuple(selected_image_ids)
    ordered_ids = tuple(ordered_pool_image_ids)
    if len(selected_ids) < 2 or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("selected_image_ids must contain at least two unique ids")
    if len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError("ordered_pool_image_ids must be unique")
    if ordered_ids[: len(selected_ids)] != selected_ids:
        raise ValueError("Stage3 pool reconstruction must place selected images first")

    entries = tuple(image_pool)
    entries_by_id = {entry.image_id: entry for entry in entries}
    if set(ordered_ids) != set(entries_by_id):
        raise ValueError("cached Stage3 image ids must match the active image pool")

    pool_index_by_id = {
        image_id: view_index for view_index, image_id in enumerate(ordered_ids)
    }
    candidate_ids, roles_by_id = _overlap_candidates(
        selected_ids=selected_ids,
        entries=entries,
    )
    stage4_view_count = _view_count(stage4_reconstruction)
    if stage4_view_count != len(selected_ids) + 1:
        raise ValueError(
            "Stage4 reconstruction must contain parents followed by helper"
        )
    if _view_count(pool_reconstruction) != len(ordered_ids):
        raise ValueError(
            "Stage3 reconstruction view count does not match cached pool ids"
        )

    alignment_pairs = tuple(
        (stage4_index, pool_index_by_id[image_id])
        for stage4_index, image_id in enumerate(selected_ids)
    )
    transform, alignment = _camera_similarity_transform(
        source_reconstruction=stage4_reconstruction,
        target_reconstruction=pool_reconstruction,
        view_index_pairs=alignment_pairs,
    )
    helper_points = _filtered_view_points(
        stage4_reconstruction,
        view_index=len(selected_ids),
        config=config,
    )
    aligned_helper_points = _apply_transform(helper_points, transform)
    helper_eval = _sample_points(
        aligned_helper_points,
        max_points=config.max_points_per_view,
        seed=601,
    )

    scale_parts = [
        _filtered_view_points(
            pool_reconstruction,
            view_index=pool_index_by_id[image_id],
            config=config,
        )
        for image_id in selected_ids
    ]
    nonempty_scale_parts = [points for points in scale_parts if points.shape[0] > 0]
    scene_scale = estimate_scene_scale(
        np.concatenate(nonempty_scale_parts, axis=0)
        if nonempty_scale_parts
        else np.zeros((0, 3), dtype=np.float32)
    )
    distance_threshold = scene_scale * config.distance_threshold_ratio

    items: list[FusionPoolOverlapItem] = []
    overlap_diagnostics: list[dict[str, object]] = []
    for image_id in candidate_ids:
        target_view_index = pool_index_by_id[image_id]
        target_points = _filtered_view_points(
            pool_reconstruction,
            view_index=target_view_index,
            config=config,
        )
        target_eval = _sample_points(
            target_points,
            max_points=config.max_points_per_view,
            seed=701 + target_view_index,
        )
        target_to_helper = _query_nearest_distances(target_eval, helper_eval)
        helper_to_target = _query_nearest_distances(helper_eval, target_eval)
        target_coverage = _safe_rate(target_to_helper <= distance_threshold)
        helper_coverage = _safe_rate(helper_to_target <= distance_threshold)
        overlap_score = (target_coverage + helper_coverage) / 2.0
        entry = entries_by_id[image_id]
        item = FusionPoolOverlapItem(
            image_id=image_id,
            kind="original" if entry.kind == "source" else "fusion",
            roles=roles_by_id[image_id],
            overlap_score=overlap_score,
        )
        items.append(item)
        overlap_diagnostics.append(
            {
                "image_id": image_id,
                "kind": item.kind,
                "roles": list(item.roles),
                "pool_view_index": target_view_index,
                "overlap_score": overlap_score,
                "target_coverage_by_helper": target_coverage,
                "helper_coverage_by_target": helper_coverage,
                "point_counts": {
                    "existing_image": int(target_points.shape[0]),
                    "new_fusion": int(helper_points.shape[0]),
                    "existing_image_eval": int(target_eval.shape[0]),
                    "new_fusion_eval": int(helper_eval.shape[0]),
                },
                "target_to_helper_distance": summarize_values(target_to_helper),
                "helper_to_target_distance": summarize_values(helper_to_target),
            }
        )

    evidence = FusionPoolOverlapEvidence(
        distance_threshold_ratio=config.distance_threshold_ratio,
        items=tuple(items),
    )
    diagnostics = {
        "candidate_policy": "all_parents_plus_other_active_fusions",
        "method": "camera_sim3_alignment_then_nearest_point_overlap",
        "config": config.to_dict(),
        "selected_image_ids": list(selected_ids),
        "ordered_pool_image_ids": list(ordered_ids),
        "helper_stage4_view_index": len(selected_ids),
        "alignment": alignment,
        "scene_scale": scene_scale,
        "distance_threshold": distance_threshold,
        "overlaps": overlap_diagnostics,
    }
    return evidence, diagnostics


def _overlap_candidates(
    *,
    selected_ids: tuple[str, ...],
    entries: Sequence[ImagePoolEntry],
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Return parents first, then other active fusions, with Stage6 roles."""

    roles: dict[str, list[str]] = {image_id: ["parent"] for image_id in selected_ids}
    for entry in entries:
        if entry.kind != "generated":
            continue
        entry_roles = roles.setdefault(entry.image_id, [])
        if "fusion" not in entry_roles:
            entry_roles.append("fusion")
    candidate_ids = tuple(roles)
    typed_roles = {
        image_id: tuple(entry_roles) for image_id, entry_roles in roles.items()
    }
    return candidate_ids, typed_roles


def _view_count(reconstruction: PoolOverlapReconstructionLike) -> int:
    """Return the validated world-point view count."""

    world_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != world_points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points spatial shape")
    return int(world_points.shape[0])


def _filtered_view_points(
    reconstruction: PoolOverlapReconstructionLike,
    *,
    view_index: int,
    config: FusionPoolOverlapConfig,
) -> np.ndarray:
    """Extract finite foreground points above one view-local confidence percentile."""

    world_points = as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    colors = vggt_view_colors(reconstruction.image_tensor, view_index)
    points = world_points[view_index]
    values = confidence[view_index]
    if colors.shape[:2] != values.shape or points.shape[:2] != values.shape:
        raise ValueError("VGGT point, confidence, and image shapes must match")
    keep = np.isfinite(points).all(axis=-1)
    keep &= np.isfinite(values) & (values > 1e-5)
    keep &= background_keep_mask(
        colors,
        mask_white_background=config.mask_white_background,
        mask_black_background=config.mask_black_background,
    )
    filtered_points = points[keep].astype(np.float32, copy=False)
    filtered_confidence = values[keep].astype(np.float32, copy=False)
    if filtered_points.shape[0] == 0 or config.confidence_percentile <= 0.0:
        return filtered_points
    threshold = float(np.percentile(filtered_confidence, config.confidence_percentile))
    return filtered_points[filtered_confidence >= threshold].astype(
        np.float32,
        copy=False,
    )


def _camera_similarity_transform(
    *,
    source_reconstruction: PoolOverlapReconstructionLike,
    target_reconstruction: PoolOverlapReconstructionLike,
    view_index_pairs: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, dict[str, object]]:
    """Align source world coordinates to target using corresponding cameras."""

    source_extrinsics = _homogeneous_extrinsics(source_reconstruction.extrinsic)
    target_extrinsics = _homogeneous_extrinsics(target_reconstruction.extrinsic)
    valid_pairs = tuple(
        (int(source_index), int(target_index))
        for source_index, target_index in view_index_pairs
        if 0 <= int(source_index) < source_extrinsics.shape[0]
        and 0 <= int(target_index) < target_extrinsics.shape[0]
    )
    if not valid_pairs:
        raise ValueError("pool overlap requires valid parent camera correspondences")

    source_poses = np.stack(
        [np.linalg.inv(source_extrinsics[source]) for source, _ in valid_pairs]
    ).astype(np.float32, copy=False)
    target_poses = np.stack(
        [np.linalg.inv(target_extrinsics[target]) for _, target in valid_pairs]
    ).astype(np.float32, copy=False)
    rotation_sum = np.zeros((3, 3), dtype=np.float64)
    for source_pose, target_pose in zip(source_poses, target_poses):
        rotation_sum += target_pose[:3, :3] @ source_pose[:3, :3].T
    rotation = _project_to_rotation(rotation_sum)

    source_centers = source_poses[:, :3, 3]
    target_centers = target_poses[:, :3, 3]
    rotated_source_centers = source_centers @ rotation.T
    scale = _median_pairwise_scale(rotated_source_centers, target_centers)
    translation = np.mean(
        target_centers - scale * rotated_source_centers,
        axis=0,
    )
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = (scale * rotation).astype(np.float32, copy=False)
    transform[:3, 3] = translation.astype(np.float32, copy=False)
    return transform, {
        "status": "complete",
        "method": "camera_correspondence_sim3",
        "num_correspondences": len(valid_pairs),
        "view_index_pairs": [list(pair) for pair in valid_pairs],
        "scale": scale,
        "rotation_source_to_target": rotation.tolist(),
        "translation_source_to_target": translation.tolist(),
        "transform_source_to_target": transform.tolist(),
    }


def _homogeneous_extrinsics(value: object) -> np.ndarray:
    """Normalize VGGT world-to-camera extrinsics to homogeneous matrices."""

    extrinsics = as_numpy_array(value, dtype=np.float32)
    if extrinsics.ndim != 3:
        raise ValueError("extrinsic must have shape [views, 4, 4] or [views, 3, 4]")
    if extrinsics.shape[1:] == (4, 4):
        return extrinsics
    if extrinsics.shape[1:] == (3, 4):
        homogeneous = np.repeat(
            np.eye(4, dtype=np.float32)[None, :, :],
            extrinsics.shape[0],
            axis=0,
        )
        homogeneous[:, :3, :4] = extrinsics
        return homogeneous
    raise ValueError("extrinsic matrices must have shape [4, 4] or [3, 4]")


def _project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    """Project one matrix to the nearest proper rotation."""

    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation.astype(np.float32, copy=False)


def _median_pairwise_scale(
    source_centers: np.ndarray,
    target_centers: np.ndarray,
) -> float:
    """Estimate scale from corresponding camera-center distances."""

    source_distances: list[float] = []
    target_distances: list[float] = []
    for left in range(source_centers.shape[0]):
        for right in range(left + 1, source_centers.shape[0]):
            source_distance = float(
                np.linalg.norm(source_centers[left] - source_centers[right])
            )
            target_distance = float(
                np.linalg.norm(target_centers[left] - target_centers[right])
            )
            if source_distance > 1e-8 and target_distance > 1e-8:
                source_distances.append(source_distance)
                target_distances.append(target_distance)
    if not source_distances:
        return 1.0
    return float(
        np.median(target_distances) / max(float(np.median(source_distances)), 1e-8)
    )


def _apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply one homogeneous transform to a point array."""

    points_h = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    return (points_h @ transform.T)[:, :3].astype(np.float32, copy=False)


def _sample_points(points: np.ndarray, *, max_points: int, seed: int) -> np.ndarray:
    """Apply Stage6 deterministic bounded random sampling."""

    if points.shape[0] <= max_points:
        return points
    indices = np.random.default_rng(seed).choice(
        points.shape[0],
        size=max_points,
        replace=False,
    )
    return points[indices]


def _query_nearest_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return nearest target distance for every source point."""

    if source.shape[0] == 0 or target.shape[0] == 0:
        return np.full((max(source.shape[0], 1),), np.inf, dtype=np.float32)
    distances, _ = cKDTree(target).query(source, k=1)
    return np.asarray(distances, dtype=np.float32)


def _safe_rate(mask: np.ndarray) -> float:
    """Return a finite Boolean mean with an empty fallback."""

    values = np.asarray(mask, dtype=bool).reshape(-1)
    return 0.0 if values.size == 0 else float(np.mean(values))
