"""Combine-BEV VGGT evidence provider and overlap scoring."""

from __future__ import annotations

import math
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from data.combine_bev.contracts.evidence import (
    VGGTEstimatedEvidence,
    VGGTOverlapPair,
    VGGTViewEvidence,
)
from data.combine_bev.engine.camera_context import build_frozen_source_camera_context
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.engine.vggt_execution import run_vggt_reconstruction
from data.combine_bev.engine.vggt_utils import estimate_scene_scale
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.async_cpu import run_cpu_bound
from data.utils.artifacts import ArtifactRef
from data.utils.json import normalize_json


Point3D = tuple[float, float, float]


class VGGTReconstructionLike(Protocol):
    """Structural VGGT reconstruction output consumed by Combine-BEV."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: object


class Reconstructor(Protocol):
    """Minimal local VGGT reconstructor protocol."""

    name: str

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> VGGTReconstructionLike:
        """Return raw VGGT reconstruction outputs."""


@dataclass(frozen=True)
class VGGTEvidenceProviderConfig:
    """Pair-overlap settings for Combine-BEV VGGT evidence."""

    conf_percentile: float = 70.0
    distance_ratio: float = 0.02
    min_overlap_score: float = 0.05
    top_k: int = 10
    retain_all_max_views: int = 4
    min_retained_pairs: int = 6
    max_points_per_view: int = 3000

    def __post_init__(self) -> None:
        """Validate bounded overlap configuration."""

        if self.conf_percentile < 0.0 or self.conf_percentile > 100.0:
            raise ValueError("conf_percentile must be between 0 and 100")
        if self.distance_ratio <= 0.0:
            raise ValueError("distance_ratio must be positive")
        if self.min_overlap_score < 0.0 or self.min_overlap_score > 1.0:
            raise ValueError("min_overlap_score must be between 0 and 1")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")
        if self.retain_all_max_views < 0:
            raise ValueError("retain_all_max_views must be non-negative")
        if self.min_retained_pairs < 0:
            raise ValueError("min_retained_pairs must be non-negative")
        if self.max_points_per_view <= 0:
            raise ValueError("max_points_per_view must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return portable config metadata."""

        return {
            "conf_percentile": self.conf_percentile,
            "distance_ratio": self.distance_ratio,
            "min_overlap_score": self.min_overlap_score,
            "top_k": self.top_k,
            "retain_all_max_views": self.retain_all_max_views,
            "min_retained_pairs": self.min_retained_pairs,
            "max_points_per_view": self.max_points_per_view,
            "global_geometry_views": "disabled_not_consumed_by_planner",
        }


@dataclass(frozen=True)
class CombineBevVGGTEvidenceProvider:
    """Prepare VGGT reconstruction evidence for Combine-BEV planning."""

    reconstructor: Reconstructor
    artifact_store: LocalArtifactStore
    config: VGGTEvidenceProviderConfig = VGGTEvidenceProviderConfig()
    name: str = "combine_bev_vggt"
    version: str = "v2"

    def build_config(self) -> dict[str, object]:
        """Return effective evidence configuration for build identity."""

        return {
            "config": self.config.to_dict(),
            "reconstructor": provider_identity(self.reconstructor),
            "artifact_store": self.artifact_store.to_dict(),
        }

    def preflight(self) -> None:
        """Validate the injected reconstruction runtime without loading weights."""

        preflight = getattr(self.reconstructor, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("reconstructor.preflight must be callable")
        result = preflight()
        if result is not None:
            raise TypeError("reconstructor.preflight must return None")

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
    ) -> Mapping[str, object]:
        """Run VGGT once over source images and compute pair overlap evidence."""

        media_sources = [
            _source_payload(record, image.media_id) for image in manifest.images
        ]
        reconstruction = await run_vggt_reconstruction(
            self.reconstructor,
            media_sources,
        )
        return await run_cpu_bound(
            self._prepare_reconstruction,
            record,
            manifest,
            reconstruction,
            task_name="combine_bev.prepare_vggt_evidence",
        )

    def _prepare_reconstruction(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        reconstruction: VGGTReconstructionLike,
    ) -> Mapping[str, object]:
        """Compute and persist deterministic VGGT evidence off the event loop."""

        record_artifacts = self.artifact_store.scoped(record.id)
        views = _extract_views(
            reconstruction,
            image_ids=tuple(image.image_id for image in manifest.images),
            conf_percentile=self.config.conf_percentile,
            max_points_per_view=self.config.max_points_per_view,
        )
        scene_scale = estimate_scene_scale(
            [point for view in views for point in view.points],
        )
        camera_context = build_frozen_source_camera_context(
            reconstruction,
            source_image_ids=tuple(image.image_id for image in manifest.images),
        )
        overlap_pairs = compute_overlap_pairs(
            views,
            scene_scale=scene_scale,
            distance_ratio=self.config.distance_ratio,
            min_overlap_score=self.config.min_overlap_score,
            top_k=self.config.top_k,
            retain_all_max_views=self.config.retain_all_max_views,
            min_retained_pairs=self.config.min_retained_pairs,
        )
        artifact = _export_reconstruction_bundle(
            artifact_store=record_artifacts,
            bundle_id="vggt-reconstruction",
            payload=_reconstruction_bundle_payload(
                record=record,
                manifest=manifest,
                reconstruction=reconstruction,
                views=views,
            ),
            metadata={
                "provider": self.name,
                "version": self.version,
            },
        )
        return VGGTEstimatedEvidence(
            reconstruction_bundle=artifact,
            scene_scale=scene_scale,
            views=tuple(view.to_evidence() for view in views),
            overlap_pairs=overlap_pairs,
            global_geometry_views=(),
            camera_context=camera_context.to_dict(),
            method={
                "provider": self.name,
                "version": self.version,
                "reconstructor": self.reconstructor.name,
                **self.config.to_dict(),
            },
        ).to_dict()


@dataclass(frozen=True)
class ExtractedViewCloud:
    """Filtered point cloud for one source view."""

    image_id: str
    view_index: int
    points: tuple[Point3D, ...]
    confidence: tuple[float, ...]
    conf_threshold: float

    def to_evidence(self) -> VGGTViewEvidence:
        """Return compact metadata for this view."""

        return VGGTViewEvidence(
            image_id=self.image_id,
            view_index=self.view_index,
            num_points=len(self.points),
            conf_threshold=self.conf_threshold,
            confidence_summary=summarize_values(self.confidence),
        )


def compute_overlap_pairs(
    views: Sequence[ExtractedViewCloud],
    *,
    scene_scale: float,
    distance_ratio: float,
    min_overlap_score: float,
    top_k: int,
    retain_all_max_views: int,
    min_retained_pairs: int,
) -> tuple[VGGTOverlapPair, ...]:
    """Compute and retain Stage6 planner candidates in global rank order."""

    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if retain_all_max_views < 0:
        raise ValueError("retain_all_max_views must be non-negative")
    if min_retained_pairs < 0:
        raise ValueError("min_retained_pairs must be non-negative")

    distance_threshold = scene_scale * distance_ratio
    scored_pairs: list[dict[str, object]] = []
    for left_index in range(len(views)):
        for right_index in range(left_index + 1, len(views)):
            left_view = views[left_index]
            right_view = views[right_index]
            left_rate = overlap_rate(
                left_view.points, right_view.points, distance_threshold
            )
            right_rate = overlap_rate(
                right_view.points, left_view.points, distance_threshold
            )
            score = (left_rate + right_rate) / 2.0
            scored_pairs.append(
                {
                    "left": left_view,
                    "right": right_view,
                    "left_rate": left_rate,
                    "right_rate": right_rate,
                    "score": score,
                }
            )

    scored_pairs.sort(key=lambda item: float(item["score"]), reverse=True)
    retain_all = len(views) <= retain_all_max_views
    fallback_count = min(min_retained_pairs, len(scored_pairs))
    selection_limit = len(scored_pairs) if retain_all else max(top_k, fallback_count)
    pairs: list[VGGTOverlapPair] = []
    for rank, item in enumerate(scored_pairs, start=1):
        score = float(item["score"])
        if retain_all:
            status = "kept"
            retention_reason = "retain_all_small_view_set"
        elif score >= min_overlap_score:
            status = "kept"
            retention_reason = "above_overlap_threshold"
        elif rank <= fallback_count:
            status = "kept_top_rank_fallback"
            retention_reason = "top_rank_fallback"
        else:
            continue
        if len(pairs) >= selection_limit:
            break
        left = item["left"]
        right = item["right"]
        if not isinstance(left, ExtractedViewCloud) or not isinstance(
            right, ExtractedViewCloud
        ):
            raise TypeError("internal overlap pair view type mismatch")
        pairs.append(
            VGGTOverlapPair(
                image_ids=(left.image_id, right.image_id),
                rank=rank,
                score=score,
                status=status,
                retention_reason=retention_reason,
                left_overlap_rate=float(item["left_rate"]),
                right_overlap_rate=float(item["right_rate"]),
                distance_threshold=distance_threshold,
            )
        )
    return tuple(pairs)


def overlap_rate(
    source: Sequence[Point3D],
    target: Sequence[Point3D],
    distance_threshold: float,
) -> float:
    """Return the fraction of source points near any target point."""

    if not source or not target:
        return 0.0
    source_array = np.asarray(source, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    tree = cKDTree(target_array)
    distances, _ = tree.query(
        source_array,
        k=1,
        distance_upper_bound=distance_threshold,
    )
    return float(np.isfinite(distances).sum() / len(source_array))


def summarize_values(values: Sequence[float]) -> dict[str, object]:
    """Return compact finite-value summary statistics."""

    finite_values = sorted(
        float(value) for value in values if math.isfinite(float(value))
    )
    if not finite_values:
        return {"count": 0}
    mean = sum(finite_values) / len(finite_values)
    return {
        "count": len(finite_values),
        "min": finite_values[0],
        "max": finite_values[-1],
        "mean": mean,
        "p50": _percentile(finite_values, 50.0),
        "p90": _percentile(finite_values, 90.0),
        "p95": _percentile(finite_values, 95.0),
        "p99": _percentile(finite_values, 99.0),
    }


def _extract_views(
    reconstruction: VGGTReconstructionLike,
    *,
    image_ids: Sequence[str],
    conf_percentile: float,
    max_points_per_view: int,
) -> tuple[ExtractedViewCloud, ...]:
    """Extract confidence-filtered point subsets from raw VGGT outputs."""

    world_points = _as_numpy_array(reconstruction.world_points, dtype=np.float32)
    confidence = _as_numpy_array(reconstruction.world_points_conf, dtype=np.float32)
    if world_points.shape[0] != len(image_ids):
        raise ValueError(
            "VGGT reconstruction view count does not match manifest images"
        )
    if confidence.shape[0] != len(image_ids):
        raise ValueError("VGGT confidence view count does not match manifest images")
    if world_points.shape[-1] != 3:
        raise ValueError("VGGT world_points must end with XYZ coordinates")

    views: list[ExtractedViewCloud] = []
    for view_index, image_id in enumerate(image_ids):
        flat_points = world_points[view_index].reshape(-1, 3)
        flat_conf = confidence[view_index].reshape(-1)
        if flat_points.shape[0] != flat_conf.shape[0]:
            raise ValueError("VGGT world_points and world_points_conf shapes differ")
        valid_mask = (
            np.isfinite(flat_points).all(axis=1)
            & np.isfinite(flat_conf)
            & (flat_conf > 1e-5)
        )
        valid_conf = flat_conf[valid_mask]
        threshold = (
            float(np.percentile(valid_conf, conf_percentile))
            if valid_conf.size > 0
            else 0.0
        )
        keep_mask = valid_mask & (flat_conf >= threshold)
        kept_points = flat_points[keep_mask]
        kept_conf = flat_conf[keep_mask]
        if kept_points.shape[0] > max_points_per_view:
            indices = _bounded_indices(kept_points.shape[0], max_points_per_view)
            kept_points = kept_points[indices]
            kept_conf = kept_conf[indices]
        views.append(
            ExtractedViewCloud(
                image_id=image_id,
                view_index=view_index,
                points=tuple(
                    tuple(float(axis) for axis in point)
                    for point in kept_points.tolist()
                ),
                confidence=tuple(float(value) for value in kept_conf.tolist()),
                conf_threshold=threshold,
            )
        )
    return tuple(views)


def _source_payload(record: ProcessedRecord, media_id: str) -> Path | bytes:
    """Return one source image payload by media id."""

    for media in record.media:
        if media.media_id == media_id:
            return _media_payload(media)
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _media_payload(media: MediaInput) -> Path | bytes:
    """Return a media payload accepted by the VGGT reconstructor."""

    if isinstance(media.payload, Path | bytes):
        return media.payload
    raise TypeError("media payload must be pathlib.Path or bytes")


def _reconstruction_bundle_payload(
    *,
    record: ProcessedRecord,
    manifest: CombineBevManifest,
    reconstruction: VGGTReconstructionLike,
    views: Sequence[ExtractedViewCloud],
) -> dict[str, object]:
    """Build a compact receipt for a recomputable VGGT reconstruction."""

    return {
        "schema_version": "combine_bev/vggt_reconstruction_receipt/v2",
        "record_id": record.record_id,
        "image_ids": [image.image_id for image in manifest.images],
        "num_views": len(views),
        "arrays": {
            "world_points": reconstruction.world_points,
            "world_points_conf": reconstruction.world_points_conf,
            "extrinsic": reconstruction.extrinsic,
            "intrinsic": reconstruction.intrinsic,
            "image_tensor": reconstruction.image_tensor,
            "depth": reconstruction.depth,
            "depth_conf": reconstruction.depth_conf,
        },
        "transform_info": normalize_json(reconstruction.transform_info),
        "view_points": [
            {
                "image_id": view.image_id,
                "view_index": view.view_index,
                "num_points": len(view.points),
                "conf_threshold": view.conf_threshold,
            }
            for view in views
        ],
    }


def _export_reconstruction_bundle(
    *,
    artifact_store: ScopedArtifactStore,
    bundle_id: str,
    payload: Mapping[str, object],
    metadata: Mapping[str, object],
) -> ArtifactRef:
    """Persist a compact reconstruction receipt without materializing dense arrays."""

    arrays = payload.get("arrays")
    if not isinstance(arrays, Mapping):
        raise TypeError("VGGT reconstruction bundle requires an arrays mapping")

    array_descriptors: dict[str, object] = {}
    for name, value in arrays.items():
        if not isinstance(name, str) or not name:
            raise ValueError("VGGT array names must be non-empty strings")
        array = _as_numpy_array(value)
        array_descriptors[name] = {
            "sha256": _array_sha256(array),
            "nbytes": int(array.nbytes),
            "shape": [int(dim) for dim in array.shape],
            "dtype": str(array.dtype),
        }

    manifest_payload = {
        "schema_version": payload["schema_version"],
        "record_id": payload["record_id"],
        "image_ids": payload["image_ids"],
        "num_views": payload["num_views"],
        "materialization": "omitted_recomputable",
        "arrays": array_descriptors,
        "transform_info": payload["transform_info"],
        "view_points": payload["view_points"],
    }
    return artifact_store.put_json(
        f"{bundle_id}-receipt",
        manifest_payload,
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.vggt-reconstruction-receipt+json"
        ),
        metadata=metadata,
    )


def _as_numpy_array(value: object, dtype: object | None = None) -> np.ndarray:
    """Convert tensor/list/array-like values to a CPU NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if str(getattr(value, "dtype", "")) == "torch.bfloat16":
        value = value.float()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _array_sha256(value: np.ndarray) -> str:
    """Hash one array's canonical C-order bytes without creating an NPY payload."""

    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def _bounded_indices(
    value_count: int,
    max_count: int,
) -> np.ndarray:
    """Return deterministic stride-sampling indices."""

    if value_count <= max_count:
        return np.arange(value_count)
    stride = max(1, math.ceil(value_count / max_count))
    return np.arange(0, value_count, stride)[:max_count]


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a linearly interpolated percentile from sorted or unsorted values."""

    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
