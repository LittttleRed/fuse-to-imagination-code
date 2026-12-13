"""Local CIELAB outlier cleanup for rendered target-view point clouds."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from PIL import Image

from data.target_view.contracts.config import TargetViewLabCleanupConfig
from data.utils.json import freeze_json, normalize_json


@dataclass(frozen=True)
class TargetViewLabCleanupResult:
    """One cleaned RGB guide, repair mask, and portable algorithm diagnostics."""

    image: Image.Image
    outlier_mask: Image.Image
    diagnostics: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate aligned image dimensions and freeze diagnostics."""

        if not isinstance(self.image, Image.Image):
            raise TypeError("image must be a PIL image")
        if not isinstance(self.outlier_mask, Image.Image):
            raise TypeError("outlier_mask must be a PIL image")
        if self.image.size != self.outlier_mask.size:
            raise ValueError("cleanup image and outlier mask must share dimensions")
        diagnostics = freeze_json(self.diagnostics)
        if not isinstance(diagnostics, Mapping):
            raise TypeError("cleanup diagnostics must be a JSON object")
        object.__setattr__(self, "image", self.image.convert("RGB").copy())
        object.__setattr__(self, "outlier_mask", self.outlier_mask.convert("L").copy())
        object.__setattr__(self, "diagnostics", diagnostics)

    def to_diagnostics(self) -> dict[str, object]:
        """Return a mutable portable copy of cleanup diagnostics."""

        return normalize_json(self.diagnostics)


def clean_target_view_lab_outliers(
    image: Image.Image,
    *,
    config: TargetViewLabCleanupConfig,
    mask_dilation_radius: int,
    white_threshold: int,
) -> TargetViewLabCleanupResult:
    """Repair Stage7-compatible small local CIELAB color outliers in memory."""

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    if not isinstance(config, TargetViewLabCleanupConfig):
        raise TypeError("config must be TargetViewLabCleanupConfig")
    if type(mask_dilation_radius) is not int or mask_dilation_radius < 0:
        raise ValueError("mask_dilation_radius must be a non-negative integer")
    if type(white_threshold) is not int or not 0 <= white_threshold <= 255:
        raise ValueError("white_threshold must be an integer in [0, 255]")

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if not config.enabled:
        return TargetViewLabCleanupResult(
            image=Image.fromarray(rgb, mode="RGB"),
            outlier_mask=Image.fromarray(
                np.zeros(rgb.shape[:2], dtype=np.uint8),
                mode="L",
            ),
            diagnostics=_disabled_diagnostics(),
        )

    cv2 = _load_cv2()
    foreground_mask = np.any(rgb < white_threshold, axis=2)
    foreground_count = int(np.count_nonzero(foreground_mask))
    height, width = rgb.shape[:2]
    bright_background = np.all(rgb >= config.background_threshold, axis=2)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    offsets = _sampled_circle_offsets(config.radius, config.max_neighbors)

    similar_count = np.zeros((height, width), dtype=np.uint16)
    background_count = np.zeros((height, width), dtype=np.uint16)
    valid_count = np.zeros((height, width), dtype=np.uint16)
    for dx, dy in offsets:
        shifted = np.zeros_like(lab)
        shifted_background = np.zeros((height, width), dtype=bool)
        source_x = slice(max(0, -dx), min(width, width - dx))
        source_y = slice(max(0, -dy), min(height, height - dy))
        target_x = slice(max(0, dx), min(width, width + dx))
        target_y = slice(max(0, dy), min(height, height + dy))
        shifted[target_y, target_x] = lab[source_y, source_x]
        shifted_background[target_y, target_x] = bright_background[
            source_y,
            source_x,
        ]

        delta_e = np.linalg.norm(lab - shifted, axis=2)
        valid = np.zeros((height, width), dtype=bool)
        valid[target_y, target_x] = True
        similar_count += valid & (delta_e < config.delta_e_threshold)
        background_count += valid & shifted_background
        valid_count += valid

    lab_color_outlier = foreground_mask & (similar_count < config.min_neighbors)
    background_ratio = np.divide(
        background_count,
        valid_count,
        out=np.zeros((height, width), dtype=np.float32),
        where=valid_count > 0,
    )
    bright_background_supported = (
        lab_color_outlier
        & ~bright_background
        & (background_ratio >= config.min_background_ratio)
    )
    colored_context_base = (
        lab_color_outlier
        & ~bright_background
        & (background_ratio < config.min_background_ratio)
    )
    colored_context_supported = _find_colored_context_outliers(
        lab=lab,
        bright_background=bright_background,
        base_mask=colored_context_base,
        offsets=offsets,
        delta_e_threshold=config.delta_e_threshold,
        min_neighbors=config.min_neighbors,
        min_consensus_ratio=config.min_color_consensus_ratio,
    )
    candidate_outlier = bright_background_supported | colored_context_supported
    repair_mask, retained_count, discarded_count = _small_component_mask(
        candidate_outlier,
        max_component_area=config.max_component_area,
        cv2=cv2,
    )
    if mask_dilation_radius > 0 and np.any(repair_mask):
        diameter = 2 * mask_dilation_radius + 1
        repair_mask = cv2.dilate(
            repair_mask,
            np.ones((diameter, diameter), dtype=np.uint8),
            iterations=1,
        )
    cleaned_rgb = cv2.inpaint(
        rgb,
        repair_mask,
        float(config.inpaint_radius),
        cv2.INPAINT_TELEA,
    )
    inpainted_count = int(np.count_nonzero(repair_mask))
    inpainted_foreground_count = int(
        np.count_nonzero((repair_mask > 0) & foreground_mask)
    )
    inpainted_foreground_ratio = inpainted_foreground_count / max(
        foreground_count,
        1,
    )
    diagnostics = {
        "method": "sampled_local_cielab_small_component_inpaint",
        "enabled": True,
        "parameters": {
            "neighborhood_radius_pixels": config.radius,
            "delta_e_76_threshold": config.delta_e_threshold,
            "min_similar_neighbors": config.min_neighbors,
            "max_neighbors": config.max_neighbors,
            "max_component_area_pixels": config.max_component_area,
            "background_threshold": config.background_threshold,
            "min_background_ratio": config.min_background_ratio,
            "min_color_consensus_ratio": config.min_color_consensus_ratio,
            "mask_dilation_radius_pixels": mask_dilation_radius,
            "inpaint_radius_pixels": config.inpaint_radius,
            "white_threshold": white_threshold,
        },
        "foreground_pixel_count": foreground_count,
        "eligible_pixel_count": foreground_count,
        "lab_color_outlier_pixel_count": int(np.count_nonzero(lab_color_outlier)),
        "bright_background_supported_outlier_pixel_count": int(
            np.count_nonzero(bright_background_supported)
        ),
        "colored_context_supported_outlier_pixel_count": int(
            np.count_nonzero(colored_context_supported)
        ),
        "candidate_outlier_pixel_count": int(np.count_nonzero(candidate_outlier)),
        "retained_component_count": retained_count,
        "discarded_large_component_count": discarded_count,
        "inpainted_pixel_count": inpainted_count,
        "inpainted_foreground_pixel_count": inpainted_foreground_count,
        "inpainted_foreground_ratio": inpainted_foreground_ratio,
        "replaced_pixel_count": inpainted_count,
        "replaced_foreground_ratio": inpainted_foreground_ratio,
    }
    return TargetViewLabCleanupResult(
        image=Image.fromarray(cleaned_rgb, mode="RGB"),
        outlier_mask=Image.fromarray(repair_mask, mode="L"),
        diagnostics=diagnostics,
    )


def _find_colored_context_outliers(
    *,
    lab: np.ndarray,
    bright_background: np.ndarray,
    base_mask: np.ndarray,
    offsets: tuple[tuple[int, int], ...],
    delta_e_threshold: float,
    min_neighbors: int,
    min_consensus_ratio: float,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Find centers that disagree with a coherent non-background neighborhood."""

    height, width = base_mask.shape
    coordinates = np.argwhere(base_mask)
    result = np.zeros_like(base_mask)
    for start in range(0, len(coordinates), chunk_size):
        chunk = coordinates[start : start + chunk_size]
        neighbor_lab = np.full(
            (len(chunk), len(offsets), 3),
            np.nan,
            dtype=np.float32,
        )
        for offset_index, (dx, dy) in enumerate(offsets):
            neighbor_y = chunk[:, 0] - dy
            neighbor_x = chunk[:, 1] - dx
            in_bounds = (
                (neighbor_y >= 0)
                & (neighbor_y < height)
                & (neighbor_x >= 0)
                & (neighbor_x < width)
            )
            bounded_indices = np.flatnonzero(in_bounds)
            if bounded_indices.size == 0:
                continue
            bounded_y = neighbor_y[bounded_indices]
            bounded_x = neighbor_x[bounded_indices]
            colored = ~bright_background[bounded_y, bounded_x]
            colored_indices = bounded_indices[colored]
            if colored_indices.size == 0:
                continue
            neighbor_lab[colored_indices, offset_index] = lab[
                neighbor_y[colored_indices],
                neighbor_x[colored_indices],
            ]

        neighbor_count = np.count_nonzero(np.isfinite(neighbor_lab[..., 0]), axis=1)
        eligible_indices = np.flatnonzero(neighbor_count >= min_neighbors)
        if eligible_indices.size == 0:
            continue
        eligible_lab = neighbor_lab[eligible_indices]
        local_median = np.nanmedian(eligible_lab, axis=1)
        center_lab = lab[chunk[eligible_indices, 0], chunk[eligible_indices, 1]]
        center_delta = np.linalg.norm(center_lab - local_median, axis=1)
        neighbor_delta = np.linalg.norm(
            eligible_lab - local_median[:, None, :],
            axis=2,
        )
        consensus_count = np.count_nonzero(
            neighbor_delta < delta_e_threshold,
            axis=1,
        )
        consensus_ratio = consensus_count / neighbor_count[eligible_indices]
        accepted = (center_delta >= delta_e_threshold) & (
            consensus_ratio >= min_consensus_ratio
        )
        accepted_coordinates = chunk[eligible_indices[accepted]]
        result[accepted_coordinates[:, 0], accepted_coordinates[:, 1]] = True
    return result


def _sampled_circle_offsets(
    radius: float,
    max_neighbors: int,
) -> tuple[tuple[int, int], ...]:
    """Return deterministic circular neighborhood offsets capped by sample count."""

    integer_radius = int(round(radius))
    offsets = [
        (dx, dy)
        for dy in range(-integer_radius, integer_radius + 1)
        for dx in range(-integer_radius, integer_radius + 1)
        if (dx != 0 or dy != 0) and dx * dx + dy * dy <= radius * radius
    ]
    if len(offsets) > max_neighbors:
        sampled_indices = np.linspace(0, len(offsets) - 1, max_neighbors).astype(int)
        offsets = [offsets[index] for index in sampled_indices]
    return tuple(offsets)


def _small_component_mask(
    candidates: np.ndarray,
    *,
    max_component_area: int,
    cv2: ModuleType,
) -> tuple[np.ndarray, int, int]:
    """Retain only connected outlier components within the configured area."""

    candidate_mask = candidates.astype(np.uint8) * 255
    component_count, labels, component_stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask,
        connectivity=8,
    )
    repair_mask = np.zeros(candidates.shape, dtype=np.uint8)
    retained_count = 0
    discarded_count = 0
    for component_id in range(1, component_count):
        area = int(component_stats[component_id, cv2.CC_STAT_AREA])
        if area <= max_component_area:
            repair_mask[labels == component_id] = 255
            retained_count += 1
        else:
            discarded_count += 1
    return repair_mask, retained_count, discarded_count


def _disabled_diagnostics() -> dict[str, object]:
    """Return Stage7-compatible diagnostics when cleanup is disabled."""

    return {
        "method": "sampled_local_cielab_small_component_inpaint",
        "enabled": False,
        "reason": "disabled_by_config",
        "foreground_pixel_count": None,
        "eligible_pixel_count": None,
        "lab_color_outlier_pixel_count": 0,
        "bright_background_supported_outlier_pixel_count": 0,
        "colored_context_supported_outlier_pixel_count": 0,
        "candidate_outlier_pixel_count": 0,
        "retained_component_count": 0,
        "discarded_large_component_count": 0,
        "inpainted_pixel_count": 0,
        "inpainted_foreground_pixel_count": 0,
        "inpainted_foreground_ratio": 0.0,
        "replaced_pixel_count": 0,
        "replaced_foreground_ratio": 0.0,
    }


def _load_cv2() -> ModuleType:
    """Load OpenCV lazily from the target-view reconstruction environment."""

    try:
        return importlib.import_module("cv2")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "target-view LAB cleanup requires OpenCV; run `make dev`"
        ) from exc
