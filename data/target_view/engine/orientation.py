"""SAM2 and Orient Anything object-orientation inspection for planning."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewOrientationConfig
from data.target_view.contracts.orientation import (
    TargetViewOrientationAxes,
    TargetViewOrientationEstimate,
    TargetViewOrientationResult,
)
from data.target_view.contracts.planner import InspectTargetViewObjectOrientation
from data.target_view.engine.reconstruction import as_numpy_array
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from provider.orient_anything import (
    OrientAnythingEstimator,
    OrientAnythingPrediction,
)
from provider.sam2 import SAM2BoxSegmenter, SAM2Segmentation


class TargetViewOrientationInspector(Protocol):
    """Estimate one queried object's axes from a scene image and frozen scene."""

    name: str

    async def inspect(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        query: InspectTargetViewObjectOrientation,
    ) -> TargetViewOrientationResult:
        """Return estimated, ambiguous, or semantic-failure orientation evidence."""


@dataclass(frozen=True)
class SAM2OrientAnythingInspector:
    """Isolate a queried object and express its estimated axes in all frames."""

    segmenter: SAM2BoxSegmenter
    orientation_estimator: OrientAnythingEstimator
    artifact_store: LocalArtifactStore
    config: TargetViewOrientationConfig = field(
        default_factory=TargetViewOrientationConfig
    )
    name: str = "sam2_orient_anything_inspector"
    version: str = "v2"

    def __post_init__(self) -> None:
        """Validate component identities and owned algorithm configuration."""

        component_identity(self.segmenter, label="segmenter")
        component_identity(
            self.orientation_estimator,
            label="orientation_estimator",
        )
        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.config, TargetViewOrientationConfig):
            raise TypeError("config must be TargetViewOrientationConfig")

    def build_config(self) -> dict[str, object]:
        """Return complete model, artifact, crop, and frame-conversion identity."""

        return {
            "config": self.config.to_dict(),
            "segmenter": component_identity(self.segmenter),
            "orientation_estimator": component_identity(self.orientation_estimator),
            "artifact_store": self.artifact_store.to_dict(),
            "bbox_coordinates": "normalized_1000_to_source_pixels_using_size_minus_one",
            "isolation": "sam2_mask_white_background_with_padded_bbox_crop",
            "camera_axis_conversion": (
                "R_cam2world @ R_XYZ(azimuth,polar,rotation) @ diag(-1,1,-1)"
            ),
            "planner_axis_conversion": "planner_basis_world_transpose",
            "front_back_sign_resolved": False,
            "planner_image_artifacts": ["sam2_mask_overlay", "orientation_input"],
        }

    async def inspect(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        query: InspectTargetViewObjectOrientation,
    ) -> TargetViewOrientationResult:
        """Run one bounded segmentation and orientation inference request."""

        del manifest
        scene_image = _resolved_scene_image(scene, query.image_id)
        camera_id = _scene_camera_id(scene, scene_image)
        image = _load_rgb_image(scene_image.payload)
        bbox_pixels = normalized_bbox_to_pixels(query.bbox_xyxy, image.size)
        segmentation = await self.segmenter.segment_async(image, bbox_pixels)
        if not isinstance(segmentation, SAM2Segmentation):
            raise TypeError("segmenter must return SAM2Segmentation")
        if segmentation.mask.shape != (image.height, image.width):
            raise ValueError("SAM2 mask must match the source image dimensions")
        if segmentation.mask_area == 0:
            return TargetViewOrientationResult(
                query=query,
                status="failed",
                reason="sam2_empty_mask",
                reconstruction_id=scene.evidence.reconstruction_id,
                planner_coordinate_frame_id=(scene.evidence.coordinate_frame.frame_id),
                source_camera_id=camera_id,
            )

        object_crop, isolated_crop, crop_box = isolate_object_crop(
            image,
            bbox_pixels,
            segmentation.mask,
            padding_ratio=self.config.crop_padding_ratio,
        )
        artifacts = _persist_orientation_inputs(
            artifact_store=self.artifact_store.scoped(record.id),
            query=query,
            source_image=image,
            bbox_pixels=bbox_pixels,
            segmentation=segmentation,
            isolated_crop=isolated_crop,
        )
        prediction = await self.orientation_estimator.estimate_async(
            object_crop,
            isolated_crop,
        )
        if not isinstance(prediction, OrientAnythingPrediction):
            raise TypeError(
                "orientation_estimator must return OrientAnythingPrediction"
            )
        axes_source_camera, axes_world, axes_planner = _orientation_axes(
            prediction,
            scene=scene,
            source_view_index=scene_image.reconstruction_view_index,
        )
        axes_overlay = render_orientation_axes_overlay(
            image,
            bbox_pixels=bbox_pixels,
            mask=segmentation.mask,
            axes_source_camera=axes_source_camera,
        )
        axes_overlay_artifact = artifacts.store.put_pil_image(
            f"{artifacts.prefix}-axes-overlay",
            axes_overlay,
            metadata={
                "object_name": query.object_name,
                "image_id": query.image_id,
                "kind": "orientation_axes_overlay",
            },
        )
        status = (
            "complete"
            if prediction.confidence >= self.config.confidence_threshold
            else "ambiguous"
        )
        reason = (
            "orientation_confidence_passed"
            if status == "complete"
            else "orientation_confidence_below_threshold"
        )
        estimate = TargetViewOrientationEstimate(
            camera_relative_angles_degrees=(
                prediction.azimuth_degrees,
                prediction.polar_degrees,
                prediction.rotation_degrees,
            ),
            confidence=prediction.confidence,
            confidence_threshold=self.config.confidence_threshold,
            axes_world=TargetViewOrientationAxes(
                frame_kind="world",
                coordinate_frame_id=scene.evidence.reconstruction_id,
                x_right=_vector_tuple(axes_world[:, 0]),
                y_down=_vector_tuple(axes_world[:, 1]),
                z_front_back=_vector_tuple(axes_world[:, 2]),
            ),
            axes_source_camera=TargetViewOrientationAxes(
                frame_kind="source_camera",
                coordinate_frame_id=camera_id,
                x_right=_vector_tuple(axes_source_camera[:, 0]),
                y_down=_vector_tuple(axes_source_camera[:, 1]),
                z_front_back=_vector_tuple(axes_source_camera[:, 2]),
            ),
            axes_planner=TargetViewOrientationAxes(
                frame_kind="planner",
                coordinate_frame_id=scene.evidence.coordinate_frame.frame_id,
                x_right=_vector_tuple(axes_planner[:, 0]),
                y_down=_vector_tuple(axes_planner[:, 1]),
                z_front_back=_vector_tuple(axes_planner[:, 2]),
            ),
            segmentation={
                "method": "sam2_box_prompt",
                **segmentation.to_dict(),
                "bbox_xyxy_normalized_1000": list(query.bbox_xyxy),
                "bbox_xyxy_pixels": list(bbox_pixels),
            },
            diagnostics={
                "signal_class": "estimated",
                "orientation_crop_box_xyxy": list(crop_box),
                "front_back_axis_sign_resolved": False,
                "artifacts": {
                    "sam2_mask": artifacts.mask.to_dict(),
                    "sam2_mask_overlay": artifacts.mask_overlay.to_dict(),
                    "orientation_input": artifacts.isolated_crop.to_dict(),
                    "orientation_axes_overlay": axes_overlay_artifact.to_dict(),
                },
            },
        )
        return TargetViewOrientationResult(
            query=query,
            status=status,
            reason=reason,
            reconstruction_id=scene.evidence.reconstruction_id,
            planner_coordinate_frame_id=scene.evidence.coordinate_frame.frame_id,
            source_camera_id=camera_id,
            estimate=estimate,
            planner_image_artifacts=(
                artifacts.mask_overlay,
                artifacts.isolated_crop,
            ),
        )


@dataclass(frozen=True)
class _OrientationInputArtifacts:
    """Internal persisted inputs shared by inference and planner replay."""

    store: ScopedArtifactStore
    prefix: str
    mask: ArtifactRef
    mask_overlay: ArtifactRef
    isolated_crop: ArtifactRef


def normalized_bbox_to_pixels(
    bbox_xyxy: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Map a strict normalized-1000 bbox to source-image pixel coordinates."""

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("source image dimensions must be positive")
    scale = (max(width - 1, 0), max(height - 1, 0))
    x1, y1, x2, y2 = bbox_xyxy
    return (
        x1 * scale[0] / 1000.0,
        y1 * scale[1] / 1000.0,
        x2 * scale[0] / 1000.0,
        y2 * scale[1] / 1000.0,
    )


def isolate_object_crop(
    image: Image.Image,
    bbox_xyxy: tuple[float, float, float, float],
    mask: np.ndarray,
    *,
    padding_ratio: float,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Return padded source and white-background masked object crops."""

    if not 0.0 <= padding_ratio <= 1.0:
        raise ValueError("padding_ratio must be in [0, 1]")
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != (image.height, image.width):
        raise ValueError("mask must match source image dimensions")
    crop_box = _padded_crop_box(
        bbox_xyxy,
        image_size=image.size,
        padding_ratio=padding_ratio,
    )
    object_crop = image.convert("RGB").crop(crop_box)
    x1, y1, x2, y2 = crop_box
    crop_mask = Image.fromarray(
        mask_array[y1:y2, x1:x2].astype(np.uint8) * 255,
        mode="L",
    )
    isolated = Image.composite(
        object_crop,
        Image.new("RGB", object_crop.size, color="white"),
        crop_mask,
    )
    return object_crop, isolated, crop_box


def render_orientation_axes_overlay(
    image: Image.Image,
    *,
    bbox_pixels: tuple[float, float, float, float],
    mask: np.ndarray,
    axes_source_camera: np.ndarray,
) -> Image.Image:
    """Draw camera-frame object axes for auditable orientation evidence."""

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    line_width = max(3, int(round(min(canvas.size) / 240.0)))
    draw.rectangle(bbox_pixels, outline=(35, 220, 80), width=line_width)
    rows, columns = np.nonzero(np.asarray(mask, dtype=bool))
    if columns.size:
        origin = np.asarray(
            [float(np.median(columns)), float(np.median(rows))],
            dtype=np.float32,
        )
    else:
        origin = np.asarray(
            [
                (bbox_pixels[0] + bbox_pixels[2]) * 0.5,
                (bbox_pixels[1] + bbox_pixels[3]) * 0.5,
            ],
            dtype=np.float32,
        )
    axis_scale = max(
        28.0,
        min(
            max(
                bbox_pixels[2] - bbox_pixels[0],
                bbox_pixels[3] - bbox_pixels[1],
            )
            * 0.42,
            min(canvas.size) * 0.22,
        ),
    )
    font = ImageFont.load_default(size=max(12, line_width * 4))
    styles = (
        (2, (35, 90, 230), "Z"),
        (1, (20, 165, 60), "Y"),
        (0, (225, 35, 35), "X"),
    )
    for axis_index, color, label in styles:
        _draw_axis_arrow(
            draw,
            origin=origin,
            vector=axes_source_camera[:, axis_index],
            scale=axis_scale,
            color=color,
            label=label,
            line_width=line_width,
            font=font,
        )
    return canvas


def _scene_camera_id(
    scene: FrozenTargetViewScene,
    scene_image: TargetViewSceneImage,
) -> str:
    """Return a stable camera-frame identity for any reconstruction view."""

    matches = tuple(
        camera
        for camera in scene.evidence.cameras
        if camera.source_image_id == scene_image.image_id
    )
    if len(matches) == 1:
        return matches[0].camera_id
    if matches:
        raise ValueError("orientation image resolves to multiple frozen cameras")
    return f"target-scene-camera-{scene_image.reconstruction_view_index + 1:02d}"


def _resolved_scene_image(
    scene: FrozenTargetViewScene,
    image_id: str,
) -> TargetViewSceneImage:
    """Resolve exactly one source or accepted-helper scene image."""

    matches = tuple(image for image in scene.scene_images if image.image_id == image_id)
    if len(matches) != 1:
        raise ValueError("orientation image must resolve to one scene image")
    return matches[0]


def _load_rgb_image(source: Path | bytes) -> Image.Image:
    """Load one source path or immutable byte payload as RGB."""

    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def _orientation_axes(
    prediction: OrientAnythingPrediction,
    *,
    scene: FrozenTargetViewScene,
    source_view_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Orient Anything camera axes into frozen world and planner frames."""

    camera_rotation = Rotation.from_euler(
        "XYZ",
        [
            prediction.azimuth_degrees,
            prediction.polar_degrees,
            prediction.rotation_degrees,
        ],
        degrees=True,
    ).as_matrix()
    handedness_fix = np.diag((-1.0, 1.0, -1.0))
    axes_source_camera = camera_rotation @ handedness_fix
    extrinsic = as_numpy_array(scene.reconstruction.extrinsic, dtype=np.float64)
    if extrinsic.ndim != 3 or extrinsic.shape[1:] != (4, 4):
        raise ValueError("reconstruction extrinsic must have shape [views, 4, 4]")
    if not 0 <= source_view_index < extrinsic.shape[0]:
        raise IndexError("orientation source camera is absent from reconstruction")
    axes_world = extrinsic[source_view_index, :3, :3].T @ axes_source_camera
    basis_world = np.asarray(
        scene.evidence.coordinate_frame.basis_columns_world,
        dtype=np.float64,
    )
    axes_planner = basis_world.T @ axes_world
    return tuple(
        _orthonormalized_axes(axes)
        for axes in (axes_source_camera, axes_world, axes_planner)
    )


def _orthonormalized_axes(axes: np.ndarray) -> np.ndarray:
    """Project small numerical camera/frame drift back onto SO(3)."""

    matrix = np.asarray(axes, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("orientation axes must be a finite 3x3 matrix")
    left, _, right = np.linalg.svd(matrix)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return rotation


def _persist_orientation_inputs(
    *,
    artifact_store: ScopedArtifactStore,
    query: InspectTargetViewObjectOrientation,
    source_image: Image.Image,
    bbox_pixels: tuple[float, float, float, float],
    segmentation: SAM2Segmentation,
    isolated_crop: Image.Image,
) -> _OrientationInputArtifacts:
    """Persist deterministic mask, overlay, and isolated inference input."""

    cache_text = (
        f"{query.image_id}:{query.object_name}:{','.join(map(str, query.bbox_xyxy))}"
    )
    digest = hashlib.sha256(cache_text.encode("utf-8")).hexdigest()[:12]
    prefix = f"orientation-{digest}"
    metadata = {
        "object_name": query.object_name,
        "image_id": query.image_id,
        "bbox_xyxy_normalized_1000": list(query.bbox_xyxy),
    }
    mask_image = Image.fromarray(
        segmentation.mask.astype(np.uint8) * 255,
        mode="L",
    )
    mask_artifact = artifact_store.put_pil_image(
        f"{prefix}-sam2-mask",
        mask_image,
        metadata={**metadata, "kind": "sam2_mask"},
    )
    overlay = _render_mask_overlay(
        source_image,
        mask=segmentation.mask,
        bbox_pixels=bbox_pixels,
    )
    overlay_artifact = artifact_store.put_pil_image(
        f"{prefix}-sam2-overlay",
        overlay,
        metadata={**metadata, "kind": "sam2_mask_overlay"},
    )
    isolated_artifact = artifact_store.put_pil_image(
        f"{prefix}-isolated-input",
        isolated_crop,
        metadata={**metadata, "kind": "orientation_input"},
    )
    return _OrientationInputArtifacts(
        store=artifact_store,
        prefix=prefix,
        mask=mask_artifact,
        mask_overlay=overlay_artifact,
        isolated_crop=isolated_artifact,
    )


def _render_mask_overlay(
    image: Image.Image,
    *,
    mask: np.ndarray,
    bbox_pixels: tuple[float, float, float, float],
) -> Image.Image:
    """Render a compact SAM2 mask and planner bbox audit image."""

    base = image.convert("RGBA")
    color = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    color[np.asarray(mask, dtype=bool)] = (35, 200, 120, 105)
    overlay = Image.alpha_composite(base, Image.fromarray(color, mode="RGBA"))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(
        bbox_pixels,
        outline=(20, 180, 90, 255),
        width=max(2, min(image.size) // 300),
    )
    return overlay.convert("RGB")


def _padded_crop_box(
    bbox_xyxy: tuple[float, float, float, float],
    *,
    image_size: tuple[int, int],
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    """Return a clamped integer crop matching the Stage7 padding policy."""

    width, height = image_size
    x1, y1, x2, y2 = (int(round(value)) for value in bbox_xyxy)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    pad_x = max(2, int(round((x2 - x1) * padding_ratio)))
    pad_y = max(2, int(round((y2 - y1) * padding_ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _draw_axis_arrow(
    draw: ImageDraw.ImageDraw,
    *,
    origin: np.ndarray,
    vector: np.ndarray,
    scale: float,
    color: tuple[int, int, int],
    label: str,
    line_width: int,
    font: ImageFont.ImageFont,
) -> None:
    """Draw one camera-frame axis, including depth-only dot/cross notation."""

    projected = np.asarray(vector[:2], dtype=np.float32)
    projected_norm = float(np.linalg.norm(projected))
    if projected_norm < 0.12:
        radius = max(5, line_width * 2)
        center = tuple(float(value) for value in origin)
        draw.ellipse(
            (
                center[0] - radius,
                center[1] - radius,
                center[0] + radius,
                center[1] + radius,
            ),
            outline=color,
            width=line_width,
        )
        if float(vector[2]) < 0.0:
            dot_radius = max(2, line_width // 2)
            draw.ellipse(
                (
                    center[0] - dot_radius,
                    center[1] - dot_radius,
                    center[0] + dot_radius,
                    center[1] + dot_radius,
                ),
                fill=color,
            )
        else:
            draw.line(
                (
                    center[0] - radius * 0.6,
                    center[1] - radius * 0.6,
                    center[0] + radius * 0.6,
                    center[1] + radius * 0.6,
                ),
                fill=color,
                width=line_width,
            )
            draw.line(
                (
                    center[0] - radius * 0.6,
                    center[1] + radius * 0.6,
                    center[0] + radius * 0.6,
                    center[1] - radius * 0.6,
                ),
                fill=color,
                width=line_width,
            )
        label_position = (center[0] + radius + 3, center[1] - radius - 3)
    else:
        endpoint = origin + projected * float(scale)
        direction = projected / projected_norm
        perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float32)
        arrow_length = max(9.0, line_width * 3.0)
        arrow_width = arrow_length * 0.45
        arrow_base = endpoint - direction * arrow_length
        draw.line(
            (*origin.tolist(), *endpoint.tolist()),
            fill=color,
            width=line_width,
        )
        draw.polygon(
            [
                tuple(endpoint.tolist()),
                tuple((arrow_base + perpendicular * arrow_width).tolist()),
                tuple((arrow_base - perpendicular * arrow_width).tolist()),
            ],
            fill=color,
        )
        label_position = tuple((endpoint + direction * 5.0).tolist())
    draw.text(
        label_position,
        label,
        fill=color,
        font=font,
        stroke_width=max(1, line_width // 2),
        stroke_fill="white",
    )


def _vector_tuple(vector: np.ndarray) -> tuple[float, float, float]:
    """Return one normalized finite three-vector tuple."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or norm <= 1e-8:
        raise ValueError("orientation axis must be finite and nonzero")
    normalized = value / norm
    return float(normalized[0]), float(normalized[1]), float(normalized[2])
