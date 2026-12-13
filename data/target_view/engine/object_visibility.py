"""Target-camera object-anchor visibility and correspondence markers."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data.target_view.contracts.candidate import TargetViewObjectVisibility
from data.target_view.contracts.config import TargetViewCandidateConfig
from data.target_view.contracts.evidence import (
    TargetViewObjectAnchor,
    TargetViewSceneEvidence,
)
from data.target_view.engine.candidate_guides import RenderedTargetViewGuides
from data.target_view.engine.projection import project_world_points_pinhole


def build_target_view_object_visibility(
    scene_evidence: TargetViewSceneEvidence,
    guides: RenderedTargetViewGuides,
    *,
    config: TargetViewCandidateConfig,
) -> tuple[TargetViewObjectVisibility, ...]:
    """Evaluate exact anchor depth then a bounded projected spherical proxy."""

    if not isinstance(scene_evidence, TargetViewSceneEvidence):
        raise TypeError("scene_evidence must be TargetViewSceneEvidence")
    if not isinstance(guides, RenderedTargetViewGuides):
        raise TypeError("guides must be RenderedTargetViewGuides")
    if not isinstance(config, TargetViewCandidateConfig):
        raise TypeError("config must be TargetViewCandidateConfig")
    camera = guides.camera
    frame = scene_evidence.coordinate_frame
    if camera.reconstruction_id != scene_evidence.reconstruction_id:
        raise ValueError("candidate camera must use the frozen reconstruction")
    if camera.coordinate_frame_id != frame.frame_id:
        raise ValueError("candidate camera must use the frozen coordinate frame")
    depth_tolerance = frame.scene_scale * config.object_depth_tolerance_scene_ratio
    proxy_radius = frame.scene_scale * config.object_proxy_radius_scene_ratio
    return tuple(
        _object_visibility(
            anchor,
            guides,
            depth_tolerance=depth_tolerance,
            depth_tolerance_scene_ratio=config.object_depth_tolerance_scene_ratio,
            proxy_radius=proxy_radius,
            proxy_radius_scene_ratio=config.object_proxy_radius_scene_ratio,
        )
        for anchor in scene_evidence.object_anchors
        if anchor.status == "complete"
    )


def render_target_view_object_markers(
    image: Image.Image,
    objects: tuple[TargetViewObjectVisibility, ...],
) -> Image.Image:
    """Draw only target-visible object markers on a copy of an RGB guide."""

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_marker_font(canvas.size)
    for item in objects:
        if not isinstance(item, TargetViewObjectVisibility):
            raise TypeError("objects must contain TargetViewObjectVisibility values")
        if not item.display_marker or item.pixel_xy is None:
            continue
        _draw_object_marker(
            draw=draw,
            image_size=canvas.size,
            point_xy=item.pixel_xy,
            label=item.object_name,
            color=item.color_rgb,
            font=font,
        )
    return canvas


def _object_visibility(
    anchor: TargetViewObjectAnchor,
    guides: RenderedTargetViewGuides,
    *,
    depth_tolerance: float,
    depth_tolerance_scene_ratio: float,
    proxy_radius: float,
    proxy_radius_scene_ratio: float,
) -> TargetViewObjectVisibility:
    """Evaluate visibility for one complete frozen object anchor."""

    if anchor.world_point is None:
        raise ValueError("complete object anchor must have a world point")
    camera = guides.camera
    world_point = np.asarray(anchor.world_point, dtype=np.float32)
    projection = project_world_points_pinhole(world_point[None, :], camera)
    in_front = bool(projection.in_front[0])
    in_frame = bool(projection.in_frame[0])
    marker_pixel: tuple[float, float] | None = None
    projected_depth = float(projection.depth[0]) if in_front else None
    nearest_scene_depth: float | None = None
    depth_difference: float | None = None
    proxy_projected_radius_pixels: float | None = None
    proxy_support_pixel_count = 0

    if not in_front:
        status = "behind_camera"
    elif not in_frame:
        status = "outside_view"
    else:
        projected_pixel = projection.pixels_xy[0]
        pixel_x = int(round(float(projected_pixel[0])))
        pixel_y = int(round(float(projected_pixel[1])))
        if not (
            0 <= pixel_x < camera.image_width and 0 <= pixel_y < camera.image_height
        ):
            status = "outside_view"
            in_frame = False
        else:
            scene_depth = float(guides.depth_buffer[pixel_y, pixel_x])
            if not math.isfinite(scene_depth):
                status = "no_rendered_depth_support"
            else:
                nearest_scene_depth = scene_depth
                if projected_depth is None:
                    raise RuntimeError("in-frame anchor must have projected depth")
                depth_difference = projected_depth - scene_depth
                if projected_depth <= scene_depth + depth_tolerance:
                    status = "visible"
                    marker_pixel = (
                        float(projected_pixel[0]),
                        float(projected_pixel[1]),
                    )
                else:
                    status = "occluded_by_scene"

            if status != "visible" and proxy_radius > 0.0:
                if projected_depth is None:
                    raise RuntimeError("in-frame anchor must have projected depth")
                (
                    proxy_pixel,
                    proxy_projected_radius_pixels,
                    proxy_support_pixel_count,
                ) = _proxy_visibility_pixel(
                    projected_pixel,
                    projected_depth=projected_depth,
                    depth_buffer=guides.depth_buffer,
                    focal_length=camera.intrinsic[0][0],
                    proxy_radius=proxy_radius,
                    depth_tolerance=depth_tolerance,
                )
                if proxy_pixel is not None:
                    marker_pixel = proxy_pixel
                    status = "visible_via_object_proxy"

    display_marker = status in {"visible", "visible_via_object_proxy"}
    return TargetViewObjectVisibility(
        candidate_id=camera.candidate_id,
        object_id=anchor.key_object.object_id,
        object_name=anchor.key_object.object_name,
        image_id=anchor.key_object.image_id,
        reconstruction_id=anchor.reconstruction_id,
        coordinate_frame_id=anchor.coordinate_frame_id,
        world_point=anchor.world_point,
        color_rgb=anchor.marker_color_rgb,
        status=status,
        in_front=in_front,
        in_frame=in_frame,
        display_marker=display_marker,
        pixel_xy=marker_pixel,
        projected_depth=projected_depth,
        nearest_scene_depth=nearest_scene_depth,
        depth_difference=depth_difference,
        depth_tolerance=depth_tolerance,
        depth_tolerance_scene_ratio=depth_tolerance_scene_ratio,
        proxy_radius=proxy_radius,
        proxy_radius_scene_ratio=proxy_radius_scene_ratio,
        proxy_projected_radius_pixels=proxy_projected_radius_pixels,
        proxy_support_pixel_count=proxy_support_pixel_count,
    )


def _proxy_visibility_pixel(
    projected_pixel: np.ndarray,
    *,
    projected_depth: float,
    depth_buffer: np.ndarray,
    focal_length: float,
    proxy_radius: float,
    depth_tolerance: float,
) -> tuple[tuple[float, float] | None, float, int]:
    """Locate target depth support inside the anchor's projected 3D proxy."""

    height, width = depth_buffer.shape
    projected_radius = focal_length * proxy_radius / max(projected_depth, 1e-6)
    search_radius = max(
        2,
        min(
            int(math.ceil(projected_radius)),
            max(int(round(min(width, height) * 0.12)), 2),
        ),
    )
    pixel_x = int(round(float(projected_pixel[0])))
    pixel_y = int(round(float(projected_pixel[1])))
    x_min = max(0, pixel_x - search_radius)
    x_max = min(width - 1, pixel_x + search_radius)
    y_min = max(0, pixel_y - search_radius)
    y_max = min(height - 1, pixel_y + search_radius)
    grid_y, grid_x = np.mgrid[y_min : y_max + 1, x_min : x_max + 1]
    inside_proxy = (grid_x - float(projected_pixel[0])) ** 2 + (
        grid_y - float(projected_pixel[1])
    ) ** 2 <= float(search_radius * search_radius)
    local_depth = depth_buffer[y_min : y_max + 1, x_min : x_max + 1]
    depth_support = (
        inside_proxy
        & np.isfinite(local_depth)
        & (np.abs(local_depth - projected_depth) <= proxy_radius + depth_tolerance)
    )
    support_count = int(np.count_nonzero(depth_support))
    if support_count == 0:
        return None, projected_radius, 0
    support_y, support_x = np.nonzero(depth_support)
    return (
        (
            float(np.median(support_x + x_min)),
            float(np.median(support_y + y_min)),
        ),
        projected_radius,
        support_count,
    )


def _load_marker_font(image_size: tuple[int, int]) -> ImageFont.ImageFont:
    """Load the deterministic Stage7 marker font with a portable fallback."""

    font_size = max(14, min(image_size) // 45)
    try:
        return ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        return ImageFont.load_default()


def _draw_object_marker(
    *,
    draw: ImageDraw.ImageDraw,
    image_size: tuple[int, int],
    point_xy: tuple[float, float],
    label: str,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    """Draw one readable object point and English label within image bounds."""

    width, height = image_size
    x, y = point_xy
    radius = max(6, int(round(min(width, height) * 0.009)))
    draw.ellipse(
        (x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
        fill=(255, 255, 255),
    )
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=color,
        outline=(20, 20, 20),
        width=max(1, radius // 4),
    )
    text_bbox = draw.textbbox((0, 0), label, font=font, stroke_width=2)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    text_x = int(round(x + radius + 5))
    if text_x + text_width >= width:
        text_x = int(round(x - radius - 5 - text_width))
    text_y = int(round(y - text_height / 2))
    text_x = max(0, min(max(width - text_width - 1, 0), text_x))
    text_y = max(0, min(max(height - text_height - 1, 0), text_y))
    draw.text(
        (text_x, text_y),
        label,
        fill=color,
        font=font,
        stroke_width=2,
        stroke_fill=(255, 255, 255),
    )
