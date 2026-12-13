"""Stage7-compatible global point-cloud views for target-camera planning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np

from data.target_view.contracts.evidence import (
    TargetViewCoordinateFrame,
    TargetViewObjectAnchor,
    Vector3,
)
from data.target_view.engine.coordinate_frame import SourceCameraGeometry


@dataclass(frozen=True)
class TargetViewGlobalViewRenderConfig:
    """Complete fixed rendering and source-camera grouping policy."""

    max_views: int = 3
    point_size: float = 1.0
    object_marker_size: float = 55.0
    figure_size: float = 8.0
    range_low_percentile: float = 1.0
    range_high_percentile: float = 99.0
    range_scale: float = 1.08
    elev: float = -70.0
    azim: float = -90.0
    axis_zoom: float = 1.45
    dpi: int = 128

    def __post_init__(self) -> None:
        """Validate bounded Stage7 rendering values."""

        if type(self.max_views) is not int or not 1 <= self.max_views <= 3:
            raise ValueError("max_views must be an integer in [1, 3]")
        for name in (
            "point_size",
            "object_marker_size",
            "figure_size",
            "range_scale",
            "axis_zoom",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not (0.0 <= self.range_low_percentile < self.range_high_percentile <= 100.0):
            raise ValueError("range percentiles must satisfy 0 <= low < high <= 100")
        if type(self.dpi) is not int or self.dpi <= 0:
            raise ValueError("dpi must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        """Return every grouping and rendering value that affects output."""

        return {
            "max_views": self.max_views,
            "merge_policy": "repeatedly_merge_most_aligned_source_camera_forwards",
            "merge_horizontal_definition": (
                "set raw reconstruction world vector component index 1 to zero"
            ),
            "virtual_y_down": "frozen_coordinate_frame_+Y",
            "point_size": self.point_size,
            "object_marker_size": self.object_marker_size,
            "figure_size_inches": self.figure_size,
            "range_low_percentile": self.range_low_percentile,
            "range_high_percentile": self.range_high_percentile,
            "range_scale": self.range_scale,
            "elev_degrees": self.elev,
            "azim_degrees": self.azim,
            "axis_zoom": self.axis_zoom,
            "dpi": self.dpi,
            "matplotlib_builtin_axes": "hidden",
            "show_title": False,
            "show_canonical_orientation_triad": True,
        }


@dataclass(frozen=True)
class RenderedTargetViewGlobalView:
    """One PNG global guide and its virtual-camera provenance."""

    view_id: str
    source_image_ids: tuple[str, ...]
    center_world: Vector3
    forward_world: Vector3
    y_down_world: Vector3
    payload: bytes
    rendering: Mapping[str, object]


def render_target_view_global_views(
    *,
    scene_points: np.ndarray,
    scene_colors: np.ndarray,
    source_cameras: Sequence[SourceCameraGeometry],
    object_anchors: Sequence[TargetViewObjectAnchor],
    coordinate_frame: TargetViewCoordinateFrame,
    config: TargetViewGlobalViewRenderConfig,
) -> tuple[RenderedTargetViewGlobalView, ...]:
    """Render source-camera-grouped planner guides from filtered scene points."""

    points, colors = _validate_scene_arrays(scene_points, scene_colors)
    if not source_cameras:
        raise ValueError("global views require at least one source camera")
    views = _merge_source_camera_views(
        source_cameras,
        max_views=config.max_views,
    )
    rendering = config.to_dict()
    rendered: list[RenderedTargetViewGlobalView] = []
    for view_index, view in enumerate(views, start=1):
        view["y_down"] = np.asarray(
            coordinate_frame.y_down_axis_world,
            dtype=np.float64,
        )
        rendered.append(
            RenderedTargetViewGlobalView(
                view_id=f"global-view-{view_index:02d}",
                source_image_ids=tuple(view["source_image_ids"]),
                center_world=_vector_tuple(view["center"]),
                forward_world=_vector_tuple(view["forward"]),
                y_down_world=_vector_tuple(view["y_down"]),
                payload=_render_global_view(
                    scene_points=points,
                    scene_colors=colors,
                    object_anchors=object_anchors,
                    coordinate_frame=coordinate_frame,
                    view=view,
                    config=config,
                ),
                rendering=rendering,
            )
        )
    return tuple(rendered)


def _merge_source_camera_views(
    source_cameras: Sequence[SourceCameraGeometry],
    *,
    max_views: int,
) -> list[dict[str, object]]:
    """Repeatedly merge the Stage7-most-aligned source camera pair."""

    views: list[dict[str, object]] = [
        {
            "source_image_ids": [camera.source_image_id],
            "center": np.asarray(camera.center, dtype=np.float64),
            "forward": np.asarray(camera.forward, dtype=np.float64),
            "y_down": np.asarray(camera.y_down, dtype=np.float64),
        }
        for camera in source_cameras
    ]
    while len(views) > max_views:
        best_pair: tuple[int, int] | None = None
        best_score = -2.0
        for left in range(len(views)):
            for right in range(left + 1, len(views)):
                left_forward = np.asarray(views[left]["forward"]).copy()
                right_forward = np.asarray(views[right]["forward"]).copy()
                left_forward[1] = 0.0
                right_forward[1] = 0.0
                left_forward = _normalize(left_forward, views[left]["forward"])
                right_forward = _normalize(right_forward, views[right]["forward"])
                score = float(np.dot(left_forward, right_forward))
                if score > best_score:
                    best_score = score
                    best_pair = left, right
        if best_pair is None:
            break
        left, right = best_pair
        merged: dict[str, object] = {
            "source_image_ids": [
                *views[left]["source_image_ids"],
                *views[right]["source_image_ids"],
            ],
            "center": np.mean(
                np.stack((views[left]["center"], views[right]["center"])),
                axis=0,
            ),
            "forward": _normalize(
                np.asarray(views[left]["forward"])
                + np.asarray(views[right]["forward"]),
                views[left]["forward"],
            ),
            "y_down": _normalize(
                np.asarray(views[left]["y_down"]) + np.asarray(views[right]["y_down"]),
                views[left]["y_down"],
            ),
        }
        views = [view for index, view in enumerate(views) if index not in {left, right}]
        views.append(merged)
    return views


def _render_global_view(
    *,
    scene_points: np.ndarray,
    scene_colors: np.ndarray,
    object_anchors: Sequence[TargetViewObjectAnchor],
    coordinate_frame: TargetViewCoordinateFrame,
    view: Mapping[str, object],
    config: TargetViewGlobalViewRenderConfig,
) -> bytes:
    """Render one uncluttered annotated Stage7 global view as PNG bytes."""

    view_basis = _camera_view_basis(view)
    view_center = np.asarray(view["center"], dtype=np.float64)
    view_points = (scene_points - view_center[None, :]) @ view_basis
    lower = np.percentile(view_points, config.range_low_percentile, axis=0)
    upper = np.percentile(view_points, config.range_high_percentile, axis=0)
    center = (lower + upper) * 0.5
    radius = max(
        float(np.max(upper - lower)) * config.range_scale * 0.5,
        1.0,
    )

    figure = plt.figure(
        figsize=(config.figure_size, config.figure_size),
        facecolor="white",
    )
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    axis.computed_zorder = False
    axis.scatter(
        view_points[:, 0],
        view_points[:, 1],
        view_points[:, 2],
        c=scene_colors[:, :3] / 255.0,
        s=config.point_size,
        depthshade=False,
        zorder=1.0,
    )
    for anchor in object_anchors:
        if anchor.status != "complete" or anchor.world_point is None:
            continue
        marker = (np.asarray(anchor.world_point) - view_center) @ view_basis
        color = np.asarray(anchor.marker_color_rgb, dtype=np.float64) / 255.0
        axis.scatter(
            *marker,
            c=[color],
            s=config.object_marker_size,
            depthshade=False,
            zorder=2.0,
        )
        label = axis.text(
            *marker,
            anchor.key_object.object_name,
            color=color,
            fontsize=9,
            fontweight="bold",
            zorder=3.0,
        )
        label.set_path_effects(
            [path_effects.withStroke(linewidth=2.5, foreground="white")]
        )

    axis.view_init(elev=config.elev, azim=config.azim)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1.0, 1.0, 1.0), zoom=config.axis_zoom)
    axis.set_axis_off()
    figure.canvas.draw()
    canonical_basis = np.asarray(
        coordinate_frame.basis_columns_world,
        dtype=np.float64,
    )
    _draw_orientation_triad(
        axis,
        center=center,
        radius=radius,
        canonical_axes_in_view=canonical_basis.T @ view_basis,
    )
    buffer = BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=config.dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.01,
    )
    plt.close(figure)
    return buffer.getvalue()


def _camera_view_basis(view: Mapping[str, object]) -> np.ndarray:
    """Return world-space virtual-camera axes as matrix columns."""

    forward = _normalize(view["forward"], (0.0, 0.0, 1.0))
    y_down = _normalize(view["y_down"], (0.0, 1.0, 0.0))
    x_axis = _normalize(np.cross(y_down, forward), (1.0, 0.0, 0.0))
    y_axis = _normalize(np.cross(forward, x_axis), y_down)
    return np.stack((x_axis, y_axis, forward), axis=1)


def _draw_orientation_triad(
    axis: object,
    *,
    center: np.ndarray,
    radius: float,
    canonical_axes_in_view: np.ndarray,
) -> None:
    """Draw a screen-space canonical planner-axis triad."""

    projection = axis.get_proj()
    base = np.asarray(
        proj3d.proj_transform(*center, projection)[:2],
        dtype=np.float64,
    )
    projected_vectors: list[tuple[str, str, np.ndarray]] = []
    for axis_index, (label, color) in enumerate(
        (("X", "red"), ("Y", "green"), ("Z", "blue"))
    ):
        endpoint = center + canonical_axes_in_view[axis_index] * radius * 0.15
        projected = np.asarray(
            proj3d.proj_transform(*endpoint, projection)[:2],
            dtype=np.float64,
        )
        projected_vectors.append((label, color, projected - base))
    max_norm = max(float(np.linalg.norm(item[2])) for item in projected_vectors)
    anchor = np.array([0.08, 0.09], dtype=np.float64)
    for label, color, vector in projected_vectors:
        delta = vector / max(max_norm, 1e-8) * 0.10
        endpoint = anchor + delta
        axis.annotate(
            "",
            xy=endpoint,
            xytext=anchor,
            xycoords=axis.transAxes,
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.0},
        )
        axis.text2D(
            float(endpoint[0]),
            float(endpoint[1]),
            label,
            transform=axis.transAxes,
            color=color,
            fontsize=9,
            fontweight="bold",
        )


def _validate_scene_arrays(
    scene_points: np.ndarray,
    scene_colors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate matching non-empty finite scene point and RGB arrays."""

    points = np.asarray(scene_points, dtype=np.float64)
    colors = np.asarray(scene_colors, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("scene_points must have non-empty shape [points, 3]")
    if colors.shape != points.shape:
        raise ValueError("scene_colors must match scene_points shape")
    if not np.isfinite(points).all():
        raise ValueError("scene_points must be finite")
    return points, colors


def _normalize(vector: object, fallback: object) -> np.ndarray:
    """Normalize one three-vector using a deterministic nonzero fallback."""

    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm > 1e-8:
        return value / norm
    fallback_value = np.asarray(fallback, dtype=np.float64).reshape(3)
    fallback_norm = float(np.linalg.norm(fallback_value))
    if fallback_norm <= 1e-8:
        raise ValueError("global-view normalization fallback must be nonzero")
    return fallback_value / fallback_norm


def _vector_tuple(value: object) -> Vector3:
    """Convert one finite array-like vector to a plain tuple."""

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("global-view vector must contain three finite values")
    return float(vector[0]), float(vector[1]), float(vector[2])
