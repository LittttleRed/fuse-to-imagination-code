"""Stage6-compatible global point-cloud views for planner bootstrap context."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import cKDTree

from data.combine_bev.engine.vggt_utils import as_numpy_array


@dataclass(frozen=True)
class GlobalGeometryViewConfig:
    """Exact Stage6 filtering, camera merge, and rendering parameters."""

    confidence_percentile: float = 20.0
    density_keep_ratio: float = 0.99
    density_knn_k: int = 12
    max_views: int = 3
    point_size: float = 1.0
    figure_size: float = 8.0
    range_low_percentile: float = 1.0
    range_high_percentile: float = 99.0
    range_scale: float = 1.08
    elev: float = -70.0
    azim: float = -90.0
    axis_zoom: float = 1.45

    def __post_init__(self) -> None:
        """Validate the bounded Stage6 rendering configuration."""

        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be between 0 and 100")
        if not 0.0 < self.density_keep_ratio <= 1.0:
            raise ValueError("density_keep_ratio must be in (0, 1]")
        if self.density_knn_k <= 0:
            raise ValueError("density_knn_k must be positive")
        if self.max_views != 3:
            raise ValueError("Stage6 global geometry max_views must remain 3")
        if self.point_size <= 0.0:
            raise ValueError("point_size must be positive")
        if self.figure_size <= 0.0:
            raise ValueError("figure_size must be positive")
        if not 0.0 <= self.range_low_percentile < self.range_high_percentile <= 100.0:
            raise ValueError("range percentiles must satisfy 0 <= low < high <= 100")
        if self.range_scale <= 0.0:
            raise ValueError("range_scale must be positive")
        if self.axis_zoom <= 0.0:
            raise ValueError("axis_zoom must be positive")

    def to_dict(self) -> dict[str, object]:
        """Return all effective rendering parameters for build identity."""

        return {
            "confidence_percentile": self.confidence_percentile,
            "density_keep_ratio": self.density_keep_ratio,
            "density_knn_k": self.density_knn_k,
            "max_views": self.max_views,
            "mask_black_background": True,
            "mask_white_background": True,
            "black_background_sum_threshold": 16,
            "white_background_channel_threshold": 240,
            "point_size": self.point_size,
            "figure_size": self.figure_size,
            "range_low_percentile": self.range_low_percentile,
            "range_high_percentile": self.range_high_percentile,
            "range_scale": self.range_scale,
            "elev": self.elev,
            "azim": self.azim,
            "axis_zoom": self.axis_zoom,
            "show_title": True,
            "show_axes": True,
        }


@dataclass(frozen=True)
class RenderedGlobalGeometryView:
    """One rendered global view and its virtual-camera provenance."""

    view_id: str
    source_image_ids: tuple[str, ...]
    center: tuple[float, float, float]
    forward: tuple[float, float, float]
    y_down: tuple[float, float, float]
    payload: bytes


def render_global_geometry_views(
    reconstruction: object,
    *,
    image_ids: tuple[str, ...],
    config: GlobalGeometryViewConfig,
) -> tuple[RenderedGlobalGeometryView, ...]:
    """Render up to three Stage6 global views from one VGGT reconstruction."""

    points, colors = _extract_scene_points(reconstruction, config=config)
    virtual_views = _merge_views_to_three(
        _camera_packets(reconstruction, image_ids=image_ids)
    )
    rendered: list[RenderedGlobalGeometryView] = []
    for view_index, view in enumerate(virtual_views, start=1):
        payload = _render_global_view(
            points=points,
            colors=colors,
            view=view,
            title=(
                f"Stage6 global geometry view {view_index} | "
                f"sources={view['source_view_indices']}"
            ),
            config=config,
        )
        rendered.append(
            RenderedGlobalGeometryView(
                view_id=f"global_geometry_view_{view_index:02d}",
                source_image_ids=tuple(str(item) for item in view["source_image_ids"]),
                center=_vector_tuple(view["center"]),
                forward=_vector_tuple(view["forward"]),
                y_down=_vector_tuple(view["y_down"]),
                payload=payload,
            )
        )
    return tuple(rendered)


def _extract_scene_points(
    reconstruction: object,
    *,
    config: GlobalGeometryViewConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the shared filtered scene point cloud used by every view."""

    points = as_numpy_array(
        getattr(reconstruction, "world_points"),
        dtype=np.float32,
    ).reshape(-1, 3)
    confidence = as_numpy_array(
        getattr(reconstruction, "world_points_conf"),
        dtype=np.float32,
    ).reshape(-1)
    colors = _image_tensor_colors(getattr(reconstruction, "image_tensor")).reshape(
        -1, 3
    )
    if points.shape[0] != confidence.shape[0] or points.shape[0] != colors.shape[0]:
        raise ValueError(
            "VGGT world_points, confidence, and image_tensor must share pixel count"
        )

    keep = (
        np.isfinite(points).all(axis=1) & np.isfinite(confidence) & (confidence > 1e-5)
    )
    if np.any(keep) and config.confidence_percentile > 0.0:
        threshold = float(np.percentile(confidence[keep], config.confidence_percentile))
        keep &= confidence >= threshold
    keep &= colors.sum(axis=1) >= 16
    keep &= ~((colors > 240).all(axis=1))

    points = points[keep].astype(np.float32, copy=False)
    colors = colors[keep].astype(np.uint8, copy=False)
    if points.shape[0] == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
        )
    return _density_filter(
        points,
        colors,
        keep_ratio=config.density_keep_ratio,
        knn_k=config.density_knn_k,
    )


def _image_tensor_colors(image_tensor: object) -> np.ndarray:
    """Convert a VGGT image tensor into Stage6 uint8 RGB values."""

    images = as_numpy_array(image_tensor)
    if images.ndim != 4:
        raise ValueError("image_tensor must have four dimensions")
    if images.shape[1] == 3:
        images = np.transpose(images, (0, 2, 3, 1))
    elif images.shape[-1] != 3:
        raise ValueError("image_tensor must contain RGB channels")
    return (images * 255).astype(np.uint8)


def _density_filter(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    keep_ratio: float,
    knn_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the densest Stage6 point fraction by local kNN distance."""

    if points.shape[0] <= 1:
        return points, colors
    ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    if ratio >= 0.999999:
        return points, colors
    keep_count = max(1, int(np.ceil(points.shape[0] * ratio)))
    if keep_count >= points.shape[0]:
        return points, colors

    k = min(max(2, int(knn_k) + 1), points.shape[0])
    tree = cKDTree(points)
    try:
        distances, _ = tree.query(points, k=k, workers=-1)
    except TypeError:
        distances, _ = tree.query(points, k=k)
    local_distance = distances[:, 1] if k == 2 else np.mean(distances[:, 1:], axis=1)
    keep_indices = np.argpartition(local_distance, keep_count - 1)[:keep_count]
    keep_mask = np.zeros((points.shape[0],), dtype=bool)
    keep_mask[keep_indices] = True
    return points[keep_mask], colors[keep_mask]


def _camera_packets(
    reconstruction: object,
    *,
    image_ids: tuple[str, ...],
) -> list[dict[str, object]]:
    """Build one camera packet per original VGGT view."""

    extrinsic = as_numpy_array(
        getattr(reconstruction, "extrinsic"),
        dtype=np.float32,
    )
    if extrinsic.ndim != 3 or extrinsic.shape[1:] != (4, 4):
        raise ValueError("VGGT extrinsic must have shape [views, 4, 4]")
    if extrinsic.shape[0] != len(image_ids):
        raise ValueError("VGGT extrinsic view count does not match image_ids")

    packets: list[dict[str, object]] = []
    for view_index, image_id in enumerate(image_ids):
        pose = np.linalg.inv(extrinsic[view_index]).astype(np.float32, copy=False)
        packets.append(
            {
                "source_image_ids": [image_id],
                "source_view_indices": [view_index + 1],
                "center": pose[:3, 3],
                "forward": _normalize(
                    pose[:3, 2],
                    np.array([0.0, 0.0, 1.0], dtype=np.float32),
                ),
                "y_down": _normalize(
                    pose[:3, 1],
                    np.array([0.0, 1.0, 0.0], dtype=np.float32),
                ),
            }
        )
    return packets


def _merge_views_to_three(
    camera_packets: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Greedily merge the most horizontally aligned cameras down to three."""

    views = [
        {
            "source_image_ids": list(packet["source_image_ids"]),
            "source_view_indices": list(packet["source_view_indices"]),
            "center": np.asarray(packet["center"], dtype=np.float32).copy(),
            "forward": np.asarray(packet["forward"], dtype=np.float32).copy(),
            "y_down": np.asarray(packet["y_down"], dtype=np.float32).copy(),
        }
        for packet in camera_packets
    ]

    while len(views) > 3:
        best_pair: tuple[int, int] | None = None
        best_score = -2.0
        for left in range(len(views)):
            for right in range(left + 1, len(views)):
                left_forward = np.asarray(
                    views[left]["forward"], dtype=np.float32
                ).copy()
                right_forward = np.asarray(
                    views[right]["forward"], dtype=np.float32
                ).copy()
                left_forward[1] = 0.0
                right_forward[1] = 0.0
                left_forward = _normalize(
                    left_forward,
                    np.asarray(views[left]["forward"], dtype=np.float32),
                )
                right_forward = _normalize(
                    right_forward,
                    np.asarray(views[right]["forward"], dtype=np.float32),
                )
                score = float(np.dot(left_forward, right_forward))
                if score > best_score:
                    best_score = score
                    best_pair = (left, right)
        if best_pair is None:
            break

        left, right = best_pair
        left_source_ids = list(views[left]["source_image_ids"])
        right_source_ids = list(views[right]["source_image_ids"])
        left_view_indices = list(views[left]["source_view_indices"])
        right_view_indices = list(views[right]["source_view_indices"])
        merged = {
            "source_image_ids": [*left_source_ids, *right_source_ids],
            "source_view_indices": [*left_view_indices, *right_view_indices],
            "center": np.mean(
                np.stack(
                    [
                        np.asarray(views[left]["center"], dtype=np.float32),
                        np.asarray(views[right]["center"], dtype=np.float32),
                    ],
                    axis=0,
                ),
                axis=0,
            ),
            "forward": _normalize(
                np.asarray(views[left]["forward"], dtype=np.float32)
                + np.asarray(views[right]["forward"], dtype=np.float32),
                np.asarray(views[left]["forward"], dtype=np.float32),
            ),
            "y_down": _normalize(
                np.asarray(views[left]["y_down"], dtype=np.float32)
                + np.asarray(views[right]["y_down"], dtype=np.float32),
                np.asarray(views[left]["y_down"], dtype=np.float32),
            ),
        }
        views = [item for index, item in enumerate(views) if index not in {left, right}]
        views.append(merged)
    return views[:3]


def _render_global_view(
    *,
    points: np.ndarray,
    colors: np.ndarray,
    view: dict[str, object],
    title: str,
    config: GlobalGeometryViewConfig,
) -> bytes:
    """Render the shared scene from one virtual camera as PNG bytes."""

    view_points = _transform_points(points, view=view)
    render_colors = colors
    if view_points.shape[0] == 0:
        view_points = np.zeros((1, 3), dtype=np.float32)
        render_colors = np.full((1, 3), 255, dtype=np.uint8)
    low = np.percentile(view_points, config.range_low_percentile, axis=0)
    high = np.percentile(view_points, config.range_high_percentile, axis=0)
    center = (low + high) / 2.0
    radius = max(float(np.max(high - low)) / 2.0 * config.range_scale, 1.0)

    fig = plt.figure(
        figsize=(config.figure_size, config.figure_size),
        facecolor="white",
    )
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    ax.computed_zorder = False
    ax.scatter(
        view_points[:, 0],
        view_points[:, 1],
        view_points[:, 2],
        c=render_colors[:, :3] / 255.0,
        s=config.point_size,
        depthshade=False,
        zorder=1.0,
    )
    ax.view_init(elev=config.elev, azim=config.azim)
    ax.set_title(title, fontsize=10, pad=3)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
    ax.set_box_aspect((1.0, 1.0, 1.0), zoom=config.axis_zoom)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    output = BytesIO()
    fig.savefig(output, format="png", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return output.getvalue()


def _transform_points(
    points: np.ndarray,
    *,
    view: dict[str, object],
) -> np.ndarray:
    """Transform world points into one virtual-camera basis."""

    center = np.asarray(view["center"], dtype=np.float32)
    return (points - center[None, :]) @ _view_basis(view)


def _view_basis(view: dict[str, object]) -> np.ndarray:
    """Return the orthonormal camera basis used by Stage6 rendering."""

    forward = _normalize(
        np.asarray(view["forward"], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    y_down = _normalize(
        np.asarray(view["y_down"], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    x_axis = _normalize(
        np.cross(y_down, forward),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    y_axis = _normalize(np.cross(forward, x_axis), y_down)
    return np.stack([x_axis, y_axis, forward], axis=1).astype(
        np.float32,
        copy=False,
    )


def _normalize(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Normalize one vector or return its Stage6 fallback."""

    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return fallback.astype(np.float32, copy=False)
    return (vector / norm).astype(np.float32, copy=False)


def _vector_tuple(value: object) -> tuple[float, float, float]:
    """Convert one NumPy camera vector into a typed tuple."""

    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (3,):
        raise ValueError("virtual-camera vectors must contain three values")
    return (float(vector[0]), float(vector[1]), float(vector[2]))
