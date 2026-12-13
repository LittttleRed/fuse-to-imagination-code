"""Validated algorithm configuration for target-view synthesis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field


TARGET_VIEW_IMAGE_WIDTH = 768
TARGET_VIEW_IMAGE_HEIGHT = 576
TARGET_VIEW_IMAGE_SIZE = (TARGET_VIEW_IMAGE_WIDTH, TARGET_VIEW_IMAGE_HEIGHT)
WORLDSTEREO_IMAGE_WIDTH = TARGET_VIEW_IMAGE_WIDTH
WORLDSTEREO_IMAGE_HEIGHT = TARGET_VIEW_IMAGE_HEIGHT
WORLDSTEREO_IMAGE_SIZE = (WORLDSTEREO_IMAGE_WIDTH, WORLDSTEREO_IMAGE_HEIGHT)
TARGET_VIEW_FOV_DEGREES = 90.0


@dataclass(frozen=True)
class TargetViewEntryFilterConfig:
    """BEV-sufficiency VLM filtering and response-validation policy."""

    max_response_validation_attempts: int = 3
    temperature: float = 0.0
    request_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        """Validate finite decoding and response-validation limits."""

        _require_positive_int(
            self.max_response_validation_attempts,
            "max_response_validation_attempts",
        )
        _require_number_between(self.temperature, "temperature", 0.0, 2.0)
        _require_positive_number(
            self.request_timeout_seconds,
            "request_timeout_seconds",
        )
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(
            self,
            "request_timeout_seconds",
            float(self.request_timeout_seconds),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable entry-filter configuration."""

        return {
            "max_response_validation_attempts": (self.max_response_validation_attempts),
            "temperature": self.temperature,
            "request_timeout_seconds": self.request_timeout_seconds,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewEntryFilterConfig:
        """Parse one strict entry-filter configuration object."""

        _reject_unknown_fields(
            payload,
            {
                "max_response_validation_attempts",
                "temperature",
                "request_timeout_seconds",
            },
            "entry_filter",
        )
        defaults = cls()
        return cls(
            max_response_validation_attempts=_optional_int(
                payload,
                "max_response_validation_attempts",
                defaults.max_response_validation_attempts,
            ),
            temperature=_optional_float(
                payload,
                "temperature",
                defaults.temperature,
            ),
            request_timeout_seconds=_optional_float(
                payload,
                "request_timeout_seconds",
                defaults.request_timeout_seconds,
            ),
        )


@dataclass(frozen=True)
class TargetViewKeyObjectConfig:
    """Strict key-object selection limits and VLM request policy."""

    max_objects: int = 8
    temperature: float = 0.0
    request_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        """Validate object count and annotation-VLM request values."""

        _require_int_between(self.max_objects, "max_objects", 1, 8)
        _require_number_between(self.temperature, "temperature", 0.0, 2.0)
        _require_positive_number(
            self.request_timeout_seconds,
            "request_timeout_seconds",
        )
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(
            self,
            "request_timeout_seconds",
            float(self.request_timeout_seconds),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable key-object configuration."""

        return {
            "max_objects": self.max_objects,
            "temperature": self.temperature,
            "request_timeout_seconds": self.request_timeout_seconds,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewKeyObjectConfig:
        """Parse a strict key-object configuration object."""

        _reject_unknown_fields(
            payload,
            {"max_objects", "temperature", "request_timeout_seconds"},
            "key_objects",
        )
        defaults = cls()
        return cls(
            max_objects=_optional_int(
                payload,
                "max_objects",
                defaults.max_objects,
            ),
            temperature=_optional_float(
                payload,
                "temperature",
                defaults.temperature,
            ),
            request_timeout_seconds=_optional_float(
                payload,
                "request_timeout_seconds",
                defaults.request_timeout_seconds,
            ),
        )


@dataclass(frozen=True)
class TargetViewPlannerConfig:
    """Finite planner and optional orientation-tool budgets."""

    max_planner_steps: int = 4
    max_orientation_queries: int = 1
    max_action_validation_attempts: int = 3
    temperature: float = 0.0

    def __post_init__(self) -> None:
        """Validate planner budgets and decoding temperature."""

        _require_positive_int(self.max_planner_steps, "max_planner_steps")
        _require_non_negative_int(
            self.max_orientation_queries,
            "max_orientation_queries",
        )
        _require_positive_int(
            self.max_action_validation_attempts,
            "max_action_validation_attempts",
        )
        _require_number_between(self.temperature, "temperature", 0.0, 2.0)
        object.__setattr__(self, "temperature", float(self.temperature))

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable planner configuration."""

        return {
            "max_planner_steps": self.max_planner_steps,
            "max_orientation_queries": self.max_orientation_queries,
            "max_action_validation_attempts": self.max_action_validation_attempts,
            "temperature": self.temperature,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> TargetViewPlannerConfig:
        """Parse a strict planner configuration object."""

        _reject_unknown_fields(
            payload,
            {
                "max_planner_steps",
                "max_orientation_queries",
                "max_action_validation_attempts",
                "temperature",
            },
            "planner",
        )
        defaults = cls()
        return cls(
            max_planner_steps=_optional_int(
                payload,
                "max_planner_steps",
                defaults.max_planner_steps,
            ),
            max_orientation_queries=_optional_int(
                payload,
                "max_orientation_queries",
                defaults.max_orientation_queries,
            ),
            max_action_validation_attempts=_optional_int(
                payload,
                "max_action_validation_attempts",
                defaults.max_action_validation_attempts,
            ),
            temperature=_optional_float(
                payload,
                "temperature",
                defaults.temperature,
            ),
        )


@dataclass(frozen=True)
class TargetViewOrientationConfig:
    """SAM2 isolation and Orient Anything confidence policy."""

    confidence_threshold: float = 0.5
    crop_padding_ratio: float = 0.1

    def __post_init__(self) -> None:
        """Validate confidence and crop-padding ratios."""

        _require_probability(self.confidence_threshold, "confidence_threshold")
        _require_probability(self.crop_padding_ratio, "crop_padding_ratio")
        object.__setattr__(
            self,
            "confidence_threshold",
            float(self.confidence_threshold),
        )
        object.__setattr__(
            self,
            "crop_padding_ratio",
            float(self.crop_padding_ratio),
        )

    def to_dict(self) -> dict[str, object]:
        """Return complete orientation inspection configuration."""

        return {
            "confidence_threshold": self.confidence_threshold,
            "crop_padding_ratio": self.crop_padding_ratio,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewOrientationConfig:
        """Parse a strict orientation inspection configuration object."""

        _reject_unknown_fields(
            payload,
            {"confidence_threshold", "crop_padding_ratio"},
            "orientation",
        )
        defaults = cls()
        return cls(
            confidence_threshold=_optional_float(
                payload,
                "confidence_threshold",
                defaults.confidence_threshold,
            ),
            crop_padding_ratio=_optional_float(
                payload,
                "crop_padding_ratio",
                defaults.crop_padding_ratio,
            ),
        )


@dataclass(frozen=True)
class TargetViewSceneEvidenceConfig:
    """Point filtering, object anchoring, and planner-view parameters."""

    confidence_percentile: float = 15.0
    density_keep_ratio: float = 0.99
    density_knn_k: int = 12
    object_point_fallback_radius: int = 5
    max_global_views: int = 0

    def __post_init__(self) -> None:
        """Validate scene-evidence filtering parameters."""

        _require_number_between(
            self.confidence_percentile,
            "confidence_percentile",
            0.0,
            100.0,
        )
        _require_probability(
            self.density_keep_ratio,
            "density_keep_ratio",
            allow_zero=False,
        )
        _require_positive_int(self.density_knn_k, "density_knn_k")
        _require_non_negative_int(
            self.object_point_fallback_radius,
            "object_point_fallback_radius",
        )
        _require_int_between(self.max_global_views, "max_global_views", 0, 0)
        object.__setattr__(
            self,
            "confidence_percentile",
            float(self.confidence_percentile),
        )
        object.__setattr__(
            self,
            "density_keep_ratio",
            float(self.density_keep_ratio),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable scene-evidence configuration."""

        return {
            "confidence_percentile": self.confidence_percentile,
            "density_keep_ratio": self.density_keep_ratio,
            "density_knn_k": self.density_knn_k,
            "object_point_fallback_radius": self.object_point_fallback_radius,
            "max_global_views": self.max_global_views,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewSceneEvidenceConfig:
        """Parse a strict scene-evidence configuration object."""

        fields = {
            "confidence_percentile",
            "density_keep_ratio",
            "density_knn_k",
            "object_point_fallback_radius",
            "max_global_views",
        }
        _reject_unknown_fields(payload, fields, "scene_evidence")
        defaults = cls()
        return cls(
            confidence_percentile=_optional_float(
                payload,
                "confidence_percentile",
                defaults.confidence_percentile,
            ),
            density_keep_ratio=_optional_float(
                payload,
                "density_keep_ratio",
                defaults.density_keep_ratio,
            ),
            density_knn_k=_optional_int(
                payload,
                "density_knn_k",
                defaults.density_knn_k,
            ),
            object_point_fallback_radius=_optional_int(
                payload,
                "object_point_fallback_radius",
                defaults.object_point_fallback_radius,
            ),
            max_global_views=_optional_int(
                payload,
                "max_global_views",
                defaults.max_global_views,
            ),
        )


@dataclass(frozen=True)
class TargetViewLabCleanupConfig:
    """Local CIELAB outlier cleanup parameters for colored guides."""

    enabled: bool = True
    radius: float = 8.0
    delta_e_threshold: float = 30.0
    min_neighbors: int = 6
    max_neighbors: int = 32
    max_component_area: int = 80
    background_threshold: int = 210
    min_background_ratio: float = 0.25
    min_color_consensus_ratio: float = 0.50
    inpaint_radius: int = 2

    def __post_init__(self) -> None:
        """Validate guide cleanup thresholds and neighborhood limits."""

        _require_bool(self.enabled, "enabled")
        _require_positive_number(self.radius, "radius")
        _require_positive_number(self.delta_e_threshold, "delta_e_threshold")
        _require_positive_int(self.min_neighbors, "min_neighbors")
        _require_positive_int(self.max_neighbors, "max_neighbors")
        if self.max_neighbors < self.min_neighbors:
            raise ValueError("max_neighbors must be at least min_neighbors")
        _require_positive_int(self.max_component_area, "max_component_area")
        _require_int_between(
            self.background_threshold,
            "background_threshold",
            0,
            255,
        )
        _require_probability(
            self.min_background_ratio,
            "min_background_ratio",
        )
        _require_probability(
            self.min_color_consensus_ratio,
            "min_color_consensus_ratio",
        )
        _require_positive_int(self.inpaint_radius, "inpaint_radius")
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(
            self,
            "delta_e_threshold",
            float(self.delta_e_threshold),
        )
        object.__setattr__(
            self,
            "min_background_ratio",
            float(self.min_background_ratio),
        )
        object.__setattr__(
            self,
            "min_color_consensus_ratio",
            float(self.min_color_consensus_ratio),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable LAB cleanup configuration."""

        return {
            "enabled": self.enabled,
            "radius": self.radius,
            "delta_e_threshold": self.delta_e_threshold,
            "min_neighbors": self.min_neighbors,
            "max_neighbors": self.max_neighbors,
            "max_component_area": self.max_component_area,
            "background_threshold": self.background_threshold,
            "min_background_ratio": self.min_background_ratio,
            "min_color_consensus_ratio": self.min_color_consensus_ratio,
            "inpaint_radius": self.inpaint_radius,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewLabCleanupConfig:
        """Parse a strict LAB cleanup configuration object."""

        fields = {
            "enabled",
            "radius",
            "delta_e_threshold",
            "min_neighbors",
            "max_neighbors",
            "max_component_area",
            "background_threshold",
            "min_background_ratio",
            "min_color_consensus_ratio",
            "inpaint_radius",
        }
        _reject_unknown_fields(payload, fields, "candidate.lab_cleanup")
        defaults = cls()
        return cls(
            enabled=_optional_bool(payload, "enabled", defaults.enabled),
            radius=_optional_float(payload, "radius", defaults.radius),
            delta_e_threshold=_optional_float(
                payload,
                "delta_e_threshold",
                defaults.delta_e_threshold,
            ),
            min_neighbors=_optional_int(
                payload,
                "min_neighbors",
                defaults.min_neighbors,
            ),
            max_neighbors=_optional_int(
                payload,
                "max_neighbors",
                defaults.max_neighbors,
            ),
            max_component_area=_optional_int(
                payload,
                "max_component_area",
                defaults.max_component_area,
            ),
            background_threshold=_optional_int(
                payload,
                "background_threshold",
                defaults.background_threshold,
            ),
            min_background_ratio=_optional_float(
                payload,
                "min_background_ratio",
                defaults.min_background_ratio,
            ),
            min_color_consensus_ratio=_optional_float(
                payload,
                "min_color_consensus_ratio",
                defaults.min_color_consensus_ratio,
            ),
            inpaint_radius=_optional_int(
                payload,
                "inpaint_radius",
                defaults.inpaint_radius,
            ),
        )


@dataclass(frozen=True)
class TargetViewCandidateConfig:
    """Target-camera rendering, visibility, and precheck parameters."""

    image_width: int = 1280
    image_height: int = 960
    fov_degrees: float = TARGET_VIEW_FOV_DEGREES
    point_radius: int = 1
    confidence_percentile: float = 15.0
    depth_near_percentile: float = 2.0
    depth_far_percentile: float = 98.0
    blank_ratio_threshold: float = 0.90
    white_threshold: int = 250
    near_camera_cone_enabled: bool = True
    near_camera_cone_half_angle_degrees: float = 65.0
    near_camera_cone_depth_ratio: float = 0.20
    duplicate_position_tolerance_scene_ratio: float = 0.01
    duplicate_forward_tolerance_degrees: float = 3.0
    object_depth_tolerance_scene_ratio: float = 0.01
    object_proxy_radius_scene_ratio: float = 0.08
    lab_cleanup: TargetViewLabCleanupConfig = field(
        default_factory=TargetViewLabCleanupConfig
    )

    def __post_init__(self) -> None:
        """Validate candidate camera, visibility, and image parameters."""

        _require_positive_int(self.image_width, "image_width")
        _require_positive_int(self.image_height, "image_height")
        _require_number_between(
            self.fov_degrees,
            "fov_degrees",
            0.0,
            180.0,
            include_lower=False,
            include_upper=False,
        )
        _require_non_negative_int(self.point_radius, "point_radius")
        _require_number_between(
            self.confidence_percentile,
            "confidence_percentile",
            0.0,
            100.0,
        )
        _require_number_between(
            self.depth_near_percentile,
            "depth_near_percentile",
            0.0,
            100.0,
        )
        _require_number_between(
            self.depth_far_percentile,
            "depth_far_percentile",
            0.0,
            100.0,
        )
        if self.depth_near_percentile >= self.depth_far_percentile:
            raise ValueError(
                "depth_near_percentile must be less than depth_far_percentile"
            )
        _require_probability(self.blank_ratio_threshold, "blank_ratio_threshold")
        _require_int_between(self.white_threshold, "white_threshold", 0, 255)
        _require_bool(self.near_camera_cone_enabled, "near_camera_cone_enabled")
        _require_number_between(
            self.near_camera_cone_half_angle_degrees,
            "near_camera_cone_half_angle_degrees",
            0.0,
            90.0,
            include_upper=False,
        )
        _require_non_negative_number(
            self.near_camera_cone_depth_ratio,
            "near_camera_cone_depth_ratio",
        )
        _require_non_negative_number(
            self.duplicate_position_tolerance_scene_ratio,
            "duplicate_position_tolerance_scene_ratio",
        )
        _require_number_between(
            self.duplicate_forward_tolerance_degrees,
            "duplicate_forward_tolerance_degrees",
            0.0,
            180.0,
        )
        _require_non_negative_number(
            self.object_depth_tolerance_scene_ratio,
            "object_depth_tolerance_scene_ratio",
        )
        _require_non_negative_number(
            self.object_proxy_radius_scene_ratio,
            "object_proxy_radius_scene_ratio",
        )
        if not isinstance(self.lab_cleanup, TargetViewLabCleanupConfig):
            raise TypeError("lab_cleanup must be TargetViewLabCleanupConfig")
        for field_name in (
            "fov_degrees",
            "confidence_percentile",
            "depth_near_percentile",
            "depth_far_percentile",
            "blank_ratio_threshold",
            "near_camera_cone_half_angle_degrees",
            "near_camera_cone_depth_ratio",
            "duplicate_position_tolerance_scene_ratio",
            "duplicate_forward_tolerance_degrees",
            "object_depth_tolerance_scene_ratio",
            "object_proxy_radius_scene_ratio",
        ):
            object.__setattr__(self, field_name, float(getattr(self, field_name)))

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable candidate configuration."""

        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "fov_degrees": self.fov_degrees,
            "point_radius": self.point_radius,
            "confidence_percentile": self.confidence_percentile,
            "depth_near_percentile": self.depth_near_percentile,
            "depth_far_percentile": self.depth_far_percentile,
            "blank_ratio_threshold": self.blank_ratio_threshold,
            "white_threshold": self.white_threshold,
            "near_camera_cone_enabled": self.near_camera_cone_enabled,
            "near_camera_cone_half_angle_degrees": (
                self.near_camera_cone_half_angle_degrees
            ),
            "near_camera_cone_depth_ratio": self.near_camera_cone_depth_ratio,
            "duplicate_position_tolerance_scene_ratio": (
                self.duplicate_position_tolerance_scene_ratio
            ),
            "duplicate_forward_tolerance_degrees": (
                self.duplicate_forward_tolerance_degrees
            ),
            "object_depth_tolerance_scene_ratio": (
                self.object_depth_tolerance_scene_ratio
            ),
            "object_proxy_radius_scene_ratio": self.object_proxy_radius_scene_ratio,
            "lab_cleanup": self.lab_cleanup.to_dict(),
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewCandidateConfig:
        """Parse a strict candidate configuration object."""

        fields = {
            "image_width",
            "image_height",
            "fov_degrees",
            "point_radius",
            "confidence_percentile",
            "depth_near_percentile",
            "depth_far_percentile",
            "blank_ratio_threshold",
            "white_threshold",
            "near_camera_cone_enabled",
            "near_camera_cone_half_angle_degrees",
            "near_camera_cone_depth_ratio",
            "duplicate_position_tolerance_scene_ratio",
            "duplicate_forward_tolerance_degrees",
            "object_depth_tolerance_scene_ratio",
            "object_proxy_radius_scene_ratio",
            "lab_cleanup",
        }
        _reject_unknown_fields(payload, fields, "candidate")
        defaults = cls()
        lab_cleanup = TargetViewLabCleanupConfig.from_mapping(
            _optional_mapping(payload, "lab_cleanup")
        )
        return cls(
            image_width=_optional_int(payload, "image_width", defaults.image_width),
            image_height=_optional_int(
                payload,
                "image_height",
                defaults.image_height,
            ),
            fov_degrees=_optional_float(
                payload,
                "fov_degrees",
                defaults.fov_degrees,
            ),
            point_radius=_optional_int(
                payload,
                "point_radius",
                defaults.point_radius,
            ),
            confidence_percentile=_optional_float(
                payload,
                "confidence_percentile",
                defaults.confidence_percentile,
            ),
            depth_near_percentile=_optional_float(
                payload,
                "depth_near_percentile",
                defaults.depth_near_percentile,
            ),
            depth_far_percentile=_optional_float(
                payload,
                "depth_far_percentile",
                defaults.depth_far_percentile,
            ),
            blank_ratio_threshold=_optional_float(
                payload,
                "blank_ratio_threshold",
                defaults.blank_ratio_threshold,
            ),
            white_threshold=_optional_int(
                payload,
                "white_threshold",
                defaults.white_threshold,
            ),
            near_camera_cone_enabled=_optional_bool(
                payload,
                "near_camera_cone_enabled",
                defaults.near_camera_cone_enabled,
            ),
            near_camera_cone_half_angle_degrees=_optional_float(
                payload,
                "near_camera_cone_half_angle_degrees",
                defaults.near_camera_cone_half_angle_degrees,
            ),
            near_camera_cone_depth_ratio=_optional_float(
                payload,
                "near_camera_cone_depth_ratio",
                defaults.near_camera_cone_depth_ratio,
            ),
            duplicate_position_tolerance_scene_ratio=_optional_float(
                payload,
                "duplicate_position_tolerance_scene_ratio",
                defaults.duplicate_position_tolerance_scene_ratio,
            ),
            duplicate_forward_tolerance_degrees=_optional_float(
                payload,
                "duplicate_forward_tolerance_degrees",
                defaults.duplicate_forward_tolerance_degrees,
            ),
            object_depth_tolerance_scene_ratio=_optional_float(
                payload,
                "object_depth_tolerance_scene_ratio",
                defaults.object_depth_tolerance_scene_ratio,
            ),
            object_proxy_radius_scene_ratio=_optional_float(
                payload,
                "object_proxy_radius_scene_ratio",
                defaults.object_proxy_radius_scene_ratio,
            ),
            lab_cleanup=lab_cleanup,
        )


@dataclass(frozen=True)
class TargetViewGenerationConfig:
    """WorldStereo scene preparation and per-record generation budgets."""

    max_attempts: int = 2
    max_accepted_views: int = 2
    include_bev_helpers: bool = True
    max_scene_points: int = 1_200_000
    point_confidence_percentile: float = 5.0
    trajectory_frames: int = 21
    render_width: int = WORLDSTEREO_IMAGE_WIDTH
    render_height: int = WORLDSTEREO_IMAGE_HEIGHT

    def __post_init__(self) -> None:
        """Validate finite generation and accepted-view budgets."""

        _require_positive_int(self.max_attempts, "max_attempts")
        _require_int_between(
            self.max_accepted_views,
            "max_accepted_views",
            1,
            2,
        )
        _require_bool(self.include_bev_helpers, "include_bev_helpers")
        _require_positive_int(self.max_scene_points, "max_scene_points")
        _require_number_between(
            self.point_confidence_percentile,
            "point_confidence_percentile",
            0.0,
            100.0,
        )
        object.__setattr__(
            self,
            "point_confidence_percentile",
            float(self.point_confidence_percentile),
        )
        if self.trajectory_frames != 21:
            raise ValueError("WorldStereo requires trajectory_frames=21")
        _require_positive_int(self.render_width, "render_width")
        _require_positive_int(self.render_height, "render_height")
        if (self.render_width, self.render_height) != WORLDSTEREO_IMAGE_SIZE:
            raise ValueError(
                "WorldStereo render size is fixed at "
                f"{WORLDSTEREO_IMAGE_WIDTH}x{WORLDSTEREO_IMAGE_HEIGHT}"
            )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable generation configuration."""

        return {
            "max_attempts": self.max_attempts,
            "max_accepted_views": self.max_accepted_views,
            "include_bev_helpers": self.include_bev_helpers,
            "max_scene_points": self.max_scene_points,
            "point_confidence_percentile": self.point_confidence_percentile,
            "trajectory_frames": self.trajectory_frames,
            "render_width": self.render_width,
            "render_height": self.render_height,
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewGenerationConfig:
        """Parse a strict generation configuration object."""

        _reject_unknown_fields(
            payload,
            {
                "max_attempts",
                "max_accepted_views",
                "include_bev_helpers",
                "max_scene_points",
                "point_confidence_percentile",
                "trajectory_frames",
                "render_width",
                "render_height",
            },
            "generation",
        )
        defaults = cls()
        return cls(
            max_attempts=_optional_int(
                payload,
                "max_attempts",
                defaults.max_attempts,
            ),
            max_accepted_views=_optional_int(
                payload,
                "max_accepted_views",
                defaults.max_accepted_views,
            ),
            include_bev_helpers=_optional_bool(
                payload,
                "include_bev_helpers",
                defaults.include_bev_helpers,
            ),
            max_scene_points=_optional_int(
                payload,
                "max_scene_points",
                defaults.max_scene_points,
            ),
            point_confidence_percentile=_optional_float(
                payload,
                "point_confidence_percentile",
                defaults.point_confidence_percentile,
            ),
            trajectory_frames=_optional_int(
                payload,
                "trajectory_frames",
                defaults.trajectory_frames,
            ),
            render_width=_optional_int(
                payload,
                "render_width",
                defaults.render_width,
            ),
            render_height=_optional_int(
                payload,
                "render_height",
                defaults.render_height,
            ),
        )


@dataclass(frozen=True)
class TargetViewVerificationConfig:
    """Target-camera verification policy."""

    camera_full_rotation_threshold_degrees: float = 30.0
    camera_position_threshold_scene_ratio: float = 0.1

    def __post_init__(self) -> None:
        """Validate the full-rotation angular threshold."""

        _require_number_between(
            self.camera_full_rotation_threshold_degrees,
            "camera_full_rotation_threshold_degrees",
            0.0,
            180.0,
            include_lower=False,
        )
        object.__setattr__(
            self,
            "camera_full_rotation_threshold_degrees",
            float(self.camera_full_rotation_threshold_degrees),
        )
        _require_number_between(
            self.camera_position_threshold_scene_ratio,
            "camera_position_threshold_scene_ratio",
            0.0,
            1.0,
            include_lower=False,
        )
        object.__setattr__(
            self,
            "camera_position_threshold_scene_ratio",
            float(self.camera_position_threshold_scene_ratio),
        )

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable verification configuration."""

        return {
            "camera_full_rotation_threshold_degrees": (
                self.camera_full_rotation_threshold_degrees
            ),
            "camera_position_threshold_scene_ratio": (
                self.camera_position_threshold_scene_ratio
            ),
        }

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> TargetViewVerificationConfig:
        """Parse a strict verification configuration object."""

        _reject_unknown_fields(
            payload,
            {
                "camera_full_rotation_threshold_degrees",
                "camera_position_threshold_scene_ratio",
            },
            "verification",
        )
        defaults = cls()
        return cls(
            camera_full_rotation_threshold_degrees=_optional_float(
                payload,
                "camera_full_rotation_threshold_degrees",
                defaults.camera_full_rotation_threshold_degrees,
            ),
            camera_position_threshold_scene_ratio=_optional_float(
                payload,
                "camera_position_threshold_scene_ratio",
                defaults.camera_position_threshold_scene_ratio,
            ),
        )


@dataclass(frozen=True)
class TargetViewConfig:
    """Complete algorithm configuration shared by one target-view build."""

    entry_filter: TargetViewEntryFilterConfig = field(
        default_factory=TargetViewEntryFilterConfig
    )
    key_objects: TargetViewKeyObjectConfig = field(
        default_factory=TargetViewKeyObjectConfig
    )
    planner: TargetViewPlannerConfig = field(default_factory=TargetViewPlannerConfig)
    orientation: TargetViewOrientationConfig = field(
        default_factory=TargetViewOrientationConfig
    )
    scene_evidence: TargetViewSceneEvidenceConfig = field(
        default_factory=TargetViewSceneEvidenceConfig
    )
    candidate: TargetViewCandidateConfig = field(
        default_factory=TargetViewCandidateConfig
    )
    generation: TargetViewGenerationConfig = field(
        default_factory=TargetViewGenerationConfig
    )
    verification: TargetViewVerificationConfig = field(
        default_factory=TargetViewVerificationConfig
    )

    def __post_init__(self) -> None:
        """Require each configuration section to use its owned contract."""

        expected_types = {
            "entry_filter": TargetViewEntryFilterConfig,
            "key_objects": TargetViewKeyObjectConfig,
            "planner": TargetViewPlannerConfig,
            "orientation": TargetViewOrientationConfig,
            "scene_evidence": TargetViewSceneEvidenceConfig,
            "candidate": TargetViewCandidateConfig,
            "generation": TargetViewGenerationConfig,
            "verification": TargetViewVerificationConfig,
        }
        for field_name, expected_type in expected_types.items():
            if not isinstance(getattr(self, field_name), expected_type):
                raise TypeError(f"{field_name} must be {expected_type.__name__}")

    def to_dict(self) -> dict[str, object]:
        """Return every effective algorithm default as portable JSON."""

        return {
            "entry_filter": self.entry_filter.to_dict(),
            "key_objects": self.key_objects.to_dict(),
            "planner": self.planner.to_dict(),
            "orientation": self.orientation.to_dict(),
            "scene_evidence": self.scene_evidence.to_dict(),
            "candidate": self.candidate.to_dict(),
            "generation": self.generation.to_dict(),
            "verification": self.verification.to_dict(),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> TargetViewConfig:
        """Parse a strict nested target-view configuration object."""

        fields = {
            "entry_filter",
            "key_objects",
            "planner",
            "orientation",
            "scene_evidence",
            "candidate",
            "generation",
            "verification",
        }
        _reject_unknown_fields(payload, fields, "target_view")
        return cls(
            entry_filter=TargetViewEntryFilterConfig.from_mapping(
                _optional_mapping(payload, "entry_filter")
            ),
            key_objects=TargetViewKeyObjectConfig.from_mapping(
                _optional_mapping(payload, "key_objects")
            ),
            planner=TargetViewPlannerConfig.from_mapping(
                _optional_mapping(payload, "planner")
            ),
            orientation=TargetViewOrientationConfig.from_mapping(
                _optional_mapping(payload, "orientation")
            ),
            scene_evidence=TargetViewSceneEvidenceConfig.from_mapping(
                _optional_mapping(payload, "scene_evidence")
            ),
            candidate=TargetViewCandidateConfig.from_mapping(
                _optional_mapping(payload, "candidate")
            ),
            generation=TargetViewGenerationConfig.from_mapping(
                _optional_mapping(payload, "generation")
            ),
            verification=TargetViewVerificationConfig.from_mapping(
                _optional_mapping(payload, "verification")
            ),
        )


def _reject_unknown_fields(
    payload: Mapping[str, object],
    allowed: set[str],
    section: str,
) -> None:
    """Reject undefined configuration fields within one owned section."""

    if not all(isinstance(key, str) for key in payload):
        raise TypeError(f"{section} config keys must be strings")
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"unknown {section} config fields: {unknown!r}")


def _optional_mapping(
    payload: Mapping[str, object],
    key: str,
) -> Mapping[str, object]:
    """Read one optional nested configuration object."""

    value = payload.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a JSON object")
    return value


def _optional_int(
    payload: Mapping[str, object],
    key: str,
    default: int,
) -> int:
    """Read one optional integer without accepting booleans."""

    value = payload.get(key, default)
    if type(value) is not int:
        raise TypeError(f"{key} must be an integer")
    return value


def _optional_float(
    payload: Mapping[str, object],
    key: str,
    default: float,
) -> float:
    """Read one optional finite numeric value without accepting booleans."""

    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{key} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _optional_bool(
    payload: Mapping[str, object],
    key: str,
    default: bool,
) -> bool:
    """Read one optional strict boolean value."""

    value = payload.get(key, default)
    if type(value) is not bool:
        raise TypeError(f"{key} must be a boolean")
    return value


def _require_bool(value: object, name: str) -> None:
    """Require one strict boolean value."""

    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean")


def _require_positive_int(value: object, name: str) -> None:
    """Require one integer greater than zero."""

    _require_int_between(value, name, 1, None)


def _require_non_negative_int(value: object, name: str) -> None:
    """Require one integer greater than or equal to zero."""

    _require_int_between(value, name, 0, None)


def _require_int_between(
    value: object,
    name: str,
    lower: int,
    upper: int | None,
) -> None:
    """Require one integer inside an inclusive range."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < lower or (upper is not None and value > upper):
        upper_text = "infinity" if upper is None else str(upper)
        raise ValueError(f"{name} must be between {lower} and {upper_text}")


def _require_positive_number(value: object, name: str) -> None:
    """Require one finite number greater than zero."""

    _require_number_between(
        value,
        name,
        0.0,
        math.inf,
        include_lower=False,
    )


def _require_non_negative_number(value: object, name: str) -> None:
    """Require one finite number greater than or equal to zero."""

    _require_number_between(value, name, 0.0, math.inf)


def _require_probability(
    value: object,
    name: str,
    *,
    allow_zero: bool = True,
) -> None:
    """Require one finite ratio in the unit interval."""

    _require_number_between(
        value,
        name,
        0.0,
        1.0,
        include_lower=allow_zero,
    )


def _require_number_between(
    value: object,
    name: str,
    lower: float,
    upper: float,
    *,
    include_lower: bool = True,
    include_upper: bool = True,
) -> None:
    """Require one finite number inside the configured range."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    lower_ok = number >= lower if include_lower else number > lower
    upper_ok = number <= upper if include_upper else number < upper
    if not lower_ok or not upper_ok:
        left = "[" if include_lower else "("
        right = "]" if include_upper else ")"
        raise ValueError(f"{name} must be in {left}{lower}, {upper}{right}")
