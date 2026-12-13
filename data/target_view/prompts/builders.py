"""Prompt builders for target-view evidence, direct planning, and generation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.candidate import TargetViewResolvedCamera
from data.target_view.contracts.config import TARGET_VIEW_FOV_DEGREES
from data.target_view.contracts.evidence import TargetViewSceneEvidence
from data.target_view.contracts.orientation import TargetViewOrientationResult
from data.target_view.contracts.planning import (
    TargetViewPlannerContext,
    TargetViewPlannerFeedback,
)
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.json import canonical_json_text
from data.utils.text_resource import read_text_resource

if TYPE_CHECKING:
    from data.target_view.engine.xz_planner_map import XZPlannerReferenceMap


_PROMPTS_ROOT = Path(__file__).resolve().parent
TARGET_VIEW_ENTRY_FILTER_PROMPT_VERSION = "v3"
TARGET_VIEW_ENTRY_FILTER_SYSTEM_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_entry_filter_system.txt"
)
TARGET_VIEW_KEY_OBJECT_PROMPT_VERSION = "v4"
TARGET_VIEW_KEY_OBJECT_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_key_objects.txt"
)
TARGET_VIEW_PLANNER_PROMPT_VERSION = "xz_map_xyz_pose_v1"
TARGET_VIEW_PLANNER_SYSTEM_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_planner_system.txt"
)
TARGET_VIEW_GENERATION_PROMPT_VERSION = "v6"
TARGET_VIEW_GENERATION_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_generation.txt"
)
TARGET_VIEW_QWEN_POSTPROCESS_PROMPT_VERSION = "v1"
TARGET_VIEW_QWEN_POSTPROCESS_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_qwen_postprocess.txt"
)
TARGET_VIEW_QWEN_WALL_FRAME_PROMPT_VERSION = "v1"
TARGET_VIEW_QWEN_WALL_FRAME_TEMPLATE_PATH = (
    _PROMPTS_ROOT / "templates" / "target_view_qwen_wall_frame_cleanup.txt"
)


def build_target_view_entry_filter_prompt(
    manifest: SpatialInterleaveManifest,
    scene_images: tuple[TargetViewSceneImage, ...],
) -> str:
    """Build the answer-free BEV-sufficiency request and image catalog."""

    if not isinstance(manifest, SpatialInterleaveManifest):
        raise TypeError("manifest must be SpatialInterleaveManifest")
    source_ids = tuple(image.image_id for image in manifest.images)
    actual_source_ids = tuple(
        image.image_id for image in scene_images if image.kind == "source"
    )
    if actual_source_ids != source_ids:
        raise ValueError("entry-filter source image order must match the manifest")
    helper_ids = tuple(
        image.image_id for image in scene_images if image.kind == "accepted_bev_helper"
    )
    if tuple(image.image_id for image in scene_images) != (*source_ids, *helper_ids):
        raise ValueError("entry-filter images must contain sources before BEV helpers")
    visible_helper_id = helper_ids[-1] if helper_ids else None
    packet = {
        "question": manifest.question,
        "options": dict(manifest.options),
        "task_type": _entry_filter_task_type(manifest),
        "bev_helper": (
            {"input_index": 1, "image_id": visible_helper_id}
            if visible_helper_id is not None
            else None
        ),
    }
    return "\n".join(
        (
            "Determine whether the existing BEV helper is already sufficient to "
            "support spatial reasoning for this question, or whether a first-person "
            "target view still needs to be generated.",
            "If an image is provided, it contains only the last accepted BEV helper.",
            "If the evidence is insufficient or the decision is uncertain, retain "
            "the target-view process.",
            "",
            "Filtering packet:",
            canonical_json_text(packet),
        )
    )


def target_view_entry_filter_system_prompt() -> str:
    """Return the exact target-view entry-filter system prompt."""

    template = target_view_entry_filter_system_template_text()
    return template


def target_view_entry_filter_system_template_text() -> str:
    """Return the entry-filter template used in build identity."""

    template = read_text_resource(
        TARGET_VIEW_ENTRY_FILTER_SYSTEM_TEMPLATE_PATH,
        strip=True,
    )
    if not template:
        raise ValueError("target-view entry-filter system template must not be empty")
    return template


def build_target_view_key_object_prompt(
    manifest: SpatialInterleaveManifest,
    scene_images: tuple[TargetViewSceneImage, ...],
    *,
    max_objects: int,
) -> str:
    """Render the answer-free key-object prompt for ordered scene images."""

    if type(max_objects) is not int or not 1 <= max_objects <= 8:
        raise ValueError("max_objects must be an integer between 1 and 8")
    template = read_text_resource(TARGET_VIEW_KEY_OBJECT_TEMPLATE_PATH, strip=True)
    if not template:
        raise ValueError("target-view key-object prompt template must not be empty")
    image_catalog = canonical_json_text(
        [
            {"input_index": index, "image_id": image.image_id}
            for index, image in enumerate(scene_images, start=1)
        ]
    )
    variables = {
        "question": manifest.question,
        "options_json": canonical_json_text(dict(manifest.options)),
        "image_catalog_json": image_catalog,
        "num_reference_images": str(len(scene_images)),
        "max_objects": str(max_objects),
    }
    rendered = template
    for key, value in variables.items():
        rendered = rendered.replace("{" + key + "}", value)
    unresolved = [key for key in variables if "{" + key + "}" in rendered]
    if unresolved:
        raise ValueError(f"unresolved target-view prompt variables: {unresolved}")
    return rendered


def target_view_key_object_template_text() -> str:
    """Return the exact default key-object template for build identity."""

    template = read_text_resource(TARGET_VIEW_KEY_OBJECT_TEMPLATE_PATH, strip=True)
    if not template:
        raise ValueError("target-view key-object prompt template must not be empty")
    return template


def build_target_view_generation_prompt(
    manifest: SpatialInterleaveManifest,
    camera: TargetViewResolvedCamera,
) -> str:
    """Return the tested answer-free WorldStereo scene-preservation prompt."""

    if not isinstance(manifest, SpatialInterleaveManifest):
        raise TypeError("manifest must be SpatialInterleaveManifest")
    if not isinstance(camera, TargetViewResolvedCamera):
        raise TypeError("camera must be TargetViewResolvedCamera")
    return target_view_generation_template_text()


def target_view_generation_template_text() -> str:
    """Return the exact default generation template for build identity."""

    template = read_text_resource(TARGET_VIEW_GENERATION_TEMPLATE_PATH, strip=True)
    if not template:
        raise ValueError("target-view generation template must not be empty")
    return template


def target_view_qwen_postprocess_template_text() -> str:
    """Return the validated local Qwen white-region completion prompt."""

    template = read_text_resource(
        TARGET_VIEW_QWEN_POSTPROCESS_TEMPLATE_PATH,
        strip=True,
    )
    if not template:
        raise ValueError("target-view Qwen postprocess template must not be empty")
    return template


def target_view_qwen_wall_frame_template_text() -> str:
    """Return the tested Target-View-only wall-frame cleanup prompt."""

    template = read_text_resource(
        TARGET_VIEW_QWEN_WALL_FRAME_TEMPLATE_PATH,
        strip=True,
    )
    if not template:
        raise ValueError("target-view Qwen wall-frame template must not be empty")
    return template


def build_target_view_planner_bootstrap_prompt(
    manifest: SpatialInterleaveManifest,
    scene_evidence: TargetViewSceneEvidence,
    planner_map: XZPlannerReferenceMap | None = None,
) -> str:
    """Build answer-guided image and geometry context for camera planning."""

    packet = build_target_view_scene_context_packet(
        manifest,
        scene_evidence,
        planner_map=planner_map,
    )
    if planner_map is not None:
        return "\n".join(
            (
                "Use the following scene packet and ordered images to select a "
                "useful first-person camera position and viewing direction in XYZ.",
                "All scene photographs are equal reference images of the same real "
                "scene; do not distinguish source images from BEV helpers. The final "
                "input image is the explicitly labeled source-only XZ planning map "
                "described below.",
                "Use the final map to reason about valid in-scene positions and camera "
                "directions. Its H1-H8 points are references, not a restriction: you "
                "may select another XZ point when it is better for the question.",
                "The adapter fixes only the FOV. Select camera Y and pitch explicitly "
                "through the XYZ fields defined by the system prompt.",
                "",
                "Camera-planning packet:",
                canonical_json_text(packet),
            )
        )
    return _build_target_view_context_prompt(
        lead=(
            "Use the following target-view scene packet and input images to directly "
            "select a camera pose that helps support the given correct answer and is "
            "suitable for generating a first-person image."
        ),
        packet_label="Camera-planning packet",
        packet=packet,
    )


def build_target_view_scene_context_packet(
    manifest: SpatialInterleaveManifest,
    scene_evidence: TargetViewSceneEvidence,
    *,
    planner_map: XZPlannerReferenceMap | None = None,
) -> dict[str, object]:
    """Return the minimal task truth and normalized scene state used by planning."""

    task: dict[str, object] = {
        "question": manifest.question,
        "options": dict(manifest.options),
        "ground_truth_answer": manifest.answer,
    }
    image_ids = (
        *scene_evidence.source_image_ids,
        *scene_evidence.accepted_bev_helper_ids,
    )
    images: list[dict[str, object]] = [
        {
            "input_index": index,
            "image_id": image_id,
        }
        for index, image_id in enumerate(image_ids, start=1)
    ]
    if planner_map is not None:
        images.append(
            {
                "input_index": len(image_ids) + 1,
                "image_id": "source_only_xz_planner_map",
                "role": "annotated_top_down_geometry_reference",
            }
        )
    packet: dict[str, object] = {
        "task": task,
        "images": images,
        "scene": {
            "scene_scale": scene_evidence.coordinate_frame.scene_scale,
            "planner_bounds_xyz": {
                "min": _xyz_dict(scene_evidence.planner_bounds.minimum),
                "max": _xyz_dict(scene_evidence.planner_bounds.maximum),
            },
        },
        "objects": [
            {
                "object_id": anchor.key_object.object_id,
                "object_name": anchor.key_object.object_name,
                "image_id": anchor.key_object.image_id,
                "point_xy": list(anchor.key_object.point_xy),
                "position_xyz": _xyz_dict(anchor.planner_position),
            }
            for anchor in scene_evidence.object_anchors
            if anchor.status == "complete" and anchor.planner_position is not None
        ],
        "cameras": (
            [camera.to_dict() for camera in planner_map.cameras]
            if planner_map is not None
            else [
                {
                    "image_id": camera.source_image_id,
                    "position_xyz": _xyz_dict(camera.planner_position),
                    "forward_xyz": _xyz_dict(camera.planner_forward),
                }
                for camera in scene_evidence.cameras
            ]
        ),
    }
    if planner_map is not None:
        hull_minimum, hull_maximum = planner_map.hull_bounds_xz
        scene = packet["scene"]
        if not isinstance(scene, dict):
            raise AssertionError("target-view scene packet must be a JSON object")
        scene.update(
            {
                "horizontal_bounds_xz": {
                    "min": {"x": hull_minimum[0], "z": hull_minimum[1]},
                    "max": {"x": hull_maximum[0], "z": hull_maximum[1]},
                },
                "fixed_fov_degrees": TARGET_VIEW_FOV_DEGREES,
                "vertical_policy": (
                    "camera position Y and camera-forward Y are selected by the "
                    "planner; +Y is world-down and -Y is world-up"
                ),
            }
        )
        packet["xz_planner_map"] = {
            "point_source": (
                "VGGT source-image views only; BEV helper points excluded"
            ),
            "axes": {"image_right": "+X", "image_up": "+Z"},
            "viewport": (
                "axis-aligned bounds containing the trimmed concave hull and all "
                "input-image camera positions, with a small outer margin"
            ),
            "candidate_points": [
                {"id": f"H{index}", "x": point[0], "z": point[1]}
                for index, point in enumerate(
                    planner_map.candidate_points_xz,
                    start=1,
                )
            ],
            "legend": {
                "teal_line": "concave hull",
                "yellow_H1_to_H8": "uniform hull-perimeter candidate points",
                "red_O": "key-object XZ anchor",
                "blue_C_arrow": (
                    "input-image camera XZ position and forward direction"
                ),
                "black_area": (
                    "forbidden outside-hull area occluded from every original "
                    "source camera; BEV helper cameras do not vote"
                ),
            },
        }
    return packet


def _build_target_view_context_prompt(
    *,
    lead: str,
    packet_label: str,
    packet: Mapping[str, object],
) -> str:
    """Render shared image ordering and coordinate semantics around one packet."""

    packet_json = canonical_json_text(packet)
    return "\n".join(
        (
            lead,
            "",
            "Image order:",
            "1. Use all input images as original reference images of the same real "
            "scene.",
            "2. Images are ordered by images.input_index; there is no need to "
            "identify or distinguish their source types.",
            "",
            (
                "All position_xyz values use the same scene_scale-normalized planner "
                "frame; forward_xyz is a direction vector in that frame."
            ),
            "",
            f"{packet_label}:",
            packet_json,
        )
    )


def build_target_view_planner_budget_event(
    context: TargetViewPlannerContext,
) -> str:
    """Build one exact pre-action budget event for planner history."""

    if context.accepted_view_count:
        instruction = (
            "A verified first-person view already exists. If these views are "
            "sufficient to support the given correct answer, call stop; otherwise, "
            "continue by selecting a camera pose that adds different key evidence. "
            "Query orientation only when the object's axial direction is genuinely "
            "necessary."
        )
    else:
        instruction = (
            "There is currently no verified first-person view, so stop cannot be "
            "called. Select a camera pose; query orientation only when the wording "
            "of the question genuinely depends on the object's axial direction."
        )
    return canonical_json_text(
        {
            "event": "target_view_planner_budget",
            "budget": context.to_dict(),
            "instruction": instruction,
        }
    )


def build_target_view_initial_stop_rejected_event() -> str:
    """Tell the planner that stop requires at least one verified target view."""

    return canonical_json_text(
        {
            "event": "target_view_initial_stop_rejected",
            "instruction": (
                "There is currently no verified first-person view, so stop is "
                "invalid. Continue selecting a camera pose; if necessary, first "
                "query the object's orientation."
            ),
        }
    )


def build_target_view_planner_validation_error_event(
    *,
    error: TypeError | ValueError,
    failed_attempt: int,
    max_attempts: int,
) -> str:
    """Request a corrected exact tool call after schema validation fails."""

    return canonical_json_text(
        {
            "event": "target_view_planner_response_rejected",
            "failed_attempt": failed_attempt,
            "remaining_attempts": max_attempts - failed_attempt,
            "validation_error": str(error),
            "instruction": (
                "Return one corrected JSON object whose only top-level field is "
                "tool_use. Do not include analysis, reasoning, explanation, status, "
                "or any other field. The complete tool call must satisfy the system "
                "schema and current scene evidence."
            ),
        }
    )


def build_target_view_orientation_tool_event(
    result: TargetViewOrientationResult,
) -> str:
    """Build the canonical orientation tool result returned to the planner."""

    return canonical_json_text(result.to_planner_event())


def build_target_view_candidate_feedback_event(
    feedback: TargetViewPlannerFeedback,
    *,
    include_image: bool = True,
) -> str:
    """Build one exact candidate result returned to the planner."""

    if not isinstance(feedback, TargetViewPlannerFeedback):
        raise TypeError("feedback must be TargetViewPlannerFeedback")
    precheck_instruction = (
        (
            "There are too many blank regions, so the current candidate cannot be "
            "rendered reliably. Prioritize using the structure of the point-cloud "
            "image returned with the feedback to make local adjustments to the "
            "camera position and direction. For example, when there is too much "
            "blank space on the left, move the camera laterally to the right; when "
            "there is too much blank space on the right, move the camera laterally "
            "to the left. Find a rendering angle with more complete point-cloud "
            "support without interfering with the viewpoint required to understand "
            "the question."
        )
        if include_image
        else (
            "This candidate failed because it contained too many blank regions. "
            "Avoid reusing the same camera pose."
        )
    )
    instructions = {
        "candidate_precheck_failed": precheck_instruction,
        "candidate_generation_failed": (
            "Qwen could not remove the excessive near-white area after three "
            "independent completions from the same grounded condition image. "
            "Choose a meaningfully different camera position or direction with "
            "better source-image support; do not reuse the failed camera pose."
        ),
        "candidate_camera_rejected": (
            "Use the compact camera-error diagnostics to choose a revised camera pose."
        ),
        "candidate_camera_accepted": (
            "This image has passed camera-pose verification. Use the given correct "
            "answer to determine whether it provides useful, non-duplicative spatial "
            "evidence: call stop if it is already sufficient; if occlusion or a "
            "relational gap remains, or a complementary direction is needed, select "
            "the next different camera pose."
        ),
    }
    return canonical_json_text(
        {
            **feedback.to_planner_event(include_image=include_image),
            "instruction": instructions[feedback.event],
        }
    )


def target_view_planner_system_prompt() -> str:
    """Return the exact default planner system template."""

    template = target_view_planner_system_template_text()
    return template


def target_view_planner_system_template_text() -> str:
    """Return the planner system template for build identity."""

    template = read_text_resource(
        TARGET_VIEW_PLANNER_SYSTEM_TEMPLATE_PATH,
        strip=True,
    )
    if not template:
        raise ValueError("target-view planner system template must not be empty")
    return template


def _entry_filter_task_type(manifest: SpatialInterleaveManifest) -> object | None:
    """Return one controlled task-type hint without forwarding arbitrary metadata."""

    for field in ("task_type", "question_type", "raw_question_type"):
        value = manifest.metadata.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _xyz_dict(vector: tuple[float, float, float]) -> dict[str, float]:
    """Return a rounded named xyz planner vector."""

    return {
        axis: round(float(component), 6)
        for axis, component in zip(("x", "y", "z"), vector, strict=True)
    }
