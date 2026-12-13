"""Tests for strict target-view planning and optional orientation tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pytest

import data.target_view.engine.planner as target_view_planner_module
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.config import TargetViewPlannerConfig
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewGlobalView,
    TargetViewObjectAnchor,
    TargetViewPlannerBounds,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.key_objects import (
    TargetViewKeyObject,
    TargetViewKeyObjectSelection,
)
from data.target_view.contracts.orientation import (
    TargetViewOrientationAxes,
    TargetViewOrientationEstimate,
    TargetViewOrientationResult,
)
from data.target_view.contracts.planner import (
    InspectTargetViewObjectOrientation,
    SelectTargetViewCameraPose,
    StopTargetViewPlanning,
    TargetViewCameraPose,
    TargetViewPlannerAction,
    parse_target_view_planner_action,
)
from data.target_view.contracts.planning import (
    TargetViewPlannerContext,
    TargetViewPlannerFeedback,
    TargetViewPlannerTurn,
)
from data.target_view.engine.planner import OpenAIJsonTargetViewPlanner
from data.target_view.engine.planning_loop import TargetViewPlannerLoop
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.target_view.engine.xz_planner_map import (
    XZPlannerCamera,
    XZPlannerMapScene,
    XZPlannerReferenceMap,
)
from data.target_view.prompts.builders import target_view_planner_system_prompt
from data.utils.artifacts import ArtifactRef
from data.utils.provider_failure import ProviderContentRejectedError
from provider.vlm import ChatMessage, VLMConfig, build_prompt_cache_key


@dataclass
class _ScriptedPlanner:
    """Return deterministic actions while retaining received contexts."""

    actions: list[TargetViewPlannerAction]
    name: str = "scripted_target_view_planner"

    def __post_init__(self) -> None:
        """Initialize call diagnostics."""

        self.contexts: list[TargetViewPlannerContext] = []

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        context: TargetViewPlannerContext,
    ) -> TargetViewPlannerAction:
        """Return the next action without inspecting answer-bearing fields."""

        del record, manifest, scene
        self.contexts.append(context)
        if not self.actions:
            raise RuntimeError("scripted planner has no remaining action")
        return self.actions.pop(0)


@dataclass
class _OrientationInspector:
    """Return deterministic complete orientation estimates."""

    name: str = "fake_orientation_inspector"

    def __post_init__(self) -> None:
        """Initialize query diagnostics."""

        self.queries: list[InspectTargetViewObjectOrientation] = []

    async def inspect(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        query: InspectTargetViewObjectOrientation,
    ) -> TargetViewOrientationResult:
        """Return identity semantic axes in every synthetic frame."""

        del record, manifest
        self.queries.append(query)
        camera_id = scene.evidence.cameras[0].camera_id
        return _orientation_result(
            query,
            scene.evidence,
            source_camera_id=camera_id,
        )


@dataclass(frozen=True)
class _Reconstruction:
    """Minimal structural reconstruction retained by a frozen test scene."""

    world_points: object = None
    world_points_conf: object = None
    extrinsic: object = None
    intrinsic: object = None
    image_tensor: object = None
    depth: object = None
    depth_conf: object = None
    transform_info: object = None


def test_planner_parser_normalizes_pose_and_binds_frozen_frame() -> None:
    """Normalize a non-unit Stage7 forward vector into the frozen frame."""

    evidence = _scene_evidence()

    action = parse_target_view_planner_action(
        {
            "tool_use": {
                "name": "select_camera_pose",
                "arguments": {
                    "camera_position_xyz": {"x": 0, "y": -0.2, "z": 0.1},
                    "camera_forward_xyz": [0, 0, 2],
                    "reason_summary": " Keep the chair visible. ",
                },
            }
        },
        evidence,
    )

    assert isinstance(action, SelectTargetViewCameraPose)
    assert action.pose.coordinate_frame_id == "planner-frame"
    assert action.pose.position == (0.0, -0.2, 0.1)
    assert action.pose.forward == (0.0, 0.0, 1.0)
    assert action.reason_summary == "Keep the chair visible."


def test_planner_camera_action_is_exactly_idempotent_after_serialization() -> None:
    """Do not reject a canonical unit vector because of repeated float division."""

    evidence = _scene_evidence()
    action = parse_target_view_planner_action(
        {
            "tool_use": {
                "name": "select_camera_pose",
                "arguments": {
                    "camera_position_xyz": {"x": 0.1, "y": -0.2, "z": 0.3},
                    "camera_forward_xyz": {"x": 0.2, "y": 0.05, "z": 0.98},
                    "reason_summary": "Keep the relevant geometry visible.",
                },
            }
        },
        evidence,
    )

    reparsed = parse_target_view_planner_action(action.to_dict(), evidence)

    assert reparsed == action


def test_production_planner_receives_role_neutral_images_then_xz_map() -> None:
    """Append the source-only planning map after all scene photographs."""

    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture one request and return a valid camera action."""

        captured.append(messages)
        return _camera_action().to_dict()

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    record = _record()
    asyncio.run(
        planner.choose_action(
            record,
            SpatialInterleaveManifest.from_record(record),
            _xz_frozen_scene(),
            TargetViewPlannerContext(
                step_index=1,
                max_planner_steps=4,
                max_orientation_queries=1,
                used_orientation_queries=0,
            ),
        )
    )

    bootstrap = captured[0][1]["content"]
    assert isinstance(bootstrap, list)
    assert len(bootstrap) == 5
    assert bootstrap[-1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,Zw=="},
    }
    text = bootstrap[0]["text"]
    assert '"image_id":"source_only_xz_planner_map"' in text
    assert '"image_id":"fusion-0001"' in text
    assert '"fixed_fov_degrees":90.0' in text
    assert "accepted_bev_helper" not in text
    assert "The rendering FOV is fixed at 90 degrees." in (
        target_view_planner_system_prompt()
    )


def test_production_planner_uses_bounded_rolling_prompt_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache the bootstrap and two latest turns within the four-breakpoint cap."""

    captured: list[tuple[Sequence[ChatMessage], dict[str, object]]] = []

    async def invoke(
        messages: Sequence[ChatMessage],
        **kwargs: object,
    ) -> Mapping[str, object]:
        captured.append((messages, dict(kwargs)))
        return _camera_action().to_dict()

    monkeypatch.setattr(
        target_view_planner_module,
        "invoke_vlm_json_async",
        invoke,
    )
    turns = tuple(
        TargetViewPlannerTurn(
            step_index=index,
            action=_camera_action(),
            candidate_feedback=TargetViewPlannerFeedback(
                event="candidate_generation_failed",
                candidate_id=f"target-view-candidate-{index:04d}",
            ),
        )
        for index in range(1, 4)
    )
    planner = OpenAIJsonTargetViewPlanner(
        vlm_config=VLMConfig(
            api_key="secret",
            base_url="https://api.openai.com/v1",
            model="gpt-6.1-sol",
        ),
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    record = _record()

    action = asyncio.run(
        planner.choose_action(
            record,
            SpatialInterleaveManifest.from_record(record),
            _xz_frozen_scene(),
            TargetViewPlannerContext(
                step_index=4,
                max_planner_steps=4,
                max_orientation_queries=1,
                used_orientation_queries=0,
                prior_turns=turns,
            ),
        )
    )

    assert action == _camera_action()
    assert len(captured) == 1
    messages, options = captured[0]
    assert options["prompt_cache"] is True
    assert options["prompt_cache_key"] == build_prompt_cache_key(
        "target_view_planner",
        record.record_id,
    )
    assert options["vlm_role"] == "planner"
    assert _prompt_cache_breakpoint_count(messages) == 4
    assert not _message_has_prompt_cache_breakpoint(messages[3])
    assert _message_has_prompt_cache_breakpoint(messages[5])
    assert _message_has_prompt_cache_breakpoint(messages[7])
    assert not _message_has_prompt_cache_breakpoint(messages[-1])
    assert planner.build_config()["request_options"] == {
        "response_format": {"type": "json_object"},
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
    }


def _message_has_prompt_cache_breakpoint(message: ChatMessage) -> bool:
    """Return whether one message contains an explicit cache boundary."""

    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, Mapping) and "prompt_cache_breakpoint" in part
        for part in content
    )


def _prompt_cache_breakpoint_count(messages: Sequence[ChatMessage]) -> int:
    """Count explicit cache boundaries in one planner request."""

    return sum(_message_has_prompt_cache_breakpoint(message) for message in messages)


def test_planner_parser_rejects_nearly_vertical_camera_forward() -> None:
    """Reject a camera whose up axis would be numerically ambiguous."""

    with pytest.raises(
        ValueError,
        match=r"abs\(normalized y\) must be <= 0\.98",
    ):
        parse_target_view_planner_action(
            {
                "tool_use": {
                    "name": "select_camera_pose",
                    "arguments": {
                        "camera_position_xyz": [0.0, 0.0, 0.0],
                        "camera_forward_xyz": [-0.046379, 0.997975, -0.043524],
                        "reason_summary": "Look almost straight down.",
                    },
                }
            },
            _scene_evidence(),
        )


def test_planner_parser_accepts_only_exact_stop_arguments() -> None:
    """Parse a bounded stop tool and reject unrelated terminal fields."""

    action = parse_target_view_planner_action(
        _stop_action().to_dict(),
        _scene_evidence(),
    )

    assert action == _stop_action()
    with pytest.raises(ValueError, match="stop arguments must contain exactly"):
        parse_target_view_planner_action(
            {
                "tool_use": {
                    "name": "stop",
                    "arguments": {
                        "reason_summary": "Enough evidence.",
                        "answer": "B",
                    },
                }
            },
            _scene_evidence(),
        )


def test_orientation_query_accepts_any_named_bbox_in_a_scene_image() -> None:
    """Allow orientation inspection independently of selected key objects."""

    payload = {
        "tool_use": {
            "name": "inspect_object_orientation",
            "arguments": {
                "image_id": "fusion-0001",
                "object_name": "unlisted_lamp",
                "bbox_xyxy": [600, 600, 800, 900],
            },
        }
    }

    action = parse_target_view_planner_action(payload, _scene_evidence())
    assert isinstance(action, InspectTargetViewObjectOrientation)
    assert action.object_name == "unlisted_lamp"
    assert action.image_id == "fusion-0001"
    assert action.bbox_xyxy == (600, 600, 800, 900)


def test_orientation_result_preserves_front_back_axis_uncertainty() -> None:
    """Expose the planner-frame axis without claiming its front/back sign."""

    evidence = _scene_evidence()
    query = _orientation_query()
    result = _orientation_result(
        query,
        evidence,
        source_camera_id="camera-left",
    )

    event = result.to_planner_event()

    assert result.status == "complete"
    assert event["result"]["orientation"]["axes_planner"]["+Z"] == {
        "x": 0.0,
        "y": 0.0,
        "z": 1.0,
    }
    assert (
        "sign is unresolved" in event["result"]["orientation"]["front_back_axis_note"]
    )


def test_openai_planner_replays_orientation_and_exposes_ground_truth() -> None:
    """Send planner-only ground truth with RGB context and typed history."""

    record = _record(answer="DO_NOT_LEAK_THIS_ANSWER")
    manifest = SpatialInterleaveManifest.from_record(record)
    evidence = _scene_evidence()
    query = _orientation_query()
    result = _orientation_result(
        query,
        evidence,
        source_camera_id="camera-left",
    )
    prior_turn = TargetViewPlannerTurn(
        step_index=1,
        action=query,
        orientation_result=result,
        orientation_budget_charged=True,
    )
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture one request and return a valid camera action."""

        captured.append(messages)
        return _camera_action().to_dict()

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    context = TargetViewPlannerContext(
        step_index=2,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=1,
        prior_turns=(prior_turn,),
    )

    action = asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _frozen_scene(evidence),
            context,
        )
    )

    assert isinstance(action, SelectTargetViewCameraPose)
    encoded = json.dumps(captured[0], ensure_ascii=False)
    assert "DO_NOT_LEAK_THIS_ANSWER" in encoded
    bootstrap_content = captured[0][1]["content"]
    assert isinstance(bootstrap_content, list)
    bootstrap_text = bootstrap_content[0]["text"]
    assert '"answer_visible_to_planner"' not in bootstrap_text
    assert '"ground_truth_answer":"DO_NOT_LEAK_THIS_ANSWER"' in bootstrap_text
    assert '"image_id":"fusion-0001","input_index":3' in bootstrap_text
    assert "accepted_bev_helper" not in bootstrap_text
    assert '"role"' not in bootstrap_text
    assert '"source_image_id"' not in bootstrap_text
    assert '"scene_scale":2.0' in bootstrap_text
    assert '"reconstruction_id"' not in bootstrap_text
    assert '"gravity_estimation"' not in bootstrap_text
    assert '"filtered_point_count"' not in bootstrap_text
    assert '"world_confidence"' not in bootstrap_text
    assert '"subset"' not in bootstrap_text
    assert '"split"' not in bootstrap_text
    assert "available_global_point_cloud_guides" not in bootstrap_text
    assert '"position_xyz"' in bootstrap_text
    assert '"current_camera_preset"' not in bootstrap_text
    assert "object_orientation_tool_result" in encoded
    assert "remaining_orientation_queries" in encoded
    assert len(bootstrap_content) == 1 + 2 + 1
    assert planner.build_config()["history_mode"] == (
        "stateless_replay_from_typed_turns"
    )
    assert planner.build_config()["answer_visible_to_planner"] is True


def test_openai_planner_replays_verified_target_view_image() -> None:
    """Expose an accepted generated view before asking for stop or another pose."""

    record = _record()
    manifest = SpatialInterleaveManifest.from_record(record)
    evidence = _scene_evidence()
    accepted_image = _artifact("accepted-target-view", "image/png")
    prior_turn = TargetViewPlannerTurn(
        step_index=1,
        action=_camera_action(),
        candidate_feedback=TargetViewPlannerFeedback(
            event="candidate_camera_accepted",
            candidate_id="target-view-candidate-0001",
            details={"full_rotation_error_degrees": 8.0},
            planner_image_artifacts=(accepted_image,),
        ),
    )
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture accepted-view feedback and stop planning."""

        captured.append(messages)
        return _stop_action().to_dict()

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    context = TargetViewPlannerContext(
        step_index=2,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=0,
        prior_turns=(prior_turn,),
    )

    action = asyncio.run(
        planner.choose_action(record, manifest, _frozen_scene(evidence), context)
    )

    assert action == _stop_action()
    encoded = json.dumps(captured[0], ensure_ascii=False)
    assert "candidate_camera_accepted" in encoded
    assert "accepted_target_view" in encoded
    assert "data:image/png;base64,Zw==" in encoded
    assert context.accepted_view_count == 1
    assert context.to_dict()["stop_allowed"] is True


def test_openai_planner_replays_candidate_failure_feedback() -> None:
    """Return a typed camera rejection to the planner before its next action."""

    record = _record()
    manifest = SpatialInterleaveManifest.from_record(record)
    evidence = _scene_evidence()
    rejected_pose = _camera_action()
    prior_turn = TargetViewPlannerTurn(
        step_index=1,
        action=rejected_pose,
        candidate_feedback=TargetViewPlannerFeedback(
            event="candidate_camera_rejected",
            candidate_id="target-view-candidate-0001",
            details={
                "full_rotation_error_degrees": 42.0,
                "threshold_degrees": 30.0,
            },
        ),
    )
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture one replay request and return a revised camera action."""

        captured.append(messages)
        return _camera_action().to_dict()

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    context = TargetViewPlannerContext(
        step_index=2,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=0,
        prior_turns=(prior_turn,),
    )

    asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _frozen_scene(evidence),
            context,
        )
    )

    encoded = json.dumps(captured[0], ensure_ascii=False)
    assert "candidate_camera_rejected" in encoded
    assert "target-view-candidate-0001" in encoded
    assert "42.0" in encoded
    assert "30.0" in encoded


def test_openai_planner_replays_blank_precheck_with_failed_point_guide() -> None:
    """Return the cleaned failed guide with directional replanning advice."""

    record = _record()
    manifest = SpatialInterleaveManifest.from_record(record)
    evidence = _scene_evidence()
    failed_guide = _artifact("failed-point-guide-cleaned", "image/png")
    prior_turn = TargetViewPlannerTurn(
        step_index=1,
        action=_camera_action(),
        candidate_feedback=TargetViewPlannerFeedback(
            event="candidate_precheck_failed",
            candidate_id="target-view-candidate-0001",
            details={
                "precheck": {
                    "blank_region_ratio": 0.82,
                    "blank_region_threshold": 0.80,
                }
            },
            planner_image_artifacts=(failed_guide,),
        ),
    )
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture one replay request and return a revised camera action."""

        captured.append(messages)
        return _camera_action().to_dict()

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    context = TargetViewPlannerContext(
        step_index=2,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=0,
        prior_turns=(prior_turn,),
    )

    asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _frozen_scene(evidence),
            context,
        )
    )

    feedback_message = captured[0][3]
    assert feedback_message["role"] == "user"
    feedback_content = feedback_message["content"]
    assert isinstance(feedback_content, list)
    assert len(feedback_content) == 2
    feedback_text = feedback_content[0]["text"]
    assert "failed_point_guide_cleaned" in feedback_text
    assert "too much blank space on the left" in feedback_text
    assert "too much blank space on the right" in feedback_text
    assert feedback_content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,Zw=="},
    }
    assert prior_turn.to_dict()["candidate_feedback"]["planner_image_artifacts"] == [
        failed_guide.to_dict()
    ]


def test_openai_planner_retries_invalid_exact_tool_schema() -> None:
    """Request a correction instead of accepting or surfacing extra fields."""

    record = _record()
    manifest = SpatialInterleaveManifest.from_record(record)
    evidence = _scene_evidence()
    valid_action = _camera_action().to_dict()
    responses: list[Mapping[str, object]] = [
        {
            **valid_action,
            "reasoning": "This field is forbidden by the exact response schema.",
        },
        valid_action,
    ]
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return one malformed response followed by a corrected action."""

        captured.append(messages)
        return responses.pop(0)

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    context = TargetViewPlannerContext(
        step_index=1,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=0,
    )

    action = asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _frozen_scene(evidence),
            context,
        )
    )

    assert action == _camera_action()
    assert len(captured) == 2
    retry_messages = captured[1]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-1]["role"] == "user"
    assert "target_view_planner_response_rejected" in retry_messages[-1]["content"]
    assert "must contain only tool_use" in retry_messages[-1]["content"]
    assert planner.build_config()["response_validation"] == {
        "schema": "exact_single_tool_use",
        "invalid_response_policy": "corrective_retry",
        "max_attempts": 3,
        "planner_step_charge_per_attempt": False,
    }
    assert planner.build_config()["camera_pose_validation"] == {
        "max_abs_normalized_vertical_forward_component": 0.98,
        "invalid_pose_policy": "corrective_retry",
    }


def test_openai_planner_retries_nearly_vertical_camera_action() -> None:
    """Return vertical-pose validation feedback without charging a planner step."""

    responses: list[Mapping[str, object]] = [
        {
            "tool_use": {
                "name": "select_camera_pose",
                "arguments": {
                    "camera_position_xyz": [0.0, 0.0, 0.0],
                    "camera_forward_xyz": [0.0, 1.0, 0.0],
                    "reason_summary": "Look straight down.",
                },
            }
        },
        _camera_action().to_dict(),
    ]
    captured: list[Sequence[ChatMessage]] = []

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return one invalid pose followed by one valid correction."""

        captured.append(messages)
        return responses.pop(0)

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        artifact_image_uri_resolver=lambda artifact: (
            f"data:{artifact.artifact_type};base64,Zw=="
        ),
    )
    record = _record()
    action = asyncio.run(
        planner.choose_action(
            record,
            SpatialInterleaveManifest.from_record(record),
            _frozen_scene(),
            TargetViewPlannerContext(
                step_index=1,
                max_planner_steps=4,
                max_orientation_queries=1,
                used_orientation_queries=0,
            ),
        )
    )

    assert action == _camera_action()
    assert len(captured) == 2
    assert "nearly vertical" in captured[1][-1]["content"]
    assert "abs(normalized y) must be <= 0.98" in captured[1][-1]["content"]


def test_openai_planner_bounds_invalid_action_retries() -> None:
    """Map exhausted semantic retries to one record-scoped content failure."""

    calls = 0

    async def invoke_json(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return the same invalid top-level response for every request."""

        nonlocal calls
        del messages
        calls += 1
        return {"tool_use": _camera_action().to_dict()["tool_use"], "extra": True}

    planner = OpenAIJsonTargetViewPlanner(
        invoke_json=invoke_json,
        config=TargetViewPlannerConfig(max_action_validation_attempts=2),
    )
    context = TargetViewPlannerContext(
        step_index=1,
        max_planner_steps=4,
        max_orientation_queries=1,
        used_orientation_queries=0,
    )

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            planner.choose_action(
                _record(),
                SpatialInterleaveManifest.from_record(_record()),
                _frozen_scene(),
                context,
            )
        )

    assert calls == 2
    assert captured.value.reason_code == "invalid_response_schema"
    assert captured.value.attempts == 2


def test_planner_loop_caches_identical_orientation_query_without_recharging() -> None:
    """Charge one actual inspection and replay an identical result from cache."""

    query = _orientation_query()
    planner = _ScriptedPlanner([query, query, _camera_action()])
    inspector = _OrientationInspector()
    loop = TargetViewPlannerLoop(
        planner=planner,
        orientation_inspector=inspector,
        config=TargetViewPlannerConfig(
            max_planner_steps=4,
            max_orientation_queries=1,
        ),
    )

    outcome = asyncio.run(
        loop.plan(
            _record(),
            SpatialInterleaveManifest.from_record(_record()),
            _frozen_scene(),
        )
    )

    assert outcome.status == "planned"
    assert outcome.budget.used_planner_steps == 3
    assert outcome.budget.used_orientation_queries == 1
    assert inspector.queries == [query]
    assert outcome.turns[0].orientation_budget_charged is True
    assert outcome.turns[1].orientation_cache_hit is True
    assert planner.contexts[2].remaining_planner_steps_including_current == 2
    assert planner.contexts[2].remaining_orientation_queries == 0


def test_planner_loop_rejects_initial_stop_then_selects_camera() -> None:
    """Spend a planner step on an invalid initial stop and continue planning."""

    planner = _ScriptedPlanner([_stop_action(), _camera_action()])
    loop = TargetViewPlannerLoop(
        planner=planner,
        config=TargetViewPlannerConfig(max_planner_steps=2),
    )
    record = _record()

    outcome = asyncio.run(
        loop.plan(
            record,
            SpatialInterleaveManifest.from_record(record),
            _frozen_scene(),
        )
    )

    assert outcome.status == "planned"
    assert outcome.budget.used_planner_steps == 2
    assert isinstance(outcome.turns[0].action, StopTargetViewPlanning)
    assert planner.contexts[1].accepted_view_count == 0


def test_planner_loop_stops_after_verified_camera_feedback() -> None:
    """Accept stop only when typed history contains one verified target view."""

    prior_turn = TargetViewPlannerTurn(
        step_index=1,
        action=_camera_action(),
        candidate_feedback=TargetViewPlannerFeedback(
            event="candidate_camera_accepted",
            candidate_id="target-view-candidate-0001",
            planner_image_artifacts=(_artifact("accepted-target-view", "image/png"),),
        ),
    )
    planner = _ScriptedPlanner([_stop_action()])
    loop = TargetViewPlannerLoop(planner=planner)
    record = _record()

    outcome = asyncio.run(
        loop.plan(
            record,
            SpatialInterleaveManifest.from_record(record),
            _frozen_scene(),
            prior_turns=(prior_turn,),
        )
    )

    assert outcome.status == "stopped"
    assert outcome.reason == "target_view_planner_stopped"
    assert outcome.stop_action == _stop_action()
    assert outcome.selected_camera is None


def test_planner_loop_reports_orientation_budget_then_abstains() -> None:
    """Return unsupported after the query budget and stop at planner exhaustion."""

    first_query = _orientation_query((200, 200, 800, 900))
    second_query = _orientation_query((100, 100, 900, 950))
    planner = _ScriptedPlanner([first_query, second_query])
    inspector = _OrientationInspector()
    loop = TargetViewPlannerLoop(
        planner=planner,
        orientation_inspector=inspector,
        config=TargetViewPlannerConfig(
            max_planner_steps=2,
            max_orientation_queries=1,
        ),
    )
    record = _record()

    outcome = asyncio.run(
        loop.plan(
            record,
            SpatialInterleaveManifest.from_record(record),
            _frozen_scene(),
        )
    )

    assert outcome.status == "abstained"
    assert outcome.reason == "abstained_target_view_planner_budget_exhausted"
    assert outcome.budget.to_dict() == {
        "max_planner_steps": 2,
        "used_planner_steps": 2,
        "max_orientation_queries": 1,
        "used_orientation_queries": 1,
    }
    assert outcome.turns[1].orientation_result is not None
    assert outcome.turns[1].orientation_result.status == "unsupported"
    assert outcome.turns[1].orientation_result.reason == (
        "orientation_query_budget_exhausted"
    )


def test_planner_loop_degrades_when_orientation_capability_is_absent() -> None:
    """Tell the planner orientation is unavailable without consuming its budget."""

    planner = _ScriptedPlanner([_orientation_query(), _camera_action()])
    loop = TargetViewPlannerLoop(
        planner=planner,
        orientation_inspector=None,
        config=TargetViewPlannerConfig(
            max_planner_steps=2,
            max_orientation_queries=1,
        ),
    )
    record = _record()

    outcome = asyncio.run(
        loop.plan(
            record,
            SpatialInterleaveManifest.from_record(record),
            _frozen_scene(),
        )
    )

    assert outcome.status == "planned"
    assert outcome.budget.used_orientation_queries == 0
    assert outcome.turns[0].orientation_result is not None
    assert outcome.turns[0].orientation_result.reason == (
        "orientation_provider_not_configured"
    )
    assert planner.contexts[1].remaining_orientation_queries == 1


def _record(answer: str = "B") -> ProcessedRecord:
    """Build one canonical two-image record for planner tests."""

    media = (
        MediaInput("media-left", "png", "image/png", b"left"),
        MediaInput("media-right", "png", "image/png", b"right"),
    )
    return ProcessedRecord(
        subset="mmsi",
        split="test",
        id="planner-sample",
        media=media,
        items=(
            RecordItem(
                "image", "user", media_id="media-left", media_role="understanding"
            ),
            RecordItem(
                "image", "user", media_id="media-right", media_role="understanding"
            ),
            RecordItem("text", "user", text="Where should the camera look?"),
        ),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where should the camera look?",
                "answer": answer,
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "left", "media_id": "media-left"},
                    {"image_id": "right", "media_id": "media-right"},
                ],
                "metadata": {
                    "benchmark": "mmsi",
                    "question_type": "object_geometry",
                    "answer_shadow": answer,
                },
            }
        },
    )


def _scene_evidence() -> TargetViewSceneEvidence:
    """Build compact frozen scene evidence with one complete object anchor."""

    frame = TargetViewCoordinateFrame(
        frame_id="planner-frame",
        reconstruction_id="reconstruction-01",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=2.0,
    )
    key_object = TargetViewKeyObject(
        object_id="chair-01",
        object_name="chair",
        image_id="left",
        point_xy=(500, 500),
    )
    anchor = TargetViewObjectAnchor(
        key_object=key_object,
        status="complete",
        source_view_index=0,
        reconstruction_id=frame.reconstruction_id,
        coordinate_frame_id=frame.frame_id,
        marker_color_rgb=(255, 0, 0),
        world_point=(0.0, 0.0, 1.0),
        planner_position=(0.0, 0.0, 0.5),
        world_confidence=2.0,
    )
    cameras = (
        _camera("camera-left", "left", 0, -0.1),
        _camera("camera-right", "right", 1, 0.1),
    )
    global_view = TargetViewGlobalView(
        view_id="global-view-01",
        source_image_ids=("left", "right"),
        reconstruction_id=frame.reconstruction_id,
        center_world=(0.0, 0.0, -1.0),
        forward_world=(0.0, 0.0, 1.0),
        y_down_world=(0.0, 1.0, 0.0),
        artifact=_artifact("global-view", "image/png"),
        rendering={"elev": -70.0, "azim": -90.0},
    )
    return TargetViewSceneEvidence(
        reconstruction_id=frame.reconstruction_id,
        reconstruction_artifact=_artifact("reconstruction"),
        key_objects_artifact=_artifact("key-objects"),
        coordinate_frame_artifact=_artifact("coordinate-frame"),
        object_anchors_artifact=_artifact("object-anchors"),
        camera_packet_artifact=_artifact("camera-packet"),
        coordinate_frame=frame,
        planner_bounds=TargetViewPlannerBounds(
            coordinate_frame_id=frame.frame_id,
            minimum=(-1.0, -1.0, -1.0),
            maximum=(1.0, 1.0, 1.0),
        ),
        filtered_point_count=10,
        filtered_confidence_summary={"mean": 2.0},
        source_image_ids=("left", "right"),
        accepted_bev_helper_ids=("fusion-0001",),
        cameras=cameras,
        object_anchors=(anchor,),
        global_views=(global_view,),
    )


def _camera(
    camera_id: str,
    source_image_id: str,
    source_view_index: int,
    x_position: float,
) -> TargetViewCameraEvidence:
    """Build one identity-orientation source camera."""

    return TargetViewCameraEvidence(
        camera_id=camera_id,
        source_image_id=source_image_id,
        source_view_index=source_view_index,
        reconstruction_id="reconstruction-01",
        coordinate_frame_id="planner-frame",
        center_world=(x_position, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        x_right_world=(1.0, 0.0, 0.0),
        y_down_world=(0.0, 1.0, 0.0),
        intrinsic=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        planner_position=(x_position / 2.0, 0.0, 0.0),
        planner_forward=(0.0, 0.0, 1.0),
        planner_y_down=(0.0, 1.0, 0.0),
        world_confidence_mean=2.0,
        world_confidence_p95=3.0,
    )


def _artifact(
    artifact_id: str,
    artifact_type: str = "application/json",
) -> ArtifactRef:
    """Build one portable synthetic artifact reference."""

    suffix = "png" if artifact_type == "image/png" else "json"
    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        uri=f"artifacts/{artifact_id}.{suffix}",
        sha256=(artifact_id.encode("utf-8").hex() + "0" * 64)[:64],
    )


def _orientation_query(
    bbox_xyxy: tuple[int, int, int, int] = (200, 200, 800, 900),
) -> InspectTargetViewObjectOrientation:
    """Build one valid request for the synthetic chair anchor."""

    return InspectTargetViewObjectOrientation(
        object_name="chair",
        image_id="left",
        bbox_xyxy=bbox_xyxy,
    )


def _camera_action() -> SelectTargetViewCameraPose:
    """Build one valid synthetic camera selection."""

    return SelectTargetViewCameraPose(
        pose=TargetViewCameraPose(
            coordinate_frame_id="planner-frame",
            position=(0.0, -0.1, 0.0),
            forward=(0.0, 0.0, 1.0),
        ),
        reason_summary="Keep the scene and chair relation visible.",
    )


def _stop_action() -> StopTargetViewPlanning:
    """Build one valid synthetic stop action."""

    return StopTargetViewPlanning(
        reason_summary="Verified views already cover the required relation."
    )


def _orientation_result(
    query: InspectTargetViewObjectOrientation,
    evidence: TargetViewSceneEvidence,
    *,
    source_camera_id: str,
) -> TargetViewOrientationResult:
    """Build one complete identity-axis orientation result."""

    estimate = TargetViewOrientationEstimate(
        camera_relative_angles_degrees=(0.0, 0.0, 0.0),
        confidence=0.8,
        confidence_threshold=0.5,
        axes_world=_axes("world", evidence.reconstruction_id),
        axes_source_camera=_axes("source_camera", source_camera_id),
        axes_planner=_axes("planner", evidence.coordinate_frame.frame_id),
        segmentation={"method": "fake_sam2", "pixel_count": 50},
    )
    return TargetViewOrientationResult(
        query=query,
        status="complete",
        reason="orientation_confidence_passed",
        reconstruction_id=evidence.reconstruction_id,
        planner_coordinate_frame_id=evidence.coordinate_frame.frame_id,
        source_camera_id=source_camera_id,
        estimate=estimate,
    )


def _axes(frame_kind: str, frame_id: str) -> TargetViewOrientationAxes:
    """Build one identity right-handed semantic basis."""

    if frame_kind not in {"world", "source_camera", "planner"}:
        raise ValueError(f"unsupported test orientation frame: {frame_kind}")
    return TargetViewOrientationAxes(
        frame_kind=frame_kind,
        coordinate_frame_id=frame_id,
        x_right=(1.0, 0.0, 0.0),
        y_down=(0.0, 1.0, 0.0),
        z_front_back=(0.0, 0.0, 1.0),
    )


def _frozen_scene(
    evidence: TargetViewSceneEvidence | None = None,
) -> FrozenTargetViewScene:
    """Build one valid frozen runtime scene without invoking a real model."""

    evidence = evidence or _scene_evidence()
    key_object = evidence.object_anchors[0].key_object
    selection = TargetViewKeyObjectSelection(
        objects=(key_object,),
        image_ids=(
            *evidence.source_image_ids,
            *evidence.accepted_bev_helper_ids,
        ),
        prompt_version="fake-v1",
        prompt_sha256="1" * 64,
        response={"objects": []},
    )
    source_payloads = (
        ("left", "media-left", b"left"),
        ("right", "media-right", b"right"),
    )
    scene_images = [
        TargetViewSceneImage(
            image_id=image_id,
            media_id=media_id,
            kind="source",
            reconstruction_view_index=index,
            payload=payload,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
        )
        for index, (image_id, media_id, payload) in enumerate(source_payloads)
    ]
    helper_payload = b"fusion"
    helper_artifact = ArtifactRef(
        artifact_id="fusion-0001",
        artifact_type="image/png",
        uri="artifacts/fusion-0001.png",
        sha256=hashlib.sha256(helper_payload).hexdigest(),
    )
    scene_images.append(
        TargetViewSceneImage(
            image_id="fusion-0001",
            media_id="combine_bev_helper_fusion-0001",
            kind="accepted_bev_helper",
            reconstruction_view_index=2,
            payload=helper_payload,
            payload_sha256=helper_artifact.sha256,
            covered_source_image_ids=("left", "right"),
            upstream_artifact=helper_artifact,
        )
    )
    return FrozenTargetViewScene(
        evidence=evidence,
        key_object_selection=selection,
        scene_images=tuple(scene_images),
        reconstruction=_Reconstruction(),
        scene_points=np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
        scene_colors=np.asarray([[128, 128, 128]], dtype=np.uint8),
        scene_confidence=np.asarray([2.0], dtype=np.float32),
    )


def _xz_frozen_scene() -> XZPlannerMapScene:
    """Augment the compact frozen scene with one persisted planner map."""

    scene = _frozen_scene()
    planner_map = XZPlannerReferenceMap(
        image_artifact=_artifact("target-view-xz-planner-map", "image/png"),
        manifest_artifact=_artifact("target-view-xz-planner-map-manifest"),
        candidate_points_xz=(
            (-1.0, -1.0),
            (0.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
        ),
        hull_bounds_xz=((-1.0, -1.0), (1.0, 1.0)),
        cameras=(
            XZPlannerCamera("left", (-0.1, 0.0, 0.0), (0.0, 0.0, 1.0)),
            XZPlannerCamera("right", (0.1, 0.0, 0.0), (0.0, 0.0, 1.0)),
            XZPlannerCamera("fusion-0001", (0.0, -0.1, -0.2), (0.0, 0.1, 1.0)),
        ),
        image_size=(1024, 768),
        source_point_count=100,
        retained_point_count=99,
        hull_method="test_concave_hull",
    )
    return XZPlannerMapScene(
        evidence=scene.evidence,
        key_object_selection=scene.key_object_selection,
        scene_images=scene.scene_images,
        reconstruction=scene.reconstruction,
        scene_points=scene.scene_points,
        scene_colors=scene.scene_colors,
        scene_confidence=scene.scene_confidence,
        reconstruction_bundle_artifact=scene.reconstruction_bundle_artifact,
        planner_reference_map=planner_map,
    )
