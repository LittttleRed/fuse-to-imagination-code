"""Finite planner-loop state and outcome contracts for target-view synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from data.target_view.contracts.orientation import TargetViewOrientationResult
from data.target_view.contracts.planner import (
    InspectTargetViewObjectOrientation,
    SelectTargetViewCameraPose,
    StopTargetViewPlanning,
    TargetViewPlannerAction,
)
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


TargetViewPlanningStatus = Literal["planned", "stopped", "abstained"]
TargetViewPlannerFeedbackEvent = Literal[
    "candidate_precheck_failed",
    "candidate_generation_failed",
    "candidate_camera_rejected",
    "candidate_camera_accepted",
]


@dataclass(frozen=True)
class TargetViewPlannerFeedback:
    """One typed candidate result returned to the planner."""

    event: TargetViewPlannerFeedbackEvent
    candidate_id: str
    details: Mapping[str, object] = field(default_factory=dict)
    planner_image_artifacts: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        """Validate the supported feedback event and freeze its JSON details."""

        if self.event not in {
            "candidate_precheck_failed",
            "candidate_generation_failed",
            "candidate_camera_rejected",
            "candidate_camera_accepted",
        }:
            raise ValueError(f"unsupported planner feedback event: {self.event}")
        validate_path_segment(self.candidate_id, "feedback.candidate_id")
        details = freeze_json(self.details)
        if not isinstance(details, Mapping):
            raise TypeError("feedback details must be a JSON object")
        for artifact in self.planner_image_artifacts:
            if not isinstance(artifact, ArtifactRef):
                raise TypeError("planner_image_artifacts must contain ArtifactRef")
            if not artifact.artifact_type.startswith("image/"):
                raise ValueError("planner feedback artifacts must be images")
        if len({item.uri for item in self.planner_image_artifacts}) != len(
            self.planner_image_artifacts
        ):
            raise ValueError("planner feedback artifacts must be unique")
        if self.event in {
            "candidate_precheck_failed",
            "candidate_camera_accepted",
        }:
            if len(self.planner_image_artifacts) != 1:
                raise ValueError(f"{self.event} requires exactly one planner image")
        elif self.planner_image_artifacts:
            raise ValueError(f"{self.event} cannot contain planner image artifacts")
        object.__setattr__(self, "details", details)

    def to_dict(self) -> dict[str, object]:
        """Return one portable planner feedback event."""

        return {
            "event": self.event,
            "candidate_id": self.candidate_id,
            "details": normalize_json(self.details),
            "planner_image_artifacts": [
                artifact.to_dict() for artifact in self.planner_image_artifacts
            ],
        }

    def to_planner_event(self, *, include_image: bool = True) -> dict[str, object]:
        """Return bounded text metadata aligned with optional image inputs."""

        payload: dict[str, object] = {
            "event": self.event,
            "candidate_id": self.candidate_id,
            "details": normalize_json(self.details),
        }
        if include_image and self.planner_image_artifacts:
            if self.event == "candidate_precheck_failed":
                role = "failed_point_guide_cleaned"
            else:
                role = "accepted_target_view"
            payload["image_inputs"] = [
                {
                    "input_index": 1,
                    "role": role,
                }
            ]
        return payload


@dataclass(frozen=True)
class TargetViewPlannerTurn:
    """One planner action and its optional orientation tool result."""

    step_index: int
    action: TargetViewPlannerAction
    orientation_result: TargetViewOrientationResult | None = None
    orientation_budget_charged: bool = False
    orientation_cache_hit: bool = False
    candidate_feedback: TargetViewPlannerFeedback | None = None

    def __post_init__(self) -> None:
        """Validate action-specific tool-result and accounting fields."""

        if type(self.step_index) is not int or self.step_index <= 0:
            raise ValueError("planner step_index must be a positive integer")
        if not isinstance(
            self.action,
            SelectTargetViewCameraPose
            | InspectTargetViewObjectOrientation
            | StopTargetViewPlanning,
        ):
            raise TypeError("action must be a target-view planner action")
        if isinstance(self.action, SelectTargetViewCameraPose):
            if self.orientation_result is not None:
                raise ValueError("camera-pose turns cannot contain orientation results")
            if self.orientation_budget_charged or self.orientation_cache_hit:
                raise ValueError("camera-pose turns cannot use orientation accounting")
            if self.candidate_feedback is not None and not isinstance(
                self.candidate_feedback,
                TargetViewPlannerFeedback,
            ):
                raise TypeError(
                    "camera-pose candidate_feedback must be TargetViewPlannerFeedback"
                )
            return
        if isinstance(self.action, StopTargetViewPlanning):
            if self.orientation_result is not None:
                raise ValueError("stop turns cannot contain orientation results")
            if self.orientation_budget_charged or self.orientation_cache_hit:
                raise ValueError("stop turns cannot use orientation accounting")
            if self.candidate_feedback is not None:
                raise ValueError("stop turns cannot contain candidate feedback")
            return
        if self.candidate_feedback is not None:
            raise ValueError("orientation turns cannot contain candidate feedback")
        if self.orientation_result is None:
            raise ValueError("orientation turns require an orientation result")
        if self.orientation_result.query != self.action:
            raise ValueError("orientation result must answer the turn's exact query")
        if self.orientation_budget_charged and self.orientation_cache_hit:
            raise ValueError("an orientation query cannot be charged and cached")

    def to_dict(self) -> dict[str, object]:
        """Return one portable trace entry."""

        payload: dict[str, object] = {
            "step_index": self.step_index,
            "action": self.action.to_dict(),
        }
        if self.orientation_result is not None:
            payload["orientation_result"] = self.orientation_result.to_dict()
            payload["orientation_budget_charged"] = self.orientation_budget_charged
            payload["orientation_cache_hit"] = self.orientation_cache_hit
        if self.candidate_feedback is not None:
            payload["candidate_feedback"] = self.candidate_feedback.to_dict()
        return payload


@dataclass(frozen=True)
class TargetViewPlannerContext:
    """Finite budget and prior trace visible to one planner invocation."""

    step_index: int
    max_planner_steps: int
    max_orientation_queries: int
    used_orientation_queries: int
    prior_turns: tuple[TargetViewPlannerTurn, ...] = ()

    def __post_init__(self) -> None:
        """Validate contiguous prior turns and pre-action budget accounting."""

        _positive_int(self.step_index, "step_index")
        _positive_int(self.max_planner_steps, "max_planner_steps")
        _non_negative_int(
            self.max_orientation_queries,
            "max_orientation_queries",
        )
        _non_negative_int(
            self.used_orientation_queries,
            "used_orientation_queries",
        )
        if self.step_index > self.max_planner_steps:
            raise ValueError("step_index must not exceed max_planner_steps")
        if self.used_orientation_queries > self.max_orientation_queries:
            raise ValueError(
                "used_orientation_queries must not exceed max_orientation_queries"
            )
        expected_indices = tuple(range(1, self.step_index))
        actual_indices = tuple(turn.step_index for turn in self.prior_turns)
        if actual_indices != expected_indices:
            raise ValueError("prior planner turns must be contiguous before step_index")
        charged_queries = sum(
            turn.orientation_budget_charged for turn in self.prior_turns
        )
        if charged_queries != self.used_orientation_queries:
            raise ValueError(
                "used_orientation_queries must equal charged prior orientation turns"
            )
        if any(
            isinstance(turn.action, SelectTargetViewCameraPose)
            and turn.candidate_feedback is None
            for turn in self.prior_turns
        ):
            raise ValueError("prior camera-pose turns require candidate feedback")
        for index, turn in enumerate(self.prior_turns):
            if not isinstance(turn.action, StopTargetViewPlanning):
                continue
            if any(
                prior.candidate_feedback is not None
                and prior.candidate_feedback.event == "candidate_camera_accepted"
                for prior in self.prior_turns[:index]
            ):
                raise ValueError("planner history cannot continue after a valid stop")

    @property
    def remaining_planner_steps_including_current(self) -> int:
        """Return planner calls still available, including this invocation."""

        return self.max_planner_steps - self.step_index + 1

    @property
    def remaining_orientation_queries(self) -> int:
        """Return uncached orientation executions still available."""

        return self.max_orientation_queries - self.used_orientation_queries

    @property
    def accepted_view_count(self) -> int:
        """Return verified target views already visible in planner history."""

        return sum(
            turn.candidate_feedback is not None
            and turn.candidate_feedback.event == "candidate_camera_accepted"
            for turn in self.prior_turns
        )

    def to_dict(self) -> dict[str, object]:
        """Return the budget status sent to the planner."""

        return {
            "current_planner_step": self.step_index,
            "max_planner_steps": self.max_planner_steps,
            "remaining_planner_steps_including_current": (
                self.remaining_planner_steps_including_current
            ),
            "used_orientation_queries": self.used_orientation_queries,
            "max_orientation_queries": self.max_orientation_queries,
            "remaining_orientation_queries": self.remaining_orientation_queries,
            "accepted_view_count": self.accepted_view_count,
            "stop_allowed": self.accepted_view_count > 0,
        }


@dataclass(frozen=True)
class TargetViewPlanningBudgetUsage:
    """Final planner and orientation usage for one partial or terminal loop."""

    max_planner_steps: int
    used_planner_steps: int
    max_orientation_queries: int
    used_orientation_queries: int

    def __post_init__(self) -> None:
        """Validate bounded final usage."""

        _positive_int(self.max_planner_steps, "max_planner_steps")
        _non_negative_int(self.used_planner_steps, "used_planner_steps")
        _non_negative_int(
            self.max_orientation_queries,
            "max_orientation_queries",
        )
        _non_negative_int(
            self.used_orientation_queries,
            "used_orientation_queries",
        )
        if self.used_planner_steps > self.max_planner_steps:
            raise ValueError("used_planner_steps exceeds max_planner_steps")
        if self.used_orientation_queries > self.max_orientation_queries:
            raise ValueError("used_orientation_queries exceeds max_orientation_queries")

    def to_dict(self) -> dict[str, object]:
        """Return portable final budget accounting."""

        return {
            "max_planner_steps": self.max_planner_steps,
            "used_planner_steps": self.used_planner_steps,
            "max_orientation_queries": self.max_orientation_queries,
            "used_orientation_queries": self.used_orientation_queries,
        }


@dataclass(frozen=True)
class TargetViewPlanningOutcome:
    """One selected pose, explicit stop, or bounded planner abstention."""

    status: TargetViewPlanningStatus
    reason: str
    reconstruction_id: str
    coordinate_frame_id: str
    budget: TargetViewPlanningBudgetUsage
    turns: tuple[TargetViewPlannerTurn, ...]
    selected_camera: SelectTargetViewCameraPose | None = None
    stop_action: StopTargetViewPlanning | None = None

    def __post_init__(self) -> None:
        """Validate terminal consistency and frozen-scene references."""

        if self.status not in {"planned", "stopped", "abstained"}:
            raise ValueError(f"unsupported target-view planning status: {self.status}")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("planning reason must be a non-empty string")
        validate_path_segment(self.reconstruction_id, "planning.reconstruction_id")
        validate_path_segment(self.coordinate_frame_id, "planning.coordinate_frame_id")
        if not isinstance(self.budget, TargetViewPlanningBudgetUsage):
            raise TypeError("budget must be TargetViewPlanningBudgetUsage")
        expected_indices = tuple(range(1, len(self.turns) + 1))
        actual_indices = tuple(turn.step_index for turn in self.turns)
        if actual_indices != expected_indices:
            raise ValueError("planner turns must be contiguous from one")
        if self.budget.used_planner_steps != len(self.turns):
            raise ValueError("used_planner_steps must equal planner turn count")
        charged = sum(turn.orientation_budget_charged for turn in self.turns)
        if self.budget.used_orientation_queries != charged:
            raise ValueError(
                "used_orientation_queries must equal charged orientation turns"
            )
        if self.status == "planned":
            if self.selected_camera is None:
                raise ValueError("planned outcome requires selected_camera")
            if not self.turns or self.turns[-1].action != self.selected_camera:
                raise ValueError("selected_camera must be the final planner action")
            if (
                self.selected_camera.pose.coordinate_frame_id
                != self.coordinate_frame_id
            ):
                raise ValueError("selected camera must use the frozen planner frame")
            if self.stop_action is not None:
                raise ValueError("planned outcome cannot contain stop_action")
        elif self.status == "stopped":
            if self.stop_action is None:
                raise ValueError("stopped outcome requires stop_action")
            if not self.turns or self.turns[-1].action != self.stop_action:
                raise ValueError("stop_action must be the final planner action")
            if self.selected_camera is not None:
                raise ValueError("stopped outcome cannot contain selected_camera")
            if not any(
                turn.candidate_feedback is not None
                and turn.candidate_feedback.event == "candidate_camera_accepted"
                for turn in self.turns[:-1]
            ):
                raise ValueError("stopped outcome requires a verified prior view")
        elif self.selected_camera is not None or self.stop_action is not None:
            raise ValueError("abstained outcome cannot contain terminal action")

    def to_dict(self) -> dict[str, object]:
        """Return one portable planner-loop result."""

        return {
            "schema_version": "target_view/planning_outcome/v2",
            "status": self.status,
            "reason": self.reason,
            "reconstruction_id": self.reconstruction_id,
            "coordinate_frame_id": self.coordinate_frame_id,
            "budget": self.budget.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
            "selected_camera": (
                self.selected_camera.to_dict() if self.selected_camera else None
            ),
            "stop_action": self.stop_action.to_dict() if self.stop_action else None,
        }


def _positive_int(value: object, name: str) -> None:
    """Require one positive non-boolean integer."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _non_negative_int(value: object, name: str) -> None:
    """Require one non-negative non-boolean integer."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
