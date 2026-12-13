"""Finite Stage7 planner and optional orientation-tool loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import TargetViewPlannerConfig
from data.target_view.contracts.orientation import (
    TargetViewOrientationResult,
    unavailable_orientation_result,
)
from data.target_view.contracts.planner import (
    InspectTargetViewObjectOrientation,
    SelectTargetViewCameraPose,
    StopTargetViewPlanning,
    parse_target_view_planner_action,
)
from data.target_view.contracts.planning import (
    TargetViewPlannerContext,
    TargetViewPlannerTurn,
    TargetViewPlanningBudgetUsage,
    TargetViewPlanningOutcome,
)
from data.target_view.engine.orientation import TargetViewOrientationInspector
from data.target_view.engine.planner import TargetViewPlanner
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.utils.component import component_identity


@dataclass(frozen=True)
class TargetViewPlannerLoop:
    """Resolve one target camera pose under explicit semantic budgets."""

    planner: TargetViewPlanner
    orientation_inspector: TargetViewOrientationInspector | None = None
    config: TargetViewPlannerConfig = field(default_factory=TargetViewPlannerConfig)
    name: str = "target_view_planner_loop"
    version: str = "v2"

    def __post_init__(self) -> None:
        """Validate component identities and finite budget configuration."""

        component_identity(self.planner, label="planner")
        if self.orientation_inspector is not None:
            component_identity(
                self.orientation_inspector,
                label="orientation_inspector",
            )
        if not isinstance(self.config, TargetViewPlannerConfig):
            raise TypeError("config must be TargetViewPlannerConfig")
        planner_config = getattr(self.planner, "config", None)
        if (
            isinstance(planner_config, TargetViewPlannerConfig)
            and planner_config != self.config
        ):
            raise ValueError("planner and loop must use the same planner config")

    def build_config(self) -> dict[str, object]:
        """Return complete planner-loop and optional capability identity."""

        orientation_identity: dict[str, object]
        if self.orientation_inspector is None:
            orientation_identity = {
                "configured": False,
                "behavior": "return_unsupported_tool_result",
            }
        else:
            orientation_identity = {
                "configured": True,
                "component": component_identity(self.orientation_inspector),
            }
        return {
            "config": self.config.to_dict(),
            "planner": component_identity(self.planner),
            "orientation_inspector": orientation_identity,
            "orientation_cache_key": "image_id_object_name_and_normalized_bbox",
            "orientation_cache_hits_consume_budget": False,
            "planner_json_transport_retries_consume_steps": False,
            "terminal_action_count_per_invocation": 1,
            "initial_stop_policy": "reject_until_verified_view_exists",
            "budget_scope": "target_view_record",
        }

    async def plan(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        *,
        prior_turns: tuple[TargetViewPlannerTurn, ...] = (),
    ) -> TargetViewPlanningOutcome:
        """Run actions until one pose, a valid stop, or budget exhaustion."""

        turns = list(prior_turns)
        used_orientation_queries = _validate_prior_turns(
            prior_turns,
            scene=scene,
            config=self.config,
        )
        orientation_cache = _orientation_cache(prior_turns)
        start_step = len(turns) + 1

        for step_index in range(start_step, self.config.max_planner_steps + 1):
            context = TargetViewPlannerContext(
                step_index=step_index,
                max_planner_steps=self.config.max_planner_steps,
                max_orientation_queries=self.config.max_orientation_queries,
                used_orientation_queries=used_orientation_queries,
                prior_turns=tuple(turns),
            )
            action = await self.planner.choose_action(
                record,
                manifest,
                scene,
                context,
            )
            validated_action = parse_target_view_planner_action(
                action.to_dict(),
                scene.evidence,
            )
            if validated_action != action:
                raise ValueError(
                    "planner returned a non-canonical action or another scene frame"
                )
            action = validated_action
            if isinstance(action, SelectTargetViewCameraPose):
                turns.append(
                    TargetViewPlannerTurn(
                        step_index=step_index,
                        action=action,
                    )
                )
                return _planning_outcome(
                    status="planned",
                    reason="target_view_camera_pose_planned",
                    scene=scene,
                    config=self.config,
                    turns=tuple(turns),
                    used_orientation_queries=used_orientation_queries,
                    selected_camera=action,
                )
            if isinstance(action, StopTargetViewPlanning):
                turns.append(
                    TargetViewPlannerTurn(
                        step_index=step_index,
                        action=action,
                    )
                )
                if _accepted_view_count(tuple(turns[:-1])) > 0:
                    return _planning_outcome(
                        status="stopped",
                        reason="target_view_planner_stopped",
                        scene=scene,
                        config=self.config,
                        turns=tuple(turns),
                        used_orientation_queries=used_orientation_queries,
                        stop_action=action,
                    )
                continue

            result, charged, cache_hit = await self._inspect_orientation(
                record=record,
                manifest=manifest,
                scene=scene,
                query=action,
                orientation_cache=orientation_cache,
                used_orientation_queries=used_orientation_queries,
            )
            if charged:
                used_orientation_queries += 1
                orientation_cache[action.cache_key] = result
            turns.append(
                TargetViewPlannerTurn(
                    step_index=step_index,
                    action=action,
                    orientation_result=result,
                    orientation_budget_charged=charged,
                    orientation_cache_hit=cache_hit,
                )
            )

        return _planning_outcome(
            status="abstained",
            reason="abstained_target_view_planner_budget_exhausted",
            scene=scene,
            config=self.config,
            turns=tuple(turns),
            used_orientation_queries=used_orientation_queries,
        )

    async def _inspect_orientation(
        self,
        *,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        query: InspectTargetViewObjectOrientation,
        orientation_cache: dict[
            tuple[str, str, tuple[int, int, int, int]],
            TargetViewOrientationResult,
        ],
        used_orientation_queries: int,
    ) -> tuple[TargetViewOrientationResult, bool, bool]:
        """Resolve a cached, unsupported, or newly executed orientation query."""

        cached = orientation_cache.get(query.cache_key)
        if cached is not None:
            return cached, False, True
        source_camera_id = _orientation_camera_id(scene, query.image_id)
        if used_orientation_queries >= self.config.max_orientation_queries:
            return (
                unavailable_orientation_result(
                    query,
                    reason="orientation_query_budget_exhausted",
                    reconstruction_id=scene.evidence.reconstruction_id,
                    planner_coordinate_frame_id=(
                        scene.evidence.coordinate_frame.frame_id
                    ),
                    source_camera_id=source_camera_id,
                ),
                False,
                False,
            )
        if self.orientation_inspector is None:
            return (
                unavailable_orientation_result(
                    query,
                    reason="orientation_provider_not_configured",
                    reconstruction_id=scene.evidence.reconstruction_id,
                    planner_coordinate_frame_id=(
                        scene.evidence.coordinate_frame.frame_id
                    ),
                    source_camera_id=source_camera_id,
                ),
                False,
                False,
            )
        result = await self.orientation_inspector.inspect(
            record,
            manifest,
            scene,
            query,
        )
        _validate_orientation_result(
            result,
            query=query,
            scene=scene,
            source_camera_id=source_camera_id,
        )
        return result, True, False


def _validate_prior_turns(
    prior_turns: tuple[TargetViewPlannerTurn, ...],
    *,
    scene: FrozenTargetViewScene,
    config: TargetViewPlannerConfig,
) -> int:
    """Validate resumable typed turns and return charged orientation usage."""

    if len(prior_turns) > config.max_planner_steps:
        raise ValueError("prior_turns exceed max_planner_steps")
    expected_indices = tuple(range(1, len(prior_turns) + 1))
    actual_indices = tuple(turn.step_index for turn in prior_turns)
    if actual_indices != expected_indices:
        raise ValueError("prior_turns must be contiguous from one")
    used_orientation_queries = sum(
        turn.orientation_budget_charged for turn in prior_turns
    )
    if used_orientation_queries > config.max_orientation_queries:
        raise ValueError("prior_turns exceed max_orientation_queries")
    cached_results: dict[
        tuple[str, str, tuple[int, int, int, int]],
        TargetViewOrientationResult,
    ] = {}
    for turn in prior_turns:
        canonical_action = parse_target_view_planner_action(
            turn.action.to_dict(),
            scene.evidence,
        )
        if canonical_action != turn.action:
            raise ValueError("prior turn contains a non-canonical planner action")
        if isinstance(turn.action, SelectTargetViewCameraPose):
            if turn.candidate_feedback is None:
                raise ValueError("prior camera pose is missing candidate feedback")
            if (
                turn.action.pose.coordinate_frame_id
                != scene.evidence.coordinate_frame.frame_id
            ):
                raise ValueError("prior camera pose uses another coordinate frame")
            continue
        if isinstance(turn.action, StopTargetViewPlanning):
            continue
        if turn.orientation_result is None:
            raise ValueError("prior orientation turn is missing its result")
        source_camera_id = _orientation_camera_id(
            scene,
            turn.action.image_id,
        )
        _validate_orientation_result(
            turn.orientation_result,
            query=turn.action,
            scene=scene,
            source_camera_id=source_camera_id,
        )
        cache_key = turn.action.cache_key
        if turn.orientation_cache_hit:
            cached_result = cached_results.get(cache_key)
            if cached_result is None or cached_result != turn.orientation_result:
                raise ValueError(
                    "prior orientation cache hit has no matching charged result"
                )
        elif turn.orientation_budget_charged:
            if cache_key in cached_results:
                raise ValueError("prior turns charge a cached orientation query twice")
            cached_results[cache_key] = turn.orientation_result
    return used_orientation_queries


def _orientation_cache(
    turns: tuple[TargetViewPlannerTurn, ...],
) -> dict[
    tuple[str, str, tuple[int, int, int, int]],
    TargetViewOrientationResult,
]:
    """Restore only actually executed orientation results into the local cache."""

    cache: dict[
        tuple[str, str, tuple[int, int, int, int]],
        TargetViewOrientationResult,
    ] = {}
    for turn in turns:
        if (
            isinstance(turn.action, InspectTargetViewObjectOrientation)
            and turn.orientation_budget_charged
            and turn.orientation_result is not None
        ):
            cache[turn.action.cache_key] = turn.orientation_result
    return cache


def _accepted_view_count(turns: tuple[TargetViewPlannerTurn, ...]) -> int:
    """Count verified camera results already attached to planner history."""

    return sum(
        turn.candidate_feedback is not None
        and turn.candidate_feedback.event == "candidate_camera_accepted"
        for turn in turns
    )


def _orientation_camera_id(
    scene: FrozenTargetViewScene,
    image_id: str,
) -> str:
    """Resolve one scene image to its stable reconstruction-camera identity."""

    matches = tuple(
        camera.camera_id
        for camera in scene.evidence.cameras
        if camera.source_image_id == image_id
    )
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"scene image resolves to multiple cameras: {image_id!r}")
    scene_images = tuple(
        image for image in scene.scene_images if image.image_id == image_id
    )
    if len(scene_images) != 1:
        raise ValueError(f"unknown orientation scene image: {image_id!r}")
    return f"target-scene-camera-{scene_images[0].reconstruction_view_index + 1:02d}"


def _validate_orientation_result(
    result: TargetViewOrientationResult,
    *,
    query: InspectTargetViewObjectOrientation,
    scene: FrozenTargetViewScene,
    source_camera_id: str,
) -> None:
    """Reject provider results bound to another query or frozen scene."""

    if not isinstance(result, TargetViewOrientationResult):
        raise TypeError("orientation inspector must return TargetViewOrientationResult")
    if result.query != query:
        raise ValueError("orientation inspector returned a result for another query")
    if result.reconstruction_id != scene.evidence.reconstruction_id:
        raise ValueError("orientation result uses another reconstruction")
    if result.planner_coordinate_frame_id != scene.evidence.coordinate_frame.frame_id:
        raise ValueError("orientation result uses another planner frame")
    if result.source_camera_id != source_camera_id:
        raise ValueError("orientation result uses another source camera")


def _planning_outcome(
    *,
    status: Literal["planned", "stopped", "abstained"],
    reason: str,
    scene: FrozenTargetViewScene,
    config: TargetViewPlannerConfig,
    turns: tuple[TargetViewPlannerTurn, ...],
    used_orientation_queries: int,
    selected_camera: SelectTargetViewCameraPose | None = None,
    stop_action: StopTargetViewPlanning | None = None,
) -> TargetViewPlanningOutcome:
    """Build one outcome with usage derived from the canonical trace."""

    return TargetViewPlanningOutcome(
        status=status,
        reason=reason,
        reconstruction_id=scene.evidence.reconstruction_id,
        coordinate_frame_id=scene.evidence.coordinate_frame.frame_id,
        budget=TargetViewPlanningBudgetUsage(
            max_planner_steps=config.max_planner_steps,
            used_planner_steps=len(turns),
            max_orientation_queries=config.max_orientation_queries,
            used_orientation_queries=used_orientation_queries,
        ),
        turns=turns,
        selected_camera=selected_camera,
        stop_action=stop_action,
    )
