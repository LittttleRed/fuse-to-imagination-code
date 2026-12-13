"""Portable result contract for target-view synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from data.utils.json import freeze_json, normalize_json


TARGET_VIEW_RESULT_SCHEMA = "spatial_interleave/target_view/v7"
TargetViewStatus = Literal["accepted", "skipped", "abstained"]


@dataclass(frozen=True)
class TargetViewResult:
    """One terminal target-view outcome with portable diagnostic state."""

    status: TargetViewStatus
    reason: str
    record_id: str
    question: str
    method: str
    dependencies: Mapping[str, object]
    entry_filter: Mapping[str, object] = field(default_factory=dict)
    scene_evidence: Mapping[str, object] = field(default_factory=dict)
    budget: Mapping[str, object] = field(default_factory=dict)
    planner_trace: tuple[Mapping[str, object], ...] = ()
    candidates: tuple[Mapping[str, object], ...] = ()
    accepted_views: tuple[Mapping[str, object], ...] = ()
    unsupported_components: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate terminal status and freeze every portable payload."""

        if self.status not in {"accepted", "skipped", "abstained"}:
            raise ValueError(f"unsupported target-view status: {self.status}")
        for value, name in (
            (self.reason, "reason"),
            (self.record_id, "record_id"),
            (self.question, "question"),
            (self.method, "method"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")

        dependencies = _freeze_mapping(self.dependencies, "dependencies")
        entry_filter = _freeze_mapping(self.entry_filter, "entry_filter")
        scene_evidence = _freeze_mapping(self.scene_evidence, "scene_evidence")
        budget = _freeze_mapping(self.budget, "budget")
        planner_trace = _freeze_mapping_sequence(
            self.planner_trace,
            "planner_trace",
        )
        candidates = _freeze_mapping_sequence(self.candidates, "candidates")
        accepted_views = _freeze_mapping_sequence(
            self.accepted_views,
            "accepted_views",
        )
        unsupported_components = _freeze_string_sequence(
            self.unsupported_components,
            "unsupported_components",
        )
        if self.status == "accepted" and not accepted_views:
            raise ValueError("accepted target-view result requires accepted_views")
        if self.status in {"skipped", "abstained"} and accepted_views:
            raise ValueError(
                f"{self.status} target-view result cannot have accepted_views"
            )

        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "entry_filter", entry_filter)
        object.__setattr__(self, "scene_evidence", scene_evidence)
        object.__setattr__(self, "budget", budget)
        object.__setattr__(self, "planner_trace", planner_trace)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "accepted_views", accepted_views)
        object.__setattr__(
            self,
            "unsupported_components",
            unsupported_components,
        )

    def to_dict(self) -> dict[str, object]:
        """Return the canonical target-view metadata representation."""

        return {
            "schema_version": TARGET_VIEW_RESULT_SCHEMA,
            "status": self.status,
            "reason": self.reason,
            "record_id": self.record_id,
            "question": self.question,
            "method": self.method,
            "dependencies": normalize_json(self.dependencies),
            "entry_filter": normalize_json(self.entry_filter),
            "scene_evidence": normalize_json(self.scene_evidence),
            "budget": normalize_json(self.budget),
            "planner_trace": normalize_json(self.planner_trace),
            "candidates": normalize_json(self.candidates),
            "accepted_views": normalize_json(self.accepted_views),
            "unsupported_components": list(self.unsupported_components),
        }


def _freeze_mapping(
    payload: object,
    name: str,
) -> Mapping[str, object]:
    """Normalize and freeze one JSON object."""

    frozen = freeze_json(payload)
    if not isinstance(frozen, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return frozen


def _freeze_mapping_sequence(
    payload: object,
    name: str,
) -> tuple[Mapping[str, object], ...]:
    """Normalize and freeze one sequence of JSON objects."""

    if not isinstance(payload, Sequence) or isinstance(
        payload,
        str | bytes | bytearray,
    ):
        raise TypeError(f"{name} must be a JSON array")
    return tuple(
        _freeze_mapping(item, f"{name}[{index}]") for index, item in enumerate(payload)
    )


def _freeze_string_sequence(payload: object, name: str) -> tuple[str, ...]:
    """Validate and freeze one sequence of unique non-empty strings."""

    if not isinstance(payload, Sequence) or isinstance(
        payload,
        str | bytes | bytearray,
    ):
        raise TypeError(f"{name} must be a JSON array")
    values = tuple(payload)
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} values must be unique")
    return values
