"""Reconstruct verifier-approved visual actions from persisted pipeline state."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.spatial_interleave.reasoning.contracts import ReasoningVisualStep
from data.utils.artifacts import ArtifactRef


class IncompleteActionLineage(ValueError):
    """Report a helper sequence that cannot be replayed without invented actions."""


_NUMERIC_CAMERA_INTENT_PATTERNS = (
    re.compile(r"\[[^\]]*[-+]?\d+(?:\.\d+)?[^\]]*,[^\]]*\]"),
    re.compile(r"(?i)(?:\bx\b|\by\b|\bz\b|fov|yaw|pitch|roll)\s*[:=]?\s*[-+]?\d"),
    re.compile(r"[-+]?\d+(?:\.\d+)?\s*(?:°|度)"),
    re.compile(r"(?:位置|坐标|朝向|向量)\s*[:：]?\s*\("),
)


def build_verified_action_replay(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    bev_trajectory: Mapping[str, object],
    target_view: Mapping[str, object],
) -> tuple[ReasoningVisualStep, ...]:
    """Return BEV lineage closure followed by accepted target-view actions."""

    if not isinstance(record, ProcessedRecord):
        raise TypeError("record must be ProcessedRecord")
    if not isinstance(manifest, SpatialInterleaveManifest):
        raise TypeError("manifest must be SpatialInterleaveManifest")
    bev_steps = _combine_bev_steps(record, manifest, bev_trajectory)
    target_steps = _target_view_steps(
        record,
        target_view,
        start_index=len(bev_steps) + 1,
    )
    steps = [*bev_steps, *target_steps]
    _validate_prefix_visibility(manifest, tuple(steps))
    return tuple(steps)


def _combine_bev_steps(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    trajectory: Mapping[str, object],
) -> tuple[ReasoningVisualStep, ...]:
    """Recover and validate the accepted BEV helper lineage."""

    state = _required_mapping(trajectory, "state")
    image_pool = _mapping_sequence(state.get("image_pool"), "state.image_pool")
    attempts = _mapping_sequence(state.get("attempts"), "state.attempts")
    entries_by_id: dict[str, Mapping[str, object]] = {}
    pool_order: list[str] = []
    for entry in image_pool:
        image_id = _required_string(entry, "image_id")
        if image_id in entries_by_id:
            raise IncompleteActionLineage(f"duplicate BEV image_id: {image_id}")
        entries_by_id[image_id] = entry
        pool_order.append(image_id)

    source_media_by_id = {image.image_id: image.media_id for image in manifest.images}
    for image_id, media_id in source_media_by_id.items():
        entry = entries_by_id.get(image_id)
        if entry is None or entry.get("kind") != "source":
            raise IncompleteActionLineage(f"missing BEV source image: {image_id}")
        if entry.get("media_id") != media_id:
            raise IncompleteActionLineage(f"BEV source media mismatch: {image_id}")

    accepted_attempts = _accepted_attempts_by_artifact(attempts)
    final_ids = tuple(
        image_id
        for image_id in pool_order
        if entries_by_id[image_id].get("kind") == "generated"
    )
    closure: set[str] = set()
    visiting: set[str] = set()

    def visit(image_id: str) -> None:
        """Add one generated entry and every generated ancestor."""

        entry = entries_by_id.get(image_id)
        if entry is None:
            raise IncompleteActionLineage(f"unknown BEV parent image: {image_id}")
        if entry.get("kind") == "source":
            return
        if entry.get("kind") != "generated":
            raise IncompleteActionLineage(f"unsupported BEV image kind: {image_id}")
        if image_id in closure:
            return
        if image_id in visiting:
            raise IncompleteActionLineage("BEV helper lineage contains a cycle")
        visiting.add(image_id)
        for parent_id in _string_sequence(
            entry.get("parent_image_ids"),
            f"image_pool[{image_id}].parent_image_ids",
        ):
            visit(parent_id)
        visiting.remove(image_id)
        closure.add(image_id)

    for image_id in final_ids:
        visit(image_id)

    available_media = {media.media_id for media in record.media}
    steps: list[ReasoningVisualStep] = []
    for image_id in pool_order:
        if image_id not in closure:
            continue
        entry = entries_by_id[image_id]
        artifact = _artifact(entry, "artifact")
        attempt = accepted_attempts.get(_artifact_key(artifact))
        if attempt is None:
            raise IncompleteActionLineage(
                f"BEV helper {image_id} has no matching accepted attempt"
            )
        parent_ids = _string_sequence(
            entry.get("parent_image_ids"),
            f"image_pool[{image_id}].parent_image_ids",
        )
        attempted_parent_ids = _string_sequence(
            attempt.get("selected_image_ids"),
            f"accepted attempt for {image_id}",
        )
        if parent_ids != attempted_parent_ids:
            raise IncompleteActionLineage(
                f"BEV helper {image_id} parent lineage disagrees with its attempt"
            )
        parent_media_ids = tuple(
            _bev_media_id(parent_id, entries_by_id, source_media_by_id)
            for parent_id in parent_ids
        )
        helper_media_id = _generated_bev_media_id(image_id)
        if helper_media_id not in available_media:
            raise IncompleteActionLineage(
                f"final BEV helper is not materialized: {helper_media_id}"
            )
        steps.append(
            ReasoningVisualStep(
                step_id=f"reasoning-step-{len(steps) + 1:04d}",
                action_kind="combine_bev",
                helper_id=image_id,
                helper_media_id=helper_media_id,
                helper_artifact=artifact,
                lineage_role="final_visible",
                parent_media_ids=parent_media_ids,
                provenance={
                    "source": "combine_bev_verified_action",
                    "selected_image_ids": list(parent_ids),
                    "accepted_attempt_id": _required_string(attempt, "attempt_id"),
                    "planner_reason_available": False,
                },
            )
        )
    return tuple(steps)


def _target_view_steps(
    record: ProcessedRecord,
    target_view: Mapping[str, object],
    *,
    start_index: int,
) -> tuple[ReasoningVisualStep, ...]:
    """Recover accepted semantic camera intents without exposing pose numbers."""

    status = target_view.get("status")
    if status in {"skipped", "abstained"}:
        return ()
    if status != "accepted":
        raise IncompleteActionLineage(f"unsupported target-view status: {status!r}")
    accepted = _mapping_sequence(
        target_view.get("accepted_views"),
        "target_view.accepted_views",
    )
    if not accepted:
        raise IncompleteActionLineage(
            "accepted target-view result requires at least one accepted view"
        )
    available_media = {media.media_id for media in record.media}
    steps: list[ReasoningVisualStep] = []
    for view in accepted:
        media_id = _required_string(view, "media_id")
        if media_id not in available_media:
            raise IncompleteActionLineage(
                f"accepted target view is not materialized: {media_id}"
            )
        candidate_id = _required_string(view, "candidate_id")
        requested_camera = _required_mapping(view, "requested_camera")
        intent = _semantic_camera_intent(view)
        artifact = _artifact(view, "artifact")
        steps.append(
            ReasoningVisualStep(
                step_id=f"reasoning-step-{start_index + len(steps):04d}",
                action_kind="target_view",
                helper_id=candidate_id,
                helper_media_id=media_id,
                helper_artifact=artifact,
                lineage_role="final_visible",
                camera_intent=intent,
                provenance={
                    "source": "target_view_accepted_camera_action",
                    "candidate_id": candidate_id,
                    "requested_camera": requested_camera,
                    "planner_reason_summary": intent,
                    "generation_artifact": view.get("generation_artifact"),
                    "verification_artifact": view.get("verification_artifact"),
                    "model_visible_camera_fields": ["camera_intent"],
                },
            )
        )
    return tuple(steps)


def _validate_prefix_visibility(
    manifest: SpatialInterleaveManifest,
    steps: tuple[ReasoningVisualStep, ...],
) -> None:
    """Require every BEV parent to be visible before its action is narrated."""

    visible = {image.media_id for image in manifest.images}
    expected_step_ids = tuple(
        f"reasoning-step-{index:04d}" for index in range(1, len(steps) + 1)
    )
    actual_step_ids = tuple(step.step_id for step in steps)
    if actual_step_ids != expected_step_ids:
        raise IncompleteActionLineage("reasoning step IDs are not contiguous")
    for step in steps:
        if step.helper_media_id in visible:
            raise IncompleteActionLineage(
                f"reasoning helper media is duplicated: {step.helper_media_id}"
            )
        missing = set(step.parent_media_ids) - visible
        if missing:
            raise IncompleteActionLineage(
                f"reasoning action references future or absent parents: {sorted(missing)}"
            )
        visible.add(step.helper_media_id)


def _accepted_attempts_by_artifact(
    attempts: tuple[Mapping[str, object], ...],
) -> dict[tuple[str, str], Mapping[str, object]]:
    """Index unique verifier-accepted attempts by generated artifact identity."""

    accepted: dict[tuple[str, str], Mapping[str, object]] = {}
    for attempt in attempts:
        if attempt.get("status") != "accepted":
            continue
        artifact = _artifact(attempt, "generated_image")
        key = _artifact_key(artifact)
        if key in accepted:
            raise IncompleteActionLineage("duplicate accepted BEV artifact")
        accepted[key] = attempt
    return accepted


def _bev_media_id(
    image_id: str,
    entries_by_id: Mapping[str, Mapping[str, object]],
    source_media_by_id: Mapping[str, str],
) -> str:
    """Resolve one source or generated BEV image to its canonical media ID."""

    entry = entries_by_id.get(image_id)
    if entry is None:
        raise IncompleteActionLineage(f"unknown BEV image: {image_id}")
    if entry.get("kind") == "source":
        try:
            return source_media_by_id[image_id]
        except KeyError as error:
            raise IncompleteActionLineage(
                f"BEV source is absent from spatial manifest: {image_id}"
            ) from error
    if entry.get("kind") == "generated":
        return _generated_bev_media_id(image_id)
    raise IncompleteActionLineage(f"unsupported BEV image kind: {image_id}")


def _generated_bev_media_id(image_id: str) -> str:
    """Return the existing Combine-BEV materialization media ID."""

    return f"combine_bev_helper_{image_id}"


def _artifact(payload: Mapping[str, object], key: str) -> ArtifactRef:
    """Parse one required artifact reference."""

    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise IncompleteActionLineage(f"missing artifact field: {key}")
    return ArtifactRef.from_mapping(value)


def _artifact_key(artifact: ArtifactRef) -> tuple[str, str]:
    """Return immutable URI and digest identity for artifact matching."""

    return artifact.uri, artifact.sha256


def _required_mapping(
    payload: Mapping[str, object],
    key: str,
) -> Mapping[str, object]:
    """Read one required JSON object."""

    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise IncompleteActionLineage(f"{key} must be a JSON object")
    return value


def _mapping_sequence(
    value: object,
    name: str,
) -> tuple[Mapping[str, object], ...]:
    """Read one JSON array of objects."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise IncompleteActionLineage(f"{name} must be a JSON array")
    if any(not isinstance(item, Mapping) for item in value):
        raise IncompleteActionLineage(f"{name} must contain JSON objects")
    return tuple(value)  # type: ignore[arg-type]


def _string_sequence(value: object, name: str) -> tuple[str, ...]:
    """Read one JSON array of unique non-empty strings."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise IncompleteActionLineage(f"{name} must be a JSON array")
    items = tuple(value)
    if any(not isinstance(item, str) or not item for item in items):
        raise IncompleteActionLineage(f"{name} must contain non-empty strings")
    if len(items) != len(set(items)):
        raise IncompleteActionLineage(f"{name} must contain unique strings")
    return items  # type: ignore[return-value]


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise IncompleteActionLineage(f"{key} must be a non-empty string")
    return value


def _semantic_camera_intent(view: Mapping[str, object]) -> str:
    """Accept planner prose only when it contains no numeric camera pose."""

    intent = _required_string(view, "planner_reason_summary").strip()
    if any(
        pattern.search(intent) is not None
        for pattern in _NUMERIC_CAMERA_INTENT_PATTERNS
    ):
        raise IncompleteActionLineage(
            "target-view camera intent contains numeric pose information"
        )
    return intent
