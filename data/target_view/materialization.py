"""Canonical record materialization for accepted target-view images."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.target_view.contracts.result import TargetViewResult
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.digest import file_sha256


TARGET_VIEW_MEDIA_ID = "target_view_001"
_MAX_TARGET_VIEW_MEDIA = 3
_SOURCE_SUPPORT_SCHEMA = "target_view/source_support/v1"


def materialize_target_view_record(
    record: ProcessedRecord,
    result: TargetViewResult,
    artifact_store: LocalArtifactStore,
) -> ProcessedRecord:
    """Attach planner context and every accepted target view atomically."""

    if not isinstance(record, ProcessedRecord):
        raise TypeError("record must be ProcessedRecord")
    if not isinstance(result, TargetViewResult):
        raise TypeError("result must be TargetViewResult")
    if not isinstance(artifact_store, LocalArtifactStore):
        raise TypeError("artifact_store must be LocalArtifactStore")
    if result.record_id != record.record_id:
        raise ValueError("target-view result must match the canonical record")
    if result.status in {"skipped", "abstained"}:
        return record
    if not 1 <= len(result.accepted_views) <= _MAX_TARGET_VIEW_MEDIA:
        raise ValueError("accepted target-view result must contain one to three views")

    existing_media_ids = {media.media_id for media in record.media}
    resolved_target_media: list[MediaInput] = []
    resolved_support_media: list[MediaInput] = []
    for index, accepted in enumerate(result.accepted_views, start=1):
        media_id = _required_string(accepted, "media_id")
        expected_media_id = target_view_media_id(index)
        if media_id != expected_media_id:
            raise ValueError("accepted target views must use contiguous media IDs")
        if media_id in existing_media_ids:
            raise ValueError(f"record already contains media_id: {media_id}")
        artifact_payload = accepted.get("artifact")
        if not isinstance(artifact_payload, Mapping):
            raise TypeError("accepted target view requires an artifact object")
        artifact = ArtifactRef.from_mapping(artifact_payload)
        if artifact.artifact_type != "image/png":
            raise ValueError("accepted target-view artifact must be image/png")
        image_path = artifact_store.path_for(artifact)
        if not image_path.is_file():
            raise FileNotFoundError(
                f"accepted target-view artifact is missing: {artifact.uri}"
            )
        if file_sha256(image_path) != artifact.sha256:
            raise ValueError("accepted target-view artifact digest mismatch")
        width, height = _png_dimensions(image_path)
        resolved_target_media.append(
            MediaInput(
                media_id=media_id,
                extension="png",
                mime_type="image/png",
                payload=image_path,
                width=width,
                height=height,
            )
        )
        support_media = _resolve_source_support_media(
            accepted,
            artifact_store,
            index=index,
            expected_size=(width, height),
        )
        for media in support_media:
            if media.media_id in existing_media_ids:
                raise ValueError(f"record already contains media_id: {media.media_id}")
            existing_media_ids.add(media.media_id)
        resolved_support_media.extend(support_media)
        existing_media_ids.add(media_id)

    camera_plan_text = _materialized_camera_plan_text(result)
    target_items = tuple(
        RecordItem(
            type="image",
            role="assistant",
            media_id=media.media_id,
            media_role="generation",
        )
        for media in resolved_target_media
    )

    materialized_media: list[MediaInput] = []
    for target, support_pair in zip(
        resolved_target_media,
        _batched_pairs(resolved_support_media),
        strict=True,
    ):
        materialized_media.extend((target, *support_pair))

    return replace(
        record,
        media=(*record.media, *materialized_media),
        items=(
            *record.items,
            RecordItem(
                type="text",
                role="assistant",
                text=camera_plan_text,
            ),
            *target_items,
        ),
    )


def target_view_media_id(index: int) -> str:
    """Return the canonical media ID for one one-based target view."""

    if type(index) is not int or not 1 <= index <= _MAX_TARGET_VIEW_MEDIA:
        raise ValueError("target-view media index must be between one and three")
    return f"target_view_{index:03d}"


def target_view_source_mask_media_id(index: int) -> str:
    """Return the canonical training-only observable-mask media ID."""

    return f"{target_view_media_id(index)}_source_observable_mask"


def target_view_source_support_media_id(index: int) -> str:
    """Return the canonical training-only source-support field media ID."""

    return f"{target_view_media_id(index)}_source_support"


def _resolve_source_support_media(
    accepted: Mapping[str, object],
    artifact_store: LocalArtifactStore,
    *,
    index: int,
    expected_size: tuple[int, int],
) -> tuple[MediaInput, MediaInput]:
    """Validate and resolve one accepted view's training-only support payloads."""

    payload = accepted.get("source_support")
    if not isinstance(payload, Mapping):
        raise TypeError("accepted target view requires source_support")
    if payload.get("schema_version") != _SOURCE_SUPPORT_SCHEMA:
        raise ValueError("accepted target view has unsupported source_support schema")
    mask_media_id = _required_string(payload, "observable_mask_media_id")
    field_media_id = _required_string(payload, "support_field_media_id")
    if mask_media_id != target_view_source_mask_media_id(index):
        raise ValueError("source-observable mask media IDs must be contiguous")
    if field_media_id != target_view_source_support_media_id(index):
        raise ValueError("source-support field media IDs must be contiguous")

    mask_artifact = _artifact_from_payload(payload, "observable_mask_artifact")
    if mask_artifact.artifact_type != "image/png":
        raise ValueError("source-observable mask artifact must be image/png")
    mask_path = _verified_artifact_path(artifact_store, mask_artifact)
    if _png_dimensions(mask_path) != expected_size:
        raise ValueError("source-observable mask dimensions must match target view")

    field_artifact = _artifact_from_payload(payload, "support_field_artifact")
    if not field_artifact.artifact_type.endswith("target-view-source-support+npz"):
        raise ValueError(
            "source-support field artifact must use the canonical NPZ type"
        )
    field_path = _verified_artifact_path(artifact_store, field_artifact)
    _validate_source_support_npz(field_path, expected_size=expected_size)
    width, height = expected_size
    return (
        MediaInput(
            media_id=mask_media_id,
            extension="png",
            mime_type="image/png",
            payload=mask_path,
            width=width,
            height=height,
        ),
        MediaInput(
            media_id=field_media_id,
            extension="npz",
            mime_type=field_artifact.artifact_type,
            payload=field_path,
            width=width,
            height=height,
        ),
    )


def _artifact_from_payload(
    payload: Mapping[str, object],
    key: str,
) -> ArtifactRef:
    """Parse one required artifact reference from a portable mapping."""

    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"source_support requires {key}")
    return ArtifactRef.from_mapping(value)


def _verified_artifact_path(
    artifact_store: LocalArtifactStore,
    artifact: ArtifactRef,
) -> Path:
    """Resolve an existing artifact and verify its immutable digest."""

    path = artifact_store.path_for(artifact)
    if not path.is_file():
        raise FileNotFoundError(
            f"target-view support artifact is missing: {artifact.uri}"
        )
    if file_sha256(path) != artifact.sha256:
        raise ValueError("target-view support artifact digest mismatch")
    return path


def _validate_source_support_npz(
    path: Path,
    *,
    expected_size: tuple[int, int],
) -> None:
    """Fail closed on malformed or unsafe training support arrays."""

    width, height = expected_size
    expected_shape = (height, width)
    try:
        with np.load(path, allow_pickle=False) as payload:
            expected_keys = {
                "observable_mask",
                "signed_distance_px",
                "distance_to_observed_px",
            }
            if set(payload.files) != expected_keys:
                raise ValueError("source-support NPZ has unexpected arrays")
            mask = payload["observable_mask"]
            signed = payload["signed_distance_px"]
            outside = payload["distance_to_observed_px"]
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(
            "source-support field is not a valid non-pickle NPZ"
        ) from error
    if mask.shape != expected_shape or signed.shape != expected_shape:
        raise ValueError("source-support field dimensions must match target view")
    if outside.shape != expected_shape:
        raise ValueError(
            "source-support outside-distance dimensions must match target view"
        )
    if mask.dtype != np.uint8 or signed.dtype != np.float32:
        raise ValueError("source-support field uses unexpected array dtypes")
    if outside.dtype != np.float32:
        raise ValueError("source-support outside distance must be float32")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("source-support observable mask must contain only zero or one")
    if not np.all(np.isfinite(signed)) or not np.all(np.isfinite(outside)):
        raise ValueError("source-support distances must be finite")
    if np.any(outside < 0.0):
        raise ValueError("source-support outside distance must be nonnegative")


def _batched_pairs(
    values: list[MediaInput],
) -> tuple[tuple[MediaInput, MediaInput], ...]:
    """Group the two support payloads associated with each accepted view."""

    if len(values) % 2:
        raise ValueError("target-view support media must occur in pairs")
    return tuple(
        (values[index], values[index + 1]) for index in range(0, len(values), 2)
    )


def _materialized_camera_plan_text(result: TargetViewResult) -> str:
    """Validate and render the planner-selected camera poses."""

    lines = ["First-person camera plan:"]
    for index, accepted in enumerate(result.accepted_views, start=1):
        reason = _required_string(accepted, "planner_reason_summary")
        requested_camera = accepted.get("requested_camera")
        if not isinstance(requested_camera, Mapping):
            raise TypeError("accepted target view requires requested_camera")
        planner_pose = requested_camera.get("planner_pose")
        if not isinstance(planner_pose, Mapping):
            raise TypeError("accepted target view requires planner_pose")
        position = _xyz_values(planner_pose.get("camera_position_xyz"), "position")
        forward = _xyz_values(planner_pose.get("camera_forward_xyz"), "forward")
        lines.append(
            f"{index}. Position {position}, forward {forward}; planning reason: "
            f"{reason}"
        )
    return "\n".join(lines)


def _xyz_values(value: object, name: str) -> list[float]:
    """Return one planner xyz object in stable axis order."""

    if not isinstance(value, Mapping) or set(value) != {"x", "y", "z"}:
        raise TypeError(f"accepted target view requires {name} xyz")
    coordinates = [value[axis] for axis in ("x", "y", "z")]
    if any(
        isinstance(item, bool) or not isinstance(item, int | float)
        for item in coordinates
    ):
        raise TypeError(f"accepted target view requires numeric {name} xyz")
    return [float(item) for item in coordinates]


def _png_dimensions(path: Path) -> tuple[int, int]:
    """Verify one PNG payload and return its positive dimensions."""

    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("accepted target-view payload is not a PNG image")
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("accepted target-view image dimensions must be positive")
    return int(width), int(height)


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string from a result mapping."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"accepted target view requires non-empty {key}")
    return value
