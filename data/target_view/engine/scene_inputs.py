"""Resolve ordered source and accepted-BEV-helper reconstruction inputs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from data.pipeline.record import MediaInput, ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.utils.artifacts import ArtifactRef
from data.utils.digest import file_sha256, validate_sha256_digest
from data.utils.path import validate_path_segment


SceneImageKind = Literal["source", "accepted_bev_helper"]


@dataclass(frozen=True)
class TargetViewSceneImage:
    """One ordered reconstruction image with portable payload provenance."""

    image_id: str
    media_id: str
    kind: SceneImageKind
    reconstruction_view_index: int
    payload: Path | bytes
    payload_sha256: str
    covered_source_image_ids: tuple[str, ...] = ()
    upstream_artifact: ArtifactRef | None = None

    def __post_init__(self) -> None:
        """Validate identity, view order, payload digest, and helper lineage."""

        validate_path_segment(self.image_id, "scene_image.image_id")
        validate_path_segment(self.media_id, "scene_image.media_id")
        if self.kind not in {"source", "accepted_bev_helper"}:
            raise ValueError(f"unsupported scene image kind: {self.kind}")
        if (
            type(self.reconstruction_view_index) is not int
            or self.reconstruction_view_index < 0
        ):
            raise ValueError("reconstruction_view_index must be non-negative")
        if not isinstance(self.payload, Path | bytes):
            raise TypeError("scene image payload must be Path or bytes")
        validate_sha256_digest(self.payload_sha256, "scene_image.payload_sha256")
        if not self.covered_source_image_ids and self.kind == "source":
            object.__setattr__(self, "covered_source_image_ids", (self.image_id,))
        if not self.covered_source_image_ids:
            raise ValueError("scene images must cover at least one source image")
        if len(set(self.covered_source_image_ids)) != len(
            self.covered_source_image_ids
        ):
            raise ValueError("covered_source_image_ids must be unique")
        for source_image_id in self.covered_source_image_ids:
            validate_path_segment(
                source_image_id,
                "scene_image.covered_source_image_id",
            )
        if self.kind == "source" and self.upstream_artifact is not None:
            raise ValueError("source scene images cannot have upstream artifacts")
        if self.kind == "source" and self.covered_source_image_ids != (self.image_id,):
            raise ValueError("source scene images must cover only themselves")
        if self.kind == "accepted_bev_helper" and self.upstream_artifact is None:
            raise ValueError("BEV helper scene images require upstream artifacts")

    def to_provenance(self) -> dict[str, object]:
        """Return payload-free reconstruction input provenance."""

        payload: dict[str, object] = {
            "image_id": self.image_id,
            "media_id": self.media_id,
            "kind": self.kind,
            "reconstruction_view_index": self.reconstruction_view_index,
            "payload_sha256": self.payload_sha256,
            "covered_source_image_ids": list(self.covered_source_image_ids),
            "vlm_visible": True,
        }
        if self.upstream_artifact is not None:
            payload["upstream_artifact"] = self.upstream_artifact.to_dict()
        return payload


def collect_target_view_scene_images(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    bev_trajectory: Mapping[str, object],
) -> tuple[TargetViewSceneImage, ...]:
    """Collect ordered source images then every retained generated pool image."""

    media_by_id = {media.media_id: media for media in record.media}
    scene_images: list[TargetViewSceneImage] = []
    for image in manifest.images:
        media = _required_media(media_by_id, image.media_id)
        _require_image_media(media, image_id=image.image_id)
        scene_images.append(
            TargetViewSceneImage(
                image_id=image.image_id,
                media_id=image.media_id,
                kind="source",
                reconstruction_view_index=len(scene_images),
                payload=media.payload,
                payload_sha256=_payload_sha256(media.payload),
                covered_source_image_ids=(image.image_id,),
            )
        )

    state = bev_trajectory.get("state")
    if not isinstance(state, Mapping):
        raise TypeError("BEV trajectory requires a state object")
    raw_pool = state.get("image_pool")
    if not isinstance(raw_pool, Sequence) or isinstance(
        raw_pool,
        str | bytes | bytearray,
    ):
        raise TypeError("BEV trajectory state.image_pool must be an array")
    source_pool_entries: list[tuple[str, str]] = []
    helper_pool_entries: list[Mapping[str, object]] = []
    for index, item in enumerate(raw_pool):
        if not isinstance(item, Mapping):
            raise TypeError(f"BEV image_pool[{index}] must be a JSON object")
        kind = item.get("kind")
        if kind == "source":
            source_pool_entries.append(
                (
                    _required_string(item, "image_id"),
                    _required_string(item, "media_id"),
                )
            )
        elif kind == "generated":
            helper_pool_entries.append(item)
        else:
            raise ValueError(f"BEV image_pool[{index}] has unsupported kind: {kind!r}")
    expected_source_entries = [
        (image.image_id, image.media_id) for image in manifest.images
    ]
    if source_pool_entries != expected_source_entries:
        raise ValueError(
            "BEV source image pool order or media does not match spatial manifest"
        )

    seen_ids = {image.image_id for image in manifest.images}
    source_ids = tuple(image.image_id for image in manifest.images)
    source_id_set = set(source_ids)
    for item in helper_pool_entries:
        image_id = _required_string(item, "image_id")
        if image_id in seen_ids:
            raise ValueError(f"duplicate BEV image_pool image_id: {image_id}")
        seen_ids.add(image_id)
        artifact_payload = item.get("artifact")
        if not isinstance(artifact_payload, Mapping):
            raise TypeError("accepted BEV helper requires an artifact object")
        artifact = ArtifactRef.from_mapping(artifact_payload)
        if not artifact.artifact_type.startswith("image/"):
            raise ValueError("accepted BEV helper artifact must be an image")
        media_id = f"combine_bev_helper_{image_id}"
        media = _required_media(media_by_id, media_id)
        _require_image_media(media, image_id=image_id)
        if media.mime_type != artifact.artifact_type:
            raise ValueError(
                f"materialized BEV helper MIME mismatch for image_id: {image_id}"
            )
        payload_sha256 = _payload_sha256(media.payload)
        if payload_sha256 != artifact.sha256:
            raise ValueError(
                f"materialized BEV helper digest mismatch for image_id: {image_id}"
            )
        covered_source_ids = _required_string_sequence(item, "source_image_ids")
        unknown_source_ids = sorted(set(covered_source_ids) - source_id_set)
        if unknown_source_ids:
            raise ValueError(
                "accepted BEV helper references unknown source image ids: "
                f"{unknown_source_ids!r}"
            )
        covered_source_ids = tuple(
            source_id for source_id in source_ids if source_id in covered_source_ids
        )
        scene_images.append(
            TargetViewSceneImage(
                image_id=image_id,
                media_id=media_id,
                kind="accepted_bev_helper",
                reconstruction_view_index=len(scene_images),
                payload=media.payload,
                payload_sha256=payload_sha256,
                covered_source_image_ids=covered_source_ids,
                upstream_artifact=artifact,
            )
        )
    return tuple(scene_images)


def _required_media(
    media_by_id: Mapping[str, MediaInput],
    media_id: str,
) -> MediaInput:
    """Return one required canonical media payload."""

    media = media_by_id.get(media_id)
    if media is None:
        raise ValueError(f"record media does not contain media_id: {media_id}")
    return media


def _require_image_media(media: MediaInput, *, image_id: str) -> None:
    """Require image media before invoking image and reconstruction providers."""

    if not media.mime_type.startswith("image/"):
        raise ValueError(f"scene image {image_id} media must use an image MIME type")


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string field."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"BEV image-pool entry requires non-empty {key}")
    return value


def _required_string_sequence(
    payload: Mapping[str, object],
    key: str,
) -> tuple[str, ...]:
    """Read one required non-empty unique string array."""

    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(
        value,
        str | bytes | bytearray,
    ):
        raise TypeError(f"BEV image-pool entry requires {key} as an array")
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise ValueError(f"BEV image-pool entry requires non-empty string {key}")
    if len(set(result)) != len(result):
        raise ValueError(f"BEV image-pool entry {key} must be unique")
    return result


def _payload_sha256(payload: Path | bytes) -> str:
    """Hash one canonical media payload without persisting its local path."""

    if isinstance(payload, bytes):
        return hashlib.sha256(payload).hexdigest()
    return file_sha256(payload)
