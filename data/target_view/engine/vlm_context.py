"""Shared image context for target-view planning VLMs."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

from data.pipeline.record import MediaInput, ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from provider.vlm import image_data_url


ArtifactImageUriResolver: TypeAlias = Callable[[ArtifactRef], str]


def target_view_entry_filter_image_urls(
    manifest: SpatialInterleaveManifest,
    scene_images: tuple[TargetViewSceneImage, ...],
) -> tuple[str, ...]:
    """Return only the latest accepted BEV helper for entry filtering."""

    source_ids = tuple(image.image_id for image in manifest.images)
    if tuple(image.image_id for image in scene_images[: len(source_ids)]) != source_ids:
        raise ValueError("entry-filter source images must match the manifest order")
    helpers = tuple(
        image for image in scene_images if image.kind == "accepted_bev_helper"
    )
    if not helpers:
        return ()
    return (_accepted_helper_image_data_url(helpers[-1]),)


def target_view_context_image_urls(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    scene: FrozenTargetViewScene,
) -> tuple[str, ...]:
    """Return source images followed by accepted BEV helpers."""

    source_count = len(manifest.images)
    image_urls = [
        _source_image_data_url(record, image.media_id) for image in manifest.images
    ]
    image_urls.extend(
        _accepted_helper_image_data_url(image)
        for image in scene.scene_images[source_count:]
    )
    return tuple(image_urls)


def local_target_view_artifact_image_uri_resolver(
    artifact_store: LocalArtifactStore,
) -> ArtifactImageUriResolver:
    """Build an image resolver for artifacts owned by one local store."""

    if not isinstance(artifact_store, LocalArtifactStore):
        raise TypeError("artifact_store must be LocalArtifactStore")

    def resolve(artifact: ArtifactRef) -> str:
        """Embed one local image artifact as a data URL."""

        return image_data_url(
            artifact_store.path_for(artifact),
            artifact.artifact_type,
        )

    return resolve


def resolve_target_view_artifact_image(
    artifact: ArtifactRef,
    resolver: ArtifactImageUriResolver,
) -> str:
    """Resolve one VLM image artifact and reject empty resolver output."""

    uri = resolver(artifact)
    if not isinstance(uri, str) or not uri:
        raise ValueError(
            f"artifact image resolver returned an invalid URI for {artifact.artifact_id}"
        )
    return uri


def default_target_view_artifact_image_uri(artifact: ArtifactRef) -> str:
    """Preserve an artifact URI for injected-fake VLM requests."""

    return artifact.uri


def _source_media(record: ProcessedRecord, media_id: str) -> MediaInput:
    """Return one source media payload by canonical media id."""

    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _source_image_data_url(record: ProcessedRecord, media_id: str) -> str:
    """Embed one canonical source image without resolving it twice."""

    media = _source_media(record, media_id)
    return image_data_url(media.payload, media.mime_type)


def _accepted_helper_image_data_url(image: TargetViewSceneImage) -> str:
    """Embed an accepted helper using retained artifact MIME provenance."""

    if image.kind != "accepted_bev_helper" or image.upstream_artifact is None:
        raise ValueError("target-view helper image lacks accepted-helper provenance")
    return image_data_url(image.payload, image.upstream_artifact.artifact_type)
