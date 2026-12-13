"""Tests for Combine-BEV geometry-guide renderer adapter."""

from __future__ import annotations

import asyncio
import json

from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.guide import (
    AnnotatedSelectedImageResult,
    CombineBevGeometryGuideRenderer,
    GeometryGuideCamera,
    GeometryGuideRequest,
    GeometryGuideResult,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


class _Backend:
    """Record guide-render requests and return deterministic PNG bytes."""

    name = "fake_guide_backend"

    def __init__(self) -> None:
        self.requests: list[GeometryGuideRequest] = []
        self.retry_preparations: list[tuple[str, int, int]] = []
        self.released_selections: list[tuple[str, int]] = []

    def prepare_retry(
        self,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Record one renderer-forwarded retry preparation."""

        self.retry_preparations.append((record_id, guide_attempt_index, attempt_index))

    def release_selection(
        self,
        record_id: str,
        guide_attempt_index: int,
    ) -> None:
        """Record one renderer-forwarded selection release."""

        self.released_selections.append((record_id, guide_attempt_index))

    async def render(self, request: GeometryGuideRequest) -> GeometryGuideResult:
        self.requests.append(request)
        return GeometryGuideResult(
            payload=b"png",
            unannotated_payload=b"clean-png",
            render_camera=_render_camera(),
            annotated_selected_images=tuple(
                AnnotatedSelectedImageResult(
                    image_id=image_id,
                    payload=f"annotated-{image_id}".encode(),
                )
                for image_id in request.reconstruction_plan.selected_image_ids
            ),
            key_object_markers=tuple(
                {
                    "image_id": key_object.image_id,
                    "object_name": key_object.object_name,
                    "world_point": [0.0, 0.0, 0.0],
                }
                for key_object in request.key_objects
            ),
            color_by_object_name={"sofa": [230, 25, 75]},
            artifact_type="image/png",
            suffix=".png",
            metadata={"view": "average_camera"},
        )


def _manifest() -> CombineBevManifest:
    """Create one manifest with three source images."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
            CombineBevImage(image_id="3", media_id="m3"),
        ),
    )


def _render_camera() -> GeometryGuideCamera:
    """Return one deterministic aligned guide camera."""

    return GeometryGuideCamera(
        camera_to_world=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        intrinsic=(
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (0.0, 0.0, 1.0),
        ),
        image_size=(2, 2),
        horizontal_fov_degrees=90.0,
        vertical_fov_degrees=90.0,
    )


def _record() -> ProcessedRecord:
    """Create one record with inline image payloads."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m1", "jpg", "image/jpeg", b"image-1"),
            MediaInput("m2", "jpg", "image/jpeg", b"image-2"),
            MediaInput("m3", "jpg", "image/jpeg", b"image-3"),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _context(image_pool) -> BevTrajectoryContext:
    """Build one loop context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=tuple(image_pool),
        attempts=(),
    )


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _key_objects(*image_ids: str) -> tuple[PlannerKeyObject, ...]:
    """Return one valid key-object annotation per selected image."""

    return tuple(
        PlannerKeyObject(image_id, "sofa", (500, 500)) for image_id in image_ids
    )


def test_geometry_guide_renderer_uses_full_pool_with_selected_first(tmp_path) -> None:
    """Build full-pool VGGT input order while rendering selected views."""

    backend = _Backend()
    store = LocalArtifactStore(tmp_path)
    renderer = CombineBevGeometryGuideRenderer(
        backend=backend,
        artifact_store=store,
    )

    artifacts = asyncio.run(
        renderer.render(
            _record(),
            _manifest(),
            {"status": "ready"},
            _context(source_image_pool(_manifest())),
            ("2", "1"),
            _key_objects("2", "1"),
            attempt_index=3,
            priority_image_ids=("2",),
        )
    )

    artifact = artifacts.geometry_guide
    assert artifact.uri == "artifacts/sample/geometry-guide-0003.png"
    assert (tmp_path / "sample" / "geometry-guide-0003.png").read_bytes() == b"png"
    assert artifacts.unannotated_geometry_guide.uri == (
        "artifacts/sample/geometry-guide-0003-unannotated.png"
    )
    assert (
        tmp_path / "sample" / "geometry-guide-0003-unannotated.png"
    ).read_bytes() == b"clean-png"
    request = backend.requests[0]
    assert request.reconstruction_plan.selected_image_ids == ("2", "1")
    assert request.reconstruction_plan.ordered_pool_image_ids == ("2", "1", "3")
    assert request.reconstruction_plan.selected_view_indices == (0, 1)
    assert request.image_sources == (b"image-2", b"image-1", b"image-3")
    assert request.key_objects == _key_objects("2", "1")
    assert request.priority_image_ids == ("2",)
    assert artifact.metadata["backend"] == "fake_guide_backend"
    assert artifact.metadata["view"] == "average_camera"
    assert [item.artifact_id for item in artifacts.annotated_selected_images] == [
        "sample-selected-01-annotated-0003",
        "sample-selected-02-annotated-0003",
    ]
    assert store.path_for(artifacts.key_object_markers).is_file()
    marker_payload = json.loads(
        store.path_for(artifacts.key_object_markers).read_text(encoding="utf-8")
    )
    assert marker_payload["schema_version"] == "combine_bev/key_object_markers/v1"
    assert [
        item["artifact_id"] for item in marker_payload["annotated_selected_images"]
    ] == [
        "sample-selected-01-annotated-0003",
        "sample-selected-02-annotated-0003",
    ]

    renderer.prepare_retry(_record().record_id, 3, 4)
    renderer.release_selection(_record().record_id, 3)
    assert backend.retry_preparations == [(_record().record_id, 3, 4)]
    assert backend.released_selections == [(_record().record_id, 3)]


def test_geometry_guide_renderer_resolves_generated_artifacts_from_store(
    tmp_path,
) -> None:
    """Generated helpers in the image pool are passed to VGGT by local path."""

    backend = _Backend()
    store = LocalArtifactStore(tmp_path)
    stored = store.put_bytes(
        "helper",
        b"helper-image",
        artifact_type="image/png",
        suffix=".png",
    )
    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=stored,
    )
    renderer = CombineBevGeometryGuideRenderer(
        backend=backend,
        artifact_store=store,
    )

    asyncio.run(
        renderer.render(
            _record(),
            _manifest(),
            {"status": "ready"},
            _context(pool),
            ("3", "4"),
            _key_objects("3", "4"),
            attempt_index=1,
        )
    )

    request = backend.requests[0]
    assert request.reconstruction_plan.ordered_pool_image_ids == ("3", "4", "1", "2")
    assert request.image_sources[1] == tmp_path / "helper.png"
