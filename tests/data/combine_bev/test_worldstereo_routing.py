"""Tests for Combine-BEV WorldStereo versus Seedream generation routing."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest
from PIL import Image

import data.combine_bev.engine.worldstereo_shortcut as shortcut_module
from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import source_image_pool
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.generation_policy import (
    CONTENT_VERIFICATION_REQUIRED,
    DIRECT_ACCEPT,
    requires_content_verification,
)
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.worldstereo_shortcut import RoutedBevImageGenerator
from data.pipeline.record import ProcessedRecord, RecordItem
from data.utils.artifacts import ArtifactRef


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one portable fake artifact."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256="0" * 64,
    )


class _Generator:
    """Record routed generation calls."""

    version = "v1"

    def __init__(self, name: str) -> None:
        """Create one named fake provider."""

        self.name = name
        self.calls = 0
        self.preflight_calls = 0

    def build_config(self) -> dict[str, object]:
        """Return one empty portable configuration."""

        return {}

    def preflight(self) -> None:
        """Record whether the route requires a runtime check."""

        self.preflight_calls += 1

    async def generate(self, *args: object, **kwargs: object) -> ArtifactRef:
        """Record one route and return its identity."""

        del args, kwargs
        self.calls += 1
        return _artifact(self.name)


def _extrinsics(angle_degrees: float) -> np.ndarray:
    """Build two world-to-camera matrices with one Y-axis rotation."""

    angle = math.radians(angle_degrees)
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = np.array(
        (
            (math.cos(angle), 0.0, math.sin(angle)),
            (0.0, 1.0, 0.0),
            (-math.sin(angle), 0.0, math.cos(angle)),
        )
    )
    return np.stack((np.eye(4), np.linalg.inv(camera_to_world)))


def _manifest() -> CombineBevManifest:
    """Create one two-source-image task manifest."""

    return CombineBevManifest(
        question="Where is the object?",
        answer="A",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
        ),
    )


def _context(manifest: CombineBevManifest) -> BevTrajectoryContext:
    """Create the first direct-annotation generation context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=source_image_pool(manifest),
        attempts=(),
    )


def _record() -> ProcessedRecord:
    """Create one minimal record carrying the cache identity."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _guide() -> GeometryGuideArtifacts:
    """Create the artifact bundle required by the generator protocol."""

    return GeometryGuideArtifacts(
        geometry_guide=_artifact("guide"),
        unannotated_geometry_guide=_artifact("clean-guide"),
        annotated_selected_images=(_artifact("one"), _artifact("two")),
        key_object_markers=_artifact("markers"),
    )


def _run_route(
    angle_degrees: float,
    *,
    worldstereo_fallback: bool = True,
) -> tuple[_Generator, _Generator, ArtifactRef]:
    """Run one route decision against a cached two-camera reconstruction."""

    cache = AttemptReconstructionCache()
    cache.put(
        record_id="default/test/sample",
        attempt_index=1,
        ordered_image_ids=("1", "2"),
        reconstruction=type(
            "Reconstruction", (), {"extrinsic": _extrinsics(angle_degrees)}
        )(),
    )
    seedream = _Generator("seedream")
    worldstereo = _Generator("worldstereo")
    router = RoutedBevImageGenerator(
        seedream_generator=seedream,
        worldstereo_generator=worldstereo,  # type: ignore[arg-type]
        reconstruction_cache=cache,
        worldstereo_fallback=worldstereo_fallback,
    )
    manifest = _manifest()
    result = asyncio.run(
        router.generate(
            _record(),
            manifest,
            {},
            _context(manifest),
            ("1", "2"),
            _guide(),
            1,
        )
    )
    return seedream, worldstereo, result


def test_angle_strictly_below_sixty_uses_worldstereo() -> None:
    """Use the local shortcut only below the approved boundary."""

    seedream, worldstereo, result = _run_route(59.9)

    assert seedream.calls == 0
    assert worldstereo.calls == 1
    assert result.artifact_id == "worldstereo"
    assert result.metadata["generation_acceptance_policy"] == DIRECT_ACCEPT
    assert result.metadata["generation_route"] == "worldstereo_two_view_shortcut"
    assert requires_content_verification(result) is False


def test_angle_equal_to_sixty_uses_seedream() -> None:
    """Keep the exact threshold on the conservative Seedream route."""

    seedream, worldstereo, result = _run_route(60.0)

    assert seedream.calls == 1
    assert worldstereo.calls == 0
    assert result.artifact_id == "seedream"
    assert (
        result.metadata["generation_acceptance_policy"] == CONTENT_VERIFICATION_REQUIRED
    )
    assert result.metadata["generation_route"] == "seedream"
    assert requires_content_verification(result) is True


def test_disabled_worldstereo_fallback_uses_seedream_below_sixty() -> None:
    """Preserve Seedream guidance and verification when the shortcut is off."""

    seedream, worldstereo, result = _run_route(30.0, worldstereo_fallback=False)

    assert seedream.calls == 1
    assert worldstereo.calls == 0
    assert result.metadata["generation_route"] == "seedream"
    assert requires_content_verification(result) is True


def test_disabled_worldstereo_fallback_skips_its_preflight() -> None:
    """Do not require the WorldStereo runtime for Seedream-only fusion."""

    seedream = _Generator("seedream")
    worldstereo = _Generator("worldstereo")
    router = RoutedBevImageGenerator(
        seedream_generator=seedream,
        worldstereo_generator=worldstereo,  # type: ignore[arg-type]
        reconstruction_cache=AttemptReconstructionCache(),
        worldstereo_fallback=False,
    )

    router.preflight()

    assert router.build_config()["routing"]["worldstereo_fallback"] is False
    assert router.requires_geometry_guide(_record(), _manifest(), ("1", "2"), 1) is True
    assert seedream.preflight_calls == 1
    assert worldstereo.preflight_calls == 0


def test_shortcut_rejects_low_resolution_worldstereo_frame() -> None:
    """Require native canonical output instead of resizing a worker frame."""

    with pytest.raises(ValueError, match="render directly"):
        shortcut_module._validate_worldstereo_frame(
            Image.new("RGB", (640, 480)),
            output_size=(768, 576),
        )
