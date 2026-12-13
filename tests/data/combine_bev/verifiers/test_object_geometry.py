"""Tests for source-camera ray-angle object geometry verification."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping, Sequence
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import source_image_pool
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.verifiers.object_geometry import (
    ObjectGeometryVerifier,
    effective_ray_angle_threshold_degrees,
    original_to_processed_point,
    parse_object_matches_payload,
    ray_angle_degrees,
    sample_world_point,
    source_camera_center_world,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from provider.vlm import VLMConfig, VLMTransportConfig


_DIGEST = "0" * 64


async def _matched_vlm(
    _messages: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Return one valid source/helper center-point pair."""

    return _matched_payload()


async def _empty_vlm(
    _messages: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Return a valid response with no object pair."""

    return {"objects": []}


async def _not_found_vlm(
    _messages: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Return one task-relevant object missing from the helper."""

    return {
        "objects": [
            {
                "object_name": "red backpack",
                "source_image_id": 1,
                "source_point_xy": [500, 500],
                "helper_image_id": 3,
                "helper_point_xy": None,
                "status": "not_found",
                "reason": "missing from helper",
            }
        ]
    }


async def _mixed_vlm(
    _messages: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Return one matched object and one missing object."""

    payload = _matched_payload()
    payload["objects"].append(
        {
            "object_name": "blue chair",
            "source_image_id": 2,
            "source_point_xy": [500, 500],
            "helper_image_id": 3,
            "helper_point_xy": None,
            "status": "not_found",
            "reason": "missing from helper",
        }
    )
    return payload


async def _two_matched_vlm(
    _messages: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Return matched points from both parent views."""

    payload = _matched_payload()
    payload["objects"].append(
        {
            "object_name": "blue chair",
            "source_image_id": 2,
            "source_point_xy": [500, 500],
            "helper_image_id": 3,
            "helper_point_xy": [1000, 500],
            "status": "matched",
            "reason": "same chair",
        }
    )
    return payload


def test_object_geometry_accepts_aligned_point_rays_from_stage4_cache(
    tmp_path,
) -> None:
    """Accept aligned rays and consume the exact Stage4 reconstruction."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    reconstruction = _reconstruction(helper_angle_degrees=10.0)
    _put_verification_cache(cache, reconstruction=reconstruction, attempt_index=1)
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_matched_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            1,
        )
    )

    assert summary.passed is True
    assert summary.metrics["selection_metric"] == (
        "max(objects[*].metrics.geometry.source_camera_ray_angle."
        "angle_to_effective_threshold_ratio)"
    )
    assert summary.metrics["max_source_camera_ray_angle_degrees"] == pytest.approx(10.0)
    assert summary.metrics["max_angle_to_effective_threshold_ratio"] == pytest.approx(
        10.0 / 45.0
    )
    assert [component.name for component in summary.components] == [
        "object_correspondence",
        "object_source_camera_ray_angle",
    ]
    assert summary.components[1].score == pytest.approx(10.0 / 45.0)
    assert summary.components[1].threshold == pytest.approx(1.0)
    assert summary.artifact is not None
    payload = json.loads(store.path_for(summary.artifact).read_text())
    assert payload["schema_version"] == "combine_bev/object_geometry_verifier/v5"
    assert payload["reconstruction_source"] == (
        "reused_vggt_confidence_parent_helper_cache"
    )
    assert (
        payload["objects"][0]["metrics"]["geometry"]["source_camera_ray_angle"][
            "source"
        ]["sampling_mode"]
        == "direct"
    )
    ray_metric = payload["objects"][0]["metrics"]["geometry"]["source_camera_ray_angle"]
    assert ray_metric["source_camera_distance"] == pytest.approx(1.0)
    assert ray_metric["source_camera_distance_ratio"] == pytest.approx(0.5)
    assert ray_metric["effective_threshold_degrees"] == pytest.approx(45.0)
    assert ray_metric["angle_to_effective_threshold_ratio"] == pytest.approx(
        10.0 / 45.0
    )
    point_pair = payload["objects"][0]["artifacts"]["point_pair_overlay"]
    assert point_pair["artifact_id"] == ("sample-object-geometry-0001-0001-point-pair")
    point_pair_path = tmp_path / "sample" / "object-geometry-0001-0001-point-pair.png"
    assert point_pair_path.exists()
    with Image.open(point_pair_path) as comparison:
        assert comparison.size == (14, 35)
    assert not list((tmp_path / "sample").glob("*-source-point.png"))
    assert not list((tmp_path / "sample").glob("*-helper-point.png"))
    with pytest.raises(RuntimeError, match="missing verification reconstruction"):
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=1,
            selected_image_ids=("1", "2"),
        )


def test_object_geometry_retries_malformed_semantic_response(tmp_path) -> None:
    """Correct object-pair schema failures before consuming Stage4 state."""

    responses: list[Mapping[str, object]] = [
        {"objects": ["red backpack"]},
        _matched_payload(),
    ]
    captured: list[Sequence[Mapping[str, object]]] = []

    async def invoke(
        messages: Sequence[Mapping[str, object]],
    ) -> Mapping[str, object]:
        captured.append(messages)
        return responses.pop(0)

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(
        cache,
        reconstruction=_reconstruction(helper_angle_degrees=10.0),
        attempt_index=1,
    )
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=invoke,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            1,
        )
    )

    assert summary.passed is True
    assert len(captured) == 2
    assert "object_correspondence_response_rejected" in str(captured[1][-1])


def test_object_geometry_build_config_records_vlm_and_cache_policy(tmp_path) -> None:
    """Bind the VLM identity and Stage4 cache policy without secrets."""

    verifier = ObjectGeometryVerifier(
        reconstruction_cache=AttemptReconstructionCache(),
        artifact_store=LocalArtifactStore(tmp_path),
        vlm_config=VLMConfig(
            api_key="secret",
            base_url="https://vlm.example/v1",
            model="object-model",
        ),
    )

    config = verifier.build_config()
    assert config["vlm_role"] == "write"
    assert config["vlm_config"] == {
        "provider": "openai_compatible",
        "base_url": "https://vlm.example/v1",
        "model": "object-model",
        "max_concurrency": 8,
        "transport": VLMTransportConfig().to_dict(),
    }
    assert config["request_options"] == {"response_format": {"type": "json_object"}}
    assert config["config"]["ray_angle_threshold_degrees"] == 45.0
    assert config["config"]["near_ray_angle_threshold_degrees"] == 75.0
    assert config["config"]["near_camera_distance_ratio"] == 0.05
    assert config["config"]["far_camera_distance_ratio"] == 0.25
    assert config["retry_policy"] == {
        "max_attempts": 3,
        "initial_delay_seconds": 1.0,
        "backoff_multiplier": 2.0,
        "retryable_errors": [
            "response_format_generation_aborted",
            "invalid_json_response",
        ],
    }
    assert config["reconstruction_cache"]["retention"] == [
        "stage3_selection_template_until_retry_completion",
        "stage3_attempt_until_stage4",
        "stage4_attempt_until_stage5",
    ]
    assert "segmenter" not in config


def test_object_geometry_requires_explicit_vlm_config_for_provider_path(
    tmp_path,
) -> None:
    """Do not let production object matching depend on ambient environment."""

    with pytest.raises(ValueError, match="vlm_config is required"):
        ObjectGeometryVerifier(
            reconstruction_cache=AttemptReconstructionCache(),
            artifact_store=LocalArtifactStore(tmp_path),
        )


def test_object_geometry_rejects_empty_objects_and_discards_stage4_cache(
    tmp_path,
) -> None:
    """Treat a valid empty VLM response as a strict Stage5 rejection."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(cache, reconstruction=_reconstruction(), attempt_index=2)
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_empty_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            2,
        )
    )

    assert summary.passed is False
    assert summary.metrics["failure_reason"] == "no_object_matches"
    assert summary.metrics["reconstruction_skipped_reason"] == "no_object_matches"
    with pytest.raises(RuntimeError, match="missing verification reconstruction"):
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=2,
            selected_image_ids=("1", "2"),
        )


def test_object_geometry_rejects_not_found_object(tmp_path) -> None:
    """Keep Combine-BEV strict when the VLM marks an object missing."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(cache, reconstruction=_reconstruction(), attempt_index=3)
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_not_found_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            3,
        )
    )

    assert summary.passed is False
    assert summary.metrics["num_not_found_objects"] == 1
    assert summary.metrics["num_incomplete_objects"] == 1
    assert summary.metrics["failure_reason"] == "incomplete_object_correspondence"
    assert summary.components[0].passed is False


def test_object_geometry_rejects_mixed_matched_and_not_found_objects(tmp_path) -> None:
    """Reject mixed responses even when one center-point pair is valid."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(
        cache,
        reconstruction=_reconstruction(helper_angle_degrees=10.0),
        attempt_index=6,
    )
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_mixed_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            6,
        )
    )

    assert summary.passed is False
    assert summary.metrics["num_complete_objects"] == 1
    assert summary.metrics["num_not_found_objects"] == 1
    assert summary.metrics["failure_reason"] == "incomplete_object_correspondence"


def test_object_geometry_uses_maximum_matched_ray_angle(tmp_path) -> None:
    """Reject when any matched object exceeds the source-camera angle threshold."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(
        cache,
        reconstruction=_reconstruction(
            helper_angle_degrees=10.0,
            alternate_helper_angle_degrees=50.0,
        ),
        attempt_index=7,
    )
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_two_matched_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            7,
        )
    )

    assert summary.passed is False
    assert summary.metrics["num_complete_objects"] == 2
    assert summary.metrics["max_source_camera_ray_angle_degrees"] == pytest.approx(50.0)
    assert summary.metrics["failure_reason"] == "source_camera_ray_angle_exceeded"


@pytest.mark.parametrize(
    ("helper_angle_degrees", "expected_passed"),
    [(44.9, True), (45.1, False)],
)
def test_object_geometry_applies_source_camera_ray_angle_threshold(
    tmp_path,
    helper_angle_degrees: float,
    expected_passed: bool,
) -> None:
    """Apply the reviewed strict-greater-than 45 degree boundary."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(
        cache,
        reconstruction=_reconstruction(helper_angle_degrees=helper_angle_degrees),
        attempt_index=4,
    )
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_matched_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            4,
        )
    )

    assert summary.passed is expected_passed
    assert summary.metrics["max_source_camera_ray_angle_degrees"] == pytest.approx(
        helper_angle_degrees
    )


def test_object_geometry_relaxes_ray_angle_threshold_for_near_source_point(
    tmp_path,
) -> None:
    """Allow a larger angular mismatch when the source point is near the camera."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    _put_verification_cache(
        cache,
        reconstruction=_reconstruction(
            helper_angle_degrees=60.0,
            parent_scene_half_extent=5.0,
        ),
        attempt_index=8,
    )
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_matched_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            8,
        )
    )

    assert summary.passed is True
    assert summary.metrics["scene_scale"] == pytest.approx(10.0)
    assert summary.metrics["max_source_camera_ray_angle_degrees"] == pytest.approx(60.0)
    assert summary.metrics["max_angle_to_effective_threshold_ratio"] == pytest.approx(
        60.0 / 67.5
    )
    assert summary.artifact is not None
    payload = json.loads(store.path_for(summary.artifact).read_text())
    metric = payload["objects"][0]["metrics"]["geometry"]["source_camera_ray_angle"]
    assert metric["source_camera_distance_ratio"] == pytest.approx(0.1)
    assert metric["effective_threshold_degrees"] == pytest.approx(67.5)


def test_object_geometry_rejects_failed_point_sampling(tmp_path) -> None:
    """Reject when a matched VLM point has no valid nearby VGGT point."""

    store = LocalArtifactStore(tmp_path)
    cache = AttemptReconstructionCache()
    reconstruction = _reconstruction()
    reconstruction.world_points_conf[2] = 0.0
    _put_verification_cache(cache, reconstruction=reconstruction, attempt_index=5)
    verifier = ObjectGeometryVerifier(
        reconstruction_cache=cache,
        artifact_store=store,
        invoke_json=_matched_vlm,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (3, 3), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            _context(),
            ("1", "2"),
            _artifact("guide"),
            helper,
            5,
        )
    )

    assert summary.passed is False
    assert summary.metrics["num_failed_objects"] == 1
    assert summary.metrics["failure_reason"] == "incomplete_object_correspondence"


def test_object_payload_parser_is_strict_and_deduplicates_by_parent_name() -> None:
    """Reject malformed point payloads and deduplicate one physical candidate key."""

    payload = _matched_payload()
    payload["objects"].append(
        {
            **payload["objects"][0],
            "source_point_xy": [499.6, 500.4],
        }
    )

    matches = parse_object_matches_payload(
        payload,
        selected_image_count=2,
        helper_image_id=3,
    )

    assert len(matches) == 1
    assert matches[0].source_point_xy == (500, 500)
    assert matches[0].helper_point_xy == (500, 500)

    malformed = _matched_payload()
    del malformed["objects"][0]["source_point_xy"]
    with pytest.raises(ValueError, match="source_point_xy"):
        parse_object_matches_payload(
            malformed,
            selected_image_count=2,
            helper_image_id=3,
        )
    with pytest.raises(ValueError, match="at most 4"):
        parse_object_matches_payload(
            {"objects": [_matched_payload()["objects"][0]] * 5},
            selected_image_count=2,
            helper_image_id=3,
        )


def test_original_to_processed_point_applies_all_vggt_transforms() -> None:
    """Apply resize, crop, per-image pad, and multi-image pad in order."""

    assert original_to_processed_point(
        (2.0, 1.0),
        image_size=(4, 4),
        transform_info={
            "original_shape": (4, 4),
            "preprocessed_shape": (8, 8),
            "crop_box": (1, 2, 7, 8),
            "pad_box": (3, 0, 4, 0),
            "multi_image_padding": (5, 0, 6, 0),
        },
    ) == (11.0, 10.0)


def test_sample_world_point_uses_nearest_then_highest_confidence_fallback() -> None:
    """Prefer spatial distance, then confidence, within radius three."""

    reconstruction = _reconstruction()
    reconstruction.world_points_conf[0] = 0.0
    reconstruction.world_points_conf[0, 1, 0] = 0.5
    reconstruction.world_points_conf[0, 1, 2] = 0.9
    reconstruction.world_points[0, 1, 2] = (9.0, 8.0, 7.0)

    sampled = sample_world_point(
        reconstruction,
        view_index=0,
        image_size=(3, 3),
        point_xy=(500, 500),
        fallback_radius=3,
    )

    assert sampled["sampling_mode"] == "local_fallback"
    assert sampled["processed_pixel_xy"] == [2, 1]
    assert sampled["world_point"] == [9.0, 8.0, 7.0]
    assert sampled["world_confidence"] == pytest.approx(0.9)


def test_source_camera_center_and_ray_angle_use_world_frame() -> None:
    """Invert the source W2C pose and measure the smaller world-ray angle."""

    reconstruction = _reconstruction()
    reconstruction.extrinsic[0, :3, 3] = [-2.0, 0.0, 0.0]

    center = source_camera_center_world(reconstruction, view_index=0)

    np.testing.assert_allclose(center, [2.0, 0.0, 0.0])
    assert ray_angle_degrees(
        np.asarray([0.0, 0.0, 1.0]),
        np.asarray([1.0, 0.0, 1.0]),
    ) == pytest.approx(45.0)


@pytest.mark.parametrize(
    ("distance_ratio", "expected_threshold"),
    [
        (0.0, 75.0),
        (0.05, 75.0),
        (0.10, 67.5),
        (0.15, 60.0),
        (0.20, 52.5),
        (0.25, 45.0),
        (0.50, 45.0),
    ],
)
def test_effective_ray_angle_threshold_interpolates_by_distance_ratio(
    distance_ratio: float,
    expected_threshold: float,
) -> None:
    """Clamp at the near/far endpoints and interpolate between them."""

    assert effective_ray_angle_threshold_degrees(distance_ratio) == pytest.approx(
        expected_threshold
    )


def _matched_payload() -> dict[str, object]:
    """Return one mutable valid point-pair payload."""

    return {
        "objects": [
            {
                "object_name": "red backpack",
                "source_image_id": 1,
                "source_point_xy": [500, 500],
                "helper_image_id": 3,
                "helper_point_xy": [500, 500],
                "status": "matched",
                "reason": "same distinctive backpack",
            }
        ]
    }


def _put_verification_cache(
    cache: AttemptReconstructionCache,
    *,
    reconstruction: SimpleNamespace,
    attempt_index: int,
) -> None:
    """Prime the Stage4-to-Stage5 reconstruction handoff."""

    cache.put_verification(
        record_id=_record().record_id,
        attempt_index=attempt_index,
        selected_image_ids=("1", "2"),
        reconstruction=reconstruction,
    )


def _reconstruction(
    helper_angle_degrees: float = 0.0,
    alternate_helper_angle_degrees: float | None = None,
    parent_scene_half_extent: float = 1.0,
) -> SimpleNamespace:
    """Create a tiny reconstruction with controlled source-camera ray angles."""

    points = np.zeros((3, 3, 3, 3), dtype=np.float32)
    points[0:2, :, :, 2] = 1.0
    points[0:2, :, 0, 0] = -parent_scene_half_extent
    points[0:2, :, 2, 0] = parent_scene_half_extent
    helper_radians = math.radians(helper_angle_degrees)
    points[2, :, :, 0] = math.sin(helper_radians)
    points[2, :, :, 2] = math.cos(helper_radians)
    if alternate_helper_angle_degrees is not None:
        alternate_radians = math.radians(alternate_helper_angle_degrees)
        points[2, 1, 2] = (
            math.sin(alternate_radians),
            0.0,
            math.cos(alternate_radians),
        )
    confidence = np.ones((3, 3, 3), dtype=np.float32)
    extrinsic = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    transform_info = tuple(
        {
            "original_shape": (3, 3),
            "preprocessed_shape": (3, 3),
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        }
        for _ in range(3)
    )
    return SimpleNamespace(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=extrinsic,
        transform_info=transform_info,
    )


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _context() -> BevTrajectoryContext:
    """Create one initial trajectory context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=source_image_pool(_manifest()),
        attempts=(),
    )


def _record() -> ProcessedRecord:
    """Create one canonical record with raw parent image bytes."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m1", "png", "image/png", _png_bytes("red")),
            MediaInput("m2", "png", "image/png", _png_bytes("blue")),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest() -> CombineBevManifest:
    """Create one two-image source manifest."""

    return CombineBevManifest(
        question="Where is the red backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
        ),
    )


def _png_bytes(color: str) -> bytes:
    """Encode a tiny RGB PNG."""

    buffer = BytesIO()
    Image.new("RGB", (3, 3), color).save(buffer, format="PNG")
    return buffer.getvalue()
