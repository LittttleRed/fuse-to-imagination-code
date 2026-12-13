"""Tests for VGGT helper-confidence and planning-overlap verification."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.verifiers.vggt_confidence import (
    VGGTConfidenceVerifier,
    VGGTConfidenceVerifierConfig,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


_DIGEST = "0" * 64


class _FakeReconstructor:
    """Return one deterministic selected-images-plus-helper reconstruction."""

    name = "fake_vggt"

    def __init__(self, reconstruction: SimpleNamespace) -> None:
        """Store the fixed Stage4 reconstruction."""

        self.reconstruction = reconstruction
        self.calls: list[Sequence[Path | bytes]] = []

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> SimpleNamespace:
        """Return the fixed reconstruction and record ordered inputs."""

        self.calls.append(image_sources)
        return self.reconstruction


def test_vggt_confidence_defaults_enable_p99_gate() -> None:
    """Apply the P99 gate by default to eligible fusion candidates."""

    config = VGGTConfidenceVerifierConfig()

    assert config.confidence_gate_enabled is True
    assert config.p99_threshold == 1.01
    assert config.confidence_max_parent_images == 3
    assert config.camera_forward_threshold_degrees == 60.0
    assert config.to_dict()["confidence_gate_enabled"] is True
    assert config.to_dict()["confidence_max_parent_images"] == 3
    assert config.to_dict()["camera_forward_threshold_degrees"] == 60.0
    assert config.pool_overlap.confidence_percentile == 70.0
    assert config.pool_overlap.distance_threshold_ratio == 0.02
    assert config.pool_overlap.max_points_per_view == 100_000


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan")])
def test_vggt_confidence_rejects_invalid_camera_forward_threshold(
    threshold: float,
) -> None:
    """Reject non-positive or non-finite target-view thresholds."""

    with pytest.raises(
        ValueError,
        match="camera_forward_threshold_degrees must be positive",
    ):
        VGGTConfidenceVerifierConfig(
            camera_forward_threshold_degrees=threshold,
        )


@pytest.mark.parametrize("limit", [0, -1, True, 3.0])
def test_vggt_confidence_rejects_invalid_parent_limit(limit: object) -> None:
    """Require one positive integer confidence applicability limit."""

    with pytest.raises(
        ValueError,
        match="confidence_max_parent_images must be positive",
    ):
        VGGTConfidenceVerifierConfig(confidence_max_parent_images=limit)  # type: ignore[arg-type]


def test_vggt_confidence_rejects_non_boolean_gate_flag() -> None:
    """Prevent ambiguous truthy values from silently re-enabling P99 filtering."""

    with pytest.raises(TypeError, match="confidence_gate_enabled must be a boolean"):
        VGGTConfidenceVerifierConfig(confidence_gate_enabled=1)  # type: ignore[arg-type]


def test_vggt_confidence_passes_above_p99_and_computes_parent_overlap(
    tmp_path,
) -> None:
    """Preserve the explicitly enabled P99 gate for future recalibration."""

    store = LocalArtifactStore(tmp_path)
    context = _context()
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=1,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 2.0),
            confidence=np.ones((2, 2, 2), dtype=np.float32),
        ),
    )
    stage4_reconstruction = _reconstruction(
        point_offsets=(0.0, 2.0, 0.0),
        confidence=_stage4_confidence(1.011),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(stage4_reconstruction),
        artifact_store=store,
        reconstruction_cache=cache,
        config=VGGTConfidenceVerifierConfig(confidence_gate_enabled=True),
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            context,
            ("1", "2"),
            _artifact("guide"),
            helper,
            1,
        )
    )

    assert summary.passed is True
    assert summary.metrics["selection_metric"] == (
        "conf.world_points_bg_filtered.helper.p99"
    )
    assert summary.metrics["p99"] > 1.01
    assert summary.metrics["count"] == 4
    assert summary.components[0].score == summary.metrics["p99"]
    assert summary.components[0].threshold == 1.01
    assert summary.pool_overlap is not None
    assert [item.image_id for item in summary.pool_overlap.items] == ["1", "2"]
    assert [item.roles for item in summary.pool_overlap.items] == [
        ("parent",),
        ("parent",),
    ]
    assert summary.artifact is not None
    artifact_payload = json.loads(store.path_for(summary.artifact).read_text())
    assert artifact_payload["selection_metric"].endswith("helper.p99")
    assert artifact_payload["pool_overlap"]["alignment"]["method"] == (
        "camera_correspondence_sim3"
    )
    cached = cache.take_verification(
        record_id=_record().record_id,
        attempt_index=1,
        selected_image_ids=("1", "2"),
    )
    assert cached.reconstruction is stage4_reconstruction


@pytest.mark.parametrize(
    ("forward_error_degrees", "expected_passed"),
    [(59.999, True), (60.001, False)],
)
def test_vggt_stage4_applies_camera_forward_gate(
    tmp_path,
    forward_error_degrees: float,
    expected_passed: bool,
) -> None:
    """Accept only helper cameras within the reviewed 60-degree forward gate."""

    store = LocalArtifactStore(tmp_path)
    context = _context()
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=4,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 2.0),
            confidence=np.ones((2, 2, 2), dtype=np.float32),
        ),
    )
    stage4_reconstruction = _reconstruction(
        point_offsets=(0.0, 2.0, 0.0),
        confidence=_stage4_confidence(1.2),
    )
    _set_camera_rotation(
        stage4_reconstruction,
        view_index=2,
        camera_to_world_rotation=_rotation_y(forward_error_degrees),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(stage4_reconstruction),
        artifact_store=store,
        reconstruction_cache=cache,
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            context,
            ("1", "2"),
            _guide_artifact(np.eye(3, dtype=np.float32)),
            helper,
            4,
        )
    )

    assert summary.passed is expected_passed
    assert summary.metrics["confidence_passed"] is True
    assert summary.metrics["camera_forward_error_degrees"] == pytest.approx(
        forward_error_degrees,
        abs=1e-4,
    )
    assert [component.name for component in summary.components] == [
        "helper_world_points_confidence",
        "target_camera_forward_consistency",
    ]
    assert summary.components[1].passed is expected_passed
    if expected_passed:
        assert summary.pool_overlap is not None
        assert (
            cache.take_verification(
                record_id=_record().record_id,
                attempt_index=4,
                selected_image_ids=("1", "2"),
            ).reconstruction
            is stage4_reconstruction
        )
    else:
        assert summary.pool_overlap is None
        with pytest.raises(RuntimeError, match="missing verification reconstruction"):
            cache.take_verification(
                record_id=_record().record_id,
                attempt_index=4,
                selected_image_ids=("1", "2"),
            )


def test_vggt_stage4_records_missing_camera_target_without_rejecting(tmp_path) -> None:
    """Preserve the upstream fail-open policy for legacy guide artifacts."""

    store = LocalArtifactStore(tmp_path)
    context = _context()
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=5,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 2.0),
            confidence=np.ones((2, 2, 2), dtype=np.float32),
        ),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(
            _reconstruction(
                point_offsets=(0.0, 2.0, 0.0),
                confidence=_stage4_confidence(1.0),
            )
        ),
        artifact_store=store,
        reconstruction_cache=cache,
        config=VGGTConfidenceVerifierConfig(confidence_gate_enabled=False),
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            context,
            ("1", "2"),
            _artifact("legacy-guide"),
            helper,
            5,
        )
    )

    assert summary.passed is True
    assert summary.metrics["confidence_observed_threshold_passed"] is False
    assert summary.metrics["confidence_gate_enabled"] is False
    assert summary.metrics["confidence_gate_applied"] is False
    assert summary.metrics["confidence_passed"] is True
    assert summary.metrics["confidence_skip_reason"] == (
        "confidence_gate_disabled_high_false_rejection_rate"
    )
    assert summary.components[0].threshold is None
    assert summary.pool_overlap is not None
    assert summary.metrics["camera_forward_passed"] is None
    assert summary.metrics["camera_rotation"]["status"] == "failed"
    assert summary.components[1].uncertainty["missing_policy"] == "pass"


@pytest.mark.parametrize("confidence", [1.0, 1.01])
def test_vggt_confidence_rejects_at_or_below_strict_p99_threshold(
    tmp_path,
    confidence: float,
) -> None:
    """Preserve strict rejection when the dormant P99 gate is enabled."""

    store = LocalArtifactStore(tmp_path)
    context = _context()
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=2,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 2.0),
            confidence=np.ones((2, 2, 2), dtype=np.float32),
        ),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(
            _reconstruction(
                point_offsets=(0.0, 2.0, 0.0),
                confidence=_stage4_confidence(confidence),
            )
        ),
        artifact_store=store,
        reconstruction_cache=cache,
        config=VGGTConfidenceVerifierConfig(confidence_gate_enabled=True),
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            context,
            ("1", "2"),
            _artifact("guide"),
            helper,
            2,
        )
    )

    assert summary.passed is False
    assert summary.metrics["p99"] <= 1.01
    assert summary.metrics["pool_overlap"] is None
    assert summary.pool_overlap is None
    with pytest.raises(RuntimeError, match="missing full-pool reconstruction"):
        cache.take(record_id=_record().record_id, attempt_index=2)
    with pytest.raises(RuntimeError, match="missing verification reconstruction"):
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=2,
            selected_image_ids=("1", "2"),
        )


def test_vggt_confidence_skips_only_confidence_gate_above_three_parents(
    tmp_path,
) -> None:
    """Keep camera, overlap, and Stage5 cache when four parents have low P99."""

    parent_count = 4
    selected_image_ids = tuple(str(index) for index in range(1, parent_count + 1))
    store = LocalArtifactStore(tmp_path)
    context = _context(parent_count)
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=6,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 1.0, 2.0, 3.0),
            confidence=np.ones((4, 2, 2), dtype=np.float32),
        ),
    )
    stage4_reconstruction = _reconstruction(
        point_offsets=(0.0, 1.0, 2.0, 3.0, 0.0),
        confidence=_stage4_confidence(1.0, parent_count=parent_count),
    )
    reconstructor = _FakeReconstructor(stage4_reconstruction)
    verifier = VGGTConfidenceVerifier(
        reconstructor=reconstructor,
        artifact_store=store,
        reconstruction_cache=cache,
        config=VGGTConfidenceVerifierConfig(confidence_gate_enabled=True),
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(parent_count),
            _manifest(parent_count),
            {},
            context,
            selected_image_ids,
            _guide_artifact(np.eye(3, dtype=np.float32)),
            helper,
            6,
        )
    )

    assert summary.passed is True
    assert summary.metrics["p99"] == pytest.approx(1.0)
    assert summary.metrics["confidence_observed_threshold_passed"] is False
    assert summary.metrics["confidence_gate_applied"] is False
    assert summary.metrics["confidence_passed"] is True
    assert summary.metrics["confidence_skip_reason"] == (
        "parent_image_count_exceeds_confidence_limit"
    )
    assert summary.metrics["camera_forward_passed"] is True
    assert summary.components[0].passed is True
    assert summary.components[0].threshold is None
    assert summary.components[0].diagnostics["gate_applied"] is False
    assert summary.pool_overlap is not None
    assert len(summary.pool_overlap.items) == parent_count
    assert len(reconstructor.calls[0]) == parent_count + 1
    assert (
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=6,
            selected_image_ids=selected_image_ids,
        ).reconstruction
        is stage4_reconstruction
    )
    assert summary.artifact is not None
    sidecar = json.loads(store.path_for(summary.artifact).read_text())
    assert sidecar["schema_version"] == "combine_bev/vggt_confidence_verifier/v4"
    assert sidecar["confidence"]["gate_applied"] is False
    assert sidecar["confidence"]["observed_threshold_passed"] is False


def test_vggt_camera_gate_still_rejects_above_three_parents(tmp_path) -> None:
    """Apply camera verification even when the confidence gate is skipped."""

    parent_count = 4
    selected_image_ids = tuple(str(index) for index in range(1, parent_count + 1))
    store = LocalArtifactStore(tmp_path)
    context = _context(parent_count)
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=7,
        reconstruction=_reconstruction(
            point_offsets=(0.0, 1.0, 2.0, 3.0),
            confidence=np.ones((4, 2, 2), dtype=np.float32),
        ),
    )
    stage4_reconstruction = _reconstruction(
        point_offsets=(0.0, 1.0, 2.0, 3.0, 0.0),
        confidence=_stage4_confidence(1.0, parent_count=parent_count),
    )
    _set_camera_rotation(
        stage4_reconstruction,
        view_index=parent_count,
        camera_to_world_rotation=_rotation_y(61.0),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(stage4_reconstruction),
        artifact_store=store,
        reconstruction_cache=cache,
        config=VGGTConfidenceVerifierConfig(confidence_gate_enabled=True),
    )
    helper = store.put_pil_image("helper", Image.new("RGB", (2, 2), "red"))

    summary = asyncio.run(
        verifier.verify(
            _record(parent_count),
            _manifest(parent_count),
            {},
            context,
            selected_image_ids,
            _guide_artifact(np.eye(3, dtype=np.float32)),
            helper,
            7,
        )
    )

    assert summary.passed is False
    assert summary.metrics["confidence_gate_applied"] is False
    assert summary.metrics["confidence_passed"] is True
    assert summary.metrics["camera_forward_passed"] is False
    assert summary.components[1].passed is False
    assert summary.pool_overlap is None
    with pytest.raises(RuntimeError, match="missing verification reconstruction"):
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=7,
            selected_image_ids=selected_image_ids,
        )


def test_vggt_confidence_overlap_covers_parents_and_active_fusions(tmp_path) -> None:
    """Measure both direct-parent and other-active-fusion overlap."""

    store = LocalArtifactStore(tmp_path)
    existing_helper = store.put_pil_image(
        "existing-helper",
        Image.new("RGB", (2, 2), "blue"),
    )
    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=existing_helper,
    )
    context = BevTrajectoryContext(
        step_index=2,
        image_pool=pool,
        attempts=(),
    )
    cache = AttemptReconstructionCache()
    _put_pool_cache(
        cache,
        context=context,
        attempt_index=3,
        ordered_image_ids=("1", "2", "3"),
        reconstruction=_reconstruction(
            point_offsets=(10.0, 12.0, 14.0),
            confidence=np.ones((3, 2, 2), dtype=np.float32),
            camera_centers=(10.0, 12.0, 14.0),
            point_scale=2.0,
        ),
    )
    stage4_reconstruction = _reconstruction(
        point_offsets=(0.0, 1.0, 2.0),
        confidence=_stage4_confidence(1.2),
        camera_centers=(0.0, 1.0, 2.0),
    )
    verifier = VGGTConfidenceVerifier(
        reconstructor=_FakeReconstructor(stage4_reconstruction),
        artifact_store=store,
        reconstruction_cache=cache,
    )
    candidate = store.put_pil_image(
        "candidate",
        Image.new("RGB", (2, 2), "red"),
    )

    summary = asyncio.run(
        verifier.verify(
            _record(),
            _manifest(),
            {},
            context,
            ("1", "2"),
            _artifact("guide"),
            candidate,
            3,
        )
    )

    assert summary.pool_overlap is not None
    assert [item.image_id for item in summary.pool_overlap.items] == ["1", "2", "3"]
    assert [item.roles for item in summary.pool_overlap.items] == [
        ("parent",),
        ("parent",),
        ("fusion",),
    ]
    assert summary.pool_overlap.items[2].kind == "fusion"
    assert summary.pool_overlap.items[2].overlap_score == pytest.approx(1.0)
    assert summary.artifact is not None
    artifact_payload = json.loads(store.path_for(summary.artifact).read_text())
    alignment = artifact_payload["pool_overlap"]["alignment"]
    assert alignment["scale"] == pytest.approx(2.0)
    assert alignment["translation_source_to_target"][0] == pytest.approx(10.0)
    assert (
        cache.take_verification(
            record_id=_record().record_id,
            attempt_index=3,
            selected_image_ids=("1", "2"),
        ).reconstruction
        is stage4_reconstruction
    )


def _put_pool_cache(
    cache: AttemptReconstructionCache,
    *,
    context: BevTrajectoryContext,
    attempt_index: int,
    reconstruction: SimpleNamespace,
    ordered_image_ids: tuple[str, ...] | None = None,
) -> None:
    """Prime the Stage3-to-Stage4 reconstruction handoff."""

    cache.put(
        record_id=_record().record_id,
        attempt_index=attempt_index,
        ordered_image_ids=(
            ordered_image_ids
            if ordered_image_ids is not None
            else tuple(entry.image_id for entry in context.image_pool)
        ),
        reconstruction=reconstruction,
    )


def _reconstruction(
    *,
    point_offsets: tuple[float, ...],
    confidence: np.ndarray,
    camera_centers: tuple[float, ...] | None = None,
    point_scale: float = 1.0,
) -> SimpleNamespace:
    """Build one tiny VGGT-like reconstruction in a controllable world frame."""

    view_count = len(point_offsets)
    if confidence.shape != (view_count, 2, 2):
        raise ValueError("confidence fixture shape must match view count")
    base = np.array(
        [
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            [[0.0, 0.1, 0.0], [0.1, 0.1, 0.0]],
        ],
        dtype=np.float32,
    )
    points = np.stack(
        [
            point_scale * base + np.array([offset, 0.0, 0.0], dtype=np.float32)
            for offset in point_offsets
        ]
    )
    centers = camera_centers or point_offsets
    extrinsic = np.repeat(
        np.eye(4, dtype=np.float32)[None, :, :],
        view_count,
        axis=0,
    )
    extrinsic[:, 0, 3] = -np.asarray(centers, dtype=np.float32)
    return SimpleNamespace(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=extrinsic,
        image_tensor=_image_tensor(view_count),
        transform_info=tuple(
            {
                "original_shape": (2, 2),
                "preprocessed_shape": (2, 2),
                "crop_box": None,
                "pad_box": None,
                "multi_image_padding": None,
            }
            for _ in range(view_count)
        ),
    )


def _stage4_confidence(
    helper_value: float,
    *,
    parent_count: int = 2,
) -> np.ndarray:
    """Create parent confidence maps followed by one helper map."""

    confidence = np.ones((parent_count + 1, 2, 2), dtype=np.float32)
    confidence[parent_count] = helper_value
    return confidence


def _artifact(
    artifact_id: str,
    *,
    metadata: Mapping[str, object] | None = None,
) -> ArtifactRef:
    """Create one deterministic artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
        metadata=metadata or {},
    )


def _guide_artifact(target_rotation: np.ndarray) -> ArtifactRef:
    """Create a guide carrying one persisted target render camera."""

    return _artifact(
        "guide",
        metadata={
            "camera_average": {
                "target_render_camera": {
                    "camera_to_world_rotation": target_rotation.tolist(),
                }
            }
        },
    )


def _rotation_y(degrees: float) -> np.ndarray:
    """Return one camera-to-world rotation around the Y axis."""

    angle = np.radians(degrees)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    return np.array(
        [
            [cosine, 0.0, sine],
            [0.0, 1.0, 0.0],
            [-sine, 0.0, cosine],
        ],
        dtype=np.float32,
    )


def _set_camera_rotation(
    reconstruction: SimpleNamespace,
    *,
    view_index: int,
    camera_to_world_rotation: np.ndarray,
) -> None:
    """Replace one fixture camera rotation while preserving its center."""

    camera_to_world = np.linalg.inv(reconstruction.extrinsic[view_index])
    camera_to_world[:3, :3] = camera_to_world_rotation
    reconstruction.extrinsic[view_index] = np.linalg.inv(camera_to_world)


def _context(image_count: int = 2) -> BevTrajectoryContext:
    """Create one initial BEV trajectory context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=source_image_pool(_manifest(image_count)),
        attempts=(),
    )


def _record(image_count: int = 2) -> ProcessedRecord:
    """Create one source record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=tuple(
            MediaInput(
                f"m{index}",
                "jpg",
                "image/jpeg",
                f"image-{index}".encode(),
            )
            for index in range(1, image_count + 1)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest(image_count: int = 2) -> CombineBevManifest:
    """Create one configurable Combine-BEV source manifest."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, image_count + 1)
        ),
    )


def _image_tensor(view_count: int) -> np.ndarray:
    """Create red foreground pixels for every reconstruction view."""

    images = np.zeros((view_count, 3, 2, 2), dtype=np.float32)
    images[:, 0] = 1.0
    return images
