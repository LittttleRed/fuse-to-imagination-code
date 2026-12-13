"""Tests for target-view joint-reconstruction camera verification."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.pipeline.record import ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.candidate import (
    TargetViewCandidatePrecheck,
    TargetViewResolvedCamera,
)
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewGlobalView,
    TargetViewPlannerBounds,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.generation import TargetViewGenerationResult
from data.target_view.contracts.key_objects import TargetViewKeyObjectSelection
from data.target_view.contracts.planner import TargetViewCameraPose
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.target_view.engine.verifier import DenseReconstructionTargetViewVerifier
from data.utils.artifact_store import (
    ARTIFACT_RETENTION_CLASS_KEY,
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    LocalArtifactStore,
)
from data.utils.artifacts import ArtifactRef


@dataclass(frozen=True)
class _Reconstruction:
    """Small reconstruction output with controlled camera extrinsics."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: object


class _Reconstructor:
    """Return one predetermined joint reconstruction."""

    name = "fake_vggt_verifier"
    version = "v1"

    def __init__(self, reconstruction: _Reconstruction) -> None:
        """Store the output and initialize the input trace."""

        self.reconstruction = reconstruction
        self.calls: list[tuple[Path | bytes, ...]] = []

    def build_config(self) -> dict[str, object]:
        """Return deterministic fake-provider identity."""

        return {"camera_source": "synthetic"}

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> _Reconstruction:
        """Record the ordered inputs and return the synthetic result."""

        self.calls.append(tuple(image_sources))
        return self.reconstruction


@pytest.mark.parametrize(
    ("rotation_degrees", "expected_status"),
    [(29.0, "accepted"), (31.0, "rejected")],
)
def test_verifier_requires_full_rotation_and_position(
    tmp_path: Path,
    rotation_degrees: float,
    expected_status: str,
) -> None:
    """Accept at 29 degrees and reject at 31 without confidence gating."""

    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    scene = _frozen_scene()
    candidate = _candidate(store)
    generation = asyncio.run(_generate(store, candidate))
    reconstructor = _Reconstructor(_joint_reconstruction(rotation_degrees))
    verifier = DenseReconstructionTargetViewVerifier(
        reconstructor=reconstructor,
        artifact_store=store,
    )

    result = asyncio.run(
        verifier.verify(
            _record(),
            scene,
            candidate,
            generation,
        )
    )

    assert result.status == expected_status
    assert result.passed is (expected_status == "accepted")
    assert result.camera.status == "complete"
    assert result.camera.rotation_error_degrees == pytest.approx(
        rotation_degrees,
        abs=1e-4,
    )
    assert result.camera.threshold_degrees == 30.0
    assert result.camera.position_error_scene_ratio == pytest.approx(0.0)
    assert result.camera.position_threshold_scene_ratio == 0.1
    assert result.reconstructability.summary["count"] == 2
    assert result.reconstructability.to_dict()["gate_applied"] is False
    assert len(reconstructor.calls) == 1
    assert reconstructor.calls[0][0] == scene.scene_images[0].payload
    assert reconstructor.calls[0][1] == store.path_for(generation.generated_image)
    assert store.path_for(result.reconstruction_artifact).is_file()
    assert store.path_for(result.verification_artifact).is_file()

    payload = json.loads(
        store.path_for(result.verification_artifact).read_text(encoding="utf-8")
    )
    assert payload["acceptance_policy"] == "camera_rotation_and_position"
    assert payload["camera"]["metric"] == "full_rotation_error_degrees"
    assert payload["camera"]["threshold"] == 30.0
    assert payload["camera"]["position_error_scene_ratio"] == pytest.approx(0.0)
    assert payload["camera"]["position_threshold_scene_ratio"] == 0.1
    assert payload["reconstructability"]["passed"] is None
    assert "threshold" not in payload["reconstructability"]

    reconstruction_manifest = json.loads(
        store.path_for(result.reconstruction_artifact).read_text(encoding="utf-8")
    )
    assert reconstruction_manifest["shared_reference_count"] == 1
    assert reconstruction_manifest["generated_view_index"] == 1
    assert [item["kind"] for item in reconstruction_manifest["input_order"]] == [
        "source",
        "generated_target_view_candidate",
    ]
    artifact_entries = [
        json.loads(line)
        for line in (store.root / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    reconstruction_entries = [
        entry
        for entry in artifact_entries
        if "verification-reconstruction" in entry["relative_path"]
    ]
    assert len(reconstruction_entries) == 9
    assert all(
        entry[ARTIFACT_RETENTION_CLASS_KEY] == TRANSIENT_RECOMPUTABLE_RETENTION_CLASS
        for entry in reconstruction_entries
    )
    assert all(
        ARTIFACT_RETENTION_CLASS_KEY not in entry["artifact"]["metadata"]
        for entry in reconstruction_entries
    )


@pytest.mark.parametrize(
    ("position_offset", "expected_status"),
    [(0.09, "accepted"), (0.10, "rejected"), (0.11, "rejected")],
)
def test_verifier_rejects_normalized_position_error_at_threshold(
    tmp_path: Path,
    position_offset: float,
    expected_status: str,
) -> None:
    """Position must be strictly less than one tenth of the frozen scene scale."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    scene = _frozen_scene()
    candidate = _candidate(store)
    generation = asyncio.run(_generate(store, candidate))
    reconstruction = _joint_reconstruction(0.0)
    extrinsics = np.asarray(reconstruction.extrinsic).copy()
    extrinsics[1, 0, 3] = -position_offset
    reconstructor = _Reconstructor(
        _Reconstruction(
            world_points=reconstruction.world_points,
            world_points_conf=reconstruction.world_points_conf,
            extrinsic=extrinsics,
            intrinsic=reconstruction.intrinsic,
            image_tensor=reconstruction.image_tensor,
            depth=reconstruction.depth,
            depth_conf=reconstruction.depth_conf,
            transform_info=reconstruction.transform_info,
        )
    )
    result = verifier_verify(store, reconstructor, scene, candidate, generation)
    assert result.status == expected_status
    assert result.camera.rotation_error_degrees == pytest.approx(0.0)
    assert result.camera.position_error_scene_ratio == pytest.approx(position_offset)
    if expected_status == "rejected":
        assert result.reason == "target_view_camera_position_exceeded"


def test_verifier_aligns_vggt_scale_and_origin_before_position_gate(
    tmp_path: Path,
) -> None:
    """A changed VGGT similarity frame must not create a false position error."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    scene = _frozen_scene()
    candidate = _candidate(store)
    generation = asyncio.run(_generate(store, candidate))
    reconstruction = _joint_reconstruction(0.0)
    shifted_points = np.asarray(reconstruction.world_points).copy() * 2.0
    shifted_points[..., 0] += 3.0
    shifted_points[..., 1] -= 4.0
    extrinsics = np.asarray(reconstruction.extrinsic).copy()
    extrinsics[0, :3, 3] = (-3.0, 4.0, 0.0)
    extrinsics[1, :3, 3] = (-3.1, 4.0, 0.0)
    reconstructor = _Reconstructor(
        _Reconstruction(
            world_points=shifted_points,
            world_points_conf=reconstruction.world_points_conf,
            extrinsic=extrinsics,
            intrinsic=reconstruction.intrinsic,
            image_tensor=reconstruction.image_tensor,
            depth=reconstruction.depth,
            depth_conf=reconstruction.depth_conf,
            transform_info=reconstruction.transform_info,
        )
    )
    result = verifier_verify(store, reconstructor, scene, candidate, generation)
    assert result.status == "accepted"
    assert result.camera.position_error_scene_ratio == pytest.approx(0.05)
    assert result.camera.diagnostics["position_alignment_scale"] == pytest.approx(0.5)


def verifier_verify(
    store: LocalArtifactStore,
    reconstructor: _Reconstructor,
    scene: FrozenTargetViewScene,
    candidate: PreparedTargetViewCandidate,
    generation: TargetViewGenerationResult,
) -> object:
    """Invoke one verifier with a controlled synthetic reconstruction."""

    verifier = DenseReconstructionTargetViewVerifier(
        reconstructor=reconstructor,
        artifact_store=store,
    )
    return asyncio.run(verifier.verify(_record(), scene, candidate, generation))


def test_verifier_marks_unlocalizable_camera_unsupported(tmp_path: Path) -> None:
    """Treat a singular estimated camera as unsupported instead of passing it."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    scene = _frozen_scene()
    candidate = _candidate(store)
    generation = asyncio.run(_generate(store, candidate))
    reconstruction = _joint_reconstruction(0.0)
    extrinsic = np.asarray(reconstruction.extrinsic).copy()
    extrinsic[1] = 0.0
    reconstructor = _Reconstructor(
        _Reconstruction(
            world_points=reconstruction.world_points,
            world_points_conf=reconstruction.world_points_conf,
            extrinsic=extrinsic,
            intrinsic=reconstruction.intrinsic,
            image_tensor=reconstruction.image_tensor,
            depth=reconstruction.depth,
            depth_conf=reconstruction.depth_conf,
            transform_info=reconstruction.transform_info,
        )
    )
    verifier = DenseReconstructionTargetViewVerifier(
        reconstructor=reconstructor,
        artifact_store=store,
    )

    result = asyncio.run(verifier.verify(_record(), scene, candidate, generation))

    assert result.status == "unsupported"
    assert not result.passed
    assert result.camera.status == "unsupported"
    assert result.camera.passed is None
    assert result.camera.rotation_error_degrees is None
    assert result.reason == "target_view_camera_localization_unavailable"


def test_verifier_build_config_has_no_confidence_gate_or_secret(
    tmp_path: Path,
) -> None:
    """Expose both camera-pose thresholds and credential-free identity."""

    verifier = DenseReconstructionTargetViewVerifier(
        reconstructor=_Reconstructor(_joint_reconstruction(0.0)),
        artifact_store=LocalArtifactStore(tmp_path / "private-root"),
    )

    payload = verifier.build_config()
    encoded = json.dumps(payload, sort_keys=True)

    assert payload["config"] == {
        "camera_full_rotation_threshold_degrees": 30.0,
        "camera_position_threshold_scene_ratio": 0.1,
    }
    assert payload["hard_gate"] == (
        "full_rotation_error_degrees <= threshold and "
        "position_error_scene_ratio < position_threshold_scene_ratio"
    )
    assert payload["confidence_policy"] == "record_diagnostic_without_gate"
    assert "confidence_gate_enabled" not in encoded
    assert str(tmp_path) not in encoded


async def _generate(
    store: LocalArtifactStore,
    candidate: PreparedTargetViewCandidate,
) -> TargetViewGenerationResult:
    """Build a complete local-video generation result for verifier isolation."""

    scope = store.scoped("sample")
    return TargetViewGenerationResult(
        candidate_id=candidate.candidate_id,
        attempt_index=1,
        requested_camera=candidate.camera,
        prompt_version="test-v1",
        prompt_sha256="1" * 64,
        provider_identity={"provider": "fake-worldstereo"},
        generated_image=scope.put_pil_image(
            "generated-target-view",
            Image.new("RGB", (20, 10), (100, 110, 120)),
        ),
        worldstereo_video_artifact=scope.put_bytes(
            "generated-video",
            b"generated",
            artifact_type="video/mp4",
            suffix=".mp4",
        ),
        qwen_generated_raw_artifact=None,
        source_observable_mask_artifact=scope.put_pil_image(
            "source-observable-mask",
            Image.new("L", (20, 10), 255),
        ),
        source_support_field_artifact=scope.put_bytes(
            "source-support-field",
            b"support",
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "target-view-source-support+npz"
            ),
            suffix=".npz",
        ),
        manifest_artifact=scope.put_json("generation-manifest", {}),
    )


def _candidate(store: LocalArtifactStore) -> PreparedTargetViewCandidate:
    """Persist the minimum passed candidate required by generation."""

    scope = store.scoped("sample")
    image = Image.new("RGB", (20, 10), (100, 110, 120))
    artifacts = {
        "resolved_camera": scope.put_json("candidate-camera", {"camera": "test"}),
        "depth_guide": scope.put_pil_image("candidate-depth", image),
        "point_guide_raw": scope.put_pil_image("candidate-point-raw", image),
        "point_guide_cleaned": scope.put_pil_image(
            "candidate-point-cleaned",
            image,
        ),
        "point_guide": scope.put_pil_image("candidate-point", image),
        "lab_cleanup_mask": scope.put_pil_image(
            "candidate-lab-mask",
            Image.new("L", (20, 10), 0),
        ),
        "object_visibility": scope.put_json(
            "candidate-object-visibility",
            {"objects": []},
        ),
        "candidate_manifest": scope.put_json(
            "candidate-manifest",
            {"candidate_id": "candidate-0001"},
        ),
    }
    return PreparedTargetViewCandidate(
        camera=_resolved_camera(),
        precheck=TargetViewCandidatePrecheck(
            candidate_id="candidate-0001",
            status="passed",
            reason="ok",
            blank_region_ratio=0.5,
            blank_region_threshold=0.9,
            white_threshold=250,
        ),
        object_visibility=(),
        artifacts=artifacts,
    )


def _resolved_camera() -> TargetViewResolvedCamera:
    """Return a target camera whose requested camera-to-world rotation is identity."""

    focal = 20.0 / (2.0 * math.tan(math.radians(90.0) * 0.5))
    return TargetViewResolvedCamera(
        candidate_id="candidate-0001",
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        planner_pose=TargetViewCameraPose(
            coordinate_frame_id="frame-001",
            position=(0.0, 0.0, 0.0),
            forward=(0.0, 0.0, 1.0),
        ),
        position_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        up_hint_world=(0.0, -1.0, 0.0),
        intrinsic=((focal, 0.0, 9.5), (0.0, focal, 4.5), (0.0, 0.0, 1.0)),
        image_width=20,
        image_height=10,
        fov_degrees=90.0,
    )


def _frozen_scene() -> FrozenTargetViewScene:
    """Return one source-only frozen scene with an identity camera."""

    source_payload = _png_bytes((100, 110, 120))
    scene_image = TargetViewSceneImage(
        image_id="source-001",
        media_id="media-001",
        kind="source",
        reconstruction_view_index=0,
        payload=source_payload,
        payload_sha256=hashlib.sha256(source_payload).hexdigest(),
    )
    selection = TargetViewKeyObjectSelection(
        objects=(),
        image_ids=("source-001",),
        prompt_version="test-v1",
        prompt_sha256="1" * 64,
        response={"objects": []},
    )
    reconstruction = _reference_reconstruction()
    points = np.asarray(reconstruction.world_points).reshape(-1, 3)
    return FrozenTargetViewScene(
        evidence=_scene_evidence(),
        key_object_selection=selection,
        scene_images=(scene_image,),
        reconstruction=reconstruction,
        scene_points=points,
        scene_colors=np.full(points.shape, 128, dtype=np.uint8),
        scene_confidence=np.ones(points.shape[0], dtype=np.float32),
    )


def _scene_evidence() -> TargetViewSceneEvidence:
    """Build frozen evidence matching the identity reference reconstruction."""

    artifact = _artifact("evidence", "application/json")
    frame = TargetViewCoordinateFrame(
        frame_id="frame-001",
        reconstruction_id="reconstruction-001",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=1.0,
    )
    source_camera = TargetViewCameraEvidence(
        camera_id="camera-001",
        source_image_id="source-001",
        source_view_index=0,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        x_right_world=(1.0, 0.0, 0.0),
        y_down_world=(0.0, 1.0, 0.0),
        intrinsic=((1.0, 0.0, 0.5), (0.0, 1.0, 0.5), (0.0, 0.0, 1.0)),
        planner_position=(0.0, 0.0, 0.0),
        planner_forward=(0.0, 0.0, 1.0),
        planner_y_down=(0.0, 1.0, 0.0),
        world_confidence_mean=1.0,
        world_confidence_p95=1.0,
    )
    return TargetViewSceneEvidence(
        reconstruction_id="reconstruction-001",
        reconstruction_artifact=artifact,
        key_objects_artifact=artifact,
        coordinate_frame_artifact=artifact,
        object_anchors_artifact=artifact,
        camera_packet_artifact=artifact,
        coordinate_frame=frame,
        planner_bounds=TargetViewPlannerBounds(
            coordinate_frame_id="frame-001",
            minimum=(-1.0, -1.0, -1.0),
            maximum=(1.0, 1.0, 1.0),
        ),
        filtered_point_count=4,
        filtered_confidence_summary={},
        source_image_ids=("source-001",),
        accepted_bev_helper_ids=(),
        cameras=(source_camera,),
        object_anchors=(),
        global_views=(
            TargetViewGlobalView(
                view_id="global-view-001",
                source_image_ids=("source-001",),
                reconstruction_id="reconstruction-001",
                center_world=(0.0, 0.0, 0.0),
                forward_world=(0.0, 0.0, 1.0),
                y_down_world=(0.0, 1.0, 0.0),
                artifact=_artifact("global-view", "image/png"),
                rendering={},
            ),
        ),
    )


def _reference_reconstruction() -> _Reconstruction:
    """Return the one-view frozen reference reconstruction."""

    return _reconstruction_from_extrinsics(np.eye(4, dtype=np.float32)[None, ...])


def _joint_reconstruction(rotation_degrees: float) -> _Reconstruction:
    """Return source plus generated cameras with controlled Y-axis rotation."""

    angle = math.radians(rotation_degrees)
    camera_to_world = np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle), 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    extrinsics = np.stack(
        (
            np.eye(4, dtype=np.float32),
            np.linalg.inv(camera_to_world).astype(np.float32),
        )
    )
    reconstruction = _reconstruction_from_extrinsics(extrinsics)
    image_tensor = np.asarray(reconstruction.image_tensor).copy()
    generated_colors = np.array(
        [
            [[0, 0, 0], [255, 255, 255]],
            [[80, 90, 100], [120, 130, 140]],
        ],
        dtype=np.float32,
    )
    image_tensor[1] = np.transpose(generated_colors / 255.0, (2, 0, 1))
    return _Reconstruction(
        world_points=reconstruction.world_points,
        world_points_conf=reconstruction.world_points_conf,
        extrinsic=reconstruction.extrinsic,
        intrinsic=reconstruction.intrinsic,
        image_tensor=image_tensor,
        depth=reconstruction.depth,
        depth_conf=reconstruction.depth_conf,
        transform_info=reconstruction.transform_info,
    )


def _reconstruction_from_extrinsics(extrinsics: np.ndarray) -> _Reconstruction:
    """Fill all required reconstruction arrays around camera extrinsics."""

    num_views = int(extrinsics.shape[0])
    points = np.zeros((num_views, 2, 2, 3), dtype=np.float32)
    points[..., 0] = np.array([[0.0, 1.0], [0.0, 1.0]])
    points[..., 1] = np.array([[0.0, 0.0], [1.0, 1.0]])
    points[..., 2] = 1.0
    confidence = np.ones((num_views, 2, 2), dtype=np.float32)
    return _Reconstruction(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=extrinsics,
        intrinsic=np.repeat(
            np.eye(3, dtype=np.float32)[None, ...],
            num_views,
            axis=0,
        ),
        image_tensor=np.full((num_views, 3, 2, 2), 0.5, dtype=np.float32),
        depth=np.ones((num_views, 2, 2, 1), dtype=np.float32),
        depth_conf=np.ones((num_views, 2, 2, 1), dtype=np.float32),
        transform_info=tuple({} for _ in range(num_views)),
    )


def _record() -> ProcessedRecord:
    """Return one record identity used by generation and verification artifacts."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest() -> SpatialInterleaveManifest:
    """Return the answer-bearing manifest whose answer remains provider-hidden."""

    return SpatialInterleaveManifest(
        question="Which side is visible?",
        answer="secret",
        images=(
            SpatialInterleaveImage(image_id="source-001", media_id="media-001"),
            SpatialInterleaveImage(image_id="source-002", media_id="media-002"),
        ),
    )


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    """Encode one tiny RGB source payload."""

    buffer = BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _artifact(name: str, artifact_type: str) -> ArtifactRef:
    """Return a portable synthetic upstream artifact."""

    return ArtifactRef(
        artifact_id=name,
        artifact_type=artifact_type,
        uri=f"upstream/{name}",
        sha256="0" * 64,
    )
