"""Integration tests for target-view candidate evidence preparation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from data.pipeline.record import ProcessedRecord, RecordItem
from data.target_view.contracts.config import (
    TargetViewCandidateConfig,
    TargetViewLabCleanupConfig,
)
from data.target_view.contracts.evidence import (
    TargetViewCameraEvidence,
    TargetViewCoordinateFrame,
    TargetViewGlobalView,
    TargetViewObjectAnchor,
    TargetViewPlannerBounds,
    TargetViewSceneEvidence,
)
from data.target_view.contracts.key_objects import (
    TargetViewKeyObject,
    TargetViewKeyObjectSelection,
)
from data.target_view.contracts.planner import (
    SelectTargetViewCameraPose,
    TargetViewCameraPose,
)
from data.target_view.engine.candidate_preparation import (
    TargetViewCandidatePreparer,
)
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


@dataclass(frozen=True)
class _Reconstruction:
    """Minimal dense reconstruction for the preparation boundary."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: object


def test_preparer_persists_point_guide_candidate(
    tmp_path: Path,
) -> None:
    """Compose Stage7 evidence while preserving the frozen source reconstruction."""

    scene = _frozen_scene()
    world_points_before = np.asarray(scene.reconstruction.world_points).copy()
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    preparer = TargetViewCandidatePreparer(
        artifact_store=store,
        candidate_config=TargetViewCandidateConfig(
            image_width=20,
            image_height=10,
            fov_degrees=90.0,
            point_radius=0,
            confidence_percentile=0.0,
            blank_ratio_threshold=1.0,
            near_camera_cone_enabled=False,
            lab_cleanup=TargetViewLabCleanupConfig(enabled=False),
        ),
    )

    candidate = preparer.prepare(
        _record(),
        scene,
        SelectTargetViewCameraPose(
            pose=TargetViewCameraPose(
                coordinate_frame_id="frame-001",
                position=(0.0, 0.0, 0.0),
                forward=(0.0, 0.0, 1.0),
            ),
            reason_summary="Look toward the reconstructed object.",
        ),
        candidate_id="candidate-0001",
    )

    assert candidate.precheck.status == "passed"
    assert candidate.object_visibility[0].status == "visible"
    assert set(candidate.artifacts) == {
        "candidate_manifest",
        "depth_guide",
        "lab_cleanup_mask",
        "object_visibility",
        "point_guide",
        "point_guide_cleaned",
        "point_guide_raw",
        "resolved_camera",
    }
    assert all(store.path_for(item).is_file() for item in candidate.artifacts.values())
    assert all(
        not Path(item.uri).is_absolute() for item in candidate.artifacts.values()
    )
    depth_guide = Image.open(store.path_for(candidate.artifacts["depth_guide"]))
    assert depth_guide.mode == "RGB"
    assert depth_guide.size == (20, 10)
    np.testing.assert_array_equal(
        np.asarray(scene.reconstruction.world_points),
        world_points_before,
    )

    manifest = json.loads(
        store.path_for(candidate.artifacts["candidate_manifest"]).read_text(
            encoding="utf-8"
        )
    )
    assert manifest["status"] == "precheck_passed"
    assert manifest["dependencies"]["source_image_ids"] == ["source-001"]
    assert manifest["dependencies"]["accepted_bev_helper_ids"] == []
    assert "helper_region" not in manifest
    assert "helper_warp" not in manifest
    assert "helper_projection" not in manifest
    assert manifest["precheck"]["metrics"]["comparison"] == (
        "blank_region_ratio > blank_region_threshold"
    )
    assert manifest["object_visibility"][0]["visibility"]["status"] == "visible"


def test_preparer_build_config_contains_all_algorithm_parameters(
    tmp_path: Path,
) -> None:
    """Keep candidate preparation thresholds and execution order in build identity."""

    preparer = TargetViewCandidatePreparer(
        artifact_store=LocalArtifactStore(tmp_path / "private-root")
    )

    payload = preparer.build_config()
    encoded = json.dumps(payload, sort_keys=True)

    assert payload["candidate"]["fov_degrees"] == 90.0
    assert "helper_region" not in payload["candidate"]
    assert "helper_projection" not in payload
    assert "helper_warp" not in payload
    assert payload["final_verifier_claim"] is False
    assert str(tmp_path) not in encoded


def test_preparer_does_not_create_helper_region_artifacts(
    tmp_path: Path,
) -> None:
    """Use BEV helpers for reconstruction without rendering them for Seedream."""

    scene = _frozen_scene(include_helper=True)
    store = LocalArtifactStore(tmp_path / "artifacts")
    preparer = TargetViewCandidatePreparer(
        artifact_store=store,
        candidate_config=TargetViewCandidateConfig(
            image_width=20,
            image_height=10,
            fov_degrees=90.0,
            point_radius=0,
            confidence_percentile=0.0,
            blank_ratio_threshold=1.0,
            near_camera_cone_enabled=False,
            lab_cleanup=TargetViewLabCleanupConfig(enabled=False),
        ),
    )

    candidate = preparer.prepare(
        _record(),
        scene,
        SelectTargetViewCameraPose(
            pose=TargetViewCameraPose(
                coordinate_frame_id="frame-001",
                position=(0.0, 0.0, 0.0),
                forward=(0.0, 0.0, 1.0),
            ),
            reason_summary="Look toward reconstructed scene evidence.",
        ),
        candidate_id="target-view-candidate-0001",
    )

    manifest = json.loads(
        store.path_for(candidate.artifacts["candidate_manifest"]).read_text(
            encoding="utf-8"
        )
    )
    assert manifest["dependencies"]["accepted_bev_helper_ids"] == ["fusion-0001"]
    assert "helper_region" not in manifest
    assert not any(name.startswith("helper_region") for name in candidate.artifacts)


def _record() -> ProcessedRecord:
    """Return the canonical record identity used for artifact scoping."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="Where is the chair?"),),
        metadata={},
    )


def _frozen_scene(*, include_helper: bool = False) -> FrozenTargetViewScene:
    """Build one valid immutable scene around a compact synthetic point map."""

    points = np.array(
        [
            [
                [(-0.2, -0.1, 1.0), (0.2, -0.1, 1.0)],
                [(-0.2, 0.1, 1.0), (0.2, 0.1, 1.0)],
            ]
        ],
        dtype=np.float32,
    )
    view_count = 2 if include_helper else 1
    points = np.repeat(points, view_count, axis=0)
    confidence = np.ones((view_count, 2, 2), dtype=np.float32)
    image_tensor = np.full((view_count, 3, 2, 2), 0.5, dtype=np.float32)
    extrinsic = np.repeat(np.eye(4, dtype=np.float32)[None, ...], view_count, axis=0)
    intrinsic = np.repeat(
        np.array(
            [[[4.0, 0.0, 0.5], [0.0, 4.0, 0.5], [0.0, 0.0, 1.0]]],
            dtype=np.float32,
        ),
        view_count,
        axis=0,
    )
    transform_info: list[dict[str, object]] = [
        {
            "original_shape": (2, 2),
            "preprocessed_shape": (2, 2),
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        }
    ]
    if include_helper:
        extrinsic[1] = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        intrinsic[1] = np.array(
            [[80.0, 0.0, 49.5], [0.0, 80.0, 39.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        transform_info.append(
            {
                "original_shape": (100, 80),
                "preprocessed_shape": (100, 80),
                "crop_box": None,
                "pad_box": None,
                "multi_image_padding": None,
            }
        )
    reconstruction = _Reconstruction(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=extrinsic,
        intrinsic=intrinsic,
        image_tensor=image_tensor,
        depth=np.ones((view_count, 2, 2, 1), dtype=np.float32),
        depth_conf=np.ones((view_count, 2, 2, 1), dtype=np.float32),
        transform_info=tuple(transform_info),
    )
    image_payload = _png_bytes()
    scene_image = TargetViewSceneImage(
        image_id="source-001",
        media_id="media-001",
        kind="source",
        reconstruction_view_index=0,
        payload=image_payload,
        payload_sha256=hashlib.sha256(image_payload).hexdigest(),
    )
    key_object = TargetViewKeyObject(
        object_id="chair-01",
        object_name="chair",
        image_id="source-001",
        point_xy=(500, 500),
    )
    scene_images = [scene_image]
    if include_helper:
        helper_payload = _png_bytes(size=(100, 80), color=(20, 80, 140))
        helper_artifact = ArtifactRef(
            artifact_id="fusion-0001",
            artifact_type="image/png",
            uri="upstream/fusion-0001.png",
            sha256=hashlib.sha256(helper_payload).hexdigest(),
        )
        scene_images.append(
            TargetViewSceneImage(
                image_id="fusion-0001",
                media_id="combine_bev_helper_fusion-0001",
                kind="accepted_bev_helper",
                reconstruction_view_index=1,
                payload=helper_payload,
                payload_sha256=helper_artifact.sha256,
                covered_source_image_ids=("source-001",),
                upstream_artifact=helper_artifact,
            )
        )
    selection = TargetViewKeyObjectSelection(
        objects=(key_object,),
        image_ids=tuple(image.image_id for image in scene_images),
        prompt_version="test-v1",
        prompt_sha256="1" * 64,
        response={"objects": []},
    )
    evidence = _scene_evidence(
        key_object,
        helper_ids=("fusion-0001",) if include_helper else (),
    )
    return FrozenTargetViewScene(
        evidence=evidence,
        key_object_selection=selection,
        scene_images=tuple(scene_images),
        reconstruction=reconstruction,
        scene_points=points.reshape(-1, 3),
        scene_colors=np.full((points.size // 3, 3), 128, dtype=np.uint8),
        scene_confidence=confidence.reshape(-1),
    )


def _scene_evidence(
    key_object: TargetViewKeyObject,
    *,
    helper_ids: tuple[str, ...] = (),
) -> TargetViewSceneEvidence:
    """Return contracts aligned with the synthetic reconstruction."""

    frame = TargetViewCoordinateFrame(
        frame_id="frame-001",
        reconstruction_id="reconstruction-001",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=1.0,
    )
    artifact = _artifact("evidence", "application/json")
    camera = TargetViewCameraEvidence(
        camera_id="camera-001",
        source_image_id="source-001",
        source_view_index=0,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        x_right_world=(1.0, 0.0, 0.0),
        y_down_world=(0.0, 1.0, 0.0),
        intrinsic=((4.0, 0.0, 0.5), (0.0, 4.0, 0.5), (0.0, 0.0, 1.0)),
        planner_position=(0.0, 0.0, 0.0),
        planner_forward=(0.0, 0.0, 1.0),
        planner_y_down=(0.0, 1.0, 0.0),
        world_confidence_mean=1.0,
        world_confidence_p95=1.0,
    )
    anchor = TargetViewObjectAnchor(
        key_object=key_object,
        status="complete",
        source_view_index=0,
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        marker_color_rgb=(230, 25, 75),
        world_point=(-0.2, -0.1, 1.0),
        planner_position=(-0.2, -0.1, 1.0),
        world_confidence=1.0,
    )
    global_view = TargetViewGlobalView(
        view_id="global-view-001",
        source_image_ids=("source-001",),
        reconstruction_id="reconstruction-001",
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        y_down_world=(0.0, 1.0, 0.0),
        artifact=_artifact("global-view", "image/png"),
        rendering={},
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
        accepted_bev_helper_ids=helper_ids,
        cameras=(camera,),
        object_anchors=(anchor,),
        global_views=(global_view,),
    )


def _png_bytes(
    *,
    size: tuple[int, int] = (2, 2),
    color: tuple[int, int, int] = (128, 128, 128),
) -> bytes:
    """Return one tiny source image payload."""

    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


def _artifact(name: str, artifact_type: str) -> ArtifactRef:
    """Return one portable synthetic artifact reference."""

    return ArtifactRef(
        artifact_id=name,
        artifact_type=artifact_type,
        uri=f"upstream/{name}",
        sha256="0" * 64,
    )
