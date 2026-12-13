"""Tests for the SAM2 plus Orient Anything planning inspector."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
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
from data.target_view.contracts.planner import InspectTargetViewObjectOrientation
from data.target_view.engine.orientation import SAM2OrientAnythingInspector
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from provider.orient_anything import OrientAnythingEstimator
from provider.sam2 import SAM2BoxSegmenter, SAM2Config


class _MaskPredictor:
    """Return one centered non-empty mask for a synthetic source image."""

    def set_image(self, image: Image.Image) -> None:
        """Retain source dimensions for the following prediction."""

        self.image_size = image.size

    def predict(self, **kwargs: object) -> tuple[np.ndarray, np.ndarray, None]:
        """Return a deterministic high-confidence binary mask."""

        del kwargs
        width, height = self.image_size
        mask = np.zeros((height, width), dtype=bool)
        mask[2 : height - 2, 3 : width - 3] = True
        return np.asarray([mask]), np.asarray([0.93], dtype=np.float32), None


@dataclass(frozen=True)
class _Reconstruction:
    """Minimal frozen reconstruction with one identity source camera."""

    extrinsic: object
    world_points: object = None
    world_points_conf: object = None
    intrinsic: object = None
    image_tensor: object = None
    depth: object = None
    depth_conf: object = None
    transform_info: object = None


def test_inspector_persists_isolation_and_converts_axes(tmp_path: Path) -> None:
    """Run the complete lightweight adapter without loading either real model."""

    record, scene = _record_and_scene()
    inspector = SAM2OrientAnythingInspector(
        segmenter=SAM2BoxSegmenter(
            SAM2Config(device="cpu"),
            predictor=_MaskPredictor(),
        ),
        orientation_estimator=OrientAnythingEstimator(
            predictor=lambda _crop, _isolated: [0.0, 0.0, 0.0, 0.8]
        ),
        artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
    )
    query = InspectTargetViewObjectOrientation(
        object_name="chair",
        image_id="source-01",
        bbox_xyxy=(200, 200, 800, 800),
    )

    result = asyncio.run(
        inspector.inspect(
            record,
            SpatialInterleaveManifest.from_record(record),
            scene,
            query,
        )
    )

    assert result.status == "complete"
    assert result.estimate is not None
    assert result.estimate.axes_source_camera.x_right == (-1.0, 0.0, 0.0)
    assert result.estimate.axes_source_camera.y_down == (0.0, 1.0, 0.0)
    assert result.estimate.axes_source_camera.z_front_back == (0.0, 0.0, -1.0)
    assert result.estimate.axes_world.x_right == (-1.0, 0.0, 0.0)
    assert result.estimate.axes_planner.x_right == (-1.0, 0.0, 0.0)
    assert result.estimate.segmentation["mask_area"] > 0
    assert len(result.planner_image_artifacts) == 2
    assert all(
        (tmp_path / artifact.uri).is_file()
        for artifact in result.planner_image_artifacts
    )
    assert inspector.build_config()["front_back_sign_resolved"] is False


def test_inspector_accepts_unlisted_object_bbox_in_helper_image(
    tmp_path: Path,
) -> None:
    """Inspect any named helper-image region without requiring a key-object anchor."""

    record, source_scene = _record_and_scene()
    scene = _scene_with_helper(source_scene)
    inspector = SAM2OrientAnythingInspector(
        segmenter=SAM2BoxSegmenter(
            SAM2Config(device="cpu"),
            predictor=_MaskPredictor(),
        ),
        orientation_estimator=OrientAnythingEstimator(
            predictor=lambda _crop, _isolated: [0.0, 0.0, 0.0, 0.8]
        ),
        artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
    )
    query = InspectTargetViewObjectOrientation(
        object_name="unlisted_cabinet",
        image_id="fusion-0001",
        bbox_xyxy=(100, 150, 700, 850),
    )

    result = asyncio.run(
        inspector.inspect(
            record,
            SpatialInterleaveManifest.from_record(record),
            scene,
            query,
        )
    )

    assert result.status == "complete"
    assert result.query.object_name == "unlisted_cabinet"
    assert result.query.image_id == "fusion-0001"
    assert result.source_camera_id == "target-scene-camera-03"
    assert result.estimate is not None
    np.testing.assert_allclose(
        result.estimate.axes_world.x_right,
        (0.0, 1.0, 0.0),
        atol=1e-7,
    )
    assert result.to_dict()["schema_version"] == "target_view/object_orientation/v2"


def _scene_with_helper(scene: FrozenTargetViewScene) -> FrozenTargetViewScene:
    """Append one accepted helper as the third frozen reconstruction view."""

    helper_bytes = _png_bytes(Image.new("RGB", (12, 10), color=(120, 160, 200)))
    helper_artifact = ArtifactRef(
        artifact_id="fusion-0001",
        artifact_type="image/png",
        uri="artifacts/fusion-0001.png",
        sha256=hashlib.sha256(helper_bytes).hexdigest(),
    )
    helper_image = TargetViewSceneImage(
        image_id="fusion-0001",
        media_id="combine_bev_helper_fusion-0001",
        kind="accepted_bev_helper",
        reconstruction_view_index=2,
        payload=helper_bytes,
        payload_sha256=helper_artifact.sha256,
        covered_source_image_ids=("source-01", "source-02"),
        upstream_artifact=helper_artifact,
    )
    helper_extrinsic = np.eye(4, dtype=np.float32)
    helper_extrinsic[:3, :3] = np.asarray(
        ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float32,
    )
    return FrozenTargetViewScene(
        evidence=replace(
            scene.evidence,
            accepted_bev_helper_ids=(helper_image.image_id,),
        ),
        key_object_selection=replace(
            scene.key_object_selection,
            image_ids=(*scene.key_object_selection.image_ids, helper_image.image_id),
        ),
        scene_images=(*scene.scene_images, helper_image),
        reconstruction=replace(
            scene.reconstruction,
            extrinsic=np.asarray(
                [np.eye(4), np.eye(4), helper_extrinsic],
                dtype=np.float32,
            ),
        ),
        scene_points=scene.scene_points,
        scene_colors=scene.scene_colors,
        scene_confidence=scene.scene_confidence,
        reconstruction_bundle_artifact=scene.reconstruction_bundle_artifact,
    )


def _record_and_scene() -> tuple[ProcessedRecord, FrozenTargetViewScene]:
    """Build one source-only record and frozen identity-coordinate scene."""

    image_bytes = _png_bytes(Image.new("RGB", (12, 10), color=(80, 120, 160)))
    second_image_bytes = _png_bytes(Image.new("RGB", (12, 10), color=(100, 140, 180)))
    record = ProcessedRecord(
        subset="mmsi",
        split="test",
        id="orientation-sample",
        media=(
            MediaInput("source-media", "png", "image/png", image_bytes),
            MediaInput(
                "source-media-02",
                "png",
                "image/png",
                second_image_bytes,
            ),
        ),
        items=(
            RecordItem(
                "image",
                "user",
                media_id="source-media",
                media_role="understanding",
            ),
            RecordItem(
                "image",
                "user",
                media_id="source-media-02",
                media_role="understanding",
            ),
            RecordItem("text", "user", text="Which way is the chair facing?"),
        ),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Which way is the chair facing?",
                "answer": "left",
                "options": {},
                "images": [
                    {"image_id": "source-01", "media_id": "source-media"},
                    {
                        "image_id": "source-02",
                        "media_id": "source-media-02",
                    },
                ],
                "metadata": {"benchmark": "mmsi"},
            }
        },
    )
    frame = TargetViewCoordinateFrame(
        frame_id="planner-frame",
        reconstruction_id="reconstruction-01",
        origin_world=(0.0, 0.0, 0.0),
        x_axis_world=(1.0, 0.0, 0.0),
        y_down_axis_world=(0.0, 1.0, 0.0),
        z_axis_world=(0.0, 0.0, 1.0),
        scene_scale=2.0,
    )
    key_object = TargetViewKeyObject(
        object_id="chair-01",
        object_name="chair",
        image_id="source-01",
        point_xy=(500, 500),
    )
    anchor = TargetViewObjectAnchor(
        key_object=key_object,
        status="complete",
        source_view_index=0,
        reconstruction_id=frame.reconstruction_id,
        coordinate_frame_id=frame.frame_id,
        marker_color_rgb=(255, 0, 0),
        world_point=(0.0, 0.0, 1.0),
        planner_position=(0.0, 0.0, 0.5),
        world_confidence=2.0,
    )
    camera = TargetViewCameraEvidence(
        camera_id="source-camera-01",
        source_image_id="source-01",
        source_view_index=0,
        reconstruction_id=frame.reconstruction_id,
        coordinate_frame_id=frame.frame_id,
        center_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        x_right_world=(1.0, 0.0, 0.0),
        y_down_world=(0.0, 1.0, 0.0),
        intrinsic=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        planner_position=(0.0, 0.0, 0.0),
        planner_forward=(0.0, 0.0, 1.0),
        planner_y_down=(0.0, 1.0, 0.0),
        world_confidence_mean=2.0,
        world_confidence_p95=2.0,
    )
    second_camera = replace(
        camera,
        camera_id="source-camera-02",
        source_image_id="source-02",
        source_view_index=1,
        center_world=(0.1, 0.0, 0.0),
        planner_position=(0.05, 0.0, 0.0),
    )
    evidence = TargetViewSceneEvidence(
        reconstruction_id=frame.reconstruction_id,
        reconstruction_artifact=_artifact("reconstruction"),
        key_objects_artifact=_artifact("key-objects"),
        coordinate_frame_artifact=_artifact("coordinate-frame"),
        object_anchors_artifact=_artifact("object-anchors"),
        camera_packet_artifact=_artifact("camera-packet"),
        coordinate_frame=frame,
        planner_bounds=TargetViewPlannerBounds(
            coordinate_frame_id=frame.frame_id,
            minimum=(-1.0, -1.0, -1.0),
            maximum=(1.0, 1.0, 1.0),
        ),
        filtered_point_count=1,
        filtered_confidence_summary={"mean": 2.0},
        source_image_ids=("source-01", "source-02"),
        accepted_bev_helper_ids=(),
        cameras=(camera, second_camera),
        object_anchors=(anchor,),
        global_views=(
            TargetViewGlobalView(
                view_id="global-view-01",
                source_image_ids=("source-01", "source-02"),
                reconstruction_id=frame.reconstruction_id,
                center_world=(0.0, 0.0, -1.0),
                forward_world=(0.0, 0.0, 1.0),
                y_down_world=(0.0, 1.0, 0.0),
                artifact=_artifact("global-view", "image/png"),
                rendering={"elev": -70.0, "azim": -90.0},
            ),
        ),
    )
    selection = TargetViewKeyObjectSelection(
        objects=(key_object,),
        image_ids=("source-01", "source-02"),
        prompt_version="fake-v1",
        prompt_sha256="1" * 64,
        response={"objects": []},
    )
    scene_images = (
        TargetViewSceneImage(
            image_id="source-01",
            media_id="source-media",
            kind="source",
            reconstruction_view_index=0,
            payload=image_bytes,
            payload_sha256=hashlib.sha256(image_bytes).hexdigest(),
        ),
        TargetViewSceneImage(
            image_id="source-02",
            media_id="source-media-02",
            kind="source",
            reconstruction_view_index=1,
            payload=second_image_bytes,
            payload_sha256=hashlib.sha256(second_image_bytes).hexdigest(),
        ),
    )
    scene = FrozenTargetViewScene(
        evidence=evidence,
        key_object_selection=selection,
        scene_images=scene_images,
        reconstruction=_Reconstruction(
            extrinsic=np.asarray([np.eye(4), np.eye(4)], dtype=np.float32)
        ),
        scene_points=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
        scene_colors=np.asarray([[80, 120, 160]], dtype=np.uint8),
        scene_confidence=np.asarray([2.0], dtype=np.float32),
    )
    return record, scene


def _artifact(
    artifact_id: str,
    artifact_type: str = "application/json",
) -> ArtifactRef:
    """Build one valid portable synthetic artifact reference."""

    suffix = "png" if artifact_type == "image/png" else "json"
    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        uri=f"artifacts/{artifact_id}.{suffix}",
        sha256=hashlib.sha256(artifact_id.encode("utf-8")).hexdigest(),
    )


def _png_bytes(image: Image.Image) -> bytes:
    """Encode one synthetic image without filesystem I/O."""

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
