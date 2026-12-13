"""Fake-provider tests for frozen target-view scene evidence assembly."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SOURCE_MANIFEST_SCHEMA,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.config import TargetViewSceneEvidenceConfig
from data.target_view.contracts.key_objects import (
    TargetViewKeyObject,
    TargetViewKeyObjectSelection,
)
from data.target_view.engine.reconstruction import (
    extract_target_view_scene_points,
    target_view_pointcloud_view_indices,
)
from data.target_view.engine.scene_inputs import TargetViewSceneImage
from data.target_view.engine.scene_evidence import TargetViewSceneEvidencePreparer
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


@dataclass(frozen=True)
class _Reconstruction:
    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: object


class _Selector:
    name = "fake_target_key_objects"
    version = "v1"

    def __init__(self) -> None:
        self.calls = 0

    def build_config(self) -> dict[str, object]:
        return {"response": "deterministic"}

    async def select(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene_images: tuple[TargetViewSceneImage, ...],
    ) -> TargetViewKeyObjectSelection:
        del record
        self.calls += 1
        key_object = TargetViewKeyObject(
            object_id="chair-01",
            object_name="chair",
            image_id=scene_images[-1].image_id,
            point_xy=(0, 0),
        )
        return TargetViewKeyObjectSelection(
            objects=(key_object,),
            image_ids=tuple(image.image_id for image in scene_images),
            prompt_version="fake-v1",
            prompt_sha256="1" * 64,
            response={"objects": []},
        )


class _Reconstructor:
    name = "fake_vggt"
    version = "v1"

    def __init__(self) -> None:
        self.calls: list[tuple[Path | bytes, ...]] = []

    def build_config(self) -> dict[str, object]:
        return {"model": "synthetic-arrays"}

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> _Reconstruction:
        self.calls.append(tuple(image_sources))
        return _reconstruction(len(image_sources))


def test_scene_evidence_freezes_one_source_plus_all_helper_reconstruction(
    tmp_path: Path,
) -> None:
    source_left = _png_bytes((160, 20, 20))
    source_right = _png_bytes((20, 160, 20))
    helper = _png_bytes((20, 20, 160))
    helper_artifact = _upstream_artifact("fusion-0001", helper)
    record = _record(source_left, source_right, helper)
    selector = _Selector()
    reconstructor = _Reconstructor()
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    preparer = TargetViewSceneEvidencePreparer(
        key_object_selector=selector,
        reconstructor=reconstructor,
        artifact_store=store,
    )

    frozen = asyncio.run(
        preparer.prepare(
            record,
            SpatialInterleaveManifest.from_record(record),
            _trajectory(helper_artifact),
        )
    )

    assert selector.calls == 1
    assert reconstructor.calls == [(source_left, source_right, helper)]
    assert [image.image_id for image in frozen.scene_images] == [
        "left",
        "right",
        "fusion-0001",
    ]
    evidence = frozen.evidence
    assert evidence.source_image_ids == ("left", "right")
    assert evidence.accepted_bev_helper_ids == ("fusion-0001",)
    assert [camera.source_image_id for camera in evidence.cameras] == [
        "left",
        "right",
    ]
    assert evidence.global_views == ()
    assert all(
        anchor.coordinate_frame_id == evidence.coordinate_frame.frame_id
        for anchor in evidence.object_anchors
    )
    assert evidence.object_anchors[0].key_object.image_id == "fusion-0001"
    assert evidence.object_anchors[0].source_view_index == 2
    assert frozen.scene_points.flags.writeable is False
    assert frozen.scene_colors.flags.writeable is False
    assert frozen.scene_confidence.flags.writeable is False
    assert frozen.reconstruction_bundle_artifact is not None

    artifact_refs = (
        evidence.reconstruction_artifact,
        frozen.reconstruction_bundle_artifact,
        evidence.key_objects_artifact,
        evidence.coordinate_frame_artifact,
        evidence.object_anchors_artifact,
        evidence.camera_packet_artifact,
        *(view.artifact for view in evidence.global_views),
    )
    assert all(not Path(artifact.uri).is_absolute() for artifact in artifact_refs)
    assert all(store.path_for(artifact).is_file() for artifact in artifact_refs)

    reconstruction_manifest = json.loads(
        store.path_for(evidence.reconstruction_artifact).read_text(encoding="utf-8")
    )
    assert reconstruction_manifest["schema_version"] == (
        "target_view/reconstruction_receipt/v3"
    )
    assert reconstruction_manifest["materialization"] == "omitted_recomputable"
    assert reconstruction_manifest["image_order"] == [
        "left",
        "right",
        "fusion-0001",
    ]
    assert reconstruction_manifest["num_source_views"] == 2
    assert reconstruction_manifest["num_accepted_bev_helper_views"] == 1
    assert reconstruction_manifest["pointcloud_source_policy"] == (
        "all_accepted_bev_helpers_plus_sources_not_covered_by_helpers"
    )
    assert reconstruction_manifest["pointcloud_view_indices"] == [2]
    assert reconstruction_manifest["pointcloud_image_order"] == ["fusion-0001"]
    assert reconstruction_manifest["inputs"][2]["vlm_visible"] is True
    assert reconstruction_manifest["inputs"][2]["upstream_artifact"] == (
        helper_artifact.to_dict()
    )
    bundle_manifest = json.loads(
        store.path_for(frozen.reconstruction_bundle_artifact).read_text(
            encoding="utf-8"
        )
    )
    assert bundle_manifest["schema_version"] == ("target_view/reconstruction_bundle/v3")
    assert bundle_manifest["pointcloud_view_indices"] == [2]
    assert set(bundle_manifest["files"]) == {
        "world_points",
        "world_points_conf",
        "extrinsic",
        "intrinsic",
        "image_tensor",
        "depth",
        "depth_conf",
        "transform_info",
    }
    artifact_entries = [
        json.loads(line)
        for line in (store.root / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    reconstruction_entries = [
        entry
        for entry in artifact_entries
        if entry["relative_path"].endswith("/target-scene-reconstruction-receipt.json")
    ]
    assert len(reconstruction_entries) == 1
    assert "retention_class" not in reconstruction_entries[0]
    runtime_entries = [
        entry
        for entry in artifact_entries
        if "/target-scene-reconstruction/" in entry["relative_path"]
    ]
    assert len(runtime_entries) == 9
    assert all(
        entry["retention_class"] == "transient_recomputable"
        for entry in runtime_entries
    )


def test_scene_evidence_supports_present_payload_with_no_accepted_helpers(
    tmp_path: Path,
) -> None:
    record = _record(
        _png_bytes((160, 20, 20)),
        _png_bytes((20, 160, 20)),
        None,
    )
    reconstructor = _Reconstructor()
    preparer = TargetViewSceneEvidencePreparer(
        key_object_selector=_Selector(),
        reconstructor=reconstructor,
        artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
    )

    frozen = asyncio.run(
        preparer.prepare(
            record,
            SpatialInterleaveManifest.from_record(record),
            _trajectory(None),
        )
    )

    assert len(reconstructor.calls) == 1
    assert len(reconstructor.calls[0]) == 2
    assert frozen.evidence.accepted_bev_helper_ids == ()
    reconstruction_manifest = json.loads(
        preparer.artifact_store.path_for(
            frozen.evidence.reconstruction_artifact
        ).read_text(encoding="utf-8")
    )
    assert reconstruction_manifest["pointcloud_view_indices"] == [0, 1]
    assert frozen.evidence.to_dict()["reconstruction"]["image_order"] == [
        "left",
        "right",
    ]


def test_scene_evidence_fails_before_providers_when_helper_media_is_missing(
    tmp_path: Path,
) -> None:
    helper = _png_bytes((20, 20, 160))
    selector = _Selector()
    reconstructor = _Reconstructor()
    record = _record(
        _png_bytes((160, 20, 20)),
        _png_bytes((20, 160, 20)),
        None,
    )
    preparer = TargetViewSceneEvidencePreparer(
        key_object_selector=selector,
        reconstructor=reconstructor,
        artifact_store=LocalArtifactStore(tmp_path / "artifacts"),
    )

    with pytest.raises(ValueError, match="combine_bev_helper_fusion-0001"):
        asyncio.run(
            preparer.prepare(
                record,
                SpatialInterleaveManifest.from_record(record),
                _trajectory(_upstream_artifact("fusion-0001", helper)),
            )
        )

    assert selector.calls == 0
    assert reconstructor.calls == []


def test_scene_evidence_build_config_is_complete_and_path_free(tmp_path: Path) -> None:
    preparer = TargetViewSceneEvidencePreparer(
        key_object_selector=_Selector(),
        reconstructor=_Reconstructor(),
        artifact_store=LocalArtifactStore(tmp_path / "private-root"),
        config=TargetViewSceneEvidenceConfig(),
    )

    payload = preparer.build_config()
    encoded = json.dumps(payload, sort_keys=True)

    assert payload["config"]["max_global_views"] == 0
    assert payload["global_views"] == "disabled_not_consumed_by_planner"
    assert payload["planner_camera_policy"] == "source_cameras_only"
    assert str(tmp_path) not in encoded
    assert "api_key" not in encoded.lower()


def test_pointcloud_view_selection_keeps_helpers_then_uncovered_sources() -> None:
    """Replace covered source point clouds while retaining uncovered views."""

    helper_payload = b"helper"
    helper_artifact = _upstream_artifact("fusion-0001", helper_payload)
    scene_images = (
        *(
            TargetViewSceneImage(
                image_id=image_id,
                media_id=f"media-{image_id}",
                kind="source",
                reconstruction_view_index=index,
                payload=image_id.encode("ascii"),
                payload_sha256=hashlib.sha256(image_id.encode("ascii")).hexdigest(),
            )
            for index, image_id in enumerate(("left", "right", "back"))
        ),
        TargetViewSceneImage(
            image_id="fusion-0001",
            media_id="combine_bev_helper_fusion-0001",
            kind="accepted_bev_helper",
            reconstruction_view_index=3,
            payload=helper_payload,
            payload_sha256=helper_artifact.sha256,
            covered_source_image_ids=("left", "right"),
            upstream_artifact=helper_artifact,
        ),
    )

    assert target_view_pointcloud_view_indices(scene_images) == (3, 2)


def test_scene_point_filter_matches_stage7_threshold_and_background_rules() -> None:
    points = np.arange(15, dtype=np.float32).reshape(1, 1, 5, 3)
    confidence = np.array([[[1.0, 2.0, 3.0, 4.0, 5.0]]], dtype=np.float32)
    colors = np.array(
        [
            [
                [127, 127, 127],
                [0, 0, 0],
                [255, 255, 255],
                [20, 80, 120],
                [1, 2, 13],
            ]
        ],
        dtype=np.float32,
    )
    image_tensor = np.transpose(colors[:, None, :, :] / 255.0, (0, 3, 1, 2))
    reconstruction = _Reconstruction(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=np.eye(4, dtype=np.float32)[None, :, :],
        intrinsic=np.eye(3, dtype=np.float32)[None, :, :],
        image_tensor=image_tensor,
        depth=np.ones((1, 1, 5, 1), dtype=np.float32),
        depth_conf=np.ones((1, 1, 5, 1), dtype=np.float32),
        transform_info=(),
    )

    filtered_points, filtered_colors, filtered_confidence, summary = (
        extract_target_view_scene_points(
            reconstruction,
            config=TargetViewSceneEvidenceConfig(
                confidence_percentile=20.0,
                density_keep_ratio=1.0,
            ),
        )
    )

    np.testing.assert_array_equal(filtered_confidence, (4.0, 5.0))
    np.testing.assert_array_equal(filtered_points, points.reshape(-1, 3)[3:])
    np.testing.assert_array_equal(
        filtered_colors,
        np.array([[20, 80, 120], [1, 2, 13]], dtype=np.uint8),
    )
    assert summary["confidence_percentile_threshold"] == pytest.approx(1.8)
    assert summary["count"] == 2


def _record(
    source_left: bytes,
    source_right: bytes,
    helper: bytes | None,
) -> ProcessedRecord:
    media = [
        MediaInput("m0", "png", "image/png", source_left),
        MediaInput("m1", "png", "image/png", source_right),
    ]
    if helper is not None:
        media.append(
            MediaInput(
                "combine_bev_helper_fusion-0001",
                "png",
                "image/png",
                helper,
            )
        )
    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=tuple(media),
        items=(RecordItem(type="text", role="user", text="Where is the chair?"),),
        metadata={
            SPATIAL_INTERLEAVE_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": "Where is the chair?",
                "answer": "A",
                "options": {"A": "left", "B": "right"},
                "images": [
                    {"image_id": "left", "media_id": "m0"},
                    {"image_id": "right", "media_id": "m1"},
                ],
            }
        },
    )


def _trajectory(helper_artifact: ArtifactRef | None) -> Mapping[str, object]:
    image_pool: list[dict[str, object]] = [
        {"image_id": "left", "kind": "source", "media_id": "m0"},
        {"image_id": "right", "kind": "source", "media_id": "m1"},
    ]
    if helper_artifact is not None:
        image_pool.append(
            {
                "image_id": "fusion-0001",
                "kind": "generated",
                "source_image_ids": ["left", "right"],
                "artifact": helper_artifact.to_dict(),
            }
        )
    return {
        "schema_version": "combine_bev/visual_trajectory/v3",
        "state": {
            "status": "stopped",
            "image_pool": image_pool,
        },
    }


def _upstream_artifact(image_id: str, payload: bytes) -> ArtifactRef:
    return ArtifactRef(
        artifact_id=f"sample-{image_id}",
        artifact_type="image/png",
        uri=f"upstream/{image_id}.png",
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 4), color).save(output, format="PNG")
    return output.getvalue()


def _reconstruction(num_views: int) -> _Reconstruction:
    points = np.empty((num_views, 4, 4, 3), dtype=np.float32)
    confidence = np.empty((num_views, 4, 4), dtype=np.float32)
    for view_index in range(num_views):
        for y in range(4):
            for x in range(4):
                points[view_index, y, x] = (
                    float(x) + view_index * 0.05,
                    float(y) * 0.2,
                    float(y * 2 + x * 0.1),
                )
                confidence[view_index, y, x] = float(1 + x + y)
    extrinsic = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_views, axis=0)
    intrinsic = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], num_views, axis=0)
    image_tensor = np.full((num_views, 3, 4, 4), 0.5, dtype=np.float32)
    depth = np.ones((num_views, 4, 4, 1), dtype=np.float32)
    transform_info = tuple(
        {
            "original_shape": (4, 4),
            "preprocessed_shape": (4, 4),
            "crop_box": None,
            "pad_box": None,
            "multi_image_padding": None,
        }
        for _ in range(num_views)
    )
    return _Reconstruction(
        world_points=points,
        world_points_conf=confidence,
        extrinsic=extrinsic,
        intrinsic=intrinsic,
        image_tensor=image_tensor,
        depth=depth,
        depth_conf=np.ones_like(depth),
        transform_info=transform_info,
    )
