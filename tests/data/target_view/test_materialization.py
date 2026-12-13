"""Tests for accepted target-view record materialization."""

from __future__ import annotations

import tarfile
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.builder import PublishedDataset
from data.target_view.contracts.result import TargetViewResult
from data.target_view.materialization import (
    TARGET_VIEW_MEDIA_ID,
    materialize_target_view_record,
    target_view_source_mask_media_id,
    target_view_source_support_media_id,
)
from data.target_view.engine.source_support import (
    signed_source_distance,
    source_support_npz_bytes,
)
from data.utils.artifact_store import LocalArtifactStore
from data.wds.spec import WDSBuildSpec
from data.wds.validation import validate_published_dataset


WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


def test_materializes_only_accepted_view_as_generation_media(tmp_path: Path) -> None:
    """Attach planner camera text and a verified PNG with stable identity."""

    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    artifact = store.scoped("sample").put_pil_image(
        "accepted-target-view",
        Image.new("RGB", (24, 12), (80, 90, 100)),
    )
    record = _record()

    output = materialize_target_view_record(
        record,
        _accepted_result(
            record,
            artifact.to_dict(),
            _source_support(store, index=1, size=(24, 12)),
        ),
        store,
    )

    assert record.media == ()
    assert len(output.media) == 3
    media = output.media[0]
    assert media.media_id == TARGET_VIEW_MEDIA_ID
    assert media.extension == "png"
    assert media.mime_type == "image/png"
    assert media.payload == store.path_for(artifact)
    assert (media.width, media.height) == (24, 12)
    assert output.media[1].media_id == target_view_source_mask_media_id(1)
    assert output.media[2].media_id == target_view_source_support_media_id(1)
    assert all(
        item.media_id
        not in {
            target_view_source_mask_media_id(1),
            target_view_source_support_media_id(1),
        }
        for item in output.items
    )
    assert output.items[-2] == RecordItem(
        type="text",
        role="assistant",
        text=(
            "First-person camera plan:\n"
            "1. Position [0.1, 0.0, 0.2], forward [0.0, 0.0, 1.0]; "
            "planning reason: An entrance-facing view can add occlusion evidence."
        ),
    )
    assert output.items[-1] == RecordItem(
        type="image",
        role="assistant",
        media_id=TARGET_VIEW_MEDIA_ID,
        media_role="generation",
    )


def test_abstained_result_does_not_add_media(tmp_path: Path) -> None:
    """Preserve the exact canonical record when target-view construction abstains."""

    record = _record()
    result = TargetViewResult(
        status="abstained",
        reason="abstained_target_view_verifier_coverage",
        record_id=record.record_id,
        question="Question?",
        method="test",
        dependencies={},
    )

    output = materialize_target_view_record(
        record,
        result,
        LocalArtifactStore(tmp_path / "artifacts"),
    )

    assert output is record


def test_materializes_three_direct_planner_views(
    tmp_path: Path,
) -> None:
    """Preserve planner order across one text state and three generated images."""

    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    artifacts = tuple(
        store.scoped("sample").put_pil_image(
            f"accepted-target-view-{index:03d}",
            Image.new("RGB", (8 + index, 8), (80, 90, 100)),
        )
        for index in range(1, 4)
    )
    record = _record()
    reasons = ("Entrance view.", "Table-side view.", "Exit view.")
    result = TargetViewResult(
        status="accepted",
        reason="target_view_cameras_verified",
        record_id=record.record_id,
        question="Question?",
        method="test",
        dependencies={},
        accepted_views=tuple(
            {
                "candidate_id": f"target-view-candidate-{index:04d}",
                "media_id": f"target_view_{index:03d}",
                "artifact": artifact.to_dict(),
                "source_support": _source_support(
                    store,
                    index=index,
                    size=(8 + index, 8),
                ),
                "planner_reason_summary": reason,
                "requested_camera": _requested_camera_payload(index),
            }
            for index, (reason, artifact) in enumerate(
                zip(reasons, artifacts, strict=True),
                start=1,
            )
        ),
    )

    output = materialize_target_view_record(record, result, store)

    assert [media.media_id for media in output.media] == [
        "target_view_001",
        "target_view_001_source_observable_mask",
        "target_view_001_source_support",
        "target_view_002",
        "target_view_002_source_observable_mask",
        "target_view_002_source_support",
        "target_view_003",
        "target_view_003_source_observable_mask",
        "target_view_003_source_support",
    ]
    assert output.items[-4].text == (
        "First-person camera plan:\n"
        "1. Position [0.1, 0.0, 0.2], forward [0.0, 0.0, 1.0]; "
        "planning reason: Entrance view.\n"
        "2. Position [0.2, 0.0, 0.4], forward [0.0, 0.0, 1.0]; "
        "planning reason: Table-side view.\n"
        "3. Position [0.3, 0.0, 0.6], forward [0.0, 0.0, 1.0]; "
        "planning reason: Exit view."
    )
    assert [item.media_id for item in output.items[-3:]] == [
        "target_view_001",
        "target_view_002",
        "target_view_003",
    ]


def test_materialization_rejects_tampered_artifact(tmp_path: Path) -> None:
    """Fail closed when artifact bytes no longer match accepted provenance."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = store.scoped("sample").put_pil_image(
        "accepted-target-view",
        Image.new("RGB", (8, 8), (80, 90, 100)),
    )
    store.path_for(artifact).write_bytes(b"tampered")
    record = _record()

    with pytest.raises(ValueError, match="digest mismatch"):
        materialize_target_view_record(
            record,
            _accepted_result(
                record,
                artifact.to_dict(),
                _source_support(store, index=1, size=(8, 8)),
            ),
            store,
        )


def test_materialization_rejects_reserved_media_collision(tmp_path: Path) -> None:
    """Never silently bind an accepted view to pre-existing media identity."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = store.scoped("sample").put_pil_image(
        "accepted-target-view",
        Image.new("RGB", (8, 8), (80, 90, 100)),
    )
    record = ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={},
    )
    colliding = ProcessedRecord(
        subset=record.subset,
        split=record.split,
        id=record.id,
        media=(_media_with_reserved_id(tmp_path),),
        items=record.items,
        metadata=record.metadata,
    )

    with pytest.raises(ValueError, match="already contains media_id"):
        materialize_target_view_record(
            colliding,
            _accepted_result(
                colliding,
                artifact.to_dict(),
                _source_support(store, index=1, size=(8, 8)),
            ),
            store,
        )


def test_materialized_view_survives_strict_self_contained_wds_validation(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Copy path-backed target media into a strictly valid Project WDS TAR."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    artifact = store.scoped("sample").put_pil_image(
        "accepted-target-view",
        Image.new("RGB", (24, 12), (80, 90, 100)),
    )
    record = _record()
    materialized = materialize_target_view_record(
        record,
        _accepted_result(
            record,
            artifact.to_dict(),
            _source_support(store, index=1, size=(24, 12)),
        ),
        store,
    )

    published = build_self_contained_wds(
        (materialized,),
        wds_spec,
        tmp_path / "published",
        False,
    )

    manifest = validate_published_dataset(published.root, strict=True)
    assert manifest.storage == "self_contained"
    shard_path = next((published.root / "shards").glob("*.tar"))
    with tarfile.open(shard_path, mode="r:") as archive:
        png_members = [
            member for member in archive.getmembers() if member.name.endswith(".png")
        ]
        assert len(png_members) == 2
        png_payloads = []
        for member in png_members:
            stream = archive.extractfile(member)
            assert stream is not None
            png_payloads.append(stream.read())
        assert store.path_for(artifact).read_bytes() in png_payloads
        assert (
            len(
                [
                    member
                    for member in archive.getmembers()
                    if member.name.endswith(".npz")
                ]
            )
            == 1
        )


def _record() -> ProcessedRecord:
    """Return one media-free synthetic record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={},
    )


def _accepted_result(
    record: ProcessedRecord,
    artifact: dict[str, object],
    source_support: dict[str, object],
) -> TargetViewResult:
    """Return one accepted result with image-aligned source support."""

    return TargetViewResult(
        status="accepted",
        reason="target_view_candidate_verified",
        record_id=record.record_id,
        question="Question?",
        method="test",
        dependencies={},
        accepted_views=(
            {
                "candidate_id": "target-view-candidate-0001",
                "media_id": TARGET_VIEW_MEDIA_ID,
                "artifact": artifact,
                "source_support": source_support,
                "planner_reason_summary": (
                    "An entrance-facing view can add occlusion evidence."
                ),
                "requested_camera": _requested_camera_payload(1),
            },
        ),
    )


def _source_support(
    store: LocalArtifactStore,
    *,
    index: int,
    size: tuple[int, int],
) -> dict[str, object]:
    """Persist one valid binary mask and signed-distance NPZ fixture."""

    width, height = size
    observable = np.zeros((height, width), dtype=bool)
    observable[:, : max(width // 2, 1)] = True
    signed = signed_source_distance(observable)
    outside = np.maximum(-signed, 0.0).astype(np.float32)
    scope = store.scoped("sample")
    mask = scope.put_pil_image(
        f"source-mask-{index:03d}",
        Image.fromarray(observable.astype(np.uint8) * 255, mode="L"),
    )
    field = scope.put_bytes(
        f"source-support-{index:03d}",
        source_support_npz_bytes(observable, signed, outside),
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-view-source-support+npz"
        ),
        suffix=".npz",
    )
    contact = scope.put_pil_image(
        f"source-support-contact-{index:03d}",
        Image.new("RGB", size, (0, 0, 0)),
    )
    manifest = scope.put_json(f"source-support-manifest-{index:03d}", {})
    return {
        "schema_version": "target_view/source_support/v1",
        "observable_mask_media_id": target_view_source_mask_media_id(index),
        "support_field_media_id": target_view_source_support_media_id(index),
        "observable_mask_artifact": mask.to_dict(),
        "support_field_artifact": field.to_dict(),
        "manifest_artifact": manifest.to_dict(),
        "contact_sheet_artifact": contact.to_dict(),
    }


def _requested_camera_payload(index: int) -> dict[str, object]:
    """Return one portable resolved-camera subset consumed by materialization."""

    return {
        "planner_pose": {
            "camera_position_xyz": {
                "x": round(0.1 * index, 6),
                "y": 0.0,
                "z": round(0.2 * index, 6),
            },
            "camera_forward_xyz": {"x": 0.0, "y": 0.0, "z": 1.0},
        },
    }


def _media_with_reserved_id(tmp_path: Path) -> MediaInput:
    """Return one valid media input occupying the target-view namespace."""

    return MediaInput(
        media_id=TARGET_VIEW_MEDIA_ID,
        extension="png",
        mime_type="image/png",
        payload=tmp_path / "existing.png",
    )
