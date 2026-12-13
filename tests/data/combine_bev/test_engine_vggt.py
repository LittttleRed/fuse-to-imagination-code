"""Tests for Combine-BEV VGGT evidence preparation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.engine.vggt import (
    CombineBevVGGTEvidenceProvider,
    VGGTEvidenceProviderConfig,
    compute_overlap_pairs,
    estimate_scene_scale,
    overlap_rate,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore


class _FakeReconstructor:
    """Return a deterministic two-view reconstruction."""

    name = "fake_vggt"

    def __init__(self) -> None:
        self.calls: list[Sequence[Path | bytes]] = []

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> SimpleNamespace:
        self.calls.append(image_sources)
        return SimpleNamespace(
            world_points=np.asarray(
                [
                    [
                        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                        [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                    ],
                    [
                        [[0.01, 0.0, 0.0], [1.01, 0.0, 0.0]],
                        [[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]],
                    ],
                ],
                dtype=np.float32,
            ),
            world_points_conf=np.asarray(
                [
                    [[1.0, 2.0], [3.0, 4.0]],
                    [[1.0, 2.0], [3.0, 4.0]],
                ],
                dtype=np.float32,
            ),
            extrinsic=np.repeat(
                np.eye(4, dtype=np.float32)[None, :, :],
                2,
                axis=0,
            ),
            intrinsic=np.repeat(
                np.eye(3, dtype=np.float32)[None, :, :],
                2,
                axis=0,
            ),
            image_tensor=np.full((2, 3, 2, 2), 0.5, dtype=np.float32),
            depth=[],
            depth_conf=[],
            transform_info=({}, {}),
        )


def _record() -> ProcessedRecord:
    """Create one source record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput(
                media_id="m1",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"image-1",
            ),
            MediaInput(
                media_id="m2",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"image-2",
            ),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest() -> CombineBevManifest:
    """Create one source manifest."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
        ),
    )


def test_overlap_rate_counts_points_near_target() -> None:
    """Compute one directional point-cloud coverage rate."""

    assert (
        overlap_rate(
            ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            ((0.1, 0.0, 0.0),),
            0.2,
        )
        == 0.5
    )


def test_estimate_scene_scale_uses_robust_percentile_diagonal() -> None:
    """Use P5-P95 bounds so isolated VGGT outliers do not dominate scale."""

    points = tuple((float(value), 0.0, 0.0) for value in (*range(20), 10_000))
    assert estimate_scene_scale(points) == 18.0
    assert estimate_scene_scale(()) == 1.0


def test_compute_overlap_pairs_retains_all_pairs_for_small_view_sets() -> None:
    """Expose every globally ranked pair when no more than four views exist."""

    from data.combine_bev.engine.vggt import ExtractedViewCloud

    views = (
        ExtractedViewCloud(
            image_id="1",
            view_index=0,
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            confidence=(1.0, 1.0),
            conf_threshold=0.0,
        ),
        ExtractedViewCloud(
            image_id="2",
            view_index=1,
            points=((0.01, 0.0, 0.0), (1.01, 0.0, 0.0)),
            confidence=(1.0, 1.0),
            conf_threshold=0.0,
        ),
        ExtractedViewCloud(
            image_id="3",
            view_index=2,
            points=((100.0, 0.0, 0.0),),
            confidence=(1.0,),
            conf_threshold=0.0,
        ),
        ExtractedViewCloud(
            image_id="4",
            view_index=3,
            points=((200.0, 0.0, 0.0),),
            confidence=(1.0,),
            conf_threshold=0.0,
        ),
    )

    pairs = compute_overlap_pairs(
        views,
        scene_scale=1.0,
        distance_ratio=0.1,
        min_overlap_score=0.5,
        top_k=1,
        retain_all_max_views=4,
        min_retained_pairs=0,
    )

    assert len(pairs) == 6
    assert pairs[0].image_ids == ("1", "2")
    assert pairs[0].score == 1.0
    assert {pair.retention_reason for pair in pairs} == {"retain_all_small_view_set"}


def test_compute_overlap_pairs_keeps_top_six_fallback_for_large_view_sets() -> None:
    """Retain six globally ranked pairs even when every score is below threshold."""

    from data.combine_bev.engine.vggt import ExtractedViewCloud

    views = tuple(
        ExtractedViewCloud(
            image_id=str(index + 1),
            view_index=index,
            points=((float(index * 100), 0.0, 0.0),),
            confidence=(1.0,),
            conf_threshold=0.0,
        )
        for index in range(5)
    )

    pairs = compute_overlap_pairs(
        views,
        scene_scale=1.0,
        distance_ratio=0.01,
        min_overlap_score=0.5,
        top_k=10,
        retain_all_max_views=4,
        min_retained_pairs=6,
    )

    assert len(pairs) == 6
    assert [pair.rank for pair in pairs] == [1, 2, 3, 4, 5, 6]
    assert {pair.status for pair in pairs} == {"kept_top_rank_fallback"}
    assert {pair.retention_reason for pair in pairs} == {"top_rank_fallback"}


def test_vggt_evidence_provider_prepares_manifest_payload(tmp_path) -> None:
    """Run a fake reconstruction through the Combine-BEV evidence provider."""

    reconstructor = _FakeReconstructor()
    provider = CombineBevVGGTEvidenceProvider(
        reconstructor=reconstructor,
        artifact_store=LocalArtifactStore(tmp_path),
        config=VGGTEvidenceProviderConfig(
            conf_percentile=0.0,
            distance_ratio=0.02,
            min_overlap_score=0.01,
            top_k=10,
            max_points_per_view=10,
        ),
    )

    payload = asyncio.run(provider.prepare(_record(), _manifest()))

    assert reconstructor.calls == [[b"image-1", b"image-2"]]
    effective_config = provider.build_config()["config"]
    assert effective_config["retain_all_max_views"] == 4
    assert effective_config["min_retained_pairs"] == 6
    assert effective_config["max_points_per_view"] == 10
    assert effective_config["global_geometry_views"] == (
        "disabled_not_consumed_by_planner"
    )
    assert payload["schema_version"] == "combine_bev/estimated_evidence/v3"
    assert payload["reconstruction_bundle"]["uri"] == (
        "artifacts/sample/vggt-reconstruction-receipt.json"
    )
    assert [view["image_id"] for view in payload["views"]] == ["1", "2"]
    assert payload["overlap_pairs"][0]["image_ids"] == ["1", "2"]
    assert payload["overlap_pairs"][0]["retention_reason"] == (
        "retain_all_small_view_set"
    )
    assert payload["global_geometry_views"] == []
    assert payload["camera_context"]["schema_version"] == (
        "combine_bev/hard_case_camera_context/v1"
    )
    assert [image["image_id"] for image in payload["camera_context"]["images"]] == [
        "1",
        "2",
    ]
    manifest_path = tmp_path / "sample" / "vggt-reconstruction-receipt.json"
    bundle_manifest = json.loads(manifest_path.read_text())
    assert (
        bundle_manifest["schema_version"]
        == "combine_bev/vggt_reconstruction_receipt/v2"
    )
    assert bundle_manifest["num_views"] == 2
    assert bundle_manifest["materialization"] == "omitted_recomputable"
    assert bundle_manifest["arrays"]["world_points"]["shape"] == [2, 2, 2, 3]
    assert bundle_manifest["arrays"]["world_points"]["nbytes"] == 96
    artifact_entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    reconstruction_entries = [
        entry
        for entry in artifact_entries
        if entry["relative_path"] == "sample/vggt-reconstruction-receipt.json"
    ]
    assert len(reconstruction_entries) == 1
    assert "retention_class" not in reconstruction_entries[0]
