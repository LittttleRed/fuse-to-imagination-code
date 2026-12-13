"""Tests for Combine-BEV record-preserving transforms."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace

import pytest

from data.combine_bev import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.transforms import (
    ESTIMATED_EVIDENCE_KEY,
    VISUAL_TRAJECTORY_KEY,
    PlanAndGenerateBevTrajectoryTransform,
    VGGTTransform,
)
from data.combine_bev.difficulty import SPATIAL_DIFFICULTY_METADATA_KEY
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.rejection import record_is_rejected


class _EvidenceProvider:
    """Test provider that emits deterministic evidence metadata."""

    name = "fake_vggt"
    version = "test"

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
    ) -> Mapping[str, object]:
        """Return one fake evidence bundle."""

        return {
            "status": "prepared",
            "record_id": record.record_id,
            "image_ids": [image.image_id for image in manifest.images],
            "camera_context": {
                "images": [
                    {
                        "image_id": manifest.images[0].image_id,
                        "forward_xyz": {"x": 0.0, "y": 0.0, "z": 1.0},
                    },
                    {
                        "image_id": manifest.images[1].image_id,
                        "forward_xyz": {"x": 1.0, "y": 0.0, "z": 0.0},
                    },
                ]
            },
        }


class _ConfiguredEvidenceProvider(_EvidenceProvider):
    """Evidence provider with explicit effective config metadata."""

    name = "configured_vggt"

    def build_config(self) -> Mapping[str, object]:
        """Return a provider config that should enter transform build identity."""

        return {"model_id": "fake-model", "confidence_percentile": 99}


class _TrajectoryProvider:
    """Test provider that emits deterministic trajectory metadata."""

    name = "fake_visual_loop"

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return one fake trajectory bundle."""

        return {
            "state": {
                "status": "accepted",
                "image_pool": [],
                "attempts": [],
                "stop_reason": "test_complete",
            },
            "record_id": record.record_id,
            "question": manifest.question,
            "used_evidence_status": estimated_evidence["status"],
        }


class _MaterializingTrajectoryProvider(_TrajectoryProvider):
    """Trajectory provider that appends one materialized helper image."""

    def materialize_record(
        self,
        record: ProcessedRecord,
        trajectory: Mapping[str, object],
    ) -> ProcessedRecord:
        """Attach one generation media item for transform-level hook coverage."""

        return replace(
            record,
            media=(
                *record.media,
                MediaInput("helper_3", "png", "image/png", b"helper"),
            ),
            items=(
                *record.items,
                RecordItem(
                    type="image",
                    role="assistant",
                    media_id="helper_3",
                    media_role="generation",
                ),
            ),
        )


class _AbstainedMaterializingTrajectoryProvider(_MaterializingTrajectoryProvider):
    """Emit a failed terminal state after retaining one verified helper."""

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return one truthful failed trajectory with prior accepted work."""

        return {
            "state": {
                "status": "abstained",
                "image_pool": [
                    {"image_id": "3", "kind": "generated"},
                ],
                "attempts": [
                    {"attempt_id": "attempt-0001", "status": "accepted"},
                    {"attempt_id": "attempt-0002", "status": "rejected"},
                ],
                "stop_reason": "abstained_verifier_budget_exhausted",
            },
            "record_id": record.record_id,
            "question": manifest.question,
            "used_evidence_status": estimated_evidence["status"],
        }


def _record(sample_id: str) -> ProcessedRecord:
    """Build one canonical Combine-BEV test record."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id=sample_id,
        media=(
            MediaInput(
                media_id="m0",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"left",
            ),
            MediaInput(
                media_id="m1",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"right",
            ),
        ),
        items=(
            RecordItem(
                type="image",
                role="user",
                media_id="m0",
                media_role="understanding",
            ),
            RecordItem(
                type="image",
                role="user",
                media_id="m1",
                media_role="understanding",
            ),
            RecordItem(type="text", role="user", text=f"Question {sample_id}"),
        ),
        metadata={
            COMBINE_BEV_METADATA_KEY: {
                "schema_version": SOURCE_MANIFEST_SCHEMA,
                "question": f"Question {sample_id}",
                "answer": "A",
                "images": [
                    {"image_id": "1", "media_id": "m0"},
                    {"image_id": "2", "media_id": "m1"},
                ],
            }
        },
    )


def test_vggt_preserves_record_order() -> None:
    """Attach VGGT evidence metadata without changing record identity or order."""

    records = (_record("a"), _record("b"))
    transform = VGGTTransform(
        provider=_EvidenceProvider(),
        config={"max_images": 8},
    )

    output = asyncio.run(transform.apply(records))

    assert [record.id for record in output] == ["a", "b"]
    assert len(output) == len(records)
    first_spatial = output[0].metadata[COMBINE_BEV_METADATA_KEY]
    assert isinstance(first_spatial, Mapping)
    first_derived = first_spatial["derived"]
    assert isinstance(first_derived, Mapping)
    assert first_derived[ESTIMATED_EVIDENCE_KEY]["status"] == "prepared"
    assert output[0].metadata[SPATIAL_DIFFICULTY_METADATA_KEY] == {
        "schema_version": "spatial_interleave/difficulty/v1",
        "label": "two_view_medium",
        "source_image_count": 2,
        "camera_forward_angle_degrees": 90.0,
        "policy": "frozen_source_camera_forward_angle_3d/v1",
    }
    assert transform.build_config() == {
        "name": "prepare_vggt_evidence",
        "provider": {"name": "fake_vggt", "version": "test"},
        "config": {"max_images": 8},
    }


def test_build_config_includes_provider_effective_config() -> None:
    """Bind transform identity to provider behavior, not only provider name."""

    transform = VGGTTransform(provider=_ConfiguredEvidenceProvider())

    assert transform.build_config()["provider"] == {
        "name": "configured_vggt",
        "version": "test",
        "effective_config": {
            "model_id": "fake-model",
            "confidence_percentile": 99,
        },
    }


def test_visual_trajectory_requires_estimated_evidence() -> None:
    """Fail closed if trajectory construction runs before evidence preparation."""

    transform = PlanAndGenerateBevTrajectoryTransform(provider=_TrajectoryProvider())

    with pytest.raises(ValueError, match=ESTIMATED_EVIDENCE_KEY):
        asyncio.run(transform.apply((_record("a"),)))


def test_visual_trajectory_uses_prepared_evidence() -> None:
    """Attach trajectory metadata after estimated evidence is present."""

    prepare = VGGTTransform(provider=_EvidenceProvider())
    trajectory = PlanAndGenerateBevTrajectoryTransform(provider=_TrajectoryProvider())

    prepared = asyncio.run(prepare.apply((_record("a"),)))
    output = asyncio.run(trajectory.apply(prepared))

    spatial = output[0].metadata[COMBINE_BEV_METADATA_KEY]
    assert isinstance(spatial, Mapping)
    derived = spatial["derived"]
    assert isinstance(derived, Mapping)
    assert derived[VISUAL_TRAJECTORY_KEY] == {
        "state": {
            "status": "accepted",
            "image_pool": [],
            "attempts": [],
            "stop_reason": "test_complete",
        },
        "record_id": "default/test/a",
        "question": "Question a",
        "used_evidence_status": "prepared",
    }


def test_visual_trajectory_materializes_provider_outputs() -> None:
    """Let accepted helper images become canonical record media/items."""

    prepare = VGGTTransform(provider=_EvidenceProvider())
    trajectory = PlanAndGenerateBevTrajectoryTransform(
        provider=_MaterializingTrajectoryProvider()
    )

    prepared = asyncio.run(prepare.apply((_record("a"),)))
    output = asyncio.run(trajectory.apply(prepared))

    assert [media.media_id for media in output[0].media] == [
        "m0",
        "m1",
        "helper_3",
    ]
    assert output[0].items[-1] == RecordItem(
        type="image",
        role="assistant",
        media_id="helper_3",
        media_role="generation",
    )


def test_failed_later_fusion_preserves_verified_prefix_for_reasoning() -> None:
    """Keep prior verified helpers active for downstream CoT construction."""

    prepare = VGGTTransform(provider=_EvidenceProvider())
    trajectory = PlanAndGenerateBevTrajectoryTransform(
        provider=_AbstainedMaterializingTrajectoryProvider()
    )

    prepared = asyncio.run(prepare.apply((_record("a"),)))
    output = asyncio.run(trajectory.apply(prepared))

    assert [media.media_id for media in output[0].media] == [
        "m0",
        "m1",
        "helper_3",
    ]
    assert not record_is_rejected(output[0])
    assert "pipeline_rejection" not in output[0].metadata


def test_failed_first_fusion_still_rejects_downstream_pipeline() -> None:
    """Reject a failed BEV trajectory when no verified helper survives."""

    class Provider:
        """Return one failure with only the original image pool."""

        name = "failed_first_fusion"

        async def construct(
            self,
            record: ProcessedRecord,
            manifest: CombineBevManifest,
            estimated_evidence: Mapping[str, object],
        ) -> Mapping[str, object]:
            """Return one terminal failure without an accepted helper."""

            del manifest, estimated_evidence
            return {
                "record_id": record.record_id,
                "state": {
                    "status": "abstained",
                    "image_pool": [],
                    "attempts": [{"status": "rejected"}],
                    "stop_reason": "abstained_verifier_budget_exhausted",
                },
            }

    prepared = asyncio.run(
        VGGTTransform(provider=_EvidenceProvider()).apply((_record("a"),))
    )
    output = asyncio.run(
        PlanAndGenerateBevTrajectoryTransform(provider=Provider()).apply(prepared)
    )

    assert record_is_rejected(output[0])
    assert output[0].metadata["pipeline_rejection"]["reason"] == (
        "combine_bev_not_successful"
    )
