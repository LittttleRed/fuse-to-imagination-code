"""Tests for hard-case fusion-plan post-verification policy."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from data.combine_bev.contracts.fusion_plan import parse_hard_case_fusion_plan
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.engine.plan_post_verifier import FusionPlanPostVerifier
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore


class _UnexpectedReconstructor:
    """Fail if a policy-only rejection unnecessarily invokes VGGT."""

    name = "unexpected_vggt"

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> object:
        """Reject any unexpected reconstruction call."""

        raise AssertionError(f"unexpected VGGT reconstruction: {image_sources}")


def test_post_verifier_rejects_single_fusion_for_four_source_record(tmp_path) -> None:
    """Apply the accepted hard-case policy before any generation or VGGT call."""

    plan = parse_hard_case_fusion_plan(
        {
            "fusion_plan": [
                {
                    "step_index": 1,
                    "input_image_ids": ["1", "2", "3", "4"],
                    "output_image_id": "5",
                    "reason_summary": "Fuse everything once.",
                }
            ],
            "final_image_id": "5",
            "plan_summary": "One fusion.",
        },
        source_image_ids=("1", "2", "3", "4"),
        max_plan_steps=4,
    )
    store = LocalArtifactStore(tmp_path)
    verifier = FusionPlanPostVerifier(
        reconstructor=_UnexpectedReconstructor(),
        artifact_store=store,
    )

    result = asyncio.run(verifier.verify(_record(), _manifest(), plan))

    assert result.effective_plan is None
    assert result.diagnostics["decision"] == (
        "reject_record_single_fusion_for_four_plus_sources"
    )
    assert result.diagnostics["passed"] is False
    assert store.path_for(result.artifact).is_file()


def _manifest() -> CombineBevManifest:
    """Create one four-source manifest."""

    return CombineBevManifest(
        question="Where is the chair?",
        answer="B",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, 5)
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record matching the four-source manifest."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id="hard-case",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="png",
                mime_type="image/png",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, 5)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )
