"""Tests for record-scoped key-object annotation reuse."""

from __future__ import annotations

import asyncio

from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import source_image_pool
from data.combine_bev.engine.key_object_lineage import (
    LineageCachingBevKeyObjectAnnotator,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore


class _Annotator:
    """Record requested image IDs and return one point per source."""

    name = "fake_key_object_annotator"

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Return deterministic annotations for the requested subset."""

        del record, manifest, context
        self.calls.append(selected_image_ids)
        return tuple(
            PlannerKeyObject(
                image_id=image_id,
                object_name=f"object_{image_id}",
                point_xy=(500, 500),
            )
            for image_id in selected_image_ids
        )


def test_lineage_annotator_requests_only_uncached_source_images(tmp_path) -> None:
    """Reuse parent-source annotations instead of resending known pixels."""

    wrapped = _Annotator()
    annotator = LineageCachingBevKeyObjectAnnotator(
        annotator=wrapped,
        artifact_store=LocalArtifactStore(tmp_path),
    )
    record = _record()
    manifest = _manifest()
    context = BevTrajectoryContext(
        step_index=1,
        image_pool=source_image_pool(manifest),
        attempts=(),
    )

    first = asyncio.run(
        annotator.annotate_key_objects(
            record,
            manifest,
            context,
            ("1", "2"),
        )
    )
    second = asyncio.run(
        annotator.annotate_key_objects(
            record,
            manifest,
            context,
            ("2", "3"),
        )
    )

    assert wrapped.calls == [("1", "2"), ("3",)]
    assert [item.image_id for item in first] == ["1", "2"]
    assert [item.image_id for item in second] == ["2", "3"]


def _manifest() -> CombineBevManifest:
    """Create one three-source annotation manifest."""

    return CombineBevManifest(
        question="Where is the object?",
        answer="A",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, 4)
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record matching the annotation manifest."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id="sample",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="png",
                mime_type="image/png",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, 4)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )
