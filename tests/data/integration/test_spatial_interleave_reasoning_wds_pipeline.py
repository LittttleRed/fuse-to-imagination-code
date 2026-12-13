"""Spatial task-gate-to-self-contained-WDS integration test."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pyarrow.parquet as pq

from data.pipeline import DatasetPipeline
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.record import ProcessedRecord
from data.recipe import spatial_interleave_reasoning
from data.spatial_interleave.contracts import (
    DERIVED_METADATA_KEY,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    STATIC_SCENE_COMPATIBILITY_KEY,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.transforms import (
    StaticSceneCompatibilityTransform,
    StaticSceneDecision,
)


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


class _FakeTaskGateProvider:
    """Return one pass and one reject decision without a network request."""

    name = "fake_static_scene_classifier"
    version = "test"

    async def classify(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
    ) -> StaticSceneDecision:
        """Classify records from their stable synthetic IDs."""

        assert manifest.question
        return "reject" if record.id == "reject" else "pass"


class _TrackingTransform:
    """Record which task-gate outputs reach the next transform."""

    name = "track_active_records"

    def __init__(self) -> None:
        """Initialize downstream call tracking."""

        self.calls: list[str] = []

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return active records unchanged after recording their IDs."""

        self.calls.extend(record.id for record in records)
        return records

    def build_config(self) -> Mapping[str, object]:
        """Return stable identity for the integration-only transform."""

        return {"name": self.name}


def _write_source(root: Path) -> None:
    """Write one static task and one dynamic-object task."""

    (root / "left.jpg").write_bytes(b"left")
    (root / "right.jpg").write_bytes(b"right")
    rows = (
        {
            "id": "pass",
            "question": "Where is the chair relative to the table?",
            "answer": "left",
            "images": [{"path": "left.jpg"}, {"path": "right.jpg"}],
        },
        {
            "id": "reject",
            "question": "In which direction is the tricycle moving?",
            "answer": "right",
            "images": [{"path": "left.jpg"}, {"path": "right.jpg"}],
        },
    )
    (root / "records.jsonl").write_text(
        "".join(f"{json.dumps(row)}\n" for row in rows),
        encoding="utf-8",
    )


def test_task_gate_publishes_rejected_record_and_skips_later_transform(
    tmp_path: Path,
) -> None:
    """Persist both records while invoking downstream work only for pass."""

    source_root = tmp_path / "source"
    source_root.mkdir()
    _write_source(source_root)
    source = spatial_interleave_reasoning.create_source_from_path(source_root)
    reader = spatial_interleave_reasoning.create_reader(source, batch_size=2)
    gate = StaticSceneCompatibilityTransform(provider=_FakeTaskGateProvider())
    downstream = _TrackingTransform()
    transforms = (gate, downstream)
    spec = spatial_interleave_reasoning.build_spec(
        source,
        transforms,
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    published = DatasetPipeline(
        reader,
        transforms=transforms,
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=source_root,
        output=tmp_path / "output",
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    assert downstream.calls == ["pass"]
    rows = pq.read_table(published.root / "records.parquet").to_pylist()
    assert [row["record_id"] for row in rows] == [
        "default/train/pass",
        "default/train/reject",
    ]
    metadata = [json.loads(row["metadata_json"]) for row in rows]
    assert "pipeline_rejection" not in metadata[0]
    assert metadata[1]["pipeline_rejection"]["status"] == "rejected"
    for value, decision in zip(metadata, ("pass", "reject"), strict=True):
        spatial = value[SPATIAL_INTERLEAVE_METADATA_KEY]
        assert (
            spatial[DERIVED_METADATA_KEY][STATIC_SCENE_COMPATIBILITY_KEY]["decision"]
            == decision
        )
