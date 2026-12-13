"""Real HumanEdit-to-self-contained-WDS pipeline integration tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline import DatasetPipeline
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.record import ProcessedRecord
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe import human_edit
from data.recipe.human_edit.spec import HUMAN_EDIT_DATASET_ID, build_spec


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


class _InterruptibleIdentityTransform:
    """Track downstream execution and optionally interrupt one source record."""

    name = "track"

    def __init__(self, *, fail_on: int | None = None) -> None:
        """Configure the source ordinal that should raise once invoked."""

        self.fail_on = fail_on
        self.calls: list[int] = []

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Record one input batch and optionally simulate interruption."""

        for record in records:
            ordinal = int(record.id)
            self.calls.append(ordinal)
            if ordinal == self.fail_on:
                raise RuntimeError("simulated tmux interruption")
        return records

    def build_config(self) -> Mapping[str, object]:
        """Return stable identity independent of test failure injection."""

        return {"name": self.name}


def _row(image_id: str, instruction: str) -> dict[str, object]:
    """Create one small upstream-shaped HumanEdit row."""

    return {
        "IMAGE_ID": image_id,
        "EDITING_TYPE": "Action",
        "CORE": 1,
        "MASK": 1,
        "EDITING_INSTRUCTION": instruction,
        "OUTPUT_DESCRIPTION": "edited output",
        "INPUT_CAPTION_BY_LLAMA": "input caption",
        "OUTPUT_CAPTION_BY_LLAMA": "output caption",
        "INPUT_IMG": {"bytes": b"input", "path": f"{image_id}.jpg"},
        "MASK_IMG": {"bytes": b"mask", "path": f"{image_id}.png"},
        "OUTPUT_IMG": {"bytes": b"output", "path": f"{image_id}.png"},
    }


def _write_source(root: Path, rows: list[dict[str, object]]) -> None:
    """Write a complete synthetic HumanEdit source snapshot."""

    data_root = root / "data"
    data_root.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows),
        data_root / "train-00000-of-00001.parquet",
    )
    (root / "README.md").write_text(
        "---\n"
        "dataset_info:\n"
        "  splits:\n"
        "  - name: train\n"
        f"    num_examples: {len(rows)}\n"
        "---\n",
        encoding="utf-8",
    )


def test_human_edit_pipeline_runs_self_contained_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compose source resolution, canonical reading, and WDS publication."""

    source_root = tmp_path / "source"
    _write_source(source_root, [_row("source-a", "raise both hands")])

    source = human_edit.create_source()
    reader = human_edit.create_reader(source, batch_size=1)
    resolve_calls: list[tuple[Path | None, bool]] = []

    def resolve_source(
        resolved_source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve the synthetic source while recording validation options."""

        assert resolved_source is source
        resolve_calls.append((path, strict))
        return source_root

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve_source)
    spec = build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )
    output = tmp_path / "output"
    published = DatasetPipeline(
        reader,
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=source_root,
        strict=True,
        output=output,
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    assert resolve_calls == [(source_root, True)]
    assert published.dataset_id == HUMAN_EDIT_DATASET_ID
    assert pq.read_table(published.root / "records.parquet").num_rows == 1


def test_human_edit_pipeline_resumes_uncheckpointed_transform_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse records and resume missing records with a different batch size."""

    source_root = tmp_path / "source"
    _write_source(
        source_root,
        [
            _row("source-a", "first"),
            _row("source-b", "second"),
            _row("source-c", "third"),
            _row("source-d", "fourth"),
        ],
    )

    source = human_edit.create_source()
    reader = human_edit.create_reader(source, batch_size=2)

    def resolve_source(
        resolved_source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve the synthetic source for interrupted and resumed runs."""

        assert resolved_source is source
        return source_root

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve_source)
    transform = _InterruptibleIdentityTransform(fail_on=2)
    spec = build_spec(
        source,
        (transform,),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )
    pipeline = DatasetPipeline(
        reader,
        transforms=(transform,),
        builder=SelfContainedWDSBuilder(),
    )
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="simulated tmux interruption"):
        pipeline.run(
            source=source_root,
            output=output,
            spec=spec,
        )

    assert transform.calls == [0, 1, 2]

    transform.fail_on = None
    transform.calls.clear()
    resumed_pipeline = DatasetPipeline(
        human_edit.create_reader(source, batch_size=1),
        transforms=(transform,),
        builder=SelfContainedWDSBuilder(),
    )
    published = resumed_pipeline.run(
        source=source_root,
        output=output,
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    assert transform.calls == [2, 3]
    assert pq.read_table(published.root / "records.parquet").num_rows == 4
    assert not list(output.parent.glob(f".{output.name}.incomplete-*"))

    reference_source = human_edit.create_source()
    reference_reader = human_edit.create_reader(reference_source, batch_size=2)
    reference_transform = _InterruptibleIdentityTransform()
    reference_spec = build_spec(
        reference_source,
        (reference_transform,),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )

    def resolve_any_source(
        resolved_source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve the same immutable synthetic snapshot for comparison."""

        return source_root

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve_any_source)
    reference_output_root = tmp_path / "reference-output"
    reference = DatasetPipeline(
        reference_reader,
        transforms=(reference_transform,),
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=source_root,
        output=reference_output_root,
        spec=reference_spec,
    )

    assert isinstance(reference, PublishedDataset)
    assert published.revision == reference.revision
