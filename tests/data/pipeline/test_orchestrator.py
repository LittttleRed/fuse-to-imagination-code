"""Contracts for canonical readers and streaming pipeline orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, cast

import pytest

from data.pipeline import DatasetPipeline, Transform
from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.wds import WDSBuilder
from data.pipeline.record import ProcessedRecord, RecordItem
from data.pipeline.rejection import reject_record, record_is_rejected
from data.pipeline.provider_failure import ConsecutiveProviderTransportFailuresError
from data.pipeline.source import Source, SourceReader
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.pipeline.source.input import HfSnapshotInput, SourceInput, WDSInput
from data.pipeline.source.wds import WDSSource
from data.utils.artifact_store import LocalArtifactStore
from data.wds.spec import WDSBuildSpec
from data.utils.provider_failure import ProviderTransportExhaustedError


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"
_HF_REVISION = "89abcdef0123456789abcdef0123456789abcdef"
_OTHER_HF_REVISION = "fedcba9876543210fedcba9876543210fedcba98"
_WDS_REVISION = "a" * 64


def _record(value: int) -> ProcessedRecord:
    """Create one canonical synthetic reader record."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id=f"{value:08d}",
        media=(),
        items=(RecordItem(type="text", role="user", text=str(value)),),
        metadata={"value": value},
    )


class _LocalSource(Source):
    """Resolve explicit local roots while recording validation strictness."""

    def __init__(self, events: list[object]) -> None:
        """Bind the shared event log."""

        self._events = events

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Return the required explicit path after recording resolution."""

        if source is None:
            raise ValueError("source path is required")
        self._events.append(("resolve", source, strict))
        return source

    def validate(self, source: Path, strict: bool = False) -> None:
        """Accept synthetic local roots without additional checks."""


class _RecordReader(SourceReader[ProcessedRecord]):
    """Yield deterministic canonical batches while recording pull order."""

    def __init__(
        self,
        source: Source,
        events: list[object],
        *,
        batch_size: int = 2,
    ) -> None:
        """Bind the source and shared event log."""

        super().__init__(source, batch_size=batch_size)
        self._events = events
        self.closed = False

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield batches only when the downstream pipeline requests them."""

        try:
            for values in ((1, 2), (3, 4)):
                self._events.append(("read", values))
                yield tuple(_record(value) for value in values)
        finally:
            self.closed = True


class _RecordSession(DatasetBuildSession[ProcessedRecord]):
    """Capture canonical outputs from a synthetic pipeline."""

    def __init__(
        self,
        events: list[object],
        name: str,
        spec: WDSBuildSpec,
        output: Path,
    ) -> None:
        """Bind publication identity and initialize accumulated outputs."""

        self._events = events
        self._name = name
        self._spec = spec
        self._output_root = output
        self._records: list[ProcessedRecord] = []

    async def process_batch(
        self,
        records: tuple[ProcessedRecord, ...],
        transform: Callable[
            [tuple[ProcessedRecord, ...]],
            Awaitable[tuple[ProcessedRecord, ...]],
        ],
    ) -> None:
        """Produce and append one source batch's transformed outputs."""

        self._events.append(("process_batch", tuple(record.id for record in records)))
        self._records.extend(await transform(records))

    def finish(self) -> PublishedDataset:
        """Return one synthetic publication after recording final outputs."""

        self._events.append(
            ("finish", self._name, tuple(record.id for record in self._records))
        )
        return PublishedDataset(self._spec.dataset_id, "a" * 64, self._output_root)

    def close(self) -> None:
        """Record session cleanup after success or failure."""

        self._events.append(("close", self._name))


class _RecordStreamSession(_RecordSession):
    """Expose the optional rolling-record session boundary."""

    @property
    def supports_record_stream(self) -> bool:
        """Advertise out-of-order record checkpoint support."""

        return True

    async def process_record_stream(
        self,
        batches: Iterable[tuple[ProcessedRecord, ...]],
        transform_record: Callable[
            [ProcessedRecord],
            Awaitable[ProcessedRecord],
        ],
        *,
        max_in_flight: int,
    ) -> None:
        """Capture rolling selection while applying records as singletons."""

        self._events.append(("process_record_stream", max_in_flight))
        for batch in batches:
            for record in batch:
                self._records.append(await transform_record(record))


class _RecordBuilder:
    """Prepare a source-keyed synthetic build session."""

    def __init__(
        self,
        events: list[object],
        name: str,
        published: PublishedDataset | None = None,
    ) -> None:
        """Bind the event log, builder identity, and optional publication."""

        self._events = events
        self._name = name
        self._published = published

    def prepare(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        force_build_from_scratch: bool = False,
    ) -> PublishedDataset | DatasetBuildSession[ProcessedRecord]:
        """Emulate the WDS builder boundary without filesystem mechanics."""

        self._events.append(("validate_build", self._name, spec.dataset_id))
        self._events.append(("find_published", self._name))
        if self._published is not None and not force_build_from_scratch:
            return self._published
        self._events.append(("open_session", self._name, force_build_from_scratch))
        return _RecordSession(self._events, self._name, spec, output)


def _builder(
    events: list[object],
    name: str = "terminal",
    *,
    published: PublishedDataset | None = None,
) -> WDSBuilder[ProcessedRecord]:
    """Type one structural synthetic builder as the pipeline contract."""

    return cast(
        WDSBuilder[ProcessedRecord],
        _RecordBuilder(events, name, published),
    )


class _BaseTransform:
    """Provide deterministic identity for one pure canonical transform."""

    def __init__(self, events: list[object], name: str) -> None:
        """Bind transform identity and event recording."""

        self._events = events
        self.name = name

    def build_config(self) -> Mapping[str, object]:
        """Return the default transform build identity."""

        return {"name": self.name}


class _BatchIdentityTransform(_BaseTransform):
    """Pass one complete canonical batch through while recording its shape."""

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return one finite canonical batch unchanged."""

        self._events.append(
            ("transform", self.name, tuple(record.id for record in records))
        )
        return records


class _IdentityTransform(_BaseTransform):
    """Pass finite canonical batches through unchanged."""

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return one finite batch without modification."""

        self._events.append(
            ("transform", self.name, tuple(record.id for record in records))
        )
        return records


class _RecordIdentityTransform(_IdentityTransform):
    """Declare that singleton and reader-batch invocation are equivalent."""

    record_independent: ClassVar[bool] = True


class _ArtifactWritingTransform(_RecordIdentityTransform):
    """Write one deterministic side artifact for every transformed record."""

    def __init__(
        self,
        events: list[object],
        name: str,
        store: LocalArtifactStore,
    ) -> None:
        """Bind the shared event log and artifact store."""

        super().__init__(events, name)
        self.store = store

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Replace stale record artifacts before writing current output."""

        for record in records:
            self.store.scoped(record.id).put_bytes(
                "result",
                b"fresh",
                artifact_type="application/octet-stream",
                suffix=".bin",
            )
        return await super().apply(records)

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose the side-artifact namespace to pipeline lifecycle handling."""

        return (self.store,)


class _FailingTransform(_BaseTransform):
    """Raise while producing the first source-record transform result."""

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Simulate a transform failure after a build session opens."""

        raise RuntimeError("transform failed")


class _PreflightTransform(_IdentityTransform):
    """Record or fail one synchronous runtime preflight."""

    def __init__(
        self,
        events: list[object],
        name: str,
        *,
        failure: BaseException | None = None,
    ) -> None:
        """Bind optional failure state."""

        super().__init__(events, name)
        self._failure = failure

    def preflight(self) -> None:
        """Run before the reader is opened."""

        self._events.append(("preflight", self.name))
        if self._failure is not None:
            raise self._failure


class _RejectingTransform(_BaseTransform):
    """Mark selected records rejected while preserving the complete batch."""

    def __init__(
        self,
        events: list[object],
        name: str,
        rejected_ids: set[str],
    ) -> None:
        """Bind transform identity and record IDs to reject."""

        super().__init__(events, name)
        self._rejected_ids = rejected_ids

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Reject configured IDs and return all records in source order."""

        self._events.append(
            ("transform", self.name, tuple(record.id for record in records))
        )
        return tuple(
            reject_record(
                record,
                transform=self.name,
                reason="synthetic_rejection",
            )
            if record.id in self._rejected_ids
            else record
            for record in records
        )


class _ConfiguredTransform(_IdentityTransform):
    """Expose one configurable immutable transform parameter."""

    def __init__(self, events: list[object], name: str, *, mode: str) -> None:
        """Bind the transform and its declared execution mode."""

        super().__init__(events, name)
        self._mode = mode

    def build_config(self) -> Mapping[str, object]:
        """Return the transform name and execution mode."""

        return {"name": self.name, "mode": self._mode}


class _SequenceConfiguredTransform(_IdentityTransform):
    """Expose tuple metadata to exercise portable JSON normalization."""

    def build_config(self) -> Mapping[str, object]:
        """Return one transform config containing a tuple sequence."""

        return {"name": self.name, "steps": ("decode", "map")}


def _local_hf_source(
    events: list[object],
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> HfSnapshotSource:
    """Create a pinned HF source resolved without external storage."""

    source = HfSnapshotSource("owner/synthetic", _HF_REVISION)

    def resolve(
        resolved_source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Record resolution of the synthetic pinned snapshot."""

        assert resolved_source is source
        events.append(("resolve", path, strict))
        return root

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve)
    return source


def _spec(
    *,
    source_input: SourceInput | None = None,
    transforms: tuple[Mapping[str, object], ...] = (),
) -> WDSBuildSpec:
    """Create one small valid pipeline output specification."""

    if source_input is None:
        source_input = HfSnapshotInput(
            repo_id="owner/synthetic",
            revision=_HF_REVISION,
            mappings=(
                {
                    "selector": {"split": "train"},
                    "subset": "default",
                    "split": "train",
                },
            ),
        )
    return WDSBuildSpec(
        dataset_id="synthetic",
        inputs=(source_input,),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
        transforms=transforms,
    )


def test_pipeline_without_publication_only_resolves_source(tmp_path: Path) -> None:
    """Return after source validation without reading or requiring a builder."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events)

    result = DatasetPipeline(reader).run(source=tmp_path, strict=True)

    assert result == tmp_path
    assert events == [("resolve", tmp_path, True)]
    assert not reader.closed


def test_pipeline_rejects_transforms_without_publication(tmp_path: Path) -> None:
    """Do not silently ignore transforms in a resolve-only invocation."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events)

    with pytest.raises(ValueError, match="required when transforms are configured"):
        DatasetPipeline(
            reader,
            transforms=(_IdentityTransform(events, "identity"),),
        ).run(source=tmp_path)

    assert events == []
    assert not reader.closed


@pytest.mark.parametrize(
    ("output", "spec", "builder", "message"),
    [
        (None, _spec(), None, "output is required"),
        (Path("output"), None, None, "spec is required"),
        (Path("output"), _spec(), None, "builder is required"),
    ],
)
def test_pipeline_requires_complete_publication_binding(
    tmp_path: Path,
    output: Path | None,
    spec: WDSBuildSpec | None,
    builder: WDSBuilder[ProcessedRecord] | None,
    message: str,
) -> None:
    """Require output, spec, and builder together for publication."""

    events: list[object] = []
    output = tmp_path / output if output is not None else None
    with pytest.raises(ValueError, match=message):
        DatasetPipeline(
            _RecordReader(_LocalSource(events), events),
            builder=builder,
        ).run(source=tmp_path / "source", output=output, spec=spec)


def test_pipeline_rejects_hf_source_input_mismatch_before_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject disagreeing HF provenance for a zero-transform base build."""

    events: list[object] = []
    source = _local_hf_source(events, tmp_path, monkeypatch)
    pipeline = DatasetPipeline(
        _RecordReader(source, events),
        builder=_builder(events),
    )

    with pytest.raises(
        ValueError,
        match="Hugging Face source does not match the declared source input",
    ):
        pipeline.run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(
                source_input=HfSnapshotInput(
                    repo_id="owner/synthetic",
                    revision=_OTHER_HF_REVISION,
                ),
            ),
        )

    assert events == [("resolve", tmp_path, False)]


def test_pipeline_rejects_wds_source_input_mismatch_before_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject disagreeing WDS provenance before builder preparation."""

    events: list[object] = []
    source = WDSSource("actual", _WDS_REVISION)

    def resolve(
        resolved_source: WDSSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Record source resolution without reading a publication."""

        assert resolved_source is source
        events.append(("resolve", path, strict))
        return tmp_path

    monkeypatch.setattr(WDSSource, "resolve", resolve)
    pipeline = DatasetPipeline(
        _RecordReader(source, events),
        builder=_builder(events),
    )

    with pytest.raises(
        ValueError,
        match="WDS source does not match the declared source input",
    ):
        pipeline.run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(
                source_input=WDSInput(
                    dataset_id="declared",
                    revision="b" * 64,
                ),
            ),
        )

    assert events == [("resolve", tmp_path, False)]


def test_pipeline_rejects_cross_type_source_input_before_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed when a supported source has the wrong input type."""

    events: list[object] = []
    source = _local_hf_source(events, tmp_path, monkeypatch)

    with pytest.raises(
        ValueError,
        match="HfSnapshotSource requires HfSnapshotInput, got WDSInput",
    ):
        DatasetPipeline(
            _RecordReader(source, events),
            builder=_builder(events),
        ).run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(source_input=WDSInput("synthetic", _WDS_REVISION)),
        )

    assert events == [("resolve", tmp_path, False)]


def test_pipeline_rejects_unsupported_source_before_builder(tmp_path: Path) -> None:
    """Fail closed when a reader binds an unsupported source implementation."""

    events: list[object] = []
    source = _LocalSource(events)

    with pytest.raises(
        ValueError,
        match="_LocalSource cannot validate HfSnapshotInput",
    ):
        DatasetPipeline(
            _RecordReader(source, events),
            builder=_builder(events),
        ).run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(),
        )

    assert events == [("resolve", tmp_path, False)]


def test_pipeline_rejects_multiple_build_inputs_before_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep source-keyed orchestration bound to one immutable input."""

    events: list[object] = []
    source = _local_hf_source(events, tmp_path, monkeypatch)
    spec = _spec()
    multiple_inputs = replace(spec, inputs=(spec.inputs[0], spec.inputs[0]))

    with pytest.raises(
        ValueError,
        match="resumable source builds currently require one input",
    ):
        DatasetPipeline(
            _RecordReader(source, events),
            builder=_builder(events),
        ).run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=multiple_inputs,
        )

    assert events == [("resolve", tmp_path, False)]


@pytest.mark.parametrize("mismatch", ["config", "order"])
def test_pipeline_rejects_transform_metadata_mismatch_before_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    """Bind complete ordered transform metadata before builder preparation."""

    events: list[object] = []
    source = _local_hf_source(events, tmp_path, monkeypatch)
    if mismatch == "config":
        transforms: tuple[Transform, ...] = (
            _ConfiguredTransform(events, "configured", mode="actual"),
        )
        declared = ({"name": "configured", "mode": "declared"},)
    else:
        transforms = (
            _IdentityTransform(events, "first"),
            _IdentityTransform(events, "second"),
        )
        declared = ({"name": "second"}, {"name": "first"})

    with pytest.raises(
        ValueError,
        match="ordered transform build configuration does not match",
    ):
        DatasetPipeline(
            _RecordReader(source, events),
            transforms=transforms,
            builder=_builder(events),
        ).run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(transforms=declared),
        )

    assert events == [("resolve", tmp_path, False)]


def test_pipeline_force_resume_ignores_transform_implementation_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow code-owned transform metadata to drift during explicit recovery."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)
    transform = _ConfiguredTransform(events, "configured", mode="current")

    result = DatasetPipeline(
        _RecordReader(source, events),
        transforms=(transform,),
        builder=_builder(events),
    ).run(
        source=source_root,
        output=tmp_path / "output",
        spec=_spec(
            transforms=({"name": "configured", "mode": "checkpoint"},),
        ),
        force_resume=True,
    )

    assert isinstance(result, PublishedDataset)
    assert ("validate_build", "terminal", "synthetic") in events


def test_pipeline_force_resume_rejects_transform_name_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep transform names and order stable while ignoring implementation drift."""

    events: list[object] = []
    source = _local_hf_source(events, tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="ordered transform names do not match"):
        DatasetPipeline(
            _RecordReader(source, events),
            transforms=(_IdentityTransform(events, "current"),),
            builder=_builder(events),
        ).run(
            source=tmp_path,
            output=tmp_path / "output",
            spec=_spec(transforms=({"name": "checkpoint"},)),
            force_resume=True,
        )

    assert events == [("resolve", tmp_path, False)]


@pytest.mark.parametrize(
    ("source_relative", "output_relative", "message"),
    [
        ("source", "source/output", "must not overlap"),
        ("synthetic", ".", "must not overlap"),
    ],
)
def test_pipeline_rejects_output_dataset_at_source_location(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_relative: str,
    output_relative: str,
    message: str,
) -> None:
    """Keep build staging unequal to and outside the immutable source tree."""

    events: list[object] = []
    source_root = tmp_path / source_relative
    source_root.mkdir()
    source = _local_hf_source(events, source_root, monkeypatch)

    with pytest.raises(ValueError, match=message):
        DatasetPipeline(
            _RecordReader(source, events),
            builder=_builder(events),
        ).run(
            source=source_root,
            output=tmp_path / output_relative,
            spec=_spec(),
        )

    assert events == [("resolve", source_root, False)]


def test_pipeline_rejects_overlap_before_creating_output_parents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not mutate the validated source tree while rejecting bad output."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = _local_hf_source(events, source_root, monkeypatch)
    output = source_root / "new-parent" / "output"

    with pytest.raises(ValueError, match="must not overlap"):
        DatasetPipeline(
            _RecordReader(source, events),
            builder=_builder(events),
        ).run(
            source=source_root,
            output=output,
            spec=_spec(),
        )

    assert not output.parent.exists()
    assert events == [("resolve", source_root, False)]


def test_pipeline_creates_missing_output_parents_after_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide CLI-level parent creation without weakening direct builders."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = _local_hf_source(events, source_root, monkeypatch)
    output = tmp_path / "new-parent" / "nested" / "output"

    result = DatasetPipeline(
        _RecordReader(source, events),
        builder=_builder(events),
    ).run(
        source=source_root,
        output=output,
        spec=_spec(),
    )

    assert isinstance(result, PublishedDataset)
    assert result.root == output
    assert output.parent.is_dir()


def test_pipeline_accepts_normalized_matching_transform_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treat tuple and list JSON containers as one transform config."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)
    transform = _SequenceConfiguredTransform(events, "configured")

    result = DatasetPipeline(
        _RecordReader(source, events),
        transforms=(transform,),
        builder=_builder(events),
    ).run(
        source=source_root,
        output=tmp_path / "output",
        spec=_spec(
            transforms=({"name": "configured", "steps": ["decode", "map"]},),
        ),
    )

    assert isinstance(result, PublishedDataset)
    assert ("validate_build", "terminal", "synthetic") in events
    assert ("read", (1, 2)) in events


def test_pipeline_uses_bound_builder_for_transformed_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply asynchronous batch transforms and publish their records."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)
    reader = _RecordReader(source, events)
    transforms: tuple[Transform, ...] = (
        _BatchIdentityTransform(events, "batch"),
        _IdentityTransform(events, "identity"),
    )

    result = DatasetPipeline(
        reader,
        transforms=transforms,
        builder=_builder(events, "terminal"),
    ).run(
        source=source_root,
        strict=True,
        output=tmp_path / "output",
        spec=_spec(transforms=({"name": "batch"}, {"name": "identity"})),
    )

    assert isinstance(result, PublishedDataset)
    assert events[0] == ("resolve", source_root, True)
    assert [event for event in events if event[0] == "process_batch"] == [
        ("process_batch", ("00000001", "00000002")),
        ("process_batch", ("00000003", "00000004")),
    ]
    assert [event for event in events if event[0] == "transform"] == [
        ("transform", "batch", ("00000001", "00000002")),
        ("transform", "identity", ("00000001", "00000002")),
        ("transform", "batch", ("00000003", "00000004")),
        ("transform", "identity", ("00000003", "00000004")),
    ]
    assert events[-2:] == [
        (
            "finish",
            "terminal",
            ("00000001", "00000002", "00000003", "00000004"),
        ),
        ("close", "terminal"),
    ]


def test_pipeline_uses_rolling_session_for_record_independent_chain(
    tmp_path: Path,
) -> None:
    """Apply each complete independent chain as one rolling record task."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events, batch_size=2)
    transform = _RecordIdentityTransform(events, "record-local")
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(transforms=({"name": "record-local"},)),
        tmp_path / "output",
    )
    pipeline = DatasetPipeline(reader, transforms=(transform,))

    result = asyncio.run(pipeline._run_session(tmp_path, session))

    assert isinstance(result, PublishedDataset)
    assert ("process_record_stream", 2) in events
    assert not [event for event in events if event[0] == "process_batch"]
    assert [event for event in events if event[0] == "transform"] == [
        ("transform", "record-local", ("00000001",)),
        ("transform", "record-local", ("00000002",)),
        ("transform", "record-local", ("00000003",)),
        ("transform", "record-local", ("00000004",)),
    ]


def test_pipeline_uses_explicit_rolling_concurrency_override(
    tmp_path: Path,
) -> None:
    """Decouple active record chains from the source reader batch size."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events, batch_size=2)
    transform = _RecordIdentityTransform(events, "record-local")
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(transforms=({"name": "record-local"},)),
        tmp_path / "output",
    )
    pipeline = DatasetPipeline(
        reader,
        transforms=(transform,),
        max_in_flight=5,
    )

    asyncio.run(pipeline._run_session(tmp_path, session))

    assert ("process_record_stream", 5) in events


def test_record_transform_exception_rejects_only_that_record(tmp_path: Path) -> None:
    """Preserve earlier results and continue later records after one local error."""

    class Enrich(_RecordIdentityTransform):
        """Attach a durable marker before the failing stage."""

        async def apply(
            self, records: tuple[ProcessedRecord, ...]
        ) -> tuple[ProcessedRecord, ...]:
            return tuple(
                replace(record, metadata={**record.metadata, "enriched": True})
                for record in records
            )

    class FailOne(_RecordIdentityTransform):
        """Fail one record without affecting the others."""

        async def apply(
            self, records: tuple[ProcessedRecord, ...]
        ) -> tuple[ProcessedRecord, ...]:
            if records[0].id == "00000002":
                raise ValueError("one bad scene")
            return records

    events: list[object] = []
    transforms: tuple[Transform, ...] = (
        Enrich(events, "enrich"),
        FailOne(events, "fail_one"),
        _RecordIdentityTransform(events, "later"),
    )
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(transforms=tuple(transform.build_config() for transform in transforms)),
        tmp_path / "output",
    )

    asyncio.run(
        DatasetPipeline(
            _RecordReader(_LocalSource(events), events),
            transforms=transforms,
        )._run_session(tmp_path, session)
    )

    records = session._records
    assert len(records) == 4
    assert all(record.metadata["enriched"] is True for record in records)
    assert [record_is_rejected(record) for record in records] == [
        False,
        True,
        False,
        False,
    ]
    assert records[1].metadata["pipeline_rejection"] == {
        "schema_version": "pipeline/record_rejection/v1",
        "status": "rejected",
        "transform": "fail_one",
        "reason": "transform_exception:ValueError",
    }


def test_record_transport_errors_keep_the_run_level_guard(tmp_path: Path) -> None:
    """Uncaught typed network failures still stop after the configured streak."""

    class NetworkFailure(_RecordIdentityTransform):
        """Raise a typed network error for every record."""

        async def apply(
            self, records: tuple[ProcessedRecord, ...]
        ) -> tuple[ProcessedRecord, ...]:
            raise ProviderTransportExhaustedError(
                "provider unavailable",
                provider="planner-vlm",
                operation="chat.completions.create",
                attempts=3,
                http_status=502,
            )

    events: list[object] = []
    transform = NetworkFailure(events, "network")
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(transforms=({"name": "network"},)),
        tmp_path / "output",
    )

    with pytest.raises(ConsecutiveProviderTransportFailuresError):
        asyncio.run(
            DatasetPipeline(
                _RecordReader(_LocalSource(events), events),
                transforms=(transform,),
            )._run_session(tmp_path, session)
        )

    assert record_is_rejected(session._records[0])
    assert session._records[0].metadata["pipeline_provider_failure"]["status"] == (
        "transport_exhausted"
    )


def test_pipeline_rejects_invalid_rolling_concurrency() -> None:
    """Reject invalid execution limits before opening a source stream."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events, batch_size=2)

    with pytest.raises(ValueError, match="max_in_flight"):
        DatasetPipeline(reader, max_in_flight=0)


def test_pipeline_resets_failed_artifacts_before_record_recomputation(
    tmp_path: Path,
) -> None:
    """Replace stale sidecars only when the session requests record work."""

    events: list[object] = []
    store = LocalArtifactStore(tmp_path / "artifacts")
    store.scoped("00000001").put_bytes(
        "result",
        b"stale",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )
    reader = _RecordReader(_LocalSource(events), events, batch_size=2)
    transform = _ArtifactWritingTransform(events, "artifact", store)
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(transforms=({"name": "artifact"},)),
        tmp_path / "output",
    )

    asyncio.run(
        DatasetPipeline(reader, transforms=(transform,))._run_session(
            tmp_path,
            session,
        )
    )

    assert (tmp_path / "artifacts" / "00000001" / "result.bin").read_bytes() == (
        b"fresh"
    )


def test_pipeline_preserves_batch_path_when_any_transform_is_unmarked(
    tmp_path: Path,
) -> None:
    """Do not infer record independence from a stream-capable session."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events, batch_size=2)
    transforms: tuple[Transform, ...] = (
        _RecordIdentityTransform(events, "record-local"),
        _IdentityTransform(events, "batch-default"),
    )
    session = _RecordStreamSession(
        events,
        "terminal",
        _spec(
            transforms=(
                {"name": "record-local"},
                {"name": "batch-default"},
            )
        ),
        tmp_path / "output",
    )
    pipeline = DatasetPipeline(reader, transforms=transforms)

    result = asyncio.run(pipeline._run_session(tmp_path, session))

    assert isinstance(result, PublishedDataset)
    assert not [event for event in events if event[0] == "process_record_stream"]
    assert [event for event in events if event[0] == "process_batch"] == [
        ("process_batch", ("00000001", "00000002")),
        ("process_batch", ("00000003", "00000004")),
    ]


def test_pipeline_skips_rejected_records_in_every_later_transform() -> None:
    """Preserve rejected records while continuing active records in order."""

    events: list[object] = []
    records = (_record(1), _record(2), _record(3))
    pipeline = DatasetPipeline(
        _RecordReader(_LocalSource(events), events),
        transforms=(
            _RejectingTransform(events, "gate", {"00000002"}),
            _IdentityTransform(events, "expensive"),
        ),
    )

    output = asyncio.run(pipeline._apply_batch(records))

    assert tuple(record.id for record in output) == (
        "00000001",
        "00000002",
        "00000003",
    )
    assert not record_is_rejected(output[0])
    assert record_is_rejected(output[1])
    assert not record_is_rejected(output[2])
    assert events == [
        (
            "transform",
            "gate",
            ("00000001", "00000002", "00000003"),
        ),
        ("transform", "expensive", ("00000001", "00000003")),
    ]


def test_pipeline_does_not_call_later_transform_for_all_rejected_batch() -> None:
    """Advance to publication when no active record remains in the batch."""

    events: list[object] = []
    records = (_record(1), _record(2))
    pipeline = DatasetPipeline(
        _RecordReader(_LocalSource(events), events),
        transforms=(
            _RejectingTransform(
                events,
                "gate",
                {"00000001", "00000002"},
            ),
            _IdentityTransform(events, "expensive"),
        ),
    )

    output = asyncio.run(pipeline._apply_batch(records))

    assert all(record_is_rejected(record) for record in output)
    assert events == [
        ("transform", "gate", ("00000001", "00000002")),
    ]


def test_pipeline_builds_reader_records_without_transforms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish a canonical recipe stream without inventing an identity transform."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)

    result = DatasetPipeline(
        _RecordReader(source, events),
        builder=_builder(events, "terminal"),
    ).run(
        source=source_root,
        output=tmp_path / "output",
        spec=_spec(),
    )

    assert isinstance(result, PublishedDataset)
    assert not [event for event in events if event[0] == "transform"]
    assert (
        "finish",
        "terminal",
        (
            "00000001",
            "00000002",
            "00000003",
            "00000004",
        ),
    ) in events


def test_pipeline_returns_existing_publication_without_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse an existing publication before opening the canonical reader."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)
    reader = _RecordReader(source, events)
    published = PublishedDataset("synthetic", "a" * 64, tmp_path / "published")

    result = DatasetPipeline(
        reader,
        builder=_builder(events, published=published),
    ).run(
        source=source_root,
        output=tmp_path / "output",
        spec=_spec(),
    )

    assert result is published
    assert not reader.closed
    assert not [event for event in events if event[0] == "read"]


def test_pipeline_closes_build_session_after_transform_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release reader and builder resources when a transform raises."""

    events: list[object] = []
    source_root = tmp_path / "source"
    source = _local_hf_source(events, source_root, monkeypatch)
    reader = _RecordReader(source, events)
    transform = _FailingTransform(events, "failing")

    with pytest.raises(RuntimeError, match="transform failed"):
        DatasetPipeline(
            reader,
            transforms=(transform,),
            builder=_builder(events),
        ).run(
            source=source_root,
            output=tmp_path / "output",
            spec=_spec(transforms=({"name": "failing"},)),
        )

    assert reader.closed
    assert events[-1] == ("close", "terminal")


def test_pipeline_preflights_before_opening_source_reader(tmp_path: Path) -> None:
    """Validate runtime dependencies before consuming the first source batch."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events)
    transform = _PreflightTransform(events, "checked")
    session = _RecordSession(
        events,
        "terminal",
        _spec(transforms=({"name": "checked"},)),
        tmp_path / "output",
    )

    result = asyncio.run(
        DatasetPipeline(reader, transforms=(transform,))._run_session(
            tmp_path,
            session,
        )
    )

    assert isinstance(result, PublishedDataset)
    assert events.index(("preflight", "checked")) < events.index(("read", (1, 2)))
    assert events[-1] == ("close", "terminal")


def test_pipeline_closes_session_without_reading_when_preflight_fails(
    tmp_path: Path,
) -> None:
    """Release the build lock while leaving the lazy source untouched."""

    events: list[object] = []
    reader = _RecordReader(_LocalSource(events), events)
    transform = _PreflightTransform(
        events,
        "checked",
        failure=RuntimeError("missing checkpoint"),
    )
    session = _RecordSession(
        events,
        "terminal",
        _spec(transforms=({"name": "checked"},)),
        tmp_path / "output",
    )

    with pytest.raises(RuntimeError, match="missing checkpoint"):
        asyncio.run(
            DatasetPipeline(reader, transforms=(transform,))._run_session(
                tmp_path,
                session,
            )
        )

    assert events == [("preflight", "checked"), ("close", "terminal")]
    assert reader.closed is False
