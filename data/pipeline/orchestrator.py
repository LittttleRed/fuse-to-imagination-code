"""Streaming dataset pipeline orchestration from resolution through publication."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Generator, Sequence
from contextlib import closing
from pathlib import Path

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.wds import WDSBuilder
from data.pipeline.provider_failure import (
    ConsecutiveProviderTransportFailureGuard,
    mark_provider_transport_failure,
)
from data.pipeline.record import ProcessedRecord
from data.pipeline.rejection import reject_record, record_is_rejected
from data.pipeline.source.base import SourceReader
from data.pipeline.transform import Transform
from data.utils.async_cpu import run_io_bound, run_source_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.fs import durable_mkdir_parents
from data.utils.json import canonical_json_text, normalize_json
from data.utils.provider_failure import ProviderTransportExhaustedError
from data.utils.provider_telemetry import provider_call_scope
from data.wds.spec import WDSBuildSpec


_LOGGER = logging.getLogger(__name__)


def _canonical_transform_configs(
    transforms: tuple[Transform, ...],
) -> tuple[dict[str, object], ...]:
    """Return validated canonical build metadata for actual transforms."""

    configs: list[dict[str, object]] = []
    for transform in transforms:
        config = normalize_json(transform.build_config())
        if not isinstance(config, dict):
            raise TypeError(
                f"transform {transform.name!r} build_config must return a JSON object"
            )
        configs.append(config)
    return tuple(configs)


class DatasetPipeline:
    """Resolve and transform one source stream, publishing terminal output as WDS."""

    def __init__(
        self,
        reader: SourceReader[ProcessedRecord],
        *,
        transforms: tuple[Transform, ...] = (),
        builder: WDSBuilder[ProcessedRecord] | None = None,
        max_consecutive_provider_transport_failures: int = 2,
        max_in_flight: int | None = None,
    ) -> None:
        """Bind a canonical reader, asynchronous transforms, and terminal builder."""

        self._reader = reader
        self._transforms = transforms
        self._builder = builder
        if max_in_flight is not None and (
            type(max_in_flight) is not int or max_in_flight <= 0
        ):
            raise ValueError("max_in_flight must be a positive integer when provided")
        self._max_in_flight = max_in_flight
        self._provider_failure_guard = ConsecutiveProviderTransportFailureGuard(
            max_consecutive_provider_transport_failures
        )
        self._artifact_stores = _transform_artifact_stores(transforms)
        self._prepared_artifact_scopes: set[str] = set()

    def run(
        self,
        *,
        source: Path | None = None,
        strict: bool = False,
        output: Path | None = None,
        spec: WDSBuildSpec | None = None,
        force_build_from_scratch: bool = False,
        force_resume: bool = False,
    ) -> Path | PublishedDataset:
        """Resolve only, or publish configured transform output as Project WDS."""

        if output is None and spec is None:
            if self._transforms:
                raise ValueError(
                    "output and spec are required when transforms are configured"
                )
            if force_build_from_scratch:
                raise ValueError(
                    "force_build_from_scratch requires a publication build"
                )
            if force_resume:
                raise ValueError("force_resume requires a publication build")
            return self._reader.source.resolve(source, strict=strict)

        if output is None:
            raise ValueError("output is required when spec is configured")
        if spec is None:
            raise ValueError("spec is required when output is configured")
        if self._builder is None:
            raise ValueError("builder is required for publication")

        root = self._reader.source.resolve(source, strict=strict)
        self._validate_build_binding(spec, force_resume=force_resume)
        prepared_output = self._prepare_output(root, output)

        prepared = self._builder.prepare(
            spec,
            prepared_output,
            force_build_from_scratch=force_build_from_scratch,
        )
        if isinstance(prepared, PublishedDataset):
            return prepared
        return asyncio.run(self._run_session(root, prepared))

    def _preflight_transforms(self) -> None:
        """Fail before source reads when a transform exposes runtime checks."""

        for transform in self._transforms:
            preflight = getattr(transform, "preflight", None)
            if preflight is None:
                continue
            if not callable(preflight):
                raise TypeError(
                    f"transform {transform.name!r} preflight must be callable"
                )
            result = preflight()
            if result is not None:
                raise TypeError(
                    f"transform {transform.name!r} preflight must return None"
                )

    async def _run_session(
        self,
        root: Path,
        session: DatasetBuildSession[ProcessedRecord],
    ) -> PublishedDataset:
        """Batch-transform only source records missing durable checkpoints."""

        with closing(session):
            self._prepared_artifact_scopes.clear()
            self._preflight_transforms()
            batches = self._reader.read(root)
            try:
                return await self._process_batches(session, batches)
            finally:
                if session.reads_source_on_dedicated_io_thread:
                    await run_source_io_bound(
                        batches.close,
                        task_name="pipeline.close_source_reader",
                    )
                else:
                    batches.close()

    async def _process_batches(
        self,
        session: DatasetBuildSession[ProcessedRecord],
        batches: Generator[tuple[ProcessedRecord, ...], None, None],
    ) -> PublishedDataset:
        """Process one opened source iterator inside the session lifetime."""

        if self._uses_record_stream(session):
            await session.process_record_stream(
                batches,
                self._apply_record,
                max_in_flight=self._max_in_flight or self._reader.batch_size,
            )
            return session.finish()
        for source_records in batches:
            await session.process_batch(
                source_records,
                self._apply_missing_batch,
            )
        return session.finish()

    def _uses_record_stream(
        self,
        session: DatasetBuildSession[ProcessedRecord],
    ) -> bool:
        """Enable rolling work only for explicitly record-local transform chains."""

        return (
            bool(self._transforms)
            and session.supports_record_stream
            and all(
                getattr(transform, "record_independent", False) is True
                for transform in self._transforms
            )
        )

    async def _apply_record(self, record: ProcessedRecord) -> ProcessedRecord:
        """Apply the unchanged transform chain to one independent record."""

        await self._prepare_artifact_scopes((record,))
        transformed = await self._apply_batch((record,))
        if len(transformed) != 1:
            raise RuntimeError("record-local transform chain changed cardinality")
        return transformed[0]

    async def _apply_missing_batch(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Reset stale sidecars before transforming records without checkpoints."""

        await self._prepare_artifact_scopes(records)
        return await self._apply_batch(records)

    async def _prepare_artifact_scopes(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> None:
        """Clear each record's failed-run artifacts once per pipeline invocation."""

        pending_scope_ids: list[str] = []
        for record in records:
            scope_id = record.id
            if scope_id in self._prepared_artifact_scopes:
                continue
            self._prepared_artifact_scopes.add(scope_id)
            pending_scope_ids.append(scope_id)
        if pending_scope_ids:
            await run_io_bound(
                _reset_artifact_scopes,
                self._artifact_stores,
                tuple(pending_scope_ids),
                task_name="pipeline.reset_artifact_scopes",
            )

    def _validate_build_binding(
        self,
        spec: WDSBuildSpec,
        *,
        force_resume: bool,
    ) -> None:
        """Validate the live source and transform chain against declared provenance."""

        if len(spec.inputs) != 1:
            raise ValueError("resumable source builds currently require one input")

        self._reader.source.validate_input(spec.inputs[0])

        actual_transforms = _canonical_transform_configs(self._transforms)
        expected_transforms = tuple(
            normalize_json(config) for config in spec.transforms
        )
        if force_resume:
            actual_names = tuple(config["name"] for config in actual_transforms)
            expected_names = tuple(config["name"] for config in expected_transforms)
            if actual_names != expected_names:
                raise ValueError(
                    "ordered transform names do not match force-resume parameters: "
                    f"actual={canonical_json_text(actual_names)}, "
                    f"expected={canonical_json_text(expected_names)}"
                )
            return
        if actual_transforms != expected_transforms:
            raise ValueError(
                "ordered transform build configuration does not match "
                "spec.transforms: "
                f"actual={canonical_json_text(actual_transforms)}, "
                f"expected={canonical_json_text(expected_transforms)}"
            )

    @staticmethod
    def _prepare_output(
        source_root: Path,
        output: Path,
    ) -> Path:
        """Validate separation, then durably create only the output parent."""

        resolved_source = source_root.expanduser().resolve()
        absolute_output = Path(os.path.abspath(output.expanduser()))
        if not absolute_output.name:
            raise ValueError("output must name one final dataset directory")
        resolved_output = absolute_output.resolve()
        if (
            resolved_output == resolved_source
            or resolved_source in resolved_output.parents
            or resolved_output in resolved_source.parents
        ):
            raise ValueError("output dataset and source root must not overlap")
        try:
            parent = durable_mkdir_parents(absolute_output.parent)
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot prepare output parent: {error}") from error
        return parent / absolute_output.name

    async def _apply_batch(
        self,
        source_records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Apply transforms to active records and preserve rejected records."""

        records = source_records
        if not records:
            return ()
        for transform in self._transforms:
            active_indices = tuple(
                index
                for index, record in enumerate(records)
                if not record_is_rejected(record)
            )
            if not active_indices:
                continue
            active_records = tuple(records[index] for index in active_indices)
            record_id = (
                active_records[0].record_id if len(active_records) == 1 else None
            )
            try:
                with provider_call_scope(record_id=record_id, stage=transform.name):
                    transformed = await transform.apply(active_records)
                if not isinstance(transformed, tuple) or not all(
                    isinstance(record, ProcessedRecord) for record in transformed
                ):
                    raise TypeError(
                        f"transform {transform.name!r} must return a tuple of "
                        "ProcessedRecord values"
                    )
                if len(transformed) != len(active_records):
                    raise ValueError(
                        f"transform {transform.name!r} must preserve batch cardinality"
                    )
                for record in transformed:
                    record_is_rejected(record)
            except ProviderTransportExhaustedError as error:
                if len(active_records) != 1:
                    raise
                failed = mark_provider_transport_failure(
                    active_records[0],
                    transform=transform.name,
                    error=error,
                )
                transformed = (
                    reject_record(
                        failed,
                        transform=transform.name,
                        reason="provider_transport_exhausted",
                    ),
                )
            except Exception as error:
                if len(active_records) != 1:
                    raise
                _LOGGER.exception(
                    "Rejecting record %s after %s failed with %s",
                    active_records[0].record_id,
                    transform.name,
                    type(error).__name__,
                )
                transformed = (
                    reject_record(
                        active_records[0],
                        transform=transform.name,
                        reason=f"transform_exception:{type(error).__name__}",
                    ),
                )

            merged = list(records)
            for index, record in zip(active_indices, transformed, strict=True):
                merged[index] = record
            records = tuple(merged)
        for record in records:
            self._provider_failure_guard.observe(record)
        return records


def _transform_artifact_stores(
    transforms: Sequence[Transform],
) -> tuple[LocalArtifactStore, ...]:
    """Collect distinct runtime stores exposed by one transform chain."""

    stores: list[LocalArtifactStore] = []
    seen: set[int] = set()
    for transform in transforms:
        resolver = getattr(transform, "artifact_stores", None)
        if resolver is None:
            continue
        if not callable(resolver):
            raise TypeError("transform.artifact_stores must be callable")
        values = resolver()
        if not isinstance(values, tuple):
            raise TypeError("transform.artifact_stores must return a tuple")
        for store in values:
            if not isinstance(store, LocalArtifactStore):
                raise TypeError("transform artifact stores must be LocalArtifactStore")
            if id(store) in seen:
                continue
            seen.add(id(store))
            stores.append(store)
    return tuple(stores)


def _reset_artifact_scopes(
    stores: tuple[LocalArtifactStore, ...],
    scope_ids: tuple[str, ...],
) -> None:
    """Reset claimed record scopes in canonical record-then-store order."""

    for scope_id in scope_ids:
        for store in stores:
            store.reset_scope(scope_id)
