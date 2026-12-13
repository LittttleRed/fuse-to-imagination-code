"""Record-preserving transforms for Combine-BEV trajectory construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar, Protocol

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    CombineBevManifest,
)
from data.combine_bev.difficulty import (
    classify_spatial_difficulty,
    with_spatial_difficulty,
)
from data.combine_bev.provider_identity import provider_identity
from data.combine_bev.terminal import (
    COMBINE_BEV_REJECTION_REASON,
    combine_bev_is_reasoning_usable,
)
from data.pipeline.concurrency import map_batch_concurrently
from data.pipeline.provider_failure import mark_provider_transport_failure_payload
from data.pipeline.record import ProcessedRecord
from data.pipeline.rejection import reject_record
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.json import freeze_json, normalize_json


DERIVED_METADATA_KEY = "derived"
ESTIMATED_EVIDENCE_KEY = "estimated_evidence"
VISUAL_TRAJECTORY_KEY = "visual_trajectory"
VGGT_TRANSFORM_NAME = "prepare_vggt_evidence"
PLAN_BEV_TRAJECTORY_TRANSFORM_NAME = "plan_bev_trajectory"


class VGGTEvidenceProvider(Protocol):
    """Provider that prepares frozen VGGT geometry evidence for one record."""

    name: str

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
    ) -> Mapping[str, object]:
        """Return portable estimated-evidence metadata for one record."""


class VisualTrajectoryProvider(Protocol):
    """Provider that constructs and verifies one visual trajectory candidate."""

    name: str

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return portable visual-trajectory metadata for one record."""


@dataclass(frozen=True)
class VGGTTransform:
    """Attach VGGT spatial evidence to each canonical record."""

    record_independent: ClassVar[bool] = True
    provider: VGGTEvidenceProvider
    config: Mapping[str, object] = field(default_factory=dict)
    name: str = VGGT_TRANSFORM_NAME

    def __post_init__(self) -> None:
        """Freeze transform configuration and validate provider identity."""

        _validate_provider(self.provider)
        config = freeze_json(self.config)
        if not isinstance(config, Mapping):
            raise TypeError("transform config must be a JSON object")
        object.__setattr__(self, "config", config)

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Prepare VGGT evidence while preserving order and cardinality."""

        transformed: list[ProcessedRecord] = []
        for record in records:
            manifest = CombineBevManifest.from_record(record)
            evidence = await self.provider.prepare(record, manifest)
            difficulty = classify_spatial_difficulty(
                source_image_count=len(manifest.images),
                camera_context=evidence.get("camera_context"),
            )
            transformed.append(
                with_spatial_difficulty(
                    _with_derived_payload(record, ESTIMATED_EVIDENCE_KEY, evidence),
                    difficulty,
                )
            )
        return tuple(transformed)

    def build_config(self) -> Mapping[str, object]:
        """Return immutable build metadata for this transform invocation."""

        return _build_config(self.name, self.provider, self.config)

    def preflight(self) -> None:
        """Validate optional provider runtime requirements before source reads."""

        _run_provider_preflight(self.provider)

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose runtime sidecar ownership without changing build identity."""

        return _provider_artifact_stores(self.provider)


@dataclass(frozen=True)
class PlanAndGenerateBevTrajectoryTransform:
    """Attach one visual trajectory candidate to each canonical record."""

    record_independent: ClassVar[bool] = True
    provider: VisualTrajectoryProvider
    config: Mapping[str, object] = field(default_factory=dict)
    name: str = PLAN_BEV_TRAJECTORY_TRANSFORM_NAME

    def __post_init__(self) -> None:
        """Freeze transform configuration and validate provider identity."""

        _validate_provider(self.provider)
        config = freeze_json(self.config)
        if not isinstance(config, Mapping):
            raise TypeError("transform config must be a JSON object")
        object.__setattr__(self, "config", config)

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Construct trajectories concurrently across the active reader batch."""

        return await map_batch_concurrently(records, self._transform_record)

    async def _transform_record(self, record: ProcessedRecord) -> ProcessedRecord:
        """Construct and materialize one independent record trajectory."""

        manifest = CombineBevManifest.from_record(record)
        evidence = _derived_payload(record, ESTIMATED_EVIDENCE_KEY)
        trajectory = await self.provider.construct(record, manifest, evidence)
        next_record = _with_derived_payload(
            record,
            VISUAL_TRAJECTORY_KEY,
            trajectory,
        )
        materialize_record = getattr(self.provider, "materialize_record", None)
        if materialize_record is not None:
            if not callable(materialize_record):
                raise TypeError("provider.materialize_record must be callable")
            next_record = await run_io_bound(
                materialize_record,
                next_record,
                trajectory,
                task_name="combine_bev.materialize_record",
            )
        provider_failure = _trajectory_transport_failure(trajectory)
        if provider_failure is not None:
            next_record = mark_provider_transport_failure_payload(
                next_record,
                transform=self.name,
                failure=provider_failure,
            )
        if not combine_bev_is_reasoning_usable(trajectory):
            return reject_record(
                next_record,
                transform=self.name,
                reason=COMBINE_BEV_REJECTION_REASON,
            )
        return next_record

    def build_config(self) -> Mapping[str, object]:
        """Return immutable build metadata for this transform invocation."""

        return _build_config(
            self.name,
            self.provider,
            {
                **self.config,
                "execution": "concurrent_per_reader_batch",
            },
        )

    def preflight(self) -> None:
        """Validate optional provider runtime requirements before source reads."""

        _run_provider_preflight(self.provider)

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose runtime sidecar ownership without changing build identity."""

        return _provider_artifact_stores(self.provider)


def _validate_provider(provider: object) -> None:
    """Require one provider with a stable non-empty name."""

    name = getattr(provider, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError("provider.name must be a non-empty string")


def _provider_artifact_stores(provider: object) -> tuple[LocalArtifactStore, ...]:
    """Return one optional provider-owned local artifact store."""

    store = getattr(provider, "artifact_store", None)
    if store is None:
        return ()
    if not isinstance(store, LocalArtifactStore):
        raise TypeError("provider.artifact_store must be LocalArtifactStore")
    return (store,)


def _run_provider_preflight(provider: object) -> None:
    """Invoke one optional synchronous provider preflight contract."""

    preflight = getattr(provider, "preflight", None)
    if preflight is None:
        return
    if not callable(preflight):
        raise TypeError("provider.preflight must be callable")
    result = preflight()
    if result is not None:
        raise TypeError("provider.preflight must return None")


def _build_config(
    name: str,
    provider: object,
    config: Mapping[str, object],
) -> Mapping[str, object]:
    """Build portable transform identity metadata."""

    return {
        "name": name,
        "provider": provider_identity(provider),
        "config": normalize_json(config),
    }


def _combine_bev_metadata(record: ProcessedRecord) -> dict[str, object]:
    """Return a mutable normalized copy of the Combine-BEV metadata."""

    metadata = normalize_json(record.metadata)
    if not isinstance(metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")
    payload = metadata.get(COMBINE_BEV_METADATA_KEY)
    if not isinstance(payload, Mapping):
        raise ValueError(f"record metadata requires {COMBINE_BEV_METADATA_KEY!r}")
    return dict(payload)


def _with_derived_payload(
    record: ProcessedRecord,
    key: str,
    payload: Mapping[str, object],
) -> ProcessedRecord:
    """Return one record with an added derived Combine-BEV payload."""

    if not isinstance(payload, Mapping):
        raise TypeError(f"{key} payload must be a JSON object")

    record_metadata = normalize_json(record.metadata)
    if not isinstance(record_metadata, Mapping):
        raise TypeError("record metadata must be a JSON object")

    combine_bev = _combine_bev_metadata(record)
    derived = combine_bev.get(DERIVED_METADATA_KEY, {})
    if not isinstance(derived, Mapping):
        raise TypeError(f"{DERIVED_METADATA_KEY} must be a JSON object")

    next_derived = dict(derived)
    next_derived[key] = normalize_json(payload)
    combine_bev[DERIVED_METADATA_KEY] = next_derived

    next_metadata = dict(record_metadata)
    next_metadata[COMBINE_BEV_METADATA_KEY] = combine_bev
    return replace(record, metadata=next_metadata)


def _derived_payload(
    record: ProcessedRecord,
    key: str,
) -> Mapping[str, object]:
    """Read one derived Combine-BEV payload from a record."""

    combine_bev = _combine_bev_metadata(record)
    derived = combine_bev.get(DERIVED_METADATA_KEY)
    if not isinstance(derived, Mapping) or key not in derived:
        raise ValueError(f"record is missing derived payload: {key}")
    payload = derived[key]
    if not isinstance(payload, Mapping):
        raise TypeError(f"{key} payload must be a JSON object")
    return payload


def _trajectory_transport_failure(
    trajectory: Mapping[str, object],
) -> Mapping[str, object] | None:
    """Read retry-exhaustion diagnostics from one terminal trajectory."""

    state = trajectory.get("state")
    if not isinstance(state, Mapping):
        raise TypeError("visual trajectory state must be a JSON object")
    failure = state.get("failure")
    if not isinstance(failure, Mapping):
        return None
    if failure.get("error_type") != "ProviderTransportExhaustedError":
        return None
    return failure
