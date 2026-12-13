"""Record-preserving target-view synthesis transform."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

from data.combine_bev.contracts.manifest import COMBINE_BEV_METADATA_KEY
from data.combine_bev.transforms import (
    DERIVED_METADATA_KEY as COMBINE_BEV_DERIVED_METADATA_KEY,
    ESTIMATED_EVIDENCE_KEY,
    VISUAL_TRAJECTORY_KEY,
)
from data.combine_bev.terminal import (
    COMBINE_BEV_REJECTION_REASON,
    combine_bev_accepted_helper_ids,
    combine_bev_is_reasoning_usable,
    combine_bev_is_usable,
    combine_bev_terminal_status,
)
from data.pipeline.concurrency import map_batch_concurrently
from data.pipeline.provider_failure import mark_provider_transport_failure
from data.pipeline.record import ProcessedRecord
from data.pipeline.rejection import reject_record
from data.spatial_interleave.contracts import (
    TARGET_VIEW_KEY,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.metadata import with_derived_payload
from data.target_view.contracts.config import TargetViewConfig
from data.target_view.contracts.result import (
    TARGET_VIEW_RESULT_SCHEMA,
    TargetViewResult,
)
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.component import component_identity
from data.utils.provider_failure import (
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
)


TARGET_VIEW_TRANSFORM_NAME = "generate_target_view"


class TargetViewEngine(Protocol):
    """Record-local state machine that constructs one target-view result."""

    name: str

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_evidence: Mapping[str, object],
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewResult:
        """Construct one terminal result from frozen upstream dependencies."""


@dataclass(frozen=True)
class TargetViewSynthesisTransform:
    """Construct target views concurrently across one active reader batch."""

    record_independent: ClassVar[bool] = True
    engine: TargetViewEngine
    config: TargetViewConfig = field(default_factory=TargetViewConfig)
    name: str = TARGET_VIEW_TRANSFORM_NAME

    def __post_init__(self) -> None:
        """Validate engine identity and the owned algorithm configuration."""

        component_identity(self.engine)
        if not isinstance(self.config, TargetViewConfig):
            raise TypeError("config must be TargetViewConfig")

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Construct target-view payloads in source order and cardinality."""

        return await map_batch_concurrently(records, self._transform_record)

    async def _transform_record(self, record: ProcessedRecord) -> ProcessedRecord:
        """Construct and attach one independent target-view result."""

        manifest = SpatialInterleaveManifest.from_record(record)
        evidence = _combine_bev_derived_payload(record, ESTIMATED_EVIDENCE_KEY)
        trajectory = _combine_bev_derived_payload(record, VISUAL_TRAJECTORY_KEY)
        trajectory_status = combine_bev_terminal_status(trajectory)
        target_view_eligible = combine_bev_is_usable(trajectory)
        reasoning_usable = combine_bev_is_reasoning_usable(trajectory)
        transport_error: ProviderTransportExhaustedError | None = None
        if not target_view_eligible:
            result = _upstream_terminal_result(
                record=record,
                manifest=manifest,
                evidence=evidence,
                trajectory=trajectory,
                trajectory_status=trajectory_status,
            )
        else:
            try:
                result = await self.engine.construct(
                    record,
                    manifest,
                    evidence,
                    trajectory,
                )
            except ProviderTransportExhaustedError as error:
                transport_error = error
                result = _provider_transport_abstention(
                    record=record,
                    manifest=manifest,
                    evidence=evidence,
                    trajectory=trajectory,
                    error=error,
                )
            except TimeoutError:
                transport_error = ProviderTransportExhaustedError(
                    "target-view provider request timed out",
                    provider=self.engine.name,
                    operation="target_view.construct",
                    attempts=1,
                )
                result = _provider_transport_abstention(
                    record=record,
                    manifest=manifest,
                    evidence=evidence,
                    trajectory=trajectory,
                    error=transport_error,
                )
            except ProviderContentRejectedError as error:
                result = _provider_content_abstention(
                    record=record,
                    manifest=manifest,
                    evidence=evidence,
                    trajectory=trajectory,
                    error=error,
                )
        if not isinstance(result, TargetViewResult):
            raise TypeError("target-view engine must return TargetViewResult")
        next_record = with_derived_payload(record, TARGET_VIEW_KEY, result.to_dict())
        if transport_error is not None:
            next_record = mark_provider_transport_failure(
                next_record,
                transform=self.name,
                error=transport_error,
            )
        if not reasoning_usable:
            return reject_record(
                next_record,
                transform=self.name,
                reason=COMBINE_BEV_REJECTION_REASON,
            )
        if not target_view_eligible:
            return next_record
        materialize_record = getattr(self.engine, "materialize_record", None)
        if materialize_record is None:
            if result.status == "accepted":
                raise ValueError(
                    "accepted target-view result requires engine materialization"
                )
            return next_record
        if not callable(materialize_record):
            raise TypeError("target-view engine.materialize_record must be callable")
        materialized = await run_io_bound(
            materialize_record,
            next_record,
            result,
            task_name="target_view.materialize_record",
        )
        if not isinstance(materialized, ProcessedRecord):
            raise TypeError("target-view materializer must return ProcessedRecord")
        return materialized

    def build_config(self) -> Mapping[str, object]:
        """Return complete target-view algorithm and execution identity."""

        return {
            "name": self.name,
            "engine": component_identity(self.engine),
            "config": {
                "schema_version": TARGET_VIEW_RESULT_SCHEMA,
                "execution": "concurrent_per_reader_batch",
                **self.config.to_dict(),
            },
        }

    def preflight(self) -> None:
        """Validate local model runtimes before the first source record."""

        preflight = getattr(self.engine, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("target-view engine preflight must be callable")
        result = preflight()
        if result is not None:
            raise TypeError("target-view engine preflight must return None")

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose runtime sidecar ownership without changing build identity."""

        store = getattr(self.engine, "artifact_store", None)
        if store is None:
            return ()
        if not isinstance(store, LocalArtifactStore):
            raise TypeError(
                "target-view engine artifact_store must be LocalArtifactStore"
            )
        return (store,)


def _combine_bev_derived_payload(
    record: ProcessedRecord,
    key: str,
) -> Mapping[str, object]:
    """Read one required Combine-BEV dependency from a canonical record."""

    combine_bev = record.metadata.get(COMBINE_BEV_METADATA_KEY)
    if not isinstance(combine_bev, Mapping):
        raise ValueError(f"record metadata requires {COMBINE_BEV_METADATA_KEY!r}")
    derived = combine_bev.get(COMBINE_BEV_DERIVED_METADATA_KEY)
    if not isinstance(derived, Mapping) or key not in derived:
        raise ValueError(f"record is missing Combine-BEV derived payload: {key}")
    payload = derived[key]
    if not isinstance(payload, Mapping):
        raise TypeError(f"{key} payload must be a JSON object")
    return payload


def _upstream_terminal_result(
    *,
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    evidence: Mapping[str, object],
    trajectory: Mapping[str, object],
    trajectory_status: str,
) -> TargetViewResult:
    """Return a target-view skip or abstention without provider calls."""

    evidence_status = evidence.get("status")
    if not isinstance(evidence_status, str) or not evidence_status:
        evidence_status = "unknown"
    accepted_helper_ids = combine_bev_accepted_helper_ids(trajectory)
    partial_prefix = bool(accepted_helper_ids)
    return TargetViewResult(
        status="skipped" if partial_prefix else "abstained",
        reason=(
            "skipped_target_view_partial_bev_prefix"
            if partial_prefix
            else "abstained_target_view_combine_bev_not_successful"
        ),
        record_id=record.record_id,
        question=manifest.question,
        method="stage7_frozen_scene_target_view",
        dependencies={
            "combine_bev_evidence_status": evidence_status,
            "combine_bev_trajectory_status": trajectory_status,
            "source_image_ids": [image.image_id for image in manifest.images],
            "accepted_bev_helper_ids": list(accepted_helper_ids),
            "reasoning_prefix_usable": partial_prefix,
        },
    )


def _provider_transport_abstention(
    *,
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    evidence: Mapping[str, object],
    trajectory: Mapping[str, object],
    error: ProviderTransportExhaustedError,
) -> TargetViewResult:
    """Preserve usable BEV state when a target-view API remains unavailable."""

    evidence_status = evidence.get("status")
    if not isinstance(evidence_status, str) or not evidence_status:
        evidence_status = "unknown"
    return TargetViewResult(
        status="abstained",
        reason="abstained_target_view_provider_transport_exhausted",
        record_id=record.record_id,
        question=manifest.question,
        method="stage7_direct_planner_target_view",
        dependencies={
            "combine_bev_evidence_status": evidence_status,
            "combine_bev_trajectory_status": combine_bev_terminal_status(trajectory),
            "source_image_ids": [image.image_id for image in manifest.images],
            "accepted_bev_helper_ids": list(
                combine_bev_accepted_helper_ids(trajectory)
            ),
            "provider_failure": error.to_dict(),
        },
    )


def _provider_content_abstention(
    *,
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    evidence: Mapping[str, object],
    trajectory: Mapping[str, object],
    error: ProviderContentRejectedError,
) -> TargetViewResult:
    """Preserve usable BEV state after an explicit provider content rejection."""

    evidence_status = evidence.get("status")
    if not isinstance(evidence_status, str) or not evidence_status:
        evidence_status = "unknown"
    return TargetViewResult(
        status="abstained",
        reason="abstained_target_view_provider_content_rejected",
        record_id=record.record_id,
        question=manifest.question,
        method="stage7_direct_planner_target_view",
        dependencies={
            "combine_bev_evidence_status": evidence_status,
            "combine_bev_trajectory_status": combine_bev_terminal_status(trajectory),
            "source_image_ids": [image.image_id for image in manifest.images],
            "accepted_bev_helper_ids": list(
                combine_bev_accepted_helper_ids(trajectory)
            ),
            "provider_failure": error.to_dict(),
        },
    )
