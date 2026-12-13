"""Record-preserving transforms for spatial interleave reasoning data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal, Protocol, TypeAlias

from data.combine_bev.contracts.manifest import COMBINE_BEV_METADATA_KEY
from data.combine_bev.transforms import (
    DERIVED_METADATA_KEY as COMBINE_BEV_DERIVED_METADATA_KEY,
    ESTIMATED_EVIDENCE_KEY,
    VISUAL_TRAJECTORY_KEY,
)
from data.combine_bev.terminal import (
    COMBINE_BEV_REJECTION_REASON,
    combine_bev_is_reasoning_usable,
)
from data.pipeline.concurrency import map_batch_concurrently
from data.pipeline.provider_failure import mark_provider_transport_failure
from data.pipeline.record import ProcessedRecord, RecordItem
from data.pipeline.rejection import reject_record
from data.spatial_interleave.contracts import (
    INTERLEAVE_REASONING_KEY,
    STATIC_SCENE_COMPATIBILITY_KEY,
    STATIC_SCENE_COMPATIBILITY_SCHEMA,
    TARGET_VIEW_KEY,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.metadata import derived_payload, with_derived_payload
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.component import component_identity
from data.utils.json import freeze_json, normalize_json
from data.utils.provider_failure import (
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
)


STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME = "classify_static_scene_compatibility"
STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION = "v3"
STATIC_SCENE_REJECTION_REASON = "requires_dynamic_scene_reasoning"
INTERLEAVE_REASONING_TRANSFORM_NAME = "write_interleave_reasoning"

StaticSceneDecision: TypeAlias = Literal["pass", "reject"]


class StaticSceneCompatibilityProvider(Protocol):
    """Provider that classifies whether one task admits a static 3D scene."""

    name: str

    async def classify(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
    ) -> StaticSceneDecision:
        """Return the strict binary task decision for one record."""


class InterleaveReasoningProvider(Protocol):
    """Provider that writes final text-image interleave reasoning."""

    name: str

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_evidence: Mapping[str, object],
        bev_trajectory: Mapping[str, object],
        target_view: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return portable reasoning metadata for one record."""


@dataclass(frozen=True)
class StaticSceneCompatibilityTransform:
    """Mark pass/reject decisions and reject incompatible pipeline records."""

    record_independent: ClassVar[bool] = True
    provider: StaticSceneCompatibilityProvider | None = None
    enabled: bool = True
    name: str = STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME

    def __post_init__(self) -> None:
        """Validate the provider's stable identity and build metadata."""

        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        if not self.enabled:
            if self.provider is not None:
                raise ValueError(
                    "disabled static-scene transform must not load a provider"
                )
            return
        if self.provider is None:
            raise ValueError("enabled static-scene transform requires a provider")
        _validate_provider(self.provider)
        component_identity(self.provider)

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Classify the active reader batch concurrently in source order."""

        if not self.enabled:
            return records
        return await map_batch_concurrently(records, self._classify_record)

    async def _classify_record(self, record: ProcessedRecord) -> ProcessedRecord:
        """Classify and annotate one independent canonical record."""

        provider = self.provider
        if provider is None:
            raise RuntimeError("enabled static-scene transform has no provider")
        manifest = SpatialInterleaveManifest.from_record(record)
        try:
            decision = await provider.classify(record, manifest)
        except ProviderTransportExhaustedError as error:
            failed = mark_provider_transport_failure(
                record,
                transform=self.name,
                error=error,
            )
            return reject_record(
                failed,
                transform=self.name,
                reason="static_scene_provider_transport_exhausted",
            )
        except TimeoutError:
            error = ProviderTransportExhaustedError(
                "static-scene provider request timed out",
                provider=provider.name,
                operation="static_scene.classify",
                attempts=1,
            )
            failed = mark_provider_transport_failure(
                record,
                transform=self.name,
                error=error,
            )
            return reject_record(
                failed,
                transform=self.name,
                reason="static_scene_provider_transport_exhausted",
            )
        except ProviderContentRejectedError:
            return reject_record(
                record,
                transform=self.name,
                reason="static_scene_provider_content_rejected",
            )
        if decision not in {"pass", "reject"}:
            raise ValueError(
                "static-scene provider decision must be 'pass' or 'reject'"
            )
        next_record = with_derived_payload(
            record,
            STATIC_SCENE_COMPATIBILITY_KEY,
            {
                "schema_version": STATIC_SCENE_COMPATIBILITY_SCHEMA,
                "decision": decision,
                "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
            },
        )
        if decision == "reject":
            next_record = reject_record(
                next_record,
                transform=self.name,
                reason=STATIC_SCENE_REJECTION_REASON,
            )
        return next_record

    def build_config(self) -> Mapping[str, object]:
        """Return complete transform, schema, prompt, and provider identity."""

        config = {
            "enabled": self.enabled,
            "schema_version": STATIC_SCENE_COMPATIBILITY_SCHEMA,
            "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
            "execution": (
                "concurrent_per_reader_batch"
                if self.enabled
                else "disabled_passthrough"
            ),
        }
        if self.provider is None:
            return {
                "name": self.name,
                "provider": None,
                "config": normalize_json(config),
            }
        return _build_config(self.name, self.provider, config)


@dataclass(frozen=True)
class InterleaveReasoningTransform:
    """Attach and optionally materialize final interleave reasoning."""

    record_independent: ClassVar[bool] = True
    artifact_retention_terminal: ClassVar[bool] = True
    provider: InterleaveReasoningProvider
    config: Mapping[str, object] = field(default_factory=dict)
    rewrite_existing_accepted_only: bool = False
    name: str = INTERLEAVE_REASONING_TRANSFORM_NAME

    def __post_init__(self) -> None:
        """Freeze transform configuration and validate provider identity."""

        _validate_provider(self.provider)
        if type(self.rewrite_existing_accepted_only) is not bool:
            raise TypeError("rewrite_existing_accepted_only must be a boolean")
        config = freeze_json(self.config)
        if not isinstance(config, Mapping):
            raise TypeError("transform config must be a JSON object")
        object.__setattr__(self, "config", config)

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Construct records concurrently while preserving order/cardinality."""

        return await map_batch_concurrently(records, self._transform_record)

    async def _transform_record(self, record: ProcessedRecord) -> ProcessedRecord:
        """Construct, attach, and materialize one independent reasoning result."""

        if self.rewrite_existing_accepted_only and not _has_accepted_reasoning(record):
            return record
        manifest = SpatialInterleaveManifest.from_record(record)
        evidence = _combine_bev_derived_payload(record, ESTIMATED_EVIDENCE_KEY)
        trajectory = _combine_bev_derived_payload(record, VISUAL_TRAJECTORY_KEY)
        if not combine_bev_is_reasoning_usable(trajectory):
            return reject_record(
                record,
                transform=self.name,
                reason=COMBINE_BEV_REJECTION_REASON,
            )
        target_view = derived_payload(record, TARGET_VIEW_KEY)
        transport_error: ProviderTransportExhaustedError | None = None
        try:
            reasoning = await self.provider.construct(
                record,
                manifest,
                evidence,
                trajectory,
                target_view,
            )
        except ProviderTransportExhaustedError as error:
            transport_error = error
            reasoning = _reasoning_provider_abstention(
                record,
                manifest,
                reason="abstained_reasoning_provider_transport_exhausted",
                error=error,
            )
        except TimeoutError:
            transport_error = ProviderTransportExhaustedError(
                "interleave-reasoning provider request timed out",
                provider=self.provider.name,
                operation="interleave_reasoning.construct",
                attempts=1,
            )
            reasoning = _reasoning_provider_abstention(
                record,
                manifest,
                reason="abstained_reasoning_provider_transport_exhausted",
                error=transport_error,
            )
        except ProviderContentRejectedError as error:
            reasoning = _reasoning_provider_abstention(
                record,
                manifest,
                reason="abstained_reasoning_provider_content_rejected",
                error=error,
            )
        if not isinstance(reasoning, Mapping):
            raise TypeError("reasoning provider result must be a JSON object")
        next_record = with_derived_payload(
            record,
            INTERLEAVE_REASONING_KEY,
            reasoning,
        )
        if transport_error is not None:
            next_record = mark_provider_transport_failure(
                next_record,
                transform=self.name,
                error=transport_error,
            )
        materialize_record = getattr(self.provider, "materialize_record", None)
        if materialize_record is not None:
            if not callable(materialize_record):
                raise TypeError("provider.materialize_record must be callable")
            next_record = await run_io_bound(
                materialize_record,
                next_record,
                reasoning,
                task_name="interleave_reasoning.materialize_record",
            )
        return _materialize_reasoning_items(next_record, reasoning)

    def build_config(self) -> Mapping[str, object]:
        """Return immutable build metadata for this transform invocation."""

        return _build_config(self.name, self.provider, self.config)

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose runtime sidecar ownership without changing build identity."""

        store = getattr(self.provider, "artifact_store", None)
        if store is None:
            return ()
        if not isinstance(store, LocalArtifactStore):
            raise TypeError(
                "reasoning provider artifact_store must be LocalArtifactStore"
            )
        return (store,)


def _validate_provider(provider: object) -> None:
    """Require one provider with a stable non-empty name."""

    name = getattr(provider, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError("provider.name must be a non-empty string")


def _build_config(
    name: str,
    provider: object,
    config: Mapping[str, object],
) -> Mapping[str, object]:
    """Build portable transform identity metadata."""

    return {
        "name": name,
        "provider": component_identity(provider),
        "config": normalize_json(config),
    }


def _combine_bev_derived_payload(
    record: ProcessedRecord,
    key: str,
) -> Mapping[str, object]:
    """Read one derived Combine-BEV payload from a record."""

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


def _has_accepted_reasoning(record: ProcessedRecord) -> bool:
    """Return whether one source record already contains accepted reasoning."""

    try:
        reasoning = derived_payload(record, INTERLEAVE_REASONING_KEY)
    except ValueError:
        return False
    return reasoning.get("status") == "accepted"


def _materialize_reasoning_items(
    record: ProcessedRecord,
    reasoning: Mapping[str, object],
) -> ProcessedRecord:
    """Replace record items when a provider returns accepted item payloads."""

    raw_items = reasoning.get("items")
    if raw_items is None:
        if reasoning.get("status") == "accepted":
            raise ValueError("accepted reasoning payload requires items")
        return record
    if not isinstance(raw_items, Sequence) or isinstance(
        raw_items, str | bytes | bytearray
    ):
        raise TypeError("reasoning.items must be a JSON array")
    if not raw_items:
        if reasoning.get("status") == "accepted":
            raise ValueError("accepted reasoning payload requires non-empty items")
        return record

    available_media = {media.media_id for media in record.media}
    return replace(
        record,
        items=tuple(
            _parse_reasoning_item(item, available_media=available_media)
            for item in raw_items
        ),
    )


def _parse_reasoning_item(
    payload: object,
    *,
    available_media: set[str],
) -> RecordItem:
    """Parse one reasoning item into the canonical record contract."""

    if not isinstance(payload, Mapping):
        raise TypeError("reasoning item must be a JSON object")
    item_type = _required_string(payload, "type")
    role = _required_string(payload, "role")
    if item_type == "text":
        return RecordItem(
            type="text", role=role, text=_required_string(payload, "text")
        )

    media_id = _required_string(payload, "media_id")
    if media_id not in available_media:
        raise ValueError(f"reasoning item references unknown media_id: {media_id}")
    media_role = payload.get("media_role")
    if media_role is not None and not isinstance(media_role, str):
        raise TypeError("reasoning item media_role must be a string or null")
    return RecordItem(
        type=item_type,
        role=role,
        media_id=media_id,
        media_role=media_role,  # type: ignore[arg-type]
    )


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string from a JSON object."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"reasoning item requires non-empty {key}")
    return value


def _reasoning_provider_abstention(
    record: ProcessedRecord,
    manifest: SpatialInterleaveManifest,
    *,
    reason: str,
    error: ProviderTransportExhaustedError | ProviderContentRejectedError,
) -> dict[str, object]:
    """Build one portable final-stage abstention without partial text output."""

    return {
        "schema_version": "spatial_interleave/reasoning/v5",
        "status": "abstained",
        "reason": reason,
        "record_id": record.record_id,
        "question": manifest.question,
        "answer_visible_to_vlm": True,
        "items": [],
        "diagnostics": {"provider_failure": error.to_dict()},
    }
