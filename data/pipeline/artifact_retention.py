"""Post-checkpoint and post-publication lifecycle for transform side artifacts."""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeAlias

import pyarrow.parquet as pq

from data.pipeline.builder import PublishedDataset
from data.pipeline.record import ProcessedRecord
from data.pipeline.transform import Transform
from data.utils.artifact_store import LocalArtifactStore
from data.utils.fs import fsync_directory
from data.utils.json import canonical_json_bytes
from data.wds.records import RECORDS_SCHEMA
from data.wds.validation import validate_published_dataset


ArtifactRetentionMode: TypeAlias = Literal["full", "sampled", "wds_only"]
ARTIFACT_RETENTION_MODES: tuple[ArtifactRetentionMode, ...] = (
    "full",
    "sampled",
    "wds_only",
)
ARTIFACT_RETENTION_RECEIPT = "artifact-retention.json"
_SAMPLE_RATE = 0.01
_SAMPLE_BUCKET_COUNT = 100


@dataclass(frozen=True)
class ArtifactRetentionConfig:
    """One runtime-only side-artifact retention policy."""

    mode: ArtifactRetentionMode = "full"
    sample_rate: float = _SAMPLE_RATE

    def __post_init__(self) -> None:
        """Validate the fixed third-round retention vocabulary."""

        if self.mode not in ARTIFACT_RETENTION_MODES:
            raise ValueError(f"unsupported artifact retention mode: {self.mode}")
        if self.sample_rate != _SAMPLE_RATE:
            raise ValueError("artifact sample rate is fixed at 0.01")

    def to_dict(self) -> dict[str, object]:
        """Return the runtime configuration shown in CLI logs."""

        return {
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "raw_vggt_reconstruction": "transient_recomputable",
            "ordinary_artifact_cleanup": (
                "retain" if self.mode == "full" else "record_checkpoint_immediate"
            ),
            "sample_rule": (
                "sha256(scope_id) uint64 modulo 100 equals 0"
                if self.mode == "sampled"
                else "not_applicable"
            ),
        }


class ArtifactRetentionController:
    """Coordinate transient cleanup and terminal artifact retention."""

    def __init__(
        self,
        *,
        config: ArtifactRetentionConfig,
        store: LocalArtifactStore,
        output: Path,
        code_revision: str,
    ) -> None:
        """Bind one terminal artifact namespace and publication output."""

        if not isinstance(config, ArtifactRetentionConfig):
            raise TypeError("config must be ArtifactRetentionConfig")
        if not isinstance(store, LocalArtifactStore):
            raise TypeError("store must be LocalArtifactStore")
        if not code_revision:
            raise ValueError("code_revision must not be empty")
        self.config = config
        self.store = store
        self.output = _canonical_path(output)
        self.code_revision = code_revision
        self._checkpointed_record_ids: set[str] = set()
        self._checkpoint_cleanup_records = 0
        self._checkpoint_cleanup_scopes = 0
        self._checkpoint_cleanup_removed_files = 0
        self._checkpoint_cleanup_removed_bytes = 0
        self._checkpoint_cleanup_freed_bytes = 0
        _configure_store_scope_persistence(store, config)

    def record_checkpointed(self, record: ProcessedRecord) -> None:
        """Release artifacts immediately after one durable record checkpoint."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        if record.record_id in self._checkpointed_record_ids:
            return
        self._checkpointed_record_ids.add(record.record_id)
        retain_scope = self.config.mode == "full" or (
            self.config.mode == "sampled" and _scope_is_sampled(record.id, self.config)
        )
        if retain_scope:
            result = self.store.remove_transient_scope(record.id)
        else:
            result = self.store.reset_scope(record.id)
            self._checkpoint_cleanup_scopes += 1
        self._checkpoint_cleanup_records += 1
        self._checkpoint_cleanup_removed_files += result.removed_files
        self._checkpoint_cleanup_removed_bytes += result.removed_bytes
        self._checkpoint_cleanup_freed_bytes += result.removed_bytes

    def finalize(self, published: PublishedDataset) -> Path:
        """Strictly validate WDS, apply retention, and write a durable receipt."""

        if not isinstance(published, PublishedDataset):
            raise TypeError("published must be PublishedDataset")
        published_root = _canonical_path(published.root)
        if published_root != self.output:
            raise ValueError("published root does not match retention output")

        started_at = _utc_now()
        manifest = validate_published_dataset(published.root, strict=True)
        if manifest.dataset_id != published.dataset_id:
            raise ValueError("published dataset identity changed before retention")
        if manifest.revision != published.revision:
            raise ValueError("published dataset revision changed before retention")

        record_ids: tuple[str, ...] = ()
        sampled_record_ids: tuple[str, ...] = ()
        try:
            record_ids = _published_record_ids(published.root)
            sampled_record_ids = _sample_record_ids(record_ids, self.config)
            retained_scope_ids = _retained_scope_ids(
                record_ids,
                sampled_record_ids=sampled_record_ids,
                mode=self.config.mode,
            )
            result = self.store.finalize_retention(
                retained_scope_ids=retained_scope_ids,
            )
        except Exception as error:
            failed_receipt = self._receipt_base(
                published,
                started_at=started_at,
                record_ids=record_ids,
                sampled_record_ids=sampled_record_ids,
            )
            failed_receipt.update(
                {
                    "status": "failed",
                    "completed_at": _utc_now(),
                    "errors": [
                        {
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    ],
                }
            )
            _write_receipt(
                self._receipt_path(published),
                canonical_json_bytes(failed_receipt),
            )
            raise

        completed_at = _utc_now()
        receipt = self._receipt_base(
            published,
            started_at=started_at,
            record_ids=record_ids,
            sampled_record_ids=sampled_record_ids,
        )
        receipt.update(
            {
                "status": "completed",
                "cleanup": result.to_dict(),
                "completed_at": completed_at,
                "errors": [],
            }
        )
        receipt_path = self._receipt_path(published)
        _write_receipt(receipt_path, canonical_json_bytes(receipt))
        return receipt_path

    def _receipt_base(
        self,
        published: PublishedDataset,
        *,
        started_at: str,
        record_ids: tuple[str, ...],
        sampled_record_ids: tuple[str, ...],
    ) -> dict[str, object]:
        """Return fields shared by successful and failed retention receipts."""

        return {
            "schema_version": "artifact-retention/v2",
            "dataset_id": published.dataset_id,
            "revision": published.revision,
            "output": str(published.root),
            "artifact_root": str(_canonical_path(self.store.root)),
            "configuration": self.config.to_dict(),
            "terminal_transform": True,
            "strict_validation": "passed",
            "record_count": len(record_ids),
            "sampled_record_ids": list(sampled_record_ids),
            "sample_rule": (
                "sha256(scope_id) uint64 modulo 100 equals 0"
                if self.config.mode == "sampled"
                else "not_applicable"
            ),
            "checkpoint_cleanup": {
                "records_observed": self._checkpoint_cleanup_records,
                "scopes_deleted": self._checkpoint_cleanup_scopes,
                "removed_files": self._checkpoint_cleanup_removed_files,
                "removed_bytes": self._checkpoint_cleanup_removed_bytes,
                "freed_bytes": self._checkpoint_cleanup_freed_bytes,
            },
            "started_at": started_at,
            "code_revision": self.code_revision,
        }

    @staticmethod
    def _receipt_path(published: PublishedDataset) -> Path:
        """Return the run-level receipt beside the final WDS directory."""

        return published.root.parent / ARTIFACT_RETENTION_RECEIPT


def create_artifact_retention_controller(
    *,
    config: ArtifactRetentionConfig,
    transforms: Sequence[Transform],
    output: Path | None,
    code_revision: str,
    source: Path | None = None,
) -> ArtifactRetentionController | None:
    """Create terminal retention or reject destructive non-terminal requests."""

    terminal = bool(transforms) and (
        getattr(transforms[-1], "artifact_retention_terminal", False) is True
    )
    if not terminal:
        if config.mode != "full":
            raise ValueError(
                "sampled and wds_only artifact retention require a terminal "
                "transform chain"
            )
        return None
    if output is None:
        raise ValueError("terminal artifact retention requires a WDS output")

    stores = _transform_artifact_stores(transforms)
    if not stores:
        raise ValueError("terminal transform chain exposes no artifact store")
    if stores[0].root.is_symlink():
        raise ValueError("artifact_root must not be a symlink")
    canonical_root = _canonical_path(stores[0].root)
    canonical_output = _canonical_path(output)
    if _paths_overlap(canonical_root, canonical_output):
        raise ValueError("artifact_root and WDS output must be disjoint directories")
    if source is not None and _paths_overlap(canonical_root, _canonical_path(source)):
        raise ValueError("artifact_root and explicit source must be disjoint paths")
    for store in stores[1:]:
        if store.root.is_symlink():
            raise ValueError("artifact_root must not be a symlink")
        root = _canonical_path(store.root)
        if root != canonical_root:
            raise ValueError(
                "terminal transform chain must use one shared artifact_root"
            )
        if store.manifest_name != stores[0].manifest_name:
            raise ValueError("terminal transform chain must use one artifact manifest")
    for store in stores:
        _configure_store_scope_persistence(store, config)
    return ArtifactRetentionController(
        config=config,
        store=stores[0],
        output=output,
        code_revision=code_revision,
    )


def _paths_overlap(first: Path, second: Path) -> bool:
    """Return whether either absolute path contains the other."""

    return first == second or first in second.parents or second in first.parents


def _canonical_path(path: Path) -> Path:
    """Resolve an absolute path, including any existing symlinked parents."""

    return Path(os.path.abspath(path.expanduser())).resolve()


def _transform_artifact_stores(
    transforms: Sequence[Transform],
) -> tuple[LocalArtifactStore, ...]:
    """Collect explicit runtime stores while preserving transform order."""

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


def _published_record_ids(root: Path) -> tuple[str, ...]:
    """Read canonical record identities without opening WDS media shards."""

    records_path = root / "records.parquet"
    record_ids: list[str] = []
    with records_path.open("rb") as file:
        parquet = pq.ParquetFile(file)
        if parquet.schema_arrow != RECORDS_SCHEMA:
            raise ValueError("records.parquet does not use the canonical schema")
        for batch in parquet.iter_batches(columns=["record_id"], batch_size=4096):
            for value in batch.column(0).to_pylist():
                if not isinstance(value, str) or not value:
                    raise ValueError("records.parquet contains an invalid record_id")
                record_ids.append(value)
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("records.parquet contains duplicate record IDs")
    return tuple(record_ids)


def _sample_record_ids(
    record_ids: tuple[str, ...],
    config: ArtifactRetentionConfig,
) -> tuple[str, ...]:
    """Select the records whose artifact scope belongs to the stable 1% bucket."""

    if config.mode != "sampled" or not record_ids:
        return ()
    return tuple(
        sorted(
            record_id
            for record_id in record_ids
            if _scope_is_sampled(record_id.rsplit("/", 1)[-1], config)
        )
    )


def _scope_is_sampled(scope_id: str, config: ArtifactRetentionConfig) -> bool:
    """Map one artifact scope to a stable one-percent hash bucket."""

    if config.mode != "sampled":
        return False
    digest_prefix = hashlib.sha256(scope_id.encode("utf-8")).digest()[:8]
    bucket = int.from_bytes(digest_prefix, byteorder="big") % _SAMPLE_BUCKET_COUNT
    return bucket == 0


def _configure_store_scope_persistence(
    store: LocalArtifactStore,
    config: ArtifactRetentionConfig,
) -> None:
    """Prevent non-retained runtime scopes from entering the durable manifest."""

    if config.mode == "full":
        store.configure_scope_persistence(
            policy="artifact-retention-full-v2",
            predicate=lambda _scope_id: True,
        )
        return
    if config.mode == "sampled":
        store.configure_scope_persistence(
            policy="artifact-retention-sampled-hash-bucket-v2",
            predicate=lambda scope_id: _scope_is_sampled(scope_id, config),
        )
        return
    store.configure_scope_persistence(
        policy="artifact-retention-wds-only-v2",
        predicate=lambda _scope_id: False,
    )


def _retained_scope_ids(
    record_ids: tuple[str, ...],
    *,
    sampled_record_ids: tuple[str, ...],
    mode: ArtifactRetentionMode,
) -> frozenset[str] | None:
    """Map canonical record IDs to the artifact store's record scopes."""

    if mode == "full":
        return None
    if mode == "wds_only":
        return frozenset()
    scope_by_record: dict[str, str] = {
        record_id: record_id.rsplit("/", 1)[-1] for record_id in record_ids
    }
    reverse: dict[str, str] = {}
    for record_id, scope_id in scope_by_record.items():
        previous = reverse.get(scope_id)
        if previous is not None and previous != record_id:
            raise ValueError(
                "record IDs map to a colliding artifact scope: "
                f"{previous!r}, {record_id!r}"
            )
        reverse[scope_id] = record_id
    return frozenset(scope_by_record[record_id] for record_id in sampled_record_ids)


def _write_receipt(path: Path, payload: bytes) -> None:
    """Atomically write and durably publish one retention receipt."""

    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"retention receipt must be a regular file: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
        fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _utc_now() -> str:
    """Return one explicit UTC timestamp for the operational receipt."""

    return datetime.now(UTC).isoformat()
