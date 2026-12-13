"""Shared finalization helpers for staged self-contained WDS builds."""

from __future__ import annotations

import shutil
from pathlib import Path

from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.incomplete import IncompleteDatasetManifest
from data.pipeline.builder.publication import atomic_publish_staging
from data.pipeline.builder.self_contained.checkpoint.shard import (
    CompletedShardCheckpoint,
    iter_completed_rows,
)
from data.pipeline.builder.self_contained.recovery import (
    require_recovery_directory,
    require_recovery_directory_if_present,
    require_recovery_file,
    require_recovery_file_if_present,
)
from data.pipeline.builder.writers import RecordParquetWriter
from data.pipeline.error import WDSBuildError
from data.utils.fs import fsync_directory, fsync_file, validate_physical_tree
from data.wds.artifact import Artifact
from data.wds.manifest import DatasetManifest
from data.wds.records import wds_record_from_row
from data.wds.shard_manifest import (
    read_shard_manifest,
    write_shard_manifest,
)
from data.wds.spec import WDSBuildSpec
from data.wds.success_marker import SuccessMarker
from data.wds.validation.dataset import (
    validate_published_dataset,
    validate_staged_dataset,
)


_FINAL_CONTENT_NAMES = ("dataset.json", "records.parquet", "shard-manifest.jsonl")


def finalize_staging(
    *,
    staging: Path,
    output: Path,
    incomplete: IncompleteDatasetManifest,
    checkpoints: tuple[CompletedShardCheckpoint, ...],
) -> PublishedDataset:
    """Build canonical metadata and atomically publish one completed staging tree."""

    records_path = staging / "records.parquet"
    records_temporary = staging / "records.parquet.tmp"
    shard_manifest_path = staging / "shard-manifest.jsonl"
    shards_temporary = staging / "shard-manifest.jsonl.tmp"
    dataset_path = staging / "dataset.json"
    dataset_temporary = staging / "dataset.json.tmp"

    record_count = 0
    previous_key: tuple[str, str, str] | None = None
    with RecordParquetWriter(records_temporary) as writer:
        for checkpoint in checkpoints:
            checkpoint_count = 0
            first_record_id: str | None = None
            last_record_id: str | None = None
            for row in iter_completed_rows(checkpoint.path):
                record = wds_record_from_row(row)
                ordering_key = (
                    record.subset,
                    record.split,
                    record.record_id.rsplit("/", 1)[-1],
                )
                if previous_key is not None and ordering_key <= previous_key:
                    raise WDSBuildError(
                        "completed records are not in strict canonical order"
                    )
                previous_key = ordering_key
                first_record_id = first_record_id or record.record_id
                last_record_id = record.record_id
                writer.write(record)
                checkpoint_count += 1
                record_count += 1
            if checkpoint_count != checkpoint.entry.record_count:
                raise WDSBuildError("completed shard checkpoint row count mismatch")
            if first_record_id != checkpoint.entry.first_record_id:
                raise WDSBuildError("completed shard first_record_id mismatch")
            if last_record_id != checkpoint.entry.last_record_id:
                raise WDSBuildError("completed shard last_record_id mismatch")
        records_sha256, records_byte_size = writer.finish()
    shards_sha256, shards_byte_size = write_shard_manifest(
        shards_temporary,
        tuple(checkpoint.entry for checkpoint in checkpoints),
    )
    records_artifact = Artifact(
        sha256=records_sha256,
        byte_size=records_byte_size,
        count=record_count,
    )
    shards_artifact = Artifact(
        sha256=shards_sha256,
        byte_size=shards_byte_size,
        count=len(checkpoints),
    )
    manifest = incomplete.complete(
        content={"records": records_artifact, "shards": shards_artifact}
    )
    manifest.write(dataset_temporary)

    fsync_file(records_temporary)
    fsync_file(shards_temporary)
    fsync_file(dataset_temporary)
    records_temporary.rename(records_path)
    shards_temporary.rename(shard_manifest_path)
    dataset_temporary.rename(dataset_path)
    fsync_directory(staging)

    return _publish_finalized_staging(
        staging,
        output,
        manifest,
        records_artifact,
        shards_artifact,
    )


def recover_finalized_staging(
    staging: Path,
    output: Path,
    spec: WDSBuildSpec,
) -> PublishedDataset | None:
    """Finish self-contained publication after either final commit boundary."""

    marker_path = staging / "_SUCCESS"
    if require_recovery_file_if_present(
        marker_path,
        context="staged success marker",
    ):
        manifest = validate_published_dataset(staging, strict=True)
        if manifest.storage != "self_contained" or manifest.to_build_spec() != spec:
            raise WDSBuildError("receipted incomplete build has a mismatched spec")
        final_root = atomic_publish_staging(
            staging,
            output,
        )
        return PublishedDataset(manifest.dataset_id, manifest.revision, final_root)

    incomplete_path = staging / "dataset.incomplete.json"
    if require_recovery_file_if_present(
        incomplete_path,
        context="incomplete dataset manifest",
    ):
        return None
    if not all(
        require_recovery_file_if_present(
            staging / name,
            context="finalized staging artifact",
        )
        for name in _FINAL_CONTENT_NAMES
    ):
        return None

    manifest = DatasetManifest.read(staging / "dataset.json")
    if manifest.storage != "self_contained" or manifest.to_build_spec() != spec:
        raise WDSBuildError("finalized incomplete build has a mismatched spec")
    success_temporary = staging / "_SUCCESS.tmp"
    if require_recovery_file_if_present(
        success_temporary,
        context="temporary success marker",
    ):
        success_temporary.unlink()
    artifacts = validate_staged_dataset(
        staging,
        allow_recovery_artifacts=True,
    )
    return _publish_finalized_staging(
        staging,
        output,
        manifest,
        artifacts["records.parquet"],
        artifacts["shard-manifest.jsonl"],
    )


def _publish_finalized_staging(
    staging: Path,
    output: Path,
    manifest: DatasetManifest,
    records: Artifact,
    shards: Artifact,
) -> PublishedDataset:
    """Remove recovery state, receipt validated content, and publish atomically."""

    # Removing the incomplete manifest is the atomic phase transition: from
    # this point recovery trusts canonical content whose evidence is established.
    incomplete_path = staging / "dataset.incomplete.json"
    if require_recovery_file_if_present(
        incomplete_path,
        context="incomplete dataset manifest",
    ):
        incomplete_path.unlink()
    fsync_directory(staging)
    remove_finalized_recovery_artifacts(staging)
    _validate_closed_tree_layout(staging, shards)
    write_success_marker(staging, manifest, records, shards)
    final_root = atomic_publish_staging(
        staging,
        output,
    )
    return PublishedDataset(manifest.dataset_id, manifest.revision, final_root)


def remove_finalized_recovery_artifacts(staging: Path) -> None:
    """Remove auxiliary checkpoints after final content becomes authoritative."""

    records_root = staging / "records"
    if require_recovery_directory_if_present(
        records_root,
        context="recovery records directory",
    ):
        shutil.rmtree(records_root)
    shards_root = staging / "shards"
    require_recovery_directory(
        shards_root,
        context="recovery shards directory",
    )
    for path in shards_root.glob("*.complete.parquet"):
        require_recovery_file(path, context="completed shard checkpoint")
        path.unlink()
    for path in shards_root.glob("*.tmp"):
        require_recovery_file(path, context="temporary shard artifact")
        path.unlink()
    success_temporary = staging / "_SUCCESS.tmp"
    if require_recovery_file_if_present(
        success_temporary,
        context="temporary success marker",
    ):
        success_temporary.unlink()
    fsync_directory(shards_root)
    fsync_directory(staging)


def write_success_marker(
    staging: Path,
    manifest: DatasetManifest,
    records: Artifact,
    shards: Artifact,
) -> None:
    """Write the receipt for producer-validated or independently audited content."""

    marker = SuccessMarker(
        revision=manifest.revision,
        artifacts={
            "dataset.json": Artifact.from_path(staging / "dataset.json"),
            "records.parquet": records,
            "shard-manifest.jsonl": shards,
        },
    )
    temporary = staging / "_SUCCESS.tmp"
    marker.write(temporary)
    fsync_file(temporary)
    temporary.rename(staging / "_SUCCESS")
    fsync_directory(staging)


def _validate_closed_tree_layout(
    staging: Path,
    shards: Artifact,
) -> None:
    """Check exact closed-tree layout without revalidating producer-owned bytes."""

    validate_physical_tree(staging, context="finalized staging dataset")
    expected_root_names = {
        "dataset.json",
        "records.parquet",
        "shard-manifest.jsonl",
        "shards",
    }
    actual_root_names = {path.name for path in staging.iterdir()}
    if actual_root_names != expected_root_names:
        raise WDSBuildError("finalized staging tree has unexpected artifacts")

    shard_manifest_path = staging / "shard-manifest.jsonl"
    if shard_manifest_path.stat().st_size != shards.byte_size:
        raise WDSBuildError("finalized shard manifest size changed")
    entries = read_shard_manifest(shard_manifest_path)
    if len(entries) != shards.count:
        raise WDSBuildError("finalized shard manifest count changed")
    shard_root = staging / "shards"
    actual_shards = sorted(
        path.relative_to(staging).as_posix() for path in shard_root.iterdir()
    )
    expected_shards = [entry.shard for entry in entries]
    if actual_shards != expected_shards:
        raise WDSBuildError("finalized shard tree does not match its manifest")
    for entry in entries:
        shard_path = staging / entry.shard
        require_recovery_file(shard_path, context="finalized shard")
        if shard_path.stat().st_size != entry.byte_size:
            raise WDSBuildError(f"finalized shard size changed: {entry.shard}")
