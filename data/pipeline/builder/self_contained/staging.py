"""Staging preparation for resumable self-contained WDS sessions."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from data.pipeline.builder.incomplete import IncompleteDatasetManifest
from data.pipeline.builder.lock import BuildLock
from data.pipeline.builder.publication import remove_sibling_directory_trees
from data.pipeline.builder.self_contained.checkpoint.shard import (
    CompletedShardCheckpoint,
    read_completed_shard_checkpoint,
)
from data.pipeline.builder.self_contained.recovery import (
    recovery_path_kind,
    require_recovery_directory,
    require_recovery_directory_if_present,
    require_recovery_file,
    require_recovery_file_if_present,
)
from data.pipeline.builder.self_contained.session import (
    SelfContainedWDSBuildSession,
)
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.wds.manifest import DatasetManifest
from data.wds.spec import WDSBuildSpec
from data.utils.fs import durable_mkdir, fsync_directory, fsync_file


_FINAL_CONTENT_NAMES = ("dataset.json", "records.parquet", "shard-manifest.jsonl")
_STORAGE = "self_contained"


def prepare_staging(
    spec: WDSBuildSpec,
    output: Path,
    *,
    force_build_from_scratch: bool,
    build_lock: BuildLock,
    record_checkpointed: Callable[[ProcessedRecord], None] | None = None,
) -> SelfContainedWDSBuildSession:
    """Create, replace, or resume staging and return its active build session."""

    manifest = IncompleteDatasetManifest.from_spec(spec, storage=_STORAGE)
    staging = output.parent / f".{output.name}.incomplete-{manifest.build_id}"

    if staging.exists() and force_build_from_scratch:
        _discard_matching_staging(staging, manifest, spec)

    if not staging.exists():
        durable_mkdir(staging)
        (staging / "records").mkdir()
        (staging / "shards").mkdir()
        _write_incomplete_manifest(staging, manifest)
    else:
        incomplete_path = staging / "dataset.incomplete.json"
        if not require_recovery_file_if_present(
            incomplete_path,
            context="incomplete dataset manifest",
        ):
            _recover_initial_manifest_write(staging, manifest)
        stored = IncompleteDatasetManifest.read(incomplete_path)
        if stored != manifest:
            raise WDSBuildError(
                "incomplete dataset manifest does not match the requested build"
            )
        _ensure_recovery_directory(staging / "records")
        _ensure_recovery_directory(staging / "shards")

    _prepare_resume_tree(staging)
    checkpoints = _load_completed_checkpoints(
        staging,
        manifest.build_id,
    )

    return SelfContainedWDSBuildSession(
        output=output,
        staging=staging,
        manifest=manifest,
        checkpoints=checkpoints,
        build_lock=build_lock,
        record_checkpointed=record_checkpointed,
    )


def _discard_matching_staging(
    staging: Path,
    incomplete: IncompleteDatasetManifest,
    spec: WDSBuildSpec,
) -> None:
    """Validate and remove only exact matching recoverable staging."""

    incomplete_path = staging / "dataset.incomplete.json"
    dataset_path = staging / "dataset.json"
    if require_recovery_file_if_present(
        incomplete_path,
        context="incomplete dataset manifest",
    ):
        stored = IncompleteDatasetManifest.read(incomplete_path)
        if stored != incomplete:
            raise WDSBuildError(
                "refusing to discard an incomplete build with a mismatched spec"
            )
    elif require_recovery_file_if_present(
        dataset_path,
        context="finalized dataset manifest",
    ):
        stored_complete = DatasetManifest.read(dataset_path)
        if stored_complete.storage != _STORAGE:
            raise WDSBuildError(
                "refusing to discard finalized state with mismatched storage"
            )
        if stored_complete.to_build_spec() != spec:
            raise WDSBuildError(
                "refusing to discard finalized state with a mismatched spec"
            )
    else:
        _validate_uninitialized_staging(staging)

    remove_sibling_directory_trees((staging,))


def _recover_initial_manifest_write(
    staging: Path,
    manifest: IncompleteDatasetManifest,
) -> None:
    """Recover a crash between staging creation and manifest publication."""

    temporary_present = _validate_uninitialized_staging(staging)
    temporary_path = staging / "dataset.incomplete.json.tmp"
    if temporary_present:
        temporary_path.unlink()
    _ensure_recovery_directory(staging / "records")
    _ensure_recovery_directory(staging / "shards")
    _write_incomplete_manifest(staging, manifest)


def _validate_uninitialized_staging(staging: Path) -> bool:
    """Require an empty pre-manifest staging layout and report a temp manifest."""

    allowed = {"records", "shards", "dataset.incomplete.json.tmp"}
    unexpected = [path for path in staging.iterdir() if path.name not in allowed]
    populated = False
    for name in ("records", "shards"):
        root = staging / name
        if require_recovery_directory_if_present(
            root,
            context=f"recovery {name} directory",
        ):
            populated |= any(root.iterdir())
    temporary_present = require_recovery_file_if_present(
        staging / "dataset.incomplete.json.tmp",
        context="temporary incomplete dataset manifest",
    )
    if unexpected or populated:
        raise WDSBuildError(
            "incomplete build without a manifest contains recovery content"
        )
    return temporary_present


def _prepare_resume_tree(staging: Path) -> None:
    """Remove only uncommitted temporary and partial finalization artifacts."""

    for name in _FINAL_CONTENT_NAMES:
        path = staging / name
        if require_recovery_file_if_present(
            path,
            context="partial finalization artifact",
        ):
            path.unlink()
        temporary = staging / f"{name}.tmp"
        if require_recovery_file_if_present(
            temporary,
            context="temporary finalization artifact",
        ):
            temporary.unlink()

    records_root = staging / "records"
    require_recovery_directory(
        records_root,
        context="recovery records directory",
    )
    for path in records_root.glob(".*.tmp"):
        require_recovery_directory(
            path,
            context="temporary record checkpoint",
        )
        shutil.rmtree(path)

    shards_root = staging / "shards"
    require_recovery_directory(
        shards_root,
        context="recovery shards directory",
    )
    for path in shards_root.glob("*.tmp"):
        require_recovery_file(
            path,
            context="temporary shard artifact",
        )
        path.unlink()
    complete_names: set[str] = set()
    for path in shards_root.glob("shard-*.complete.parquet"):
        require_recovery_file(
            path,
            context="completed shard checkpoint",
        )
        complete_names.add(path.name.removesuffix(".complete.parquet") + ".tar")
    for shard in shards_root.glob("shard-*.tar"):
        require_recovery_file(
            shard,
            context="recovered shard TAR",
        )
        if shard.name not in complete_names:
            shard.unlink()


def _load_completed_checkpoints(
    staging: Path,
    build_id: str,
) -> tuple[CompletedShardCheckpoint, ...]:
    """Load committed shard checkpoints in exact canonical shard order."""

    checkpoints: list[CompletedShardCheckpoint] = []
    next_ordinal = 0
    for index, path in enumerate(
        sorted((staging / "shards").glob("shard-*.complete.parquet"))
    ):
        checkpoint = read_completed_shard_checkpoint(
            path,
            root=staging,
            build_id=build_id,
        )
        expected_shard = f"shards/shard-{index:06d}.tar"
        if checkpoint.entry.shard != expected_shard:
            raise WDSBuildError(
                "completed shard checkpoints are not contiguous and canonical"
            )
        if checkpoint.ordinal_start != next_ordinal:
            raise WDSBuildError(
                "completed source ranges are not a contiguous input prefix"
            )
        next_ordinal = checkpoint.ordinal_end + 1
        checkpoints.append(checkpoint)
    return tuple(checkpoints)


def _ensure_recovery_directory(path: Path) -> None:
    """Create one missing recovery directory or validate its existing role."""

    kind = recovery_path_kind(path, context="recovery execution directory")
    if kind == "missing":
        path.mkdir()
        return
    if kind != "directory":
        raise WDSBuildError(f"recovery execution path must be a real directory: {path}")


def _write_incomplete_manifest(
    staging: Path,
    manifest: IncompleteDatasetManifest,
) -> None:
    """Atomically install the recoverable build identity."""

    path = staging / "dataset.incomplete.json"
    temporary = staging / "dataset.incomplete.json.tmp"
    manifest.write(temporary)
    fsync_file(temporary)
    temporary.rename(path)
    fsync_directory(staging)
