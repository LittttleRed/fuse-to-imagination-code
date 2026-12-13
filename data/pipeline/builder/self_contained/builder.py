"""Deterministic resumable self-contained WDS building and publication."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.lock import BuildLock
from data.pipeline.builder.self_contained.finalization import (
    recover_finalized_staging,
)
from data.pipeline.builder.self_contained.recovery import (
    validate_recovery_staging,
)
from data.pipeline.builder.self_contained.staging import prepare_staging
from data.pipeline.builder.wds import WDSBuilder
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.wds.spec import WDSBuildSpec


class SelfContainedWDSBuilder(WDSBuilder[ProcessedRecord]):
    """Deterministically checkpoint, build, and publish self-contained WDS."""

    storage = "self_contained"

    def __init__(
        self,
        *,
        record_checkpointed: Callable[[ProcessedRecord], None] | None = None,
    ) -> None:
        """Bind one optional side-effect callback outside WDS build identity."""

        if record_checkpointed is not None and not callable(record_checkpointed):
            raise TypeError("record_checkpointed must be callable or None")
        self._record_checkpointed = record_checkpointed

    def _validate_spec(self, spec: WDSBuildSpec) -> None:
        """Require the single immutable input supported by resumable builds."""

        if len(spec.inputs) != 1:
            raise WDSBuildError("resumable self-contained builds require one input")

    def _validate_staging(self, staging: Path) -> None:
        """Reject unsafe filesystem entries before any recovery operation."""

        validate_recovery_staging(staging)

    def _prepare_staging(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        force_build_from_scratch: bool,
        build_lock: BuildLock,
    ) -> DatasetBuildSession[ProcessedRecord]:
        """Create, replace, or resume self-contained staging."""

        return prepare_staging(
            spec,
            output,
            force_build_from_scratch=force_build_from_scratch,
            build_lock=build_lock,
            record_checkpointed=self._record_checkpointed,
        )

    def _recover_finalized_staging(
        self,
        staging: Path,
        output: Path,
        spec: WDSBuildSpec,
    ) -> PublishedDataset | None:
        """Finish self-contained publication from finalized staging."""

        return recover_finalized_staging(staging, output, spec)
