"""Local atomic lifecycle for storage-specific Project WDS builders."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import final

from data.pipeline.builder import (
    DatasetBuildSession,
    PublishedDataset,
)
from data.pipeline.builder.incomplete import IncompleteDatasetManifest
from data.pipeline.builder.lock import BuildLock
from data.pipeline.builder.publication import remove_sibling_directory_trees
from data.pipeline.error import WDSBuildError
from data.wds.error import WDSValidationError
from data.wds.manifest import DatasetManifest, WDSStorage
from data.wds.spec import WDSBuildSpec
from data.wds.validation.dataset import validate_published_dataset


class WDSBuilder[RecordT](ABC):
    """Coordinate local atomic WDS recovery and storage-specific execution."""

    storage: WDSStorage

    @final
    def prepare(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        force_build_from_scratch: bool = False,
    ) -> PublishedDataset | DatasetBuildSession[RecordT]:
        """Reuse a publication unless a from-scratch build is explicitly forced."""

        self._validate_spec(spec)
        resolved_output = self._resolve_output(output)
        return self._open_or_resume(
            spec,
            resolved_output,
            force_build_from_scratch=force_build_from_scratch,
        )

    @final
    def _open_or_resume(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        force_build_from_scratch: bool,
    ) -> PublishedDataset | DatasetBuildSession[RecordT]:
        """Open one locked local WDS lifecycle around backend-specific staging."""

        incomplete = IncompleteDatasetManifest.from_spec(
            spec,
            storage=self.storage,
        )
        build_lock = BuildLock.acquire(
            output.parent / f".{output.name}.build.lock"
        )

        try:
            staging = output.parent / (
                f".{output.name}.incomplete-{incomplete.build_id}"
            )
            published = self._find_published(
                spec,
                output,
                strict=force_build_from_scratch,
            )

            if published is not None and not force_build_from_scratch:
                build_lock.close()
                return published

            if staging.is_symlink() or staging.exists():
                self._validate_staging(staging)

            if force_build_from_scratch:
                session = self._prepare_staging(
                    spec,
                    output,
                    force_build_from_scratch=True,
                    build_lock=build_lock,
                )
                if published is not None:
                    remove_sibling_directory_trees((output,))
                return session

            if staging.exists():
                published = self._recover_finalized_staging(
                    staging,
                    output,
                    spec,
                )
                if published is not None:
                    build_lock.close()
                    return published

            return self._prepare_staging(
                spec,
                output,
                force_build_from_scratch=False,
                build_lock=build_lock,
            )
        except BaseException:
            build_lock.close()
            raise

    @abstractmethod
    def _validate_staging(self, staging: Path) -> None:
        """Validate backend-specific staging before recovery or replacement."""

    @staticmethod
    def _resolve_output(output: Path) -> Path:
        """Resolve one absent or published final root under an existing parent."""

        absolute = Path(os.path.abspath(output.expanduser()))
        if not absolute.name:
            raise WDSBuildError("output must name one final dataset directory")
        try:
            parent = absolute.parent.resolve(strict=True)
        except OSError as error:
            raise WDSBuildError(
                f"output parent must be an existing directory: {output.parent}"
            ) from error
        if not parent.is_dir():
            raise WDSBuildError(
                f"output parent must be an existing directory: {output.parent}"
            )
        resolved = parent / absolute.name
        if resolved.is_symlink():
            raise WDSBuildError(f"output must not be a symlink: {resolved}")
        if resolved.exists() and not resolved.is_dir():
            raise WDSBuildError(
                f"output must be an absent or published directory: {resolved}"
            )
        return resolved

    def _find_published(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        strict: bool = False,
    ) -> PublishedDataset | None:
        """Validate the publication occupying one final output path."""

        if not output.exists():
            return None

        try:
            declared = DatasetManifest.read(output / "dataset.json")
        except (OSError, TypeError, UnicodeError, ValueError) as error:
            if strict:
                raise WDSBuildError(
                    "refusing to force-delete an invalid matching "
                    f"publication: {output}"
                ) from error
            raise WDSValidationError(str(error)) from error
        if declared.storage != self.storage or declared.to_build_spec() != spec:
            raise WDSBuildError(
                "output is occupied by a different WDS publication: "
                f"{output}"
            )

        try:
            manifest = validate_published_dataset(output, strict=strict)
        except WDSValidationError as error:
            if strict:
                raise WDSBuildError(
                    "refusing to force-delete an invalid matching "
                    f"publication: {output}"
                ) from error
            raise
        return PublishedDataset(
            dataset_id=manifest.dataset_id,
            revision=manifest.revision,
            root=output,
        )

    @abstractmethod
    def _validate_spec(self, spec: WDSBuildSpec) -> None:
        """Validate requirements imposed by one WDS storage backend."""

    @abstractmethod
    def _prepare_staging(
        self,
        spec: WDSBuildSpec,
        output: Path,
        *,
        force_build_from_scratch: bool,
        build_lock: BuildLock,
    ) -> DatasetBuildSession[RecordT]:
        """Create, replace, or resume storage-specific staging."""

    @abstractmethod
    def _recover_finalized_staging(
        self,
        staging: Path,
        output: Path,
        spec: WDSBuildSpec,
    ) -> PublishedDataset | None:
        """Finish backend publication after its final staged commit boundary."""
