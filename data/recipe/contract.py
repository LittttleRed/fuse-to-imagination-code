"""Structural contract implemented by dataset recipe modules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from data.pipeline.record import ProcessedRecord
from data.pipeline.source import Source, SourceReader
from data.pipeline.transform import Transform
from data.wds.spec import WDSBuildSpec


class Recipe(Protocol):
    """Describe the recipe capabilities consumed by the data CLI."""

    dataset_id: str

    def create_source(self) -> Source:
        """Create the recipe's immutable default source."""

    def create_reader(
        self,
        source: Source,
        *,
        batch_size: int,
    ) -> SourceReader[ProcessedRecord]:
        """Create a canonical record reader bound to the selected source."""

    def resolve_transform(
        self,
        name: str,
        config: Mapping[str, object],
    ) -> Transform:
        """Create one configured optional transform registered by this recipe."""

    def build_spec(
        self,
        source: Source,
        transforms: Sequence[Transform],
        *,
        dataset_id: str,
        code_revision: str,
        target_bytes: int,
    ) -> WDSBuildSpec:
        """Build immutable provenance for one publication invocation."""
