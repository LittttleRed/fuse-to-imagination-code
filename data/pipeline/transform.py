"""Pure finite-batch record transformations for dataset pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from data.pipeline.record import ProcessedRecord


class Transform(Protocol):
    """Asynchronously transform one finite batch of canonical records."""

    name: str

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return one order- and cardinality-preserving active batch subset."""

    def build_config(self) -> Mapping[str, object]:
        """Return immutable build metadata for this transform invocation."""
