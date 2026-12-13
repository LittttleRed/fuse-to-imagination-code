"""Abstract runtime source, provenance binding, and bounded reader contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path

from data.pipeline.source.input import SourceInput


class Source(ABC):
    """A materialized upstream source that can validate its local state."""

    def download(self, force: bool = False) -> Path:
        """Materialize the source locally when the implementation supports it."""

        raise NotImplementedError(f"{type(self).__name__} does not support downloading")

    def validate_input(self, source_input: SourceInput) -> None:
        """Fail closed unless this runtime source supports the declared input."""

        raise ValueError(
            f"{type(self).__name__} cannot validate {type(source_input).__name__}"
        )

    @abstractmethod
    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve and validate a usable local source root."""

    @abstractmethod
    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate a local source root or raise SourceValidationError."""


class SourceReader[RecordT](ABC):
    """Stream bounded record batches from one bound immutable source."""

    def __init__(self, source: Source, *, batch_size: int = 8) -> None:
        """Bind the source and maximum records yielded in one batch."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._source = source
        self._batch_size = batch_size

    @property
    def source(self) -> Source:
        """Return the immutable source bound to this reader."""

        return self._source

    @property
    def batch_size(self) -> int:
        """Return the maximum records emitted in one source batch."""

        return self._batch_size

    @abstractmethod
    def read(self, root: Path) -> Generator[tuple[RecordT, ...], None, None]:
        """Lazily yield non-empty bounded batches in canonical source order."""
