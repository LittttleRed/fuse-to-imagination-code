"""Format-independent source and bounded reader contracts."""

from collections.abc import Generator
from pathlib import Path

import pytest

from data.pipeline.source.input import HfSnapshotInput
from data.pipeline.source import Source, SourceReader


_HF_REVISION = "89abcdef0123456789abcdef0123456789abcdef"


class _Source(Source):
    """Minimal local source for reader construction tests."""

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Return the required explicit source path."""

        if source is None:
            raise ValueError("source path is required")
        return source

    def validate(self, source: Path, strict: bool = False) -> None:
        """Accept the synthetic local root."""


class _Reader(SourceReader[int]):
    """Minimal bounded reader implementation."""

    def read(self, root: Path) -> Generator[tuple[int, ...], None, None]:
        """Yield no records."""

        yield from ()


def test_source_reader_requires_positive_batch_size() -> None:
    """Keep source decoding batches bounded and non-empty."""

    with pytest.raises(ValueError, match="batch_size must be positive"):
        _Reader(_Source(), batch_size=0)


def test_source_input_validation_fails_closed_by_default() -> None:
    """Keep custom and resolve-only sources outside builds unless opted in."""

    source_input = HfSnapshotInput("owner/synthetic", _HF_REVISION)

    with pytest.raises(ValueError, match="_Source cannot validate HfSnapshotInput"):
        _Source().validate_input(source_input)
