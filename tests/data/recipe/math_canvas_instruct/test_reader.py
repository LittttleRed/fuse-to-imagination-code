"""MathCanvas-Instruct bounded source reader contracts."""

from collections.abc import Callable
from pathlib import Path

import pytest

from data.pipeline.error import SourceValidationError
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.math_canvas_instruct.reader import (
    MathCanvasInstructHFSnapshotReader,
)
from data.recipe.math_canvas_instruct.spec import MATH_CANVAS_CONFIGS


def _write_partitions(
    root: Path,
    row_factory: Callable[[str], dict[str, object]],
    writer: Callable[[Path, list[dict[str, object]]], None],
) -> None:
    """Write one canonical shard for every configured subset."""

    for config, subset in MATH_CANVAS_CONFIGS:
        writer(
            root / f"data/train/{config}-00000-of-00001.parquet",
            [row_factory(f"{subset}-0")],
        )


def test_math_canvas_reader_streams_canonical_partition_order(
    tmp_path: Path,
    math_canvas_source: HfSnapshotSource,
    math_canvas_row: Callable[[str], dict[str, object]],
    write_math_canvas_parquet: Callable[
        [Path, list[dict[str, object]]], None
    ],
    write_math_canvas_card: Callable[[Path], None],
) -> None:
    """Stream configs, shards, and rows with stable physical provenance."""

    _write_partitions(tmp_path, math_canvas_row, write_math_canvas_parquet)
    write_math_canvas_parquet(
        tmp_path / "data/train/Algebra-00000-of-00001.parquet",
        [math_canvas_row("algebra-0"), math_canvas_row("algebra-1")],
    )
    write_math_canvas_card(tmp_path)

    rows = [
        row
        for batch in MathCanvasInstructHFSnapshotReader(
            math_canvas_source,
            batch_size=1,
        ).read(tmp_path)
        for row in batch
    ]

    assert len(rows) == len(MATH_CANVAS_CONFIGS) + 1
    assert [row.metadata["record_index"] for row in rows] == list(
        range(len(rows))
    )
    assert [row.id for row in rows[:3]] == [
        "00000000",
        "00000001",
        "00000000",
    ]
    assert [row.subset for row in rows[:3]] == [
        "algebra",
        "algebra",
        "analytic_geometry",
    ]
    assert rows[0].metadata["source_file"] == (
        "data/train/Algebra-00000-of-00001.parquet"
    )
    assert [
        rows[0].metadata["source_row"],
        rows[1].metadata["source_row"],
    ] == [0, 1]


def test_math_canvas_reader_rejects_missing_partition(
    tmp_path: Path,
    math_canvas_source: HfSnapshotSource,
    math_canvas_row: Callable[[str], dict[str, object]],
    write_math_canvas_parquet: Callable[
        [Path, list[dict[str, object]]], None
    ],
    write_math_canvas_card: Callable[[Path], None],
) -> None:
    """Reject a source tree missing any pinned config partition."""

    _write_partitions(tmp_path, math_canvas_row, write_math_canvas_parquet)
    missing_config = MATH_CANVAS_CONFIGS[-1][0]
    (
        tmp_path / f"data/train/{missing_config}-00000-of-00001.parquet"
    ).unlink()
    write_math_canvas_card(tmp_path)

    reader = MathCanvasInstructHFSnapshotReader(
        math_canvas_source,
        batch_size=1,
    )
    with pytest.raises(SourceValidationError):
        next(reader.read(tmp_path))


def test_math_canvas_reader_preflights_cross_config_schema(
    tmp_path: Path,
    math_canvas_source: HfSnapshotSource,
    math_canvas_row: Callable[[str], dict[str, object]],
    write_math_canvas_parquet: Callable[
        [Path, list[dict[str, object]]], None
    ],
    write_math_canvas_card: Callable[[Path], None],
) -> None:
    """Reject schema drift in a later config before yielding source rows."""

    _write_partitions(tmp_path, math_canvas_row, write_math_canvas_parquet)
    config = MATH_CANVAS_CONFIGS[-1][0]
    row = math_canvas_row("schema-drift")
    row["answer"] = 2
    write_math_canvas_parquet(
        tmp_path / f"data/train/{config}-00000-of-00001.parquet",
        [row],
    )
    write_math_canvas_card(tmp_path)

    reader = MathCanvasInstructHFSnapshotReader(
        math_canvas_source,
        batch_size=1,
    )
    with pytest.raises(SourceValidationError, match="Parquet schema mismatch"):
        next(reader.read(tmp_path))
