"""Synthetic MathCanvas-Instruct fixtures for recipe-owned tests."""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.math_canvas_instruct.spec import (
    MATH_CANVAS_CONFIGS,
    MATH_CANVAS_INSTRUCT_REPO_ID,
    MATH_CANVAS_INSTRUCT_REVISION,
)


@pytest.fixture
def math_canvas_row() -> Callable[[str], dict[str, object]]:
    """Return a factory for one upstream-shaped interleaved row."""

    def make_row(record_id: str) -> dict[str, object]:
        """Create one synthetic MathCanvas-Instruct source row."""

        return {
            "id": record_id,
            "question_interleave": [
                {"type": "text", "content": "Solve the problem.", "index": 0},
                {
                    "type": "image",
                    "content": f"images/{record_id}-question.png",
                    "index": 0,
                },
            ],
            "question_images": [
                {"bytes": b"question-image", "path": None},
            ],
            "solution_interleave": [
                {"type": "text", "content": "Construct a diagram.", "index": 0},
                {
                    "type": "image",
                    "content": f"images/{record_id}-solution.png",
                    "index": 0,
                },
                {"type": "text", "content": "Therefore, x = 2.", "index": 1},
            ],
            "solution_images": [
                {"bytes": b"solution-image", "path": None},
            ],
            "answer": "2",
            "options": [
                {"letter": "A", "value": "1"},
                {"letter": "B", "value": "2"},
            ],
            "knowledge": "Algebra",
            "subknowledge": "Equations",
        }

    return make_row


@pytest.fixture
def write_math_canvas_parquet() -> Callable[
    [Path, list[dict[str, object]]], None
]:
    """Return a writer for one synthetic MathCanvas-Instruct shard."""

    def write(path: Path, rows: list[dict[str, object]]) -> None:
        """Write upstream-shaped rows with an inferred Arrow schema."""

        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    return write


@pytest.fixture
def write_math_canvas_card() -> Callable[[Path], None]:
    """Return a writer for the eight pinned config partitions."""

    def write(root: Path) -> None:
        """Write explicit config-to-Parquet topology."""

        config_lines = "".join(
            "  - config_name: "
            f"{config}\n"
            "    data_files:\n"
            "      - split: train\n"
            f"        path: data/train/{config}-*\n"
            for config, _ in MATH_CANVAS_CONFIGS
        )
        (root / "README.md").write_text(
            f"---\nconfigs:\n{config_lines}---\n",
            encoding="utf-8",
        )

    return write


@pytest.fixture
def math_canvas_source() -> HfSnapshotSource:
    """Create the pinned MathCanvas-Instruct source without resolving it."""

    return HfSnapshotSource(
        repo_id=MATH_CANVAS_INSTRUCT_REPO_ID,
        revision=MATH_CANVAS_INSTRUCT_REVISION,
    )
