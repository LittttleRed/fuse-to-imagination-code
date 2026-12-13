"""Synthetic HumanEdit source fixtures for recipe-owned tests."""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.human_edit.spec import HUMAN_EDIT_REPO_ID, HUMAN_EDIT_REVISION


@pytest.fixture
def human_edit_row() -> Callable[[str, str], dict[str, object]]:
    """Return a factory for one upstream-shaped HumanEdit row."""

    def make_row(image_id: str, instruction: str) -> dict[str, object]:
        """Create one synthetic source row."""

        return {
            "IMAGE_ID": image_id,
            "EDITING_TYPE": "Action",
            "CORE": 1,
            "MASK": 1,
            "EDITING_INSTRUCTION": instruction,
            "OUTPUT_DESCRIPTION": "edited output",
            "INPUT_CAPTION_BY_LLAMA": "input caption",
            "OUTPUT_CAPTION_BY_LLAMA": "output caption",
            "INPUT_IMG": {"bytes": b"input", "path": f"{image_id}.jpg"},
            "MASK_IMG": {"bytes": b"mask", "path": f"{image_id}.png"},
            "OUTPUT_IMG": {"bytes": b"output", "path": f"{image_id}.png"},
        }

    return make_row


@pytest.fixture
def write_human_edit_parquet() -> Callable[[Path, list[dict[str, object]]], None]:
    """Return a writer for one synthetic HumanEdit Parquet shard."""

    def write(path: Path, rows: list[dict[str, object]]) -> None:
        """Write upstream-shaped rows with an inferred Arrow schema."""

        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    return write


@pytest.fixture
def write_human_edit_card() -> Callable[[Path, int], None]:
    """Return a writer for HumanEdit Dataset Card split metadata."""

    def write(root: Path, num_examples: int) -> None:
        """Write the default-config train topology and example count."""

        (root / "README.md").write_text(
            "---\n"
            "dataset_info:\n"
            "  splits:\n"
            "  - name: train\n"
            f"    num_examples: {num_examples}\n"
            "---\n",
            encoding="utf-8",
        )

    return write


@pytest.fixture
def human_edit_source() -> HfSnapshotSource:
    """Create the pinned HumanEdit source without resolving it."""

    return HfSnapshotSource(
        repo_id=HUMAN_EDIT_REPO_ID,
        revision=HUMAN_EDIT_REVISION,
    )
