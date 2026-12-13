"""Real MathCanvas-Instruct-to-self-contained-WDS integration test."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline import DatasetPipeline
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe import math_canvas_instruct
from data.recipe.math_canvas_instruct.spec import (
    MATH_CANVAS_CONFIGS,
    MATH_CANVAS_INSTRUCT_DATASET_ID,
    build_spec,
)


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _row(record_id: str) -> dict[str, object]:
    """Create one small upstream-shaped MathCanvas-Instruct row."""

    return {
        "id": record_id,
        "question_interleave": [
            {"type": "text", "content": "Solve the problem.", "index": 0},
        ],
        "question_images": [],
        "solution_interleave": [
            {"type": "text", "content": "Draw a diagram.", "index": 0},
            {
                "type": "image",
                "content": f"images/{record_id}.png",
                "index": 0,
            },
            {"type": "text", "content": "Therefore, x = 2.", "index": 1},
        ],
        "solution_images": [{"bytes": b"solution", "path": None}],
        "answer": "2",
        "options": [],
        "knowledge": "Algebra",
        "subknowledge": "Equations",
    }


def _write_source(root: Path) -> None:
    """Write one source row for every configured partition."""

    data_root = root / "data/train"
    data_root.mkdir(parents=True)
    for config, subset in MATH_CANVAS_CONFIGS:
        pq.write_table(
            pa.Table.from_pylist([_row(f"{subset}-0")]),
            data_root / f"{config}-00000-of-00001.parquet",
        )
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


def test_math_canvas_pipeline_builds_all_config_subsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish one canonical record from every pinned source config."""

    source_root = tmp_path / "source"
    _write_source(source_root)

    source = math_canvas_instruct.create_source()
    reader = math_canvas_instruct.create_reader(source, batch_size=2)

    def resolve_source(
        resolved_source: HfSnapshotSource,
        path: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Resolve the synthetic source without contacting Hugging Face."""

        assert resolved_source is source
        assert path == source_root
        assert strict
        return source_root

    monkeypatch.setattr(HfSnapshotSource, "resolve", resolve_source)
    spec = build_spec(
        source,
        (),
        code_revision=_CODE_REVISION,
        target_bytes=1024,
    )
    output = tmp_path / "output"
    published = DatasetPipeline(
        reader,
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=source_root,
        strict=True,
        output=output,
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    assert published.dataset_id == MATH_CANVAS_INSTRUCT_DATASET_ID
    records = pq.read_table(published.root / "records.parquet")
    assert records.num_rows == len(MATH_CANVAS_CONFIGS)
    assert records.column("subset").to_pylist() == [
        subset for _, subset in MATH_CANVAS_CONFIGS
    ]
