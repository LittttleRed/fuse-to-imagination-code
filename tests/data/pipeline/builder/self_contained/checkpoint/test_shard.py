"""Completed self-contained shard checkpoint validation."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from data.pipeline.builder import DatasetBuildSession
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.wds.spec import WDSBuildSpec


def test_resume_rejects_a_complete_shard_with_mismatched_sha256(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Never skip a complete input span whose committed TAR no longer matches."""

    spec = replace(wds_spec, dataset_id="corrupt-resume", target_bytes=1)
    output_root = tmp_path / "output"
    opened = SelfContainedWDSBuilder().prepare(spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    asyncio.run(
        opened.process_batch(
            processed_records[:2],
            _return_records,
        )
    )
    asyncio.run(
        opened.process_batch(
            processed_records[2:4],
            _return_records,
        )
    )

    staging = next(output_root.parent.glob(f".{output_root.name}.incomplete-*"))
    shard = staging / "shards" / "shard-000000.tar"
    content = bytearray(shard.read_bytes())
    content[512] ^= 0xFF
    shard.write_bytes(content)
    opened.close()

    with pytest.raises(WDSBuildError, match="invalid completed shard checkpoint"):
        SelfContainedWDSBuilder().prepare(spec, output_root)


async def _return_records(
    records: tuple[ProcessedRecord, ...],
) -> tuple[ProcessedRecord, ...]:
    """Return one transformed batch."""

    return records
