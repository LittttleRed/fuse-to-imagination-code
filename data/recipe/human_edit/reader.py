"""Canonical record reader for the HumanEdit Hugging Face snapshot."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq

from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.pipeline.source.huggingface.layout.parquet import (
    discover_native_parquet_layout,
    verify_parquet_schema,
)
from data.utils.media import mime_type_from_extension


def _required_text(
    row: Mapping[str, Any],
    field: str,
    *,
    allow_empty: bool = False,
) -> str:
    """Read one required string field without coercing invalid values."""

    value = row.get(field)
    if not isinstance(value, str):
        raise DatasetProcessingError(f"HumanEdit {field} must be a string")
    if not allow_empty and not value.strip():
        raise DatasetProcessingError(f"HumanEdit {field} must not be empty")
    return value


def _required_int(row: Mapping[str, Any], field: str) -> int:
    """Read one required integer field without accepting booleans."""

    value = row.get(field)
    if type(value) is not int:
        raise DatasetProcessingError(f"HumanEdit {field} must be an integer")
    return value


def _media_input(
    row: Mapping[str, Any],
    field: str,
    media_id: str,
) -> tuple[MediaInput, str]:
    """Convert one Hugging Face image struct into a canonical media input."""

    value = row.get(field)
    if not isinstance(value, Mapping):
        raise DatasetProcessingError(f"HumanEdit {field} must be an image object")
    if set(value) != {"bytes", "path"}:
        raise DatasetProcessingError(
            f"HumanEdit {field} has unexpected or missing image fields"
        )

    payload = value.get("bytes")
    source_path = value.get("path")
    if not isinstance(payload, bytes) or not payload:
        raise DatasetProcessingError(f"HumanEdit {field} bytes must not be empty")
    if not isinstance(source_path, str) or not source_path:
        raise DatasetProcessingError(f"HumanEdit {field} path must not be empty")

    portable_path = PurePosixPath(source_path)
    if portable_path.is_absolute() or ".." in portable_path.parts:
        raise DatasetProcessingError(f"HumanEdit {field} has an unsafe image path")
    extension = portable_path.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(
            f"HumanEdit {field} has an unsupported image extension: {extension!r}"
        )

    return (
        MediaInput(
            media_id=media_id,
            extension=extension,
            mime_type=mime_type,
            payload=payload,
        ),
        source_path,
    )


def _processed_record(
    row: Mapping[str, Any],
    *,
    source_file: str,
    source_row: int,
    record_index: int,
) -> ProcessedRecord:
    """Convert one physical source row into its canonical logical record."""

    instruction = _required_text(row, "EDITING_INSTRUCTION")
    input_media, input_path = _media_input(row, "INPUT_IMG", "input")
    mask_media, mask_path = _media_input(row, "MASK_IMG", "mask")
    output_media, output_path = _media_input(row, "OUTPUT_IMG", "output")

    return ProcessedRecord(
        subset="default",
        split="train",
        id=f"{record_index:08d}",
        media=(input_media, mask_media, output_media),
        items=(
            RecordItem(
                type="image",
                role="user",
                media_id="input",
                media_role="understanding",
            ),
            RecordItem(type="text", role="user", text=instruction),
            RecordItem(
                type="image",
                role="assistant",
                media_id="output",
                media_role="edit",
            ),
        ),
        metadata={
            "source_file": source_file,
            "source_row": source_row,
            "source_image_id": _required_text(row, "IMAGE_ID"),
            "editing_type": _required_text(row, "EDITING_TYPE"),
            "core": _required_int(row, "CORE"),
            "mask": _required_int(row, "MASK"),
            "instruction": instruction,
            "output_description": _required_text(
                row,
                "OUTPUT_DESCRIPTION",
                allow_empty=True,
            ),
            "input_caption_by_llama": _required_text(
                row,
                "INPUT_CAPTION_BY_LLAMA",
                allow_empty=True,
            ),
            "output_caption_by_llama": _required_text(
                row,
                "OUTPUT_CAPTION_BY_LLAMA",
                allow_empty=True,
            ),
            "input_path": input_path,
            "mask_path": mask_path,
            "output_path": output_path,
        },
    )


class HumanEditHFSnapshotReader(SourceReader[ProcessedRecord]):
    """Stream canonical records from the pinned HumanEdit snapshot."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield canonical bounded batches in stable physical row order."""

        source_root = root.expanduser().resolve()
        layout = discover_native_parquet_layout(source_root)
        partition = layout.partition("default", "train")
        verify_parquet_schema(partition.shards)

        record_index = 0
        for parquet_path in partition.shards:
            source_file = parquet_path.relative_to(source_root).as_posix()
            with parquet_path.open("rb") as file:
                parquet = pq.ParquetFile(file)
                source_row = 0
                for batch in parquet.iter_batches(batch_size=self._batch_size):
                    records: list[ProcessedRecord] = []
                    for row in batch.to_pylist():
                        records.append(
                            _processed_record(
                                row,
                                source_file=source_file,
                                source_row=source_row,
                                record_index=record_index,
                            )
                        )
                        source_row += 1
                        record_index += 1
                    yield tuple(records)

        if (
            partition.num_examples is not None
            and record_index != partition.num_examples
        ):
            raise DatasetProcessingError(
                "HumanEdit record count mismatch: "
                f"expected={partition.num_examples}, actual={record_index}"
            )
