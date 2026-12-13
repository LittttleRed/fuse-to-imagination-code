"""Canonical record reader for the MathCanvas-Instruct HF snapshot."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq

from data.pipeline.error import DatasetProcessingError, SourceValidationError
from data.pipeline.record import (
    MediaInput,
    MediaRole,
    ProcessedRecord,
    RecordItem,
)
from data.pipeline.source import SourceReader
from data.pipeline.source.huggingface.layout.parquet import (
    HfParquetPartition,
    discover_native_parquet_layout,
    verify_parquet_schema,
)
from data.recipe.math_canvas_instruct.spec import MATH_CANVAS_CONFIGS
from data.utils.media import mime_type_from_extension


def _required_text(row: Mapping[str, Any], field: str) -> str:
    """Read one required non-empty string without coercion."""

    value = row.get(field)
    if not isinstance(value, str):
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} must be a string"
        )
    if not value.strip():
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} must not be empty"
        )
    return value


def _required_list(row: Mapping[str, Any], field: str) -> list[Any]:
    """Read one required list without accepting other sequence types."""

    value = row.get(field)
    if not isinstance(value, list):
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} must be a list"
        )
    return value


def _portable_image_path(value: str, field: str) -> PurePosixPath:
    """Validate one image path and its supported extension."""

    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} has an unsafe image path"
        )
    extension = path.suffix.lower().removeprefix(".")
    if mime_type_from_extension(extension) is None:
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} has an unsupported image extension: "
            f"{extension!r}"
        )
    return path


def _options(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Validate and normalize the optional multiple-choice options."""

    values = _required_list(row, "options")
    options: list[dict[str, str]] = []
    for index, value in enumerate(values):
        if not isinstance(value, Mapping) or set(value) != {"letter", "value"}:
            raise DatasetProcessingError(
                "MathCanvas-Instruct option has unexpected or missing fields: "
                f"index={index}"
            )
        letter = value.get("letter")
        option = value.get("value")
        if not isinstance(letter, str) or not letter.strip():
            raise DatasetProcessingError(
                f"MathCanvas-Instruct option letter is invalid: index={index}"
            )
        if not isinstance(option, str):
            raise DatasetProcessingError(
                f"MathCanvas-Instruct option value is invalid: index={index}"
            )
        options.append({"letter": letter, "value": option})
    return options


def _media_input(
    value: object,
    *,
    field: str,
    media_id: str,
    logical_path: str,
) -> MediaInput:
    """Convert one HF image object into a canonical media payload."""

    if not isinstance(value, Mapping) or set(value) != {"bytes", "path"}:
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} image has unexpected or missing fields"
        )
    payload = value.get("bytes")
    if not isinstance(payload, bytes) or not payload:
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {field} image bytes must not be empty"
        )

    embedded_path = value.get("path")
    if embedded_path is not None:
        if not isinstance(embedded_path, str) or not embedded_path:
            raise DatasetProcessingError(
                f"MathCanvas-Instruct {field} image path must be a string or null"
            )
        _portable_image_path(embedded_path, f"{field} embedded image")

    path = _portable_image_path(logical_path, field)
    extension = path.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise AssertionError("validated image extension has no MIME type")
    return MediaInput(
        media_id=media_id,
        extension=extension,
        mime_type=mime_type,
        payload=payload,
    )


def _interleave(
    row: Mapping[str, Any],
    *,
    section: str,
    role: str,
    media_role: MediaRole,
) -> tuple[tuple[MediaInput, ...], tuple[RecordItem, ...], tuple[str, ...]]:
    """Validate and convert one ordered text-image section."""

    segments = _required_list(row, f"{section}_interleave")
    images = _required_list(row, f"{section}_images")
    if not segments:
        raise DatasetProcessingError(
            f"MathCanvas-Instruct {section}_interleave must not be empty"
        )

    media: list[MediaInput] = []
    items: list[RecordItem] = []
    image_paths: list[str] = []
    next_indexes = {"text": 0, "image": 0}

    for segment_position, segment in enumerate(segments):
        if (
            not isinstance(segment, Mapping)
            or set(segment) != {"type", "content", "index"}
        ):
            raise DatasetProcessingError(
                "MathCanvas-Instruct interleave segment has unexpected or "
                f"missing fields: section={section!r}, position={segment_position}"
            )
        segment_type = segment.get("type")
        if segment_type not in next_indexes:
            raise DatasetProcessingError(
                "MathCanvas-Instruct interleave segment has unsupported type: "
                f"section={section!r}, position={segment_position}, "
                f"type={segment_type!r}"
            )
        content = segment.get("content")
        if not isinstance(content, str) or not content.strip():
            raise DatasetProcessingError(
                "MathCanvas-Instruct interleave content must be non-empty: "
                f"section={section!r}, position={segment_position}"
            )
        index = segment.get("index")
        expected_index = next_indexes[segment_type]
        if type(index) is not int or index != expected_index:
            raise DatasetProcessingError(
                "MathCanvas-Instruct interleave index is not canonical: "
                f"section={section!r}, type={segment_type!r}, "
                f"expected={expected_index}, actual={index!r}"
            )
        next_indexes[segment_type] += 1

        if segment_type == "text":
            items.append(RecordItem(type="text", role=role, text=content))
            continue

        if index >= len(images):
            raise DatasetProcessingError(
                "MathCanvas-Instruct image index is out of bounds: "
                f"section={section!r}, index={index}, images={len(images)}"
            )
        media_id = f"{section}_{index:03d}"
        media.append(
            _media_input(
                images[index],
                field=f"{section}_images[{index}]",
                media_id=media_id,
                logical_path=content,
            )
        )
        image_paths.append(content)
        items.append(
            RecordItem(
                type="image",
                role=role,
                media_id=media_id,
                media_role=media_role,
            )
        )

    if next_indexes["image"] != len(images):
        raise DatasetProcessingError(
            "MathCanvas-Instruct image list and interleave segments differ: "
            f"section={section!r}, segments={next_indexes['image']}, "
            f"images={len(images)}"
        )
    return tuple(media), tuple(items), tuple(image_paths)


def _processed_record(
    row: Mapping[str, Any],
    *,
    config: str,
    subset: str,
    source_file: str,
    source_row: int,
    partition_row: int,
    record_index: int,
) -> ProcessedRecord:
    """Convert one physical source row into its canonical logical record."""

    question_media, question_items, question_paths = _interleave(
        row,
        section="question",
        role="user",
        media_role="understanding",
    )
    solution_media, solution_items, solution_paths = _interleave(
        row,
        section="solution",
        role="assistant",
        media_role="generation",
    )

    return ProcessedRecord(
        subset=subset,
        split="train",
        id=f"{partition_row:08d}",
        media=question_media + solution_media,
        items=question_items + solution_items,
        metadata={
            "source_file": source_file,
            "source_row": source_row,
            "record_index": record_index,
            "source_record_id": _required_text(row, "id"),
            "source_config": config,
            "answer": _required_text(row, "answer"),
            "options": _options(row),
            "knowledge": _required_text(row, "knowledge"),
            "subknowledge": _required_text(row, "subknowledge"),
            "question_image_paths": list(question_paths),
            "solution_image_paths": list(solution_paths),
        },
    )


class MathCanvasInstructHFSnapshotReader(SourceReader[ProcessedRecord]):
    """Stream canonical records from the pinned MathCanvas-Instruct snapshot."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded batches in canonical config, shard, and row order."""

        source_root = root.expanduser().resolve()
        layout = discover_native_parquet_layout(source_root)
        expected = {(config, "train") for config, _ in MATH_CANVAS_CONFIGS}
        actual = {
            (partition.config, partition.split)
            for partition in layout.partitions
        }
        if actual != expected:
            missing = tuple(sorted(expected - actual))
            extra = tuple(sorted(actual - expected))
            raise SourceValidationError(
                "MathCanvas-Instruct partitions do not match the pinned contract: "
                f"missing={missing}, extra={extra}"
            )

        partitions = tuple(
            (subset, layout.partition(config, "train"))
            for config, subset in MATH_CANVAS_CONFIGS
        )
        all_shards = tuple(
            shard
            for _, partition in partitions
            for shard in partition.shards
        )
        verify_parquet_schema(all_shards)

        record_index = 0
        for subset, partition in partitions:
            for batch in self._read_partition(
                source_root,
                subset,
                partition,
                record_index,
            ):
                record_index += len(batch)
                yield batch

    def _read_partition(
        self,
        source_root: Path,
        subset: str,
        partition: HfParquetPartition,
        record_index: int,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield one partition while preserving its row-local identity."""

        partition_row = 0
        for parquet_path in partition.shards:
            source_file = parquet_path.relative_to(source_root).as_posix()
            with parquet_path.open("rb") as file:
                parquet = pq.ParquetFile(file)
                source_row = 0
                for arrow_batch in parquet.iter_batches(
                    batch_size=self._batch_size
                ):
                    records: list[ProcessedRecord] = []
                    for row in arrow_batch.to_pylist():
                        records.append(
                            _processed_record(
                                row,
                                config=partition.config,
                                subset=subset,
                                source_file=source_file,
                                source_row=source_row,
                                partition_row=partition_row,
                                record_index=record_index,
                            )
                        )
                        source_row += 1
                        partition_row += 1
                        record_index += 1
                    yield tuple(records)

        if (
            partition.num_examples is not None
            and partition_row != partition.num_examples
        ):
            raise SourceValidationError(
                "MathCanvas-Instruct partition record count mismatch: "
                f"config={partition.config!r}, "
                f"expected={partition.num_examples}, actual={partition_row}"
            )
