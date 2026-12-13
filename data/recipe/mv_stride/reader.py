"""Canonical reader driven by one audited MV-STRIDE selection manifest."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping, Sequence
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.mv_stride.constants import (
    MV_STRIDE_METADATA_KEY,
    MV_STRIDE_SOURCE_SCHEMA,
    MV_STRIDE_SOURCES,
)
from data.recipe.mv_stride.source import MVStrideSource
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.media import mime_type_from_extension


_OPTIONS_PATTERN = re.compile(
    r"(?:\r?\n)?Options:\s*"
    r"A:\s*(.*?)\s*,\s*"
    r"B:\s*(.*?)\s*,\s*"
    r"C:\s*(.*?)\s*,\s*"
    r"D:\s*(.*?)\s*$",
    re.IGNORECASE | re.DOTALL,
)


class MVStrideReader(SourceReader[ProcessedRecord]):
    """Stream selected rows from both atomic annotation arrays."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield canonical records in selection-index order."""

        if not isinstance(self.source, MVStrideSource):
            raise TypeError("MVStrideReader requires MVStrideSource")
        source_root = root.expanduser().resolve()
        manifest_path = source_root / self.source.source_manifest_file
        manifest = _json_object(
            manifest_path.read_text(encoding="utf-8"),
            path=manifest_path,
            line_number=1,
        )
        source_files = manifest.get("source_files")
        if not isinstance(source_files, Mapping):
            raise DatasetProcessingError(
                "MV-STRIDE manifest source_files must be an object"
            )
        selection_path = source_root / self.source.selection_file
        batch: list[ProcessedRecord] = []
        selected_count = 0
        for source_name in MV_STRIDE_SOURCES:
            annotation_path = _annotation_path(
                source_root,
                source_files,
                source_name,
            )
            selected = iter(_selection_rows(selection_path, source_name))
            selection = next(selected, None)
            for source_row, raw in enumerate(_iter_json_array(annotation_path)):
                if selection is None:
                    break
                selected_row = selection.get("source_row")
                if type(selected_row) is not int:
                    raise DatasetProcessingError(
                        "MV-STRIDE selection source_row must be an integer"
                    )
                if selected_row < source_row:
                    raise DatasetProcessingError(
                        "MV-STRIDE selection is not strictly ordered"
                    )
                if selected_row != source_row:
                    continue
                if not isinstance(raw, Mapping):
                    raise DatasetProcessingError(
                        f"MV-STRIDE {source_name} row {source_row} must be an object"
                    )
                batch.append(
                    _processed_record(
                        raw,
                        selection,
                        source_root=source_root,
                        source_name=source_name,
                        annotation_path=annotation_path,
                        source_row=source_row,
                        selection_file=self.source.selection_file,
                    )
                )
                selected_count += 1
                selection = next(selected, None)
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
            if selection is not None or next(selected, None) is not None:
                raise DatasetProcessingError(
                    f"MV-STRIDE {source_name} selection references a missing row"
                )
        if selected_count == 0:
            raise DatasetProcessingError("MV-STRIDE selection must not be empty")
        if batch:
            yield tuple(batch)


def _processed_record(
    row: Mapping[str, object],
    index: Mapping[str, object],
    *,
    source_root: Path,
    source_name: str,
    annotation_path: Path,
    source_row: int,
    selection_file: str,
) -> ProcessedRecord:
    """Map one selected atomic row into the spatial-interleave contract."""

    sample_id = _required_string(index, "id", source_row)
    expected_id = f"{source_name}:{source_row:06d}"
    if sample_id != expected_id:
        raise DatasetProcessingError(
            f"MV-STRIDE selection id mismatch at {source_name} row {source_row}"
        )
    category = _required_string(row, "category", source_row)
    scene_name = _required_string(row, "scene_name", source_row)
    if (
        category != index.get("category")
        or scene_name != index.get("scene_name")
        or row.get("data_source") != source_name
    ):
        raise DatasetProcessingError(
            f"MV-STRIDE selection metadata mismatch at {source_name} row {source_row}"
        )
    raw_question = _message_text(row, "user", source_row)
    raw_answer = _message_text(row, "assistant", source_row)
    question, options = _question_and_options(raw_question)
    answer_option = index.get("answer_option")
    if answer_option is not None:
        if answer_option not in options:
            raise DatasetProcessingError(
                f"MV-STRIDE options are invalid at {source_name} row {source_row}"
            )
        if not raw_answer.lstrip().upper().startswith(f"{answer_option}:"):
            raise DatasetProcessingError(
                f"MV-STRIDE answer/index mismatch at {source_name} row {source_row}"
            )
        answer = str(answer_option)
        answer_format = "multiple_choice"
    else:
        if options:
            raise DatasetProcessingError(
                f"MV-STRIDE open answer unexpectedly has options at row {source_row}"
            )
        answer = raw_answer.strip()
        answer_format = "open"

    image_paths = _string_sequence(row.get("images"), "images", source_row)
    if len(image_paths) != index.get("image_count"):
        raise DatasetProcessingError(
            f"MV-STRIDE image count mismatch at {source_name} row {source_row}"
        )
    media: list[MediaInput] = []
    images: list[SpatialInterleaveImage] = []
    for image_index, relative in enumerate(image_paths, start=1):
        media_input, image = _image_entry(
            source_root,
            relative,
            index=image_index,
        )
        media.append(media_input)
        images.append(image)

    relative_annotation = annotation_path.relative_to(source_root).as_posix()
    if index.get("source_file") != relative_annotation:
        raise DatasetProcessingError(
            f"MV-STRIDE source file mismatch at {source_name} row {source_row}"
        )
    task_metadata: dict[str, object] = {
        "benchmark": "mv_stride",
        "source": source_name,
        "scene_id": scene_name,
        "category": category,
        "question_type": category,
        "task_type": category,
        "level": _required_string(index, "level", source_row),
        "answer_format": answer_format,
        "source_file": relative_annotation,
        "source_row": source_row,
        "selection_file": selection_file,
        "image_group_sha256": _required_string(
            index,
            "image_group_sha256",
            source_row,
        ),
    }
    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options=options,
        images=tuple(images),
        metadata=task_metadata,
    )
    return ProcessedRecord(
        subset="mv_stride",
        split="train",
        id=sample_id,
        media=tuple(media),
        items=(
            RecordItem(type="text", role="user", text=question),
            *(
                RecordItem(
                    type="image",
                    role="user",
                    media_id=image.media_id,
                    media_role="understanding",
                )
                for image in images
            ),
        ),
        metadata={
            MV_STRIDE_METADATA_KEY: {
                "schema_version": MV_STRIDE_SOURCE_SCHEMA,
                **task_metadata,
            },
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Expose selected MV-STRIDE records to the Combine-BEV contract."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": dict(manifest.options),
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "mv_stride",
            "mv_stride_source": manifest.metadata["source"],
            "scene_id": manifest.metadata["scene_id"],
            "question_type": manifest.metadata["question_type"],
            "level": manifest.metadata["level"],
            "answer_format": manifest.metadata["answer_format"],
        },
    }


def _selection_rows(
    path: Path,
    source_name: str,
) -> Generator[dict[str, object], None, None]:
    """Yield one source's rows from the ordered selection index."""

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = _json_object(line, path=path, line_number=line_number)
            if value.get("source") == source_name:
                yield value


def _annotation_path(
    root: Path,
    source_files: Mapping[str, object],
    source_name: str,
) -> Path:
    """Resolve one manifest-bound atomic annotation path."""

    source_payload = source_files.get(source_name)
    annotation = (
        source_payload.get("annotation")
        if isinstance(source_payload, Mapping)
        else None
    )
    relative = annotation.get("path") if isinstance(annotation, Mapping) else None
    if not isinstance(relative, str):
        raise DatasetProcessingError(
            f"MV-STRIDE manifest is missing {source_name} annotation path"
        )
    logical = _portable_media_path(relative)
    path = root.joinpath(*logical.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"MV-STRIDE annotation is missing: {path}")
    return path


def _iter_json_array(path: Path, *, chunk_size: int = 1 << 20) -> Iterator[object]:
    """Stream values from one top-level JSON array."""

    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as file:
        buffer = ""
        position = 0
        started = False
        eof = False
        while True:
            if position >= len(buffer) or len(buffer) - position < 4096:
                buffer = buffer[position:] + file.read(chunk_size)
                position = 0
                eof = len(buffer) == 0 or file.tell() == path.stat().st_size
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if not started:
                if position >= len(buffer):
                    if eof:
                        raise DatasetProcessingError(f"empty JSON annotation: {path}")
                    continue
                if buffer[position] != "[":
                    raise DatasetProcessingError(
                        f"annotation is not a JSON array: {path}"
                    )
                started = True
                position += 1
                continue
            while position < len(buffer) and (
                buffer[position].isspace() or buffer[position] == ","
            ):
                position += 1
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                value, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError as error:
                if eof:
                    raise DatasetProcessingError(
                        f"truncated or invalid JSON annotation: {path}"
                    ) from error
                buffer = buffer[position:] + file.read(chunk_size)
                position = 0
                eof = file.tell() == path.stat().st_size
                continue
            yield value
            position = end


def _question_and_options(text: str) -> tuple[str, dict[str, str]]:
    """Remove image placeholders and split one canonical A-D option block."""

    cleaned = text.replace("<image>", "").strip()
    match = _OPTIONS_PATTERN.search(cleaned)
    if match is None:
        return cleaned, {}
    question = cleaned[: match.start()].strip()
    options = {
        label: value.strip()
        for label, value in zip(("A", "B", "C", "D"), match.groups(), strict=True)
    }
    if not question or any(not value for value in options.values()):
        raise DatasetProcessingError("MV-STRIDE question/options must not be empty")
    return question, options


def _message_text(
    row: Mapping[str, object],
    role: str,
    source_row: int,
) -> str:
    """Return the first non-empty message for one role."""

    messages = row.get("messages")
    if isinstance(messages, Sequence) and not isinstance(
        messages,
        str | bytes | bytearray,
    ):
        for message in messages:
            if not isinstance(message, Mapping) or message.get("role") != role:
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    raise DatasetProcessingError(
        f"MV-STRIDE source row {source_row} requires a {role} message"
    )


def _image_entry(
    source_root: Path,
    value: str,
    *,
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Resolve one source-relative MV-STRIDE image."""

    logical_path = _portable_media_path(value)
    path = source_root.joinpath(*logical_path.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"MV-STRIDE image does not exist: {path}")
    extension = logical_path.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(
            f"unsupported MV-STRIDE image extension: {logical_path.suffix}"
        )
    media_id = f"view_{index:03d}"
    return (
        MediaInput(
            media_id=media_id,
            extension=extension,
            mime_type=mime_type,
            payload=path,
        ),
        SpatialInterleaveImage(
            image_id=str(index),
            media_id=media_id,
            metadata={"path": logical_path.as_posix()},
        ),
    )


def _string_sequence(value: object, name: str, source_row: int) -> tuple[str, ...]:
    """Parse one non-empty sequence of non-empty strings."""

    if not isinstance(value, Sequence) or isinstance(
        value,
        str | bytes | bytearray,
    ):
        raise DatasetProcessingError(
            f"MV-STRIDE source row {source_row} requires {name} as an array"
        )
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise DatasetProcessingError(
            f"MV-STRIDE source row {source_row} has invalid {name}"
        )
    return result


def _required_string(
    row: Mapping[str, object],
    field: str,
    source_row: int,
) -> str:
    """Read one required non-empty string."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(
            f"MV-STRIDE source row {source_row} requires non-empty {field}"
        )
    return value


def _portable_media_path(value: object) -> PurePosixPath:
    """Validate one source-relative portable path."""

    if not isinstance(value, str) or not value:
        raise DatasetProcessingError("MV-STRIDE path must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe MV-STRIDE path: {value}")
    return path


def _json_object(line: str, *, path: Path, line_number: int) -> dict[str, Any]:
    """Parse one JSON object with physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise DatasetProcessingError(
            f"invalid JSON in {path.name} line {line_number}"
        ) from error
    if not isinstance(value, dict):
        raise DatasetProcessingError(
            f"{path.name} line {line_number} must be a JSON object"
        )
    return value
