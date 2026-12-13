"""Canonical reader for manifest-bound SpatialLadder selections."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
import json
from pathlib import Path, PurePosixPath
import re

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.spatialladder.constants import (
    SPATIALLADDER_METADATA_KEY,
    SPATIALLADDER_RAW_FILE,
    SPATIALLADDER_SOURCE_SCHEMA,
)
from data.recipe.spatialladder.source import SpatialLadderSource
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.media import mime_type_from_extension


_OPTION_PATTERN = re.compile(r"^\s*([A-Z])\s*[.)]\s*(.+?)\s*$")


class SpatialLadderReader(SourceReader[ProcessedRecord]):
    """Stream retained source rows in canonical record order."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded canonical records without loading the corpus."""

        if not isinstance(self.source, SpatialLadderSource):
            raise TypeError("SpatialLadderReader requires SpatialLadderSource")
        source_root = root.expanduser().resolve()
        raw_path = source_root / SPATIALLADDER_RAW_FILE
        selection_path = source_root / self.source.selection_file
        batch: list[ProcessedRecord] = []
        selection = _selection_rows(selection_path)
        offsets = _selected_row_offsets(raw_path, selection)
        with raw_path.open("r", encoding="utf-8") as raw_file:
            for selected in selection:
                source_row = selected.get("source_row")
                if type(source_row) is not int:
                    raise DatasetProcessingError(
                        "SpatialLadder selection source_row must be an integer"
                    )
                raw_file.seek(offsets[source_row])
                raw = _json_object(raw_file.readline(), raw_path, source_row + 1)
                batch.append(
                    _processed_record(
                        raw,
                        selected,
                        source_root=source_root,
                        source_row=source_row,
                        selection_file=self.source.selection_file,
                    )
                )
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
        if batch:
            yield tuple(batch)


def _selection_rows(path: Path) -> tuple[dict[str, object], ...]:
    """Read selection objects in strict canonical record-id order."""

    identified: list[tuple[str, dict[str, object]]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = _json_object(line, path, line_number)
            question_id = row.get("question_id")
            source_row = row.get("source_row")
            if type(question_id) is not int or question_id <= 0:
                raise DatasetProcessingError(
                    f"SpatialLadder question_id is invalid at line {line_number}"
                )
            if type(source_row) is not int or source_row < 0:
                raise DatasetProcessingError(
                    f"SpatialLadder source_row is invalid at line {line_number}"
                )
            identified.append((f"question-{question_id:08d}", row))
    if not identified:
        raise DatasetProcessingError("SpatialLadder selection must not be empty")
    identified.sort(key=lambda item: item[0])
    for previous, current in zip(identified, identified[1:]):
        if previous[0] == current[0]:
            raise DatasetProcessingError(
                "SpatialLadder selection has duplicate canonical record id: "
                f"{current[0]}"
            )
    return tuple(row for _, row in identified)


def _selected_row_offsets(
    path: Path,
    selection: Sequence[Mapping[str, object]],
) -> dict[int, int]:
    """Scan raw JSONL once and retain offsets for selected source rows."""

    remaining = {int(row["source_row"]) for row in selection}
    offsets: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as file:
        source_row = 0
        while remaining:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            if source_row in remaining:
                offsets[source_row] = offset
                remaining.remove(source_row)
            source_row += 1
    if remaining:
        raise DatasetProcessingError(
            f"SpatialLadder selection references missing source rows: "
            f"{sorted(remaining)[:3]}"
        )
    return offsets


def _processed_record(
    row: Mapping[str, object],
    index: Mapping[str, object],
    *,
    source_root: Path,
    source_row: int,
    selection_file: str,
) -> ProcessedRecord:
    """Map one selected SpatialLadder row into the shared spatial contract."""

    question_id = _required_integer(row, "question_id", source_row)
    question = _required_string(row, "question", source_row)
    answer = _required_string(row, "answer", source_row)
    question_type = _required_string(row, "question_type", source_row)
    data_type = _required_string(row, "data_type", source_row)
    if (
        question_id != index.get("question_id")
        or question_type != index.get("question_type")
        or data_type != index.get("data_type")
    ):
        raise DatasetProcessingError(
            f"SpatialLadder selection mismatch at source row {source_row}"
        )
    options = _options(row.get("options"), source_row)
    if options and answer not in options:
        raise DatasetProcessingError(
            f"SpatialLadder answer is not an option at source row {source_row}"
        )
    image_paths = _string_sequence(row.get("image"), "image", source_row)
    if len(image_paths) != index.get("image_count"):
        raise DatasetProcessingError(
            f"SpatialLadder image count mismatch at source row {source_row}"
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
    metadata: dict[str, object] = {
        "benchmark": "spatialladder",
        "task_type": question_type,
        "question_type": question_type,
        "data_type": data_type,
        "source_file": SPATIALLADDER_RAW_FILE,
        "source_row": source_row,
        "selection_file": selection_file,
    }
    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options=options,
        images=tuple(images),
        metadata=metadata,
    )
    sample_id = f"question-{question_id:08d}"
    return ProcessedRecord(
        subset="spatialladder",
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
            SPATIALLADDER_METADATA_KEY: {
                "schema_version": SPATIALLADDER_SOURCE_SCHEMA,
                **metadata,
            },
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Expose SpatialLadder records to the shared Combine-BEV transform."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": dict(manifest.options),
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "spatialladder",
            "question_type": manifest.metadata["question_type"],
            "data_type": manifest.metadata["data_type"],
        },
    }


def _image_entry(
    source_root: Path,
    value: str,
    *,
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Resolve one source-relative SpatialLadder image."""

    relative = _portable_path(value, "image path")
    path = source_root / "images" / relative
    if not path.is_file():
        raise DatasetProcessingError(f"SpatialLadder image does not exist: {path}")
    extension = relative.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(
            f"unsupported SpatialLadder image extension: {relative.suffix}"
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
            metadata={"path": f"images/{relative.as_posix()}"},
        ),
    )


def _options(value: object, source_row: int) -> dict[str, str]:
    """Parse optional lettered answer choices."""

    if value is None:
        return {}
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise DatasetProcessingError(
            f"SpatialLadder options must be an array at source row {source_row}"
        )
    options: dict[str, str] = {}
    for item in value:
        if not isinstance(item, str):
            raise DatasetProcessingError(
                f"SpatialLadder option must be text at source row {source_row}"
            )
        match = _OPTION_PATTERN.fullmatch(item)
        if match is None or match.group(1) in options:
            raise DatasetProcessingError(
                f"invalid SpatialLadder option at source row {source_row}"
            )
        options[match.group(1)] = match.group(2)
    return options


def _string_sequence(value: object, name: str, source_row: int) -> tuple[str, ...]:
    """Read one non-empty sequence of non-empty strings."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise DatasetProcessingError(
            f"SpatialLadder {name} must be an array at source row {source_row}"
        )
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise DatasetProcessingError(
            f"SpatialLadder {name} is invalid at source row {source_row}"
        )
    return result


def _required_string(
    row: Mapping[str, object],
    name: str,
    source_row: int,
) -> str:
    """Read one required non-empty string."""

    value = row.get(name)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(
            f"SpatialLadder {name} is invalid at source row {source_row}"
        )
    return value


def _required_integer(
    row: Mapping[str, object],
    name: str,
    source_row: int,
) -> int:
    """Read one required positive integer."""

    value = row.get(name)
    if type(value) is not int or value <= 0:
        raise DatasetProcessingError(
            f"SpatialLadder {name} is invalid at source row {source_row}"
        )
    return value


def _portable_path(value: object, name: str) -> PurePosixPath:
    """Require one portable non-traversing media path."""

    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"{name} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe SpatialLadder {name}: {value}")
    return path


def _json_object(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one JSONL object with physical provenance."""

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
