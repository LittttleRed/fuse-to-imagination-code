#!/usr/bin/env python3
"""Prepare auditable SpatialLadder eight-view multi-view selection indexes."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT_DIR / "data/.cache/data/SpatialLadder"
RAW_FILENAME = "spld_spatial_data.jsonl"
HF_METADATA = PurePosixPath(
    ".cache/huggingface/download/spld_spatial_data.jsonl.metadata"
)
SELECTION_FILENAME = "SpatialLadder_8view_mv_selection.jsonl"
EXCLUDED_FILENAME = "SpatialLadder_8view_mv_excluded.jsonl"
MANIFEST_FILENAME = "SpatialLadder_8view_mv_selection.manifest.json"
REPORT_FILENAME = "SpatialLadder_8view_mv_selection_report.md"
FORMAT = "spatialladder/8view_mv_selection/v1"
DATA_TYPE = "multi_view"
IMAGE_COUNT = 8
SELECTED_QUESTION_TYPES = (
    "object count",
    "relative direction",
    "relative distance",
)
NON_MV_REASON = "data_type_not_multi_view"
NON_EIGHT_VIEW_REASON = "image_count_not_eight"
QUESTION_TYPE_REASON = "question_type_not_selected"
EXPECTED_FIELDS = frozenset(
    {
        "question_id",
        "question",
        "options",
        "answer",
        "image",
        "question_type",
        "data_type",
    }
)
REPORT_SAMPLE_COUNT = 20
REPORT_SAMPLE_SEED = 20260923
READ_CHUNK_BYTES = 8 * 1024 * 1024
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")


def _parser() -> argparse.ArgumentParser:
    """Create the SpatialLadder preprocessing command parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="SpatialLadder root containing JSONL annotations and images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to <source>/processed.",
    )
    return parser


def _canonical_json_bytes(value: object) -> bytes:
    """Serialize one portable value deterministically with a trailing newline."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    """Hash one file in bounded chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    """Atomically replace one generated file after flushing its bytes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _upstream_revision(metadata_path: Path, source_sha256: str) -> str:
    """Validate Hugging Face download metadata and return its pinned revision."""

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"missing SpatialLadder Hugging Face metadata: {metadata_path}"
        )
    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("SpatialLadder Hugging Face metadata is incomplete")
    revision, metadata_sha256 = lines[:2]
    if REVISION_PATTERN.fullmatch(revision) is None:
        raise ValueError("SpatialLadder Hugging Face revision is invalid")
    if SHA256_PATTERN.fullmatch(metadata_sha256) is None:
        raise ValueError("SpatialLadder Hugging Face source digest is invalid")
    if metadata_sha256 != source_sha256:
        raise ValueError(
            "SpatialLadder source SHA-256 does not match Hugging Face metadata"
        )
    return revision


def _json_object(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one JSONL object with physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in {path.name} line {line_number}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} line {line_number} must be a JSON object")
    if set(value) != EXPECTED_FIELDS:
        raise ValueError(f"{path.name} line {line_number} has unexpected fields")
    return value


def _required_string(
    row: Mapping[str, object], field: str, path: Path, line_number: int
) -> str:
    """Read one required non-empty string from a source row."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path.name} line {line_number} requires non-empty {field}")
    return value


def _question_id(row: Mapping[str, object], path: Path, line_number: int) -> int:
    """Read one non-negative integer question ID."""

    value = row.get("question_id")
    if type(value) is not int or value < 0:
        raise ValueError(f"{path.name} line {line_number} has invalid question_id")
    return value


def _options(row: Mapping[str, object], path: Path, line_number: int) -> None:
    """Validate optional multiple-choice answers without changing their format."""

    value = row.get("options")
    if value is None:
        return
    if not isinstance(value, list) or not value:
        raise ValueError(f"{path.name} line {line_number} has invalid options")
    if not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{path.name} line {line_number} has invalid option text")


def _image_paths(
    row: Mapping[str, object], path: Path, line_number: int
) -> tuple[str, ...]:
    """Validate and return source-relative image paths."""

    value = row.get("image")
    if not isinstance(value, list) or not value:
        raise ValueError(f"{path.name} line {line_number} requires image list")
    paths: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"{path.name} line {line_number} image[{index}] must be text"
            )
        relative = PurePosixPath(item)
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError(f"unsafe SpatialLadder image path: {item}")
        paths.append(relative.as_posix())
    return tuple(paths)


def _exclusion_reason(
    *, data_type: str, question_type: str, image_count: int
) -> str | None:
    """Return the first stable reason a row is outside the approved selection."""

    if data_type != DATA_TYPE:
        return NON_MV_REASON
    if image_count != IMAGE_COUNT:
        return NON_EIGHT_VIEW_REASON
    if question_type not in SELECTED_QUESTION_TYPES:
        return QUESTION_TYPE_REASON
    return None


def _index_entry(
    *,
    question_id: int,
    source_row: int,
    data_type: str,
    question_type: str,
    image_count: int,
    reason: str | None = None,
) -> dict[str, object]:
    """Build one retained or excluded source-row index entry."""

    entry: dict[str, object] = {
        "question_id": question_id,
        "source_row": source_row,
        "data_type": data_type,
        "question_type": question_type,
        "image_count": image_count,
    }
    if reason is not None:
        entry["reason"] = reason
    return entry


def _counter_dict(counter: Counter[object]) -> dict[str, int]:
    """Return a stable string-keyed counter mapping."""

    return {str(key): counter[key] for key in sorted(counter, key=str)}


def _jsonl_bytes(entries: Sequence[Mapping[str, object]]) -> bytes:
    """Serialize ordered index entries as canonical JSONL."""

    return b"".join(_canonical_json_bytes(entry) for entry in entries)


def _sample_rows(
    rows: list[dict[str, object]], *, seed_suffix: str
) -> list[dict[str, object]]:
    """Choose a deterministic report-only sample without changing indexes."""

    if len(rows) <= REPORT_SAMPLE_COUNT:
        return list(rows)
    rng = random.Random(f"{REPORT_SAMPLE_SEED}:{seed_suffix}")
    return rng.sample(rows, REPORT_SAMPLE_COUNT)


def _report_table(rows: Sequence[Mapping[str, object]]) -> str:
    """Render sampled questions as a compact Markdown table."""

    lines = [
        "| source_row | question_id | data_type | question_type | reason | question |",
        "| ---: | ---: | --- | --- | --- | --- |",
    ]
    for row in rows:
        question = str(row["question"]).replace("|", "\\|").replace("\n", " ")
        reason = str(row.get("reason", "retained"))
        lines.append(
            f"| {row['source_row']} | {row['question_id']} | `{row['data_type']}` "
            f"| `{row['question_type']}` | `{reason}` | {question} |"
        )
    return "\n".join(lines)


def _report_text(
    *,
    source_path: Path,
    manifest: Mapping[str, object],
    selected_samples: list[dict[str, object]],
    excluded_samples: list[dict[str, object]],
) -> str:
    """Build the human-readable SpatialLadder selection report."""

    counts = manifest["counts"]
    assert isinstance(counts, Mapping)
    question_types = ", ".join(f"`{value}`" for value in SELECTED_QUESTION_TYPES)
    return f"""# SpatialLadder 8 图 MV 筛选报告

## 筛选口径

- 原始标注：`{source_path}`
- 只保留 `data_type={DATA_TYPE}`、图片数为 {IMAGE_COUNT}，且 `question_type` 属于 {question_types} 的记录。
- 当前源数据中所有 `multi_view` 都是 8 图；图片数条件仍作为独立约束保留，用于阻止未来数据漂移。
- 原始 JSONL 与图片不修改、不删除、不复制。排除记录只写轻量索引，不进入后续 WDS。
- `object count` 是开放数值回答；另外两类是选择题，筛选不会改写原始答案格式。

## 统计

- 原始记录：{counts["source_records"]}
- 保留记录：{counts["selected_records"]}
- 排除记录：{counts["excluded_records"]}
- 保留记录引用的唯一图片：{counts["selected_unique_images"]}
- 保留题型分布：`{json.dumps(counts["selected_by_question_type"], ensure_ascii=False, sort_keys=True)}`
- 排除原因：`{json.dumps(counts["excluded_by_reason"], ensure_ascii=False, sort_keys=True)}`
- 原始 data_type 分布：`{json.dumps(counts["source_by_data_type"], ensure_ascii=False, sort_keys=True)}`
- 原始图片数分布：`{json.dumps(counts["source_by_image_count"], ensure_ascii=False, sort_keys=True)}`

## 保留题随机样例

{_report_table(selected_samples)}

## 排除题随机样例

{_report_table(excluded_samples)}
"""


def prepare(source: Path, output_dir: Path | None = None) -> dict[str, object]:
    """Build deterministic SpatialLadder selection indexes and audit files."""

    source = source.expanduser().resolve()
    raw_path = source / RAW_FILENAME
    image_root = source / "images"
    metadata_path = source.joinpath(*HF_METADATA.parts)
    if not raw_path.is_file():
        raise FileNotFoundError(f"missing SpatialLadder source: {raw_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"missing SpatialLadder image root: {image_root}")
    destination = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else source / "processed"
    )

    source_sha256 = _file_sha256(raw_path)
    upstream_revision = _upstream_revision(metadata_path, source_sha256)
    selected_entries: list[dict[str, object]] = []
    excluded_entries: list[dict[str, object]] = []
    selected_report_rows: list[dict[str, object]] = []
    excluded_report_rows: list[dict[str, object]] = []
    selected_images: set[str] = set()
    source_images: set[str] = set()
    seen_ids: set[int] = set()
    source_by_data_type: Counter[str] = Counter()
    source_by_question_type: Counter[str] = Counter()
    source_by_image_count: Counter[int] = Counter()
    selected_by_question_type: Counter[str] = Counter()
    excluded_by_reason: Counter[str] = Counter()

    with raw_path.open("r", encoding="utf-8") as file:
        for source_row, line in enumerate(file):
            line_number = source_row + 1
            if not line.strip():
                raise ValueError(
                    f"{raw_path.name} line {line_number} must not be blank"
                )
            row = _json_object(line, raw_path, line_number)
            question_id = _question_id(row, raw_path, line_number)
            if question_id in seen_ids:
                raise ValueError(f"duplicate SpatialLadder question_id: {question_id}")
            seen_ids.add(question_id)
            question = _required_string(row, "question", raw_path, line_number)
            _required_string(row, "answer", raw_path, line_number)
            question_type = _required_string(
                row, "question_type", raw_path, line_number
            )
            data_type = _required_string(row, "data_type", raw_path, line_number)
            _options(row, raw_path, line_number)
            images = _image_paths(row, raw_path, line_number)
            source_images.update(images)
            source_by_data_type[data_type] += 1
            source_by_question_type[question_type] += 1
            source_by_image_count[len(images)] += 1

            reason = _exclusion_reason(
                data_type=data_type,
                question_type=question_type,
                image_count=len(images),
            )
            entry = _index_entry(
                question_id=question_id,
                source_row=source_row,
                data_type=data_type,
                question_type=question_type,
                image_count=len(images),
                reason=reason,
            )
            report_row = {
                **entry,
                "question": question,
            }
            if reason is None:
                selected_entries.append(entry)
                selected_images.update(images)
                selected_by_question_type[question_type] += 1
                selected_report_rows.append(report_row)
            else:
                excluded_entries.append(entry)
                excluded_by_reason[reason] += 1
                excluded_report_rows.append(report_row)

    missing_images = [
        relative
        for relative in sorted(source_images)
        if not image_root.joinpath(*PurePosixPath(relative).parts).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"SpatialLadder records reference missing images: {missing_images[:20]}"
        )

    media_inventory: list[dict[str, object]] = []
    for relative in sorted(selected_images):
        image_path = image_root.joinpath(*PurePosixPath(relative).parts)
        media_inventory.append(
            {
                "path": f"images/{relative}",
                "byte_size": image_path.stat().st_size,
                "sha256": _file_sha256(image_path),
            }
        )

    selection_bytes = _jsonl_bytes(selected_entries)
    excluded_bytes = _jsonl_bytes(excluded_entries)
    base_manifest: dict[str, object] = {
        "format": FORMAT,
        "source": {
            "file": RAW_FILENAME,
            "byte_size": raw_path.stat().st_size,
            "sha256": source_sha256,
            "upstream_revision": upstream_revision,
        },
        "filter": {
            "data_type": DATA_TYPE,
            "image_count": IMAGE_COUNT,
            "question_types": list(SELECTED_QUESTION_TYPES),
            "exclusion_precedence": [
                NON_MV_REASON,
                NON_EIGHT_VIEW_REASON,
                QUESTION_TYPE_REASON,
            ],
        },
        "indexes": {
            "selection": {
                "file": f"processed/{SELECTION_FILENAME}",
                "records": len(selected_entries),
                "byte_size": len(selection_bytes),
                "sha256": hashlib.sha256(selection_bytes).hexdigest(),
            },
            "excluded": {
                "file": f"processed/{EXCLUDED_FILENAME}",
                "records": len(excluded_entries),
                "byte_size": len(excluded_bytes),
                "sha256": hashlib.sha256(excluded_bytes).hexdigest(),
            },
        },
        "counts": {
            "source_records": len(selected_entries) + len(excluded_entries),
            "selected_records": len(selected_entries),
            "excluded_records": len(excluded_entries),
            "source_unique_images": len(source_images),
            "selected_unique_images": len(selected_images),
            "source_by_data_type": _counter_dict(source_by_data_type),
            "source_by_question_type": _counter_dict(source_by_question_type),
            "source_by_image_count": _counter_dict(source_by_image_count),
            "selected_by_question_type": _counter_dict(selected_by_question_type),
            "excluded_by_reason": _counter_dict(excluded_by_reason),
        },
        "media": media_inventory,
    }
    revision = hashlib.sha256(_canonical_json_bytes(base_manifest)).hexdigest()
    manifest = {**base_manifest, "revision": revision}
    report = _report_text(
        source_path=raw_path,
        manifest=manifest,
        selected_samples=_sample_rows(selected_report_rows, seed_suffix="selected"),
        excluded_samples=_sample_rows(excluded_report_rows, seed_suffix="excluded"),
    ).encode("utf-8")

    _atomic_write(destination / SELECTION_FILENAME, selection_bytes)
    _atomic_write(destination / EXCLUDED_FILENAME, excluded_bytes)
    _atomic_write(destination / REPORT_FILENAME, report)
    _atomic_write(destination / MANIFEST_FILENAME, _canonical_json_bytes(manifest))
    return manifest


def main() -> None:
    """Run SpatialLadder preprocessing and print the selection summary."""

    args = _parser().parse_args()
    manifest = prepare(args.source, args.output_dir)
    counts = manifest["counts"]
    assert isinstance(counts, Mapping)
    print(
        json.dumps(
            {
                "revision": manifest["revision"],
                "selected_records": counts["selected_records"],
                "excluded_records": counts["excluded_records"],
                "selected_by_question_type": counts["selected_by_question_type"],
                "selected_unique_images": counts["selected_unique_images"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
