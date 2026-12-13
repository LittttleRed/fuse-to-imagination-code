#!/usr/bin/env python3
"""Prepare auditable MindCube train-selection indexes from the full corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT_DIR / "data/.cache/data/MindCube"
RAW_JSONL = PurePosixPath("raw/MindCube.jsonl")
TINYBENCH_JSONL = PurePosixPath("raw/MindCube_tinybench.jsonl")
SELECTION_FILENAME = "MindCube_train_selection.jsonl"
EXCLUDED_FILENAME = "MindCube_train_excluded.jsonl"
MANIFEST_FILENAME = "MindCube_train_selection.manifest.json"
REPORT_FILENAME = "MindCube_train_selection_report.md"
FORMAT = "mindcube/train_selection/v2"
ROTATION_EXCLUSION_REASON = "rotation_not_supported_for_spatial_data_generation"
TINYBENCH_EXCLUSION_REASON = "held_out_mindcube_tinybench"
REPORT_SAMPLE_COUNT = 20
REPORT_SAMPLE_SEED = 20260923
READ_CHUNK_BYTES = 8 * 1024 * 1024
RAW_ID_PATTERN = re.compile(r'^\s*\{\s*"id"\s*:\s*"([^"]+)"')


def _parser() -> argparse.ArgumentParser:
    """Create the preprocessing command parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Create MindCube full-corpus train-selection indexes while leaving "
            "all original annotations and images untouched."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="MindCube repository root or its data directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to <data-root>/processed.",
    )
    return parser


def _data_root(source: Path) -> Path:
    """Resolve a MindCube repository root or direct data directory."""

    candidate = source.expanduser().resolve()
    if all(
        (candidate / relative.as_posix()).is_file()
        for relative in (RAW_JSONL, TINYBENCH_JSONL)
    ):
        return candidate
    nested = candidate / "data"
    if all(
        (nested / relative.as_posix()).is_file()
        for relative in (RAW_JSONL, TINYBENCH_JSONL)
    ):
        return nested
    raise FileNotFoundError(
        "cannot find MindCube.jsonl and MindCube_tinybench.jsonl below "
        f"MindCube source: {candidate}"
    )


def _file_sha256(path: Path) -> str:
    """Hash one file in bounded chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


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


def _parse_json_object(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one JSONL object with precise physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in {path.name} line {line_number}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} line {line_number} must be an object")
    return value


def _raw_id(line: str, path: Path, line_number: int) -> str:
    """Extract a leading MindCube ID before parsing a potentially damaged row."""

    match = RAW_ID_PATTERN.match(line)
    if match is None:
        raise ValueError(f"{path.name} line {line_number} has no leading string id")
    return match.group(1)


def _tinybench_rows(path: Path) -> dict[str, dict[str, object]]:
    """Load the held-out TinyBench rows used as the exclusion ID contract."""

    rows: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = _parse_json_object(line, path, line_number)
            sample_id = _required_string(row, "id", path, line_number)
            if sample_id in rows:
                raise ValueError(f"duplicate TinyBench sample id: {sample_id}")
            rows[sample_id] = row
    if not rows:
        raise ValueError("MindCube_tinybench.jsonl must not be empty")
    return rows


def _scene_type(sample_id: str) -> str:
    """Return the normalized scene family encoded by a MindCube sample ID."""

    prefix = sample_id.split("_", 1)[0]
    mapping = {
        "among": "among",
        "around": "around",
        "aroundnew": "around",
        "rotation": "rotation",
    }
    try:
        return mapping[prefix]
    except KeyError as error:
        raise ValueError(f"unknown MindCube ID prefix in {sample_id!r}") from error


def _required_string(
    row: Mapping[str, object],
    field: str,
    path: Path,
    line_number: int,
) -> str:
    """Read one required non-empty string from a raw row."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path.name} line {line_number} requires non-empty {field}")
    return value


def _sample_type(row: Mapping[str, object], path: Path, line_number: int) -> str:
    """Normalize MindCube's mixed string/integer ``type`` field for statistics."""

    value = row.get("type")
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise ValueError(f"{path.name} line {line_number} has invalid type field")
    normalized = str(value)
    if not normalized:
        raise ValueError(f"{path.name} line {line_number} has empty type field")
    return normalized


def _image_paths(
    row: Mapping[str, object], path: Path, line_number: int
) -> tuple[str, ...]:
    """Validate and return portable image paths from one raw row."""

    value = row.get("images")
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{path.name} line {line_number} requires at least two images")
    paths: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"{path.name} line {line_number} images[{index}] must be text"
            )
        relative = PurePosixPath(item)
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError(f"unsafe MindCube image path: {item}")
        paths.append(relative.as_posix())
    return tuple(paths)


def _category_values(
    row: Mapping[str, object], path: Path, line_number: int
) -> tuple[str, ...]:
    """Validate and return category labels from one raw row."""

    value = row.get("category")
    if not isinstance(value, list) or not value:
        raise ValueError(f"{path.name} line {line_number} requires category list")
    if not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{path.name} line {line_number} has invalid categories")
    return tuple(value)


def _index_entry(
    *,
    sample_id: str,
    source_row: int,
    scene_type: str,
    image_count: int,
    reason: str | None = None,
) -> dict[str, object]:
    """Build one retained or excluded index entry."""

    entry: dict[str, object] = {
        "id": sample_id,
        "source_row": source_row,
        "scene_type": scene_type,
        "image_count": image_count,
    }
    if reason is not None:
        entry["reason"] = reason
    return entry


def _counter_dict(counter: Counter[object]) -> dict[str, int]:
    """Return a stable string-keyed counter mapping."""

    return {str(key): counter[key] for key in sorted(counter, key=str)}


def _jsonl_bytes(entries: list[dict[str, object]]) -> bytes:
    """Serialize ordered index entries as canonical JSONL."""

    return b"".join(_canonical_json_bytes(entry) for entry in entries)


def _sample_rows(
    rows: list[dict[str, object]],
    *,
    seed_suffix: str,
) -> list[dict[str, object]]:
    """Choose a deterministic report-only sample without changing indexes."""

    if len(rows) <= REPORT_SAMPLE_COUNT:
        return list(rows)
    rng = random.Random(f"{REPORT_SAMPLE_SEED}:{seed_suffix}")
    return rng.sample(rows, REPORT_SAMPLE_COUNT)


def _report_table(rows: list[dict[str, object]]) -> str:
    """Render sampled raw questions as a compact Markdown table."""

    lines = [
        "| source_row | id | scene_type | reason | question |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for row in rows:
        question = str(row["question"]).replace("|", "\\|").replace("\n", " ")
        reason = str(row.get("reason", "retained"))
        lines.append(
            f"| {row['source_row']} | `{row['id']}` | {row['scene_type']} "
            f"| `{reason}` | {question} |"
        )
    return "\n".join(lines)


def _report_text(
    *,
    raw_path: Path,
    tinybench_path: Path,
    manifest: Mapping[str, object],
    retained_samples: list[dict[str, object]],
    excluded_samples: list[dict[str, object]],
) -> str:
    """Build the human-readable filtering audit report."""

    counts = manifest["counts"]
    assert isinstance(counts, Mapping)
    return f"""# MindCube 完整集筛选报告

## 筛选口径

- 完整标注：`{raw_path}`
- Held-out 排除来源：`{tinybench_path}`
- 原始数据不修改、不删除，也不复制图片。
- 首先按 ID 排除 TinyBench 全部 {counts["tinybench_records"]} 条，再从剩余数据排除 `rotation`。
- TinyBench 排除优先于 rotation，因此 TinyBench 内的 rotation 不重复计数。
- 保留 `among` 与 `around`；`around_*` 和 `aroundnew_*` 统一记为 `around`。
- 完整标注中一个损坏 JSON 行属于 TinyBench；脚本先读取其稳定 ID，再使用 TinyBench 合法副本完成排除审计，不修写原文件。
- recipe 只消费 selection index，被排除记录不会进入 WDS。

## 统计

- 完整集记录：{counts["source_records"]}
- 保留记录：{counts["selected_records"]}
- 排除记录：{counts["excluded_records"]}
- 排除原因：`{json.dumps(counts["excluded_by_reason"], ensure_ascii=False, sort_keys=True)}`
- 保留记录引用的唯一图片：{counts["selected_unique_images"]}
- 原始场景类型分布：`{json.dumps(counts["source_by_scene_type"], ensure_ascii=False, sort_keys=True)}`
- 保留图片数分布：`{json.dumps(counts["selected_by_image_count"], ensure_ascii=False, sort_keys=True)}`
- 排除图片数分布：`{json.dumps(counts["excluded_by_image_count"], ensure_ascii=False, sort_keys=True)}`

## 保留题随机样例

{_report_table(retained_samples)}

## 排除题随机样例

{_report_table(excluded_samples)}
"""


def prepare(source: Path, output_dir: Path | None = None) -> dict[str, object]:
    """Build deterministic full-corpus selection indexes and audit files."""

    data_root = _data_root(source)
    raw_path = data_root.joinpath(*RAW_JSONL.parts)
    tinybench_path = data_root.joinpath(*TINYBENCH_JSONL.parts)
    destination = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else data_root / "processed"
    )
    selection_path = destination / SELECTION_FILENAME
    excluded_path = destination / EXCLUDED_FILENAME
    manifest_path = destination / MANIFEST_FILENAME
    report_path = destination / REPORT_FILENAME

    tinybench_rows = _tinybench_rows(tinybench_path)
    selected_entries: list[dict[str, object]] = []
    excluded_entries: list[dict[str, object]] = []
    retained_report_rows: list[dict[str, object]] = []
    excluded_report_rows: list[dict[str, object]] = []
    selected_images: set[str] = set()
    seen_ids: set[str] = set()
    seen_tinybench_ids: set[str] = set()
    source_by_scene_type: Counter[str] = Counter()
    source_by_sample_type: Counter[str] = Counter()
    source_by_category: Counter[str] = Counter()
    selected_by_image_count: Counter[int] = Counter()
    excluded_by_image_count: Counter[int] = Counter()
    excluded_by_reason: Counter[str] = Counter()

    with raw_path.open("r", encoding="utf-8") as file:
        for source_row, line in enumerate(file):
            line_number = source_row + 1
            if not line.strip():
                raise ValueError(
                    f"{raw_path.name} line {line_number} must not be blank"
                )
            sample_id = _raw_id(line, raw_path, line_number)
            if sample_id in seen_ids:
                raise ValueError(f"duplicate MindCube sample id: {sample_id}")
            seen_ids.add(sample_id)

            is_tinybench = sample_id in tinybench_rows
            if is_tinybench:
                row = tinybench_rows[sample_id]
                seen_tinybench_ids.add(sample_id)
            else:
                row = _parse_json_object(line, raw_path, line_number)
                if _required_string(row, "id", raw_path, line_number) != sample_id:
                    raise ValueError(
                        f"{raw_path.name} line {line_number} id extraction mismatch"
                    )

            question = _required_string(row, "question", raw_path, line_number)
            _required_string(row, "gt_answer", raw_path, line_number)
            sample_type = _sample_type(row, raw_path, line_number)
            categories = _category_values(row, raw_path, line_number)
            image_paths = _image_paths(row, raw_path, line_number)
            scene_type = _scene_type(sample_id)

            source_by_scene_type[scene_type] += 1
            source_by_sample_type[sample_type] += 1
            source_by_category.update(categories)
            report_row: dict[str, object] = {
                "source_row": source_row,
                "id": sample_id,
                "scene_type": scene_type,
                "question": question,
            }
            reason: str | None = None
            if is_tinybench:
                reason = TINYBENCH_EXCLUSION_REASON
            elif scene_type == "rotation":
                reason = ROTATION_EXCLUSION_REASON

            if reason is not None:
                excluded_entries.append(
                    _index_entry(
                        sample_id=sample_id,
                        source_row=source_row,
                        scene_type=scene_type,
                        image_count=len(image_paths),
                        reason=reason,
                    )
                )
                excluded_by_image_count[len(image_paths)] += 1
                excluded_by_reason[reason] += 1
                report_row["reason"] = reason
                excluded_report_rows.append(report_row)
                continue

            selected_entries.append(
                _index_entry(
                    sample_id=sample_id,
                    source_row=source_row,
                    scene_type=scene_type,
                    image_count=len(image_paths),
                )
            )
            selected_by_image_count[len(image_paths)] += 1
            selected_images.update(image_paths)
            retained_report_rows.append(report_row)

    missing_tinybench_ids = set(tinybench_rows) - seen_tinybench_ids
    if missing_tinybench_ids:
        examples = sorted(missing_tinybench_ids)[:10]
        raise ValueError(f"TinyBench IDs missing from MindCube.jsonl: {examples}")

    selection_bytes = _jsonl_bytes(selected_entries)
    excluded_bytes = _jsonl_bytes(excluded_entries)
    media_inventory: list[dict[str, object]] = []
    for relative_path in sorted(selected_images):
        image_path = data_root.joinpath(*PurePosixPath(relative_path).parts)
        if not image_path.is_file():
            raise FileNotFoundError(f"missing selected MindCube image: {image_path}")
        media_inventory.append(
            {
                "path": relative_path,
                "byte_size": image_path.stat().st_size,
                "sha256": _file_sha256(image_path),
            }
        )

    base_manifest: dict[str, object] = {
        "format": FORMAT,
        "sources": {
            "full": {
                "file": RAW_JSONL.as_posix(),
                "byte_size": raw_path.stat().st_size,
                "sha256": _file_sha256(raw_path),
            },
            "tinybench": {
                "file": TINYBENCH_JSONL.as_posix(),
                "byte_size": tinybench_path.stat().st_size,
                "sha256": _file_sha256(tinybench_path),
            },
        },
        "filter": {
            "scene_type_rule": "sample_id_prefix/v2",
            "included_scene_types": ["among", "around"],
            "excluded_scene_types": ["rotation"],
            "benchmark_exclusion_rule": "tinybench_id_membership/v1",
            "exclusion_precedence": ["tinybench", "rotation"],
            "tinybench_exclusion_reason": TINYBENCH_EXCLUSION_REASON,
            "rotation_exclusion_reason": ROTATION_EXCLUSION_REASON,
        },
        "indexes": {
            "selection": {
                "file": f"processed/{SELECTION_FILENAME}",
                "byte_size": len(selection_bytes),
                "sha256": hashlib.sha256(selection_bytes).hexdigest(),
            },
            "excluded": {
                "file": f"processed/{EXCLUDED_FILENAME}",
                "byte_size": len(excluded_bytes),
                "sha256": hashlib.sha256(excluded_bytes).hexdigest(),
            },
        },
        "counts": {
            "source_records": len(selected_entries) + len(excluded_entries),
            "tinybench_records": len(tinybench_rows),
            "selected_records": len(selected_entries),
            "excluded_records": len(excluded_entries),
            "excluded_by_reason": _counter_dict(excluded_by_reason),
            "selected_unique_images": len(media_inventory),
            "source_by_scene_type": _counter_dict(source_by_scene_type),
            "source_by_sample_type": _counter_dict(source_by_sample_type),
            "source_by_category": _counter_dict(source_by_category),
            "selected_by_image_count": _counter_dict(selected_by_image_count),
            "excluded_by_image_count": _counter_dict(excluded_by_image_count),
        },
        "media": media_inventory,
    }
    revision = hashlib.sha256(_canonical_json_bytes(base_manifest)).hexdigest()
    manifest = {**base_manifest, "revision": revision}
    report = _report_text(
        raw_path=raw_path,
        tinybench_path=tinybench_path,
        manifest=manifest,
        retained_samples=_sample_rows(retained_report_rows, seed_suffix="selected"),
        excluded_samples=_sample_rows(excluded_report_rows, seed_suffix="excluded"),
    ).encode("utf-8")

    _atomic_write(selection_path, selection_bytes)
    _atomic_write(excluded_path, excluded_bytes)
    _atomic_write(report_path, report)
    _atomic_write(manifest_path, _canonical_json_bytes(manifest))
    return manifest


def main() -> None:
    """Run MindCube preprocessing and print the published selection summary."""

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
                "excluded_by_reason": counts["excluded_by_reason"],
                "selected_unique_images": counts["selected_unique_images"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
