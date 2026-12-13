#!/usr/bin/env python3
"""Prepare auditable SPAR-7M-RGBD 2-to-8-image selection indexes."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import tempfile
from typing import BinaryIO


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT_DIR / "data/.cache/data/SPAR-7M-RGBD/spar"
SOURCE_NAMES = ("scannet", "scannetpp", "structured3d")
QUALITY_CATEGORIES = (
    "camera_motion_infer",
    "obj_spatial_relation_oc_mv",
    "obj_spatial_relation_oo_mv",
    "spatial_imagination_oc_mv",
    "spatial_imagination_oo_mv",
)
MIN_IMAGES = 2
MAX_IMAGES = 8
QUALITY_FILENAME = "SPAR_quality_categories_2to8.jsonl"
OTHER_FILENAME = "SPAR_other_categories_2to8.jsonl"
MANIFEST_FILENAME = "SPAR_2to8_selection.manifest.json"
REPORT_FILENAME = "SPAR_2to8_selection_report.md"
FORMAT = "spar_7m_rgbd/2to8_category_selection/v1"
REPORT_SAMPLE_COUNT = 20
REPORT_SAMPLE_SEED = 20260923
OPTION_PATTERN = re.compile(r"(?m)^\s*([ABCD])\s*[.)]\s*\S")
ANSWER_PATTERN = re.compile(r"[ABCD]")


def _parser() -> argparse.ArgumentParser:
    """Create the SPAR preprocessing command parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Extracted SPAR root containing source-specific qa_jsonl directories.",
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


def _atomic_write(path: Path, payload: bytes) -> None:
    """Atomically replace one generated control file after flushing its bytes."""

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


def _discover_qa_files(source: Path) -> tuple[Path, ...]:
    """Discover current QA JSONL files without traversing SPAR image trees."""

    files: list[Path] = []
    missing_roots: list[Path] = []
    for source_name in SOURCE_NAMES:
        qa_root = source / source_name / "qa_jsonl"
        if not qa_root.is_dir():
            missing_roots.append(qa_root)
            continue
        files.extend(path for path in qa_root.rglob("*.jsonl") if path.is_file())
    if missing_roots:
        missing = ", ".join(str(path) for path in missing_roots)
        raise FileNotFoundError(f"missing SPAR qa_jsonl roots: {missing}")
    if not files:
        raise FileNotFoundError(f"no SPAR QA JSONL files below {source}")
    return tuple(sorted(files, key=lambda path: path.relative_to(source).as_posix()))


def _conversation_text(record: Mapping[str, object], role: str) -> str:
    """Return the first normalized conversation turn for one role."""

    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        return ""
    for turn in conversations:
        if isinstance(turn, Mapping) and turn.get("from") == role:
            value = turn.get("value")
            return value.strip() if isinstance(value, str) else ""
    return ""


def _multiple_choice_failure(record: Mapping[str, object]) -> str | None:
    """Return why a row is not a strict four-option multiple-choice question."""

    question = _conversation_text(record, "human")
    labels = {match.group(1) for match in OPTION_PATTERN.finditer(question)}
    if labels != {"A", "B", "C", "D"}:
        return "missing_abcd_option_lines"
    answer = _conversation_text(record, "gpt")
    if ANSWER_PATTERN.fullmatch(answer) is None:
        return "answer_not_single_abcd"
    return None


def _required_string(
    record: Mapping[str, object],
    field: str,
    *,
    source_file: str,
    line_number: int,
) -> str:
    """Read one required non-empty string from a source row."""

    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{source_file}:{line_number} requires non-empty string field {field!r}"
        )
    return value


def _image_count(
    record: Mapping[str, object], *, source_file: str, line_number: int
) -> int:
    """Validate SPAR image references and return their count."""

    value = record.get("image")
    if not isinstance(value, list) or not value:
        raise ValueError(f"{source_file}:{line_number} requires a non-empty image list")
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"{source_file}:{line_number} image[{index}] must be non-empty text"
            )
        path = PurePosixPath(item)
        if path.is_absolute() or ".." in path.parts or not path.name:
            raise ValueError(
                f"{source_file}:{line_number} contains unsafe image path {item!r}"
            )
    return len(value)


def _source_context(relative_path: PurePosixPath) -> tuple[str, str, str]:
    """Extract source, split, and declared answer format from one QA path."""

    parts = relative_path.parts
    if len(parts) < 6 or parts[1] != "qa_jsonl":
        raise ValueError(f"unexpected SPAR QA path: {relative_path.as_posix()}")
    return parts[0], parts[2], parts[-2]


def _index_entry(
    *,
    sample_id: str,
    source_file: str,
    source_row: int,
    source_name: str,
    split: str,
    category: str,
    declared_format: str,
    image_count: int,
) -> dict[str, object]:
    """Build one portable source-row index entry."""

    return {
        "category": category,
        "declared_format": declared_format,
        "id": sample_id,
        "image_count": image_count,
        "source": source_name,
        "source_file": source_file,
        "source_row": source_row,
        "split": split,
    }


class _StreamingIndexWriter:
    """Write a deterministic JSONL index while computing its publication metadata."""

    def __init__(self, path: Path) -> None:
        """Open a sibling temporary file for one final index path."""

        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        self.path = path
        self.temporary = Path(temporary_name)
        self.file: BinaryIO = os.fdopen(descriptor, "wb")
        self.digest = hashlib.sha256()
        self.byte_size = 0
        self.row_count = 0
        self._closed = False

    def write(self, entry: Mapping[str, object]) -> None:
        """Append one canonical JSON object to the index."""

        payload = _canonical_json_bytes(entry)
        self.file.write(payload)
        self.digest.update(payload)
        self.byte_size += len(payload)
        self.row_count += 1

    def finalize(self) -> dict[str, object]:
        """Flush and atomically publish the index, returning bound metadata."""

        if self._closed:
            raise RuntimeError(f"index writer already closed: {self.path}")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        self._closed = True
        self.temporary.replace(self.path)
        return {
            "file": self.path.name,
            "records": self.row_count,
            "byte_size": self.byte_size,
            "sha256": self.digest.hexdigest(),
        }

    def abort(self) -> None:
        """Close and remove an unpublished temporary index."""

        if not self._closed:
            self.file.close()
            self._closed = True
        self.temporary.unlink(missing_ok=True)


def _counter_dict(counter: Counter[object]) -> dict[str, int]:
    """Return a stable string-keyed counter mapping."""

    return {str(key): counter[key] for key in sorted(counter, key=str)}


def _reservoir_add(
    reservoir: list[dict[str, object]],
    candidate: dict[str, object],
    *,
    seen: int,
    rng: random.Random,
) -> None:
    """Maintain a deterministic bounded report sample."""

    if len(reservoir) < REPORT_SAMPLE_COUNT:
        reservoir.append(candidate)
        return
    replacement = rng.randrange(seen)
    if replacement < REPORT_SAMPLE_COUNT:
        reservoir[replacement] = candidate


def _sample_table(rows: Iterable[Mapping[str, object]]) -> str:
    """Render sampled questions as a compact Markdown table."""

    lines = [
        "| source_file:row | id | category | images | question |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        question = str(row["question"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{row['source_file']}:{int(row['source_row']) + 1}` "
            f"| `{row['id']}` | `{row['category']}` | {row['image_count']} "
            f"| {question} |"
        )
    return "\n".join(lines)


def _report_text(
    *,
    source: Path,
    counts: Mapping[str, object],
    quality_samples: list[dict[str, object]],
    other_samples: list[dict[str, object]],
) -> str:
    """Build the human-readable SPAR selection report."""

    quality_categories = ", ".join(f"`{item}`" for item in QUALITY_CATEGORIES)
    return f"""# SPAR-7M-RGBD 2–8 图筛选报告

## 筛选口径

- 数据根目录：`{source}`
- 当前磁盘上的 QA 记录全部通过严格选择题检查：题干包含 `A/B/C/D` 四个选项，答案是单个 `A/B/C/D`。
- 优质集包含五个类别：{quality_categories}。
- 两份索引均只保留 2–8 图记录。原始 JSONL 与图片不修改、不删除、不复制。
- 本步骤只校验图片引用格式，不遍历或哈希大规模图片目录；实际媒体存在性由后续 recipe/materialization 审计负责。

## 总量

- QA 文件：{counts["source_files"]}
- 当前 QA 记录：{counts["source_records"]}
- 2–8 图记录：{counts["eligible_records"]}
- 优质五类 2–8 图记录：{counts["quality_records"]}
- 其他类别 2–8 图记录：{counts["other_records"]}
- 2–8 图之外、未写入索引：{counts["outside_image_range_records"]}

## 分布

- 全量图片数：`{json.dumps(counts["source_by_image_count"], ensure_ascii=False, sort_keys=True)}`
- 优质集类别：`{json.dumps(counts["quality_by_category"], ensure_ascii=False, sort_keys=True)}`
- 其他集类别：`{json.dumps(counts["other_by_category"], ensure_ascii=False, sort_keys=True)}`
- 优质集来源：`{json.dumps(counts["quality_by_source"], ensure_ascii=False, sort_keys=True)}`
- 其他集来源：`{json.dumps(counts["other_by_source"], ensure_ascii=False, sort_keys=True)}`

## 优质集随机样例

{_sample_table(quality_samples)}

## 其他类别随机样例

{_sample_table(other_samples)}
"""


def prepare(source: Path, output_dir: Path | None = None) -> dict[str, object]:
    """Build deterministic SPAR 2-to-8-image category indexes and audit files."""

    source = source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"SPAR source root does not exist: {source}")
    destination = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else source / "processed"
    )
    destination.mkdir(parents=True, exist_ok=True)
    quality_writer = _StreamingIndexWriter(destination / QUALITY_FILENAME)
    other_writer = _StreamingIndexWriter(destination / OTHER_FILENAME)

    qa_files = _discover_qa_files(source)
    source_files: list[dict[str, object]] = []
    source_by_image_count: Counter[int] = Counter()
    quality_by_category: Counter[str] = Counter()
    other_by_category: Counter[str] = Counter()
    quality_by_source: Counter[str] = Counter()
    other_by_source: Counter[str] = Counter()
    quality_by_split: Counter[str] = Counter()
    other_by_split: Counter[str] = Counter()
    quality_by_image_count: Counter[int] = Counter()
    other_by_image_count: Counter[int] = Counter()
    quality_samples: list[dict[str, object]] = []
    other_samples: list[dict[str, object]] = []
    quality_rng = random.Random(f"{REPORT_SAMPLE_SEED}:quality")
    other_rng = random.Random(f"{REPORT_SAMPLE_SEED}:other")
    source_records = 0
    outside_image_range_records = 0

    try:
        for file_index, path in enumerate(qa_files, start=1):
            relative = PurePosixPath(path.relative_to(source).as_posix())
            relative_text = relative.as_posix()
            source_name, split, declared_format = _source_context(relative)
            source_digest = hashlib.sha256()
            rows_in_file = 0
            with path.open("rb") as file:
                for source_row, line in enumerate(file):
                    line_number = source_row + 1
                    source_digest.update(line)
                    if not line.strip():
                        raise ValueError(
                            f"{relative_text}:{line_number} must not be blank"
                        )
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(
                            f"{relative_text}:{line_number} must contain a JSON object"
                        )
                    sample_id = _required_string(
                        value,
                        "id",
                        source_file=relative_text,
                        line_number=line_number,
                    )
                    category = _required_string(
                        value,
                        "type",
                        source_file=relative_text,
                        line_number=line_number,
                    )
                    question = _conversation_text(value, "human")
                    failure = _multiple_choice_failure(value)
                    if failure is not None:
                        raise ValueError(
                            f"{relative_text}:{line_number} is not a strict "
                            f"multiple-choice record: {failure}"
                        )
                    image_count = _image_count(
                        value,
                        source_file=relative_text,
                        line_number=line_number,
                    )
                    rows_in_file += 1
                    source_records += 1
                    source_by_image_count[image_count] += 1
                    if not MIN_IMAGES <= image_count <= MAX_IMAGES:
                        outside_image_range_records += 1
                        continue

                    entry = _index_entry(
                        sample_id=sample_id,
                        source_file=relative_text,
                        source_row=source_row,
                        source_name=source_name,
                        split=split,
                        category=category,
                        declared_format=declared_format,
                        image_count=image_count,
                    )
                    sample = {
                        **entry,
                        "question": question,
                    }
                    if category in QUALITY_CATEGORIES:
                        quality_writer.write(entry)
                        quality_by_category[category] += 1
                        quality_by_source[source_name] += 1
                        quality_by_split[split] += 1
                        quality_by_image_count[image_count] += 1
                        _reservoir_add(
                            quality_samples,
                            sample,
                            seen=quality_writer.row_count,
                            rng=quality_rng,
                        )
                    else:
                        other_writer.write(entry)
                        other_by_category[category] += 1
                        other_by_source[source_name] += 1
                        other_by_split[split] += 1
                        other_by_image_count[image_count] += 1
                        _reservoir_add(
                            other_samples,
                            sample,
                            seen=other_writer.row_count,
                            rng=other_rng,
                        )
            source_files.append(
                {
                    "file": relative_text,
                    "records": rows_in_file,
                    "byte_size": path.stat().st_size,
                    "sha256": source_digest.hexdigest(),
                }
            )
            print(
                f"scanned {file_index}/{len(qa_files)} {relative_text}: "
                f"rows={rows_in_file:,}",
                flush=True,
            )

        indexes = {
            "quality_categories": quality_writer.finalize(),
            "other_categories": other_writer.finalize(),
        }
    except BaseException:
        quality_writer.abort()
        other_writer.abort()
        raise

    eligible_records = int(indexes["quality_categories"]["records"]) + int(
        indexes["other_categories"]["records"]
    )
    if source_records != eligible_records + outside_image_range_records:
        raise AssertionError("SPAR record accounting mismatch")
    counts: dict[str, object] = {
        "source_files": len(source_files),
        "source_records": source_records,
        "eligible_records": eligible_records,
        "quality_records": indexes["quality_categories"]["records"],
        "other_records": indexes["other_categories"]["records"],
        "outside_image_range_records": outside_image_range_records,
        "source_by_image_count": _counter_dict(source_by_image_count),
        "quality_by_category": _counter_dict(quality_by_category),
        "other_by_category": _counter_dict(other_by_category),
        "quality_by_source": _counter_dict(quality_by_source),
        "other_by_source": _counter_dict(other_by_source),
        "quality_by_split": _counter_dict(quality_by_split),
        "other_by_split": _counter_dict(other_by_split),
        "quality_by_image_count": _counter_dict(quality_by_image_count),
        "other_by_image_count": _counter_dict(other_by_image_count),
    }
    base_manifest: dict[str, object] = {
        "format": FORMAT,
        "source_root": source.name,
        "source_files": source_files,
        "filter": {
            "minimum_images": MIN_IMAGES,
            "maximum_images": MAX_IMAGES,
            "quality_categories": list(QUALITY_CATEGORIES),
            "multiple_choice_rule": "abcd_option_lines_and_single_abcd_answer/v1",
            "non_multiple_choice_policy": "fail_closed",
        },
        "indexes": indexes,
        "counts": counts,
    }
    revision = hashlib.sha256(_canonical_json_bytes(base_manifest)).hexdigest()
    manifest = {**base_manifest, "revision": revision}
    report = _report_text(
        source=source,
        counts=counts,
        quality_samples=quality_samples,
        other_samples=other_samples,
    )
    _atomic_write(destination / REPORT_FILENAME, report.encode("utf-8"))
    _atomic_write(destination / MANIFEST_FILENAME, _canonical_json_bytes(manifest))
    return manifest


def main() -> None:
    """Run SPAR preprocessing and print the published selection summary."""

    args = _parser().parse_args()
    manifest = prepare(args.source, args.output_dir)
    counts = manifest["counts"]
    assert isinstance(counts, Mapping)
    print(
        json.dumps(
            {
                "revision": manifest["revision"],
                "quality_records": counts["quality_records"],
                "other_records": counts["other_records"],
                "eligible_records": counts["eligible_records"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
