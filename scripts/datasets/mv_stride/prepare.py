#!/usr/bin/env python3
"""Create a deterministic, scene-capped 120K MV-STRIDE selection index."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = ROOT_DIR / "data/.cache/data/MV-STRIDE"
DEFAULT_TARGET = 120_000
DEFAULT_SEED = 20260923
SOURCE_WEIGHTS = {"infinigen": 0.65, "scannetpp": 0.35}
SOURCE_SCENE_CAPS = {"infinigen": 220, "scannetpp": 420}
SOURCE_SCENE_CATEGORY_CAPS = {"infinigen": 20, "scannetpp": 40}
IMAGE_GROUP_CATEGORY_CAP = 2
MIN_IMAGES = 2
MAX_IMAGES = 6
MSR_CATEGORIES = frozenset({"MSR_Cam", "MSR_Cam_Obj", "MSR_Counting", "MSR_Obj_Obj"})
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
ANSWER_PATTERN = re.compile(r"^\s*([A-D])(?:\s*:|\b)", re.IGNORECASE)
FORMAT = "mv_stride/scene_capped_selection/v1"
READ_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Candidate:
    """One eligible MV-STRIDE QA represented by compact sampling metadata."""

    source: str
    source_row: int
    scene_name: str
    category: str
    level: str
    image_count: int
    image_group_sha256: str
    question_sha256: str
    answer_option: str | None
    priority: str


@dataclass(frozen=True)
class SourceScan:
    """Eligible candidates and audit counters for one physical source."""

    source: str
    annotation_path: Path
    config_path: Path
    candidates_by_category: Mapping[str, tuple[Candidate, ...]]
    total_rows: int
    rejected: Mapping[str, int]
    image_files: int
    image_bytes: int


def _parser() -> argparse.ArgumentParser:
    """Create the preprocessing command parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to <source>/processed.",
    )
    parser.add_argument("--target-total", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def _iter_json_array(path: Path, *, chunk_size: int = 1 << 20) -> Iterator[object]:
    """Stream values from a top-level JSON array without loading it entirely."""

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
                        raise ValueError(f"empty JSON annotation: {path}")
                    continue
                if buffer[position] != "[":
                    raise ValueError(f"annotation is not a JSON array: {path}")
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
                    raise ValueError(
                        f"truncated or invalid JSON annotation: {path}"
                    ) from error
                buffer = buffer[position:] + file.read(chunk_size)
                position = 0
                eof = file.tell() == path.stat().st_size
                continue
            yield value
            position = end


def _source_files(root: Path, source: str) -> tuple[Path, Path]:
    """Resolve atomic annotations and hierarchy config for one source."""

    if source == "infinigen":
        annotation = (
            "Infinigen_MultilevelCategories_20260403_sampled_MCA_Multistage_atomic.json"
        )
        config = "qa_config_infinigen.json"
    elif source == "scannetpp":
        annotation = (
            "ScannetppIphone_MultilevelCategories_20260313_sampled_"
            "MCA_Multistage_atomic.json"
        )
        config = "qa_config_scannetpp.json"
    else:
        raise ValueError(f"unsupported MV-STRIDE source: {source}")
    return root / "annotations" / source / annotation, root / "configs" / config


def _level_mapping(path: Path) -> dict[str, str]:
    """Map configured question categories to hierarchy levels."""

    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"invalid MV-STRIDE config: {path}")
    result: dict[str, str] = {}
    groups = (
        ("Level I", "level1_qa_types"),
        ("Level II", "level2_qa_types"),
        ("Level III", "qa_types"),
        ("Level III", "msr_qa_types"),
    )
    for level, key in groups:
        categories = config.get(key)
        if not isinstance(categories, dict):
            raise ValueError(f"missing {key!r} in {path}")
        for category in categories:
            previous = result.setdefault(category, level)
            if previous != level:
                raise ValueError(
                    f"category {category!r} belongs to {previous} and {level}"
                )
    return result


def _available_images(root: Path, source: str) -> tuple[set[str], int]:
    """Return existing image references and their total byte size."""

    image_root = root / "images" / source
    if not image_root.is_dir():
        raise FileNotFoundError(f"missing image root: {image_root}")
    paths: set[str] = set()
    total_bytes = 0
    for path in image_root.rglob("*"):
        if (
            not path.is_file()
            or path.suffix.lower() not in IMAGE_SUFFIXES
            or path.stat().st_size <= 0
        ):
            continue
        paths.add(path.relative_to(root).as_posix())
        total_bytes += path.stat().st_size
    if not paths:
        raise FileNotFoundError(f"no images below {image_root}")
    return paths, total_bytes


def _message_text(record: Mapping[str, object], role: str) -> str | None:
    """Return the first non-empty message for one role."""

    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != role:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


def _stable_digest(*parts: object) -> str:
    """Hash a sequence of semantic sampling values."""

    text = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _answer_option(answer: str) -> str | None:
    """Extract a strict A-D answer option from an assistant response."""

    match = ANSWER_PATTERN.match(answer)
    return match.group(1).upper() if match is not None else None


def _candidate(
    record: Mapping[str, object],
    *,
    source: str,
    source_row: int,
    levels: Mapping[str, str],
    available_images: set[str],
    seed: int,
) -> tuple[Candidate | None, str | None]:
    """Validate one row and return either a compact candidate or rejection reason."""

    category = record.get("category")
    if not isinstance(category, str):
        return None, "invalid_category"
    level = levels.get(category)
    if level not in {"Level II", "Level III"}:
        return None, "level_i_or_unknown"
    scene_name = record.get("scene_name")
    if not isinstance(scene_name, str) or not scene_name:
        return None, "invalid_scene"
    images = record.get("images")
    if (
        not isinstance(images, list)
        or not MIN_IMAGES <= len(images) <= MAX_IMAGES
        or not all(isinstance(path, str) and path for path in images)
    ):
        return None, "invalid_image_list"
    normalized_images = tuple(str(path) for path in images)
    if len(set(normalized_images)) != len(normalized_images):
        return None, "duplicate_image_reference"
    if not all(path in available_images for path in normalized_images):
        return None, "missing_image"
    question = _message_text(record, "user")
    answer = _message_text(record, "assistant")
    if question is None or answer is None:
        return None, "invalid_messages"
    option = _answer_option(answer)
    image_group = _stable_digest(*sorted(normalized_images))
    normalized_question = " ".join(question.replace("<image>", " ").split())
    question_digest = _stable_digest(normalized_question)
    return (
        Candidate(
            source=source,
            source_row=source_row,
            scene_name=scene_name,
            category=category,
            level=level,
            image_count=len(normalized_images),
            image_group_sha256=image_group,
            question_sha256=question_digest,
            answer_option=option,
            priority=_stable_digest(seed, source, category, source_row),
        ),
        None,
    )


def _scan_source(root: Path, source: str, seed: int) -> SourceScan:
    """Scan one source once and collect compact eligible candidates."""

    annotation_path, config_path = _source_files(root, source)
    if not annotation_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"incomplete MV-STRIDE source: {source}")
    levels = _level_mapping(config_path)
    available_images, image_bytes = _available_images(root, source)
    by_category: dict[str, list[Candidate]] = defaultdict(list)
    rejected: Counter[str] = Counter()
    total_rows = 0
    for source_row, raw in enumerate(_iter_json_array(annotation_path)):
        total_rows += 1
        if not isinstance(raw, Mapping):
            rejected["non_object_row"] += 1
            continue
        candidate, reason = _candidate(
            raw,
            source=source,
            source_row=source_row,
            levels=levels,
            available_images=available_images,
            seed=seed,
        )
        if candidate is None:
            assert reason is not None
            rejected[reason] += 1
            continue
        by_category[candidate.category].append(candidate)
    return SourceScan(
        source=source,
        annotation_path=annotation_path,
        config_path=config_path,
        candidates_by_category={
            category: tuple(candidates)
            for category, candidates in sorted(by_category.items())
        },
        total_rows=total_rows,
        rejected=dict(rejected),
        image_files=len(available_images),
        image_bytes=image_bytes,
    )


def _allocate(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    """Allocate an exact integer total using largest fractional remainders."""

    weight_sum = sum(weights.values())
    if total < 0 or weight_sum <= 0:
        raise ValueError("allocation requires non-negative total and positive weights")
    exact = {key: total * weight / weight_sum for key, weight in weights.items()}
    result = {key: int(value) for key, value in exact.items()}
    remainder = total - sum(result.values())
    order = sorted(weights, key=lambda key: (-(exact[key] - result[key]), key))
    for key in order[:remainder]:
        result[key] += 1
    return result


def _sqrt_category_targets(scan: SourceScan, source_target: int) -> dict[str, int]:
    """Keep all MSR rows and square-root downsample other categories."""

    counts = {
        category: len(candidates)
        for category, candidates in scan.candidates_by_category.items()
    }
    fixed = {
        category: count
        for category, count in counts.items()
        if category in MSR_CATEGORIES
    }
    fixed_total = sum(fixed.values())
    if fixed_total > source_target:
        raise ValueError(
            f"{scan.source} target {source_target} is smaller than its "
            f"{fixed_total} retained MSR rows"
        )
    remaining_counts = {
        category: count
        for category, count in counts.items()
        if category not in MSR_CATEGORIES
    }
    remaining_target = source_target - fixed_total
    if remaining_target > sum(remaining_counts.values()):
        raise ValueError(f"{scan.source} does not have enough eligible non-MSR rows")

    lower = 0.0
    upper = 1.0
    while (
        sum(min(count, upper * math.sqrt(count)) for count in remaining_counts.values())
        < remaining_target
    ):
        upper *= 2.0
    for _ in range(80):
        middle = (lower + upper) / 2.0
        allocated = sum(
            min(count, middle * math.sqrt(count)) for count in remaining_counts.values()
        )
        if allocated < remaining_target:
            lower = middle
        else:
            upper = middle
    exact = {
        category: min(count, upper * math.sqrt(count))
        for category, count in remaining_counts.items()
    }
    result = {category: int(value) for category, value in exact.items()}
    remainder = remaining_target - sum(result.values())
    order = sorted(
        remaining_counts,
        key=lambda category: (
            -(exact[category] - result[category]),
            category,
        ),
    )
    for category in order:
        if remainder <= 0:
            break
        if result[category] < remaining_counts[category]:
            result[category] += 1
            remainder -= 1
    if remainder:
        raise AssertionError(f"failed to allocate {remainder} rows for {scan.source}")
    return dict(sorted({**result, **fixed}.items()))


def _candidate_allowed(
    candidate: Candidate,
    *,
    selected_questions: set[tuple[str, str, str, str]],
    scene_counts: Counter[str],
    scene_category_counts: Counter[tuple[str, str]],
    image_group_counts: Counter[tuple[str, str, str]],
    enforce_image_group_cap: bool = True,
) -> bool:
    """Check monotonic duplicate and scene-concentration constraints."""

    source = candidate.source
    scene_category = (candidate.scene_name, candidate.category)
    image_group = (
        candidate.scene_name,
        candidate.category,
        candidate.image_group_sha256,
    )
    question = (
        candidate.scene_name,
        candidate.category,
        candidate.image_group_sha256,
        candidate.question_sha256,
    )
    return (
        question not in selected_questions
        and scene_counts[candidate.scene_name] < SOURCE_SCENE_CAPS[source]
        and scene_category_counts[scene_category] < SOURCE_SCENE_CATEGORY_CAPS[source]
        and (
            not enforce_image_group_cap
            or image_group_counts[image_group] < IMAGE_GROUP_CATEGORY_CAP
        )
    )


def _record_selection(
    candidate: Candidate,
    *,
    selected: list[Candidate],
    selected_questions: set[tuple[str, str, str, str]],
    scene_counts: Counter[str],
    scene_category_counts: Counter[tuple[str, str]],
    image_group_counts: Counter[tuple[str, str, str]],
) -> None:
    """Add one candidate and update every monotonic selection counter."""

    selected.append(candidate)
    scene_counts[candidate.scene_name] += 1
    scene_category_counts[(candidate.scene_name, candidate.category)] += 1
    image_group_counts[
        (
            candidate.scene_name,
            candidate.category,
            candidate.image_group_sha256,
        )
    ] += 1
    selected_questions.add(
        (
            candidate.scene_name,
            candidate.category,
            candidate.image_group_sha256,
            candidate.question_sha256,
        )
    )


def _select_source(
    scan: SourceScan, category_targets: Mapping[str, int]
) -> list[Candidate]:
    """Select exact category quotas under source-specific scene caps."""

    selected: list[Candidate] = []
    selected_questions: set[tuple[str, str, str, str]] = set()
    scene_counts: Counter[str] = Counter()
    scene_category_counts: Counter[tuple[str, str]] = Counter()
    image_group_counts: Counter[tuple[str, str, str]] = Counter()
    category_counts: Counter[str] = Counter()
    answer_counts: Counter[tuple[str, str]] = Counter()

    for category in sorted(MSR_CATEGORIES):
        candidates = scan.candidates_by_category.get(category, ())
        if len(candidates) != category_targets.get(category, 0):
            raise AssertionError(f"{scan.source}/{category} MSR quota is not complete")
        for candidate in sorted(candidates, key=lambda item: item.priority):
            if not _candidate_allowed(
                candidate,
                selected_questions=selected_questions,
                scene_counts=scene_counts,
                scene_category_counts=scene_category_counts,
                image_group_counts=image_group_counts,
                enforce_image_group_cap=False,
            ):
                raise RuntimeError(
                    f"cannot retain every {scan.source}/{category} MSR row "
                    "under the configured duplicate and scene caps"
                )
            _record_selection(
                candidate,
                selected=selected,
                selected_questions=selected_questions,
                scene_counts=scene_counts,
                scene_category_counts=scene_category_counts,
                image_group_counts=image_group_counts,
            )
            category_counts[category] += 1
            answer_counts[(category, candidate.answer_option or "__open__")] += 1

    queues: dict[tuple[str, str], list[Candidate]] = {}
    pointers: Counter[tuple[str, str]] = Counter()
    for category, candidates in scan.candidates_by_category.items():
        if category in MSR_CATEGORIES:
            continue
        by_answer: dict[str, list[Candidate]] = defaultdict(list)
        for candidate in candidates:
            by_answer[candidate.answer_option or "__open__"].append(candidate)
        for answer, answer_candidates in by_answer.items():
            queues[(category, answer)] = sorted(
                answer_candidates, key=lambda item: item.priority
            )

    active = {
        category
        for category, target in category_targets.items()
        if category not in MSR_CATEGORIES and target > 0
    }
    while active:
        category = max(
            active,
            key=lambda item: (
                (category_targets[item] - category_counts[item])
                / category_targets[item],
                item,
            ),
        )
        if category_counts[category] >= category_targets[category]:
            active.remove(category)
            continue
        chosen: Candidate | None = None
        answers = sorted(
            (
                answer
                for candidate_category, answer in queues
                if candidate_category == category
            ),
            key=lambda answer: (answer_counts[(category, answer)], answer),
        )
        for answer in answers:
            key = (category, answer)
            queue = queues[key]
            while pointers[key] < len(queue):
                candidate = queue[pointers[key]]
                pointers[key] += 1
                if _candidate_allowed(
                    candidate,
                    selected_questions=selected_questions,
                    scene_counts=scene_counts,
                    scene_category_counts=scene_category_counts,
                    image_group_counts=image_group_counts,
                ):
                    chosen = candidate
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise RuntimeError(
                f"cannot fill {scan.source}/{category}: "
                f"selected={category_counts[category]}, "
                f"target={category_targets[category]}; scene caps are too strict"
            )
        _record_selection(
            chosen,
            selected=selected,
            selected_questions=selected_questions,
            scene_counts=scene_counts,
            scene_category_counts=scene_category_counts,
            image_group_counts=image_group_counts,
        )
        category_counts[category] += 1
        answer_counts[(category, chosen.answer_option or "__open__")] += 1

    expected = sum(category_targets.values())
    if len(selected) != expected:
        raise AssertionError(
            f"{scan.source}: selected {len(selected)}, expected {expected}"
        )
    return selected


def _relative_source_file(root: Path, scan: SourceScan) -> str:
    """Return portable source annotation provenance."""

    return scan.annotation_path.relative_to(root).as_posix()


def _selection_entry(
    root: Path, scan: SourceScan, candidate: Candidate
) -> dict[str, object]:
    """Build one lightweight source-row index entry."""

    return {
        "answer_option": candidate.answer_option,
        "category": candidate.category,
        "id": f"{candidate.source}:{candidate.source_row:06d}",
        "image_count": candidate.image_count,
        "image_group_sha256": candidate.image_group_sha256,
        "level": candidate.level,
        "scene_name": candidate.scene_name,
        "source": candidate.source,
        "source_file": _relative_source_file(root, scan),
        "source_row": candidate.source_row,
    }


def _canonical_json(value: object) -> bytes:
    """Serialize deterministic UTF-8 JSON with a trailing newline."""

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
    """Atomically replace one generated file after flushing it."""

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


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Publish one deterministic JSONL index and return content metadata."""

    payload = b"".join(_canonical_json(row) for row in rows)
    _atomic_write(path, payload)
    return {
        "file": path.name,
        "records": len(rows),
        "byte_size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _file_sha256(path: Path) -> str:
    """Hash one source file in bounded chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _quantiles(values: Sequence[int]) -> dict[str, int]:
    """Return stable nearest-rank scene-count summary values."""

    ordered = sorted(values)
    if not ordered:
        return {}

    def value(fraction: float) -> int:
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]

    return {
        "min": ordered[0],
        "p25": value(0.25),
        "p50": value(0.50),
        "p75": value(0.75),
        "p90": value(0.90),
        "p95": value(0.95),
        "max": ordered[-1],
    }


def _selection_stats(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Compute source, level, category, image, answer, and scene distributions."""

    scene_counts = Counter(f"{row['source']}:{row['scene_name']}" for row in rows)
    return {
        "answer_formats": dict(
            sorted(
                Counter(
                    "multiple_choice" if row["answer_option"] is not None else "open"
                    for row in rows
                ).items()
            )
        ),
        "answer_options": dict(
            sorted(
                Counter(
                    str(row["answer_option"])
                    for row in rows
                    if row["answer_option"] is not None
                ).items()
            )
        ),
        "categories": dict(
            sorted(Counter(str(row["category"]) for row in rows).items())
        ),
        "image_counts": dict(
            sorted(Counter(str(row["image_count"]) for row in rows).items())
        ),
        "levels": dict(sorted(Counter(str(row["level"]) for row in rows).items())),
        "records": len(rows),
        "scene_count": len(scene_counts),
        "records_per_scene": _quantiles(tuple(scene_counts.values())),
        "sources": dict(sorted(Counter(str(row["source"]) for row in rows).items())),
    }


def _report(
    *,
    rows: Sequence[Mapping[str, object]],
    scans: Mapping[str, SourceScan],
    source_targets: Mapping[str, int],
    category_targets: Mapping[str, Mapping[str, int]],
    target_total: int,
    seed: int,
) -> str:
    """Build a human-readable audit report for the generated selection."""

    stats = _selection_stats(rows)
    lines = [
        f"# MV-STRIDE {target_total:,} 题下采样报告",
        "",
        f"固定随机种子：`{seed}`；目标题数：`{target_total}`；实际题数：`{len(rows)}`。",
        "",
        "- 只使用 atomic annotation 中的 Level II/III、2–6 图且本地图片完整的题目。",
        "- Infinigen/ScanNet++ 按 65%/35% 分配。",
        "- 四类 MSR 全量保留，其余类别按平方根配额下采样。",
        "- 普通类别中，同一场景、类别、图片组合最多 2 题；四类 MSR 为保留完整多步问题而豁免。",
        "- 所有类别均应用 source-specific 场景上限和完全重复检查。",
        "- 产物仅保存原始 annotation 行索引，不复制或修改图片。",
        "",
        "## 总览",
        "",
        "| 来源 | 原始行 | Level II/III 有效候选 | 目标 | 选中 | 场景上限 | 场景类别上限 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected_source_counts = Counter(str(row["source"]) for row in rows)
    for source in SOURCE_WEIGHTS:
        scan = scans[source]
        eligible = sum(len(value) for value in scan.candidates_by_category.values())
        lines.append(
            f"| `{source}` | {scan.total_rows} | {eligible} | "
            f"{source_targets[source]} | {selected_source_counts[source]} | "
            f"{SOURCE_SCENE_CAPS[source]} | "
            f"{SOURCE_SCENE_CATEGORY_CAPS[source]} |"
        )
    lines.extend(
        [
            "",
            f"Level 分布：`{stats['levels']}`。",
            "",
            f"图数分布：`{stats['image_counts']}`。",
            "",
            f"答案格式分布：`{stats['answer_formats']}`。",
            "",
            f"选择题答案位置分布：`{stats['answer_options']}`。",
            "",
            f"覆盖场景：`{stats['scene_count']}`；每场景题数：`{stats['records_per_scene']}`。",
            "",
            "## 类别配额",
            "",
            "| 类别 | Infinigen | ScanNet++ | 合计 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    categories = sorted(
        set(category_targets["infinigen"]) | set(category_targets["scannetpp"])
    )
    for category in categories:
        infinigen = category_targets["infinigen"].get(category, 0)
        scannetpp = category_targets["scannetpp"].get(category, 0)
        lines.append(
            f"| `{category}` | {infinigen} | {scannetpp} | {infinigen + scannetpp} |"
        )
    lines.extend(("", "## 排除统计", ""))
    for source, scan in scans.items():
        lines.append(f"- `{source}`：`{dict(sorted(scan.rejected.items()))}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Scan local MV-STRIDE data and publish the requested 120K index."""

    args = _parser().parse_args()
    if args.target_total <= 0:
        raise ValueError("--target-total must be positive")
    root = args.source.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "processed"
    )
    source_targets = _allocate(args.target_total, SOURCE_WEIGHTS)
    scans: dict[str, SourceScan] = {}
    category_targets: dict[str, dict[str, int]] = {}
    selections: dict[str, list[Candidate]] = {}
    for source in SOURCE_WEIGHTS:
        print(f"Scanning {source}...", flush=True)
        scan = _scan_source(root, source, args.seed)
        scans[source] = scan
        targets = _sqrt_category_targets(scan, source_targets[source])
        category_targets[source] = targets
        eligible = sum(len(value) for value in scan.candidates_by_category.values())
        print(
            f"  rows={scan.total_rows} eligible={eligible} "
            f"target={source_targets[source]}",
            flush=True,
        )
        selections[source] = _select_source(scan, targets)
        print(f"  selected={len(selections[source])}", flush=True)

    rows: list[dict[str, object]] = []
    for source in SOURCE_WEIGHTS:
        scan = scans[source]
        rows.extend(
            _selection_entry(root, scan, candidate) for candidate in selections[source]
        )
    rows.sort(key=lambda row: (str(row["source"]), int(row["source_row"])))
    if len(rows) != args.target_total:
        raise AssertionError(f"selected {len(rows)} rows, expected {args.target_total}")

    stem = f"MV_STRIDE_level23_{args.target_total // 1000}k"
    index_path = output_dir / f"{stem}.jsonl"
    index_metadata = _write_jsonl(index_path, rows)
    report_text = _report(
        rows=rows,
        scans=scans,
        source_targets=source_targets,
        category_targets=category_targets,
        target_total=args.target_total,
        seed=args.seed,
    )
    report_path = output_dir / f"{stem}_report.md"
    _atomic_write(report_path, report_text.encode("utf-8"))
    manifest = {
        "category_targets": category_targets,
        "constraints": {
            "accepted_levels": ["Level II", "Level III"],
            "image_count_range": [MIN_IMAGES, MAX_IMAGES],
            "image_group_category_cap": IMAGE_GROUP_CATEGORY_CAP,
            "image_group_category_cap_exemptions": sorted(MSR_CATEGORIES),
            "retain_all_msr": sorted(MSR_CATEGORIES),
            "scene_caps": SOURCE_SCENE_CAPS,
            "scene_category_caps": SOURCE_SCENE_CATEGORY_CAPS,
        },
        "format": FORMAT,
        "index": index_metadata,
        "seed": args.seed,
        "selected_stats": _selection_stats(rows),
        "source_files": {
            source: {
                "annotation": {
                    "path": scan.annotation_path.relative_to(root).as_posix(),
                    "byte_size": scan.annotation_path.stat().st_size,
                    "sha256": _file_sha256(scan.annotation_path),
                },
                "config": {
                    "path": scan.config_path.relative_to(root).as_posix(),
                    "byte_size": scan.config_path.stat().st_size,
                    "sha256": _file_sha256(scan.config_path),
                },
                "image_inventory": {
                    "files": scan.image_files,
                    "byte_size": scan.image_bytes,
                },
            }
            for source, scan in scans.items()
        },
        "source_targets": source_targets,
        "target_total": args.target_total,
    }
    manifest_path = output_dir / f"{stem}.manifest.json"
    _atomic_write(manifest_path, _canonical_json(manifest))
    print(f"index={index_path}", flush=True)
    print(f"report={report_path}", flush=True)
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
