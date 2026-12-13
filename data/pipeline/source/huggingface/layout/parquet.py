"""Native Parquet partition discovery for local Hugging Face snapshots."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from glob import escape as escape_glob
from pathlib import Path, PurePosixPath
from typing import Final

from huggingface_hub import DatasetCard

from data.pipeline.error import SourceValidationError
from data.utils.schema.parquet import (
    infer_parquet_schema,
    verify_parquet_schema as verify_file_parquet_schema,
)


_DEFAULT_PARTITION: Final[str] = "default"
_SHARD_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<prefix>.+)-(?P<index>[0-9]+)-of-(?P<count>[0-9]+)"
    r"(?:-[^.]+)?\.parquet"
)


@dataclass(frozen=True)
class HfParquetPartition:
    """One upstream Hugging Face config and split with ordered shards."""

    config: str
    split: str
    shards: tuple[Path, ...]
    num_examples: int | None = None


@dataclass(frozen=True)
class HfParquetLayout:
    """Discovered Parquet topology of one local Hugging Face snapshot."""

    partitions: tuple[HfParquetPartition, ...]

    def __post_init__(self) -> None:
        """Require non-empty partitions with unique config and split keys."""

        if not self.partitions:
            raise ValueError("HF Parquet layout must contain at least one partition")
        keys = [(partition.config, partition.split) for partition in self.partitions]
        if len(keys) != len(set(keys)):
            raise ValueError("HF Parquet layout contains duplicate partitions")

    def partition(self, config: str, split: str) -> HfParquetPartition:
        """Return one config and split partition or reject a missing selector."""

        for partition in self.partitions:
            if partition.config == config and partition.split == split:
                return partition
        raise SourceValidationError(
            f"HF Parquet partition does not exist: config={config!r}, split={split!r}"
        )


def discover_native_parquet_layout(snapshot: Path) -> HfParquetLayout:
    """Discover native config, split, and Parquet topology from a snapshot."""

    root = snapshot.expanduser().resolve()
    if not root.is_dir():
        raise SourceValidationError(f"HF snapshot directory does not exist: {root}")

    parquet_files = tuple(
        sorted(path for path in root.rglob("*.parquet") if path.is_file())
    )
    if not parquet_files:
        raise SourceValidationError(f"HF snapshot contains no Parquet files: {root}")

    metadata = _dataset_card_metadata(root)
    counts = _dataset_info_counts(metadata.get("dataset_info"))
    patterns = _partition_patterns(metadata.get("configs"), counts)

    matched_by: dict[Path, tuple[str, str]] = {}
    partitions: list[HfParquetPartition] = []
    for (config, split), partition_patterns in patterns.items():
        matched = _match_partition(root, config, split, partition_patterns)
        for path in matched:
            key = (config, split)
            previous = matched_by.get(path)
            if previous is not None and previous != key:
                relative = path.relative_to(root).as_posix()
                raise SourceValidationError(
                    f"HF Parquet shard matches multiple partitions: {relative}"
                )
            matched_by[path] = key
        partitions.append(
            HfParquetPartition(
                config=config,
                split=split,
                shards=_ordered_shards(root, matched),
                num_examples=counts.get((config, split)),
            )
        )

    unmatched = tuple(
        path.relative_to(root).as_posix()
        for path in parquet_files
        if path not in matched_by
    )
    if unmatched:
        raise SourceValidationError(
            f"HF snapshot contains unmatched Parquet files: {unmatched}"
        )

    ordered_partitions = tuple(
        sorted(partitions, key=lambda partition: (partition.config, partition.split))
    )
    return HfParquetLayout(partitions=ordered_partitions)


def verify_parquet_schema(shards: Sequence[Path]) -> None:
    """Require every shard to use the first shard's structural Arrow schema."""

    if not shards:
        raise SourceValidationError("HF Parquet schema verification requires shards")

    expected = infer_parquet_schema(shards[0])
    try:
        for shard in shards[1:]:
            verify_file_parquet_schema(shard, expected)
    except ValueError as error:
        raise SourceValidationError(str(error)) from error


def _dataset_card_metadata(snapshot: Path) -> Mapping[str, object]:
    """Load normalized metadata from the snapshot's local Dataset Card."""

    readme = snapshot / "README.md"
    if not readme.is_file():
        raise SourceValidationError(f"HF snapshot has no Dataset Card: {readme}")

    try:
        metadata = DatasetCard.load(readme).data.to_dict()
    except Exception as error:
        raise SourceValidationError(f"invalid HF Dataset Card: {readme}") from error
    return metadata


def _dataset_info_counts(value: object) -> dict[tuple[str, str], int | None]:
    """Extract optional example counts keyed by normalized config and split."""

    if isinstance(value, Mapping):
        infos: Sequence[object] = (value,)
    elif _is_sequence(value):
        infos = value
    else:
        return {}

    counts: dict[tuple[str, str], int | None] = {}
    for info in infos:
        if not isinstance(info, Mapping):
            raise SourceValidationError("HF dataset_info entries must be objects")

        config_value = info.get("config_name", _DEFAULT_PARTITION)
        if not isinstance(config_value, str) or not config_value:
            raise SourceValidationError(
                "HF dataset_info config_name must be a non-empty string"
            )

        splits = info.get("splits", ())
        if not _is_sequence(splits):
            raise SourceValidationError("HF dataset_info splits must be a list")
        for split_info in splits:
            if not isinstance(split_info, Mapping):
                raise SourceValidationError("HF dataset_info split must be an object")
            split_value = split_info.get("name", _DEFAULT_PARTITION)
            if not isinstance(split_value, str) or not split_value:
                raise SourceValidationError(
                    "HF dataset_info split name must be a non-empty string"
                )
            num_examples = split_info.get("num_examples")
            if num_examples is not None and type(num_examples) is not int:
                raise SourceValidationError("HF num_examples must be an integer")
            partition = (config_value, split_value)
            if partition in counts:
                raise SourceValidationError(
                    "HF dataset_info contains a duplicate config/split: "
                    f"{partition}"
                )
            counts[partition] = num_examples

    return counts


def _partition_patterns(
    value: object,
    counts: Mapping[tuple[str, str], int | None],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Resolve explicit topology or build the default-config fallback."""

    if value is not None:
        configured = _configured_partition_patterns(value)
        if configured:
            return configured
        raise SourceValidationError(
            "HF configs must declare Parquet topology through data_files"
        )

    if counts:
        named_configs = tuple(
            sorted({config for config, _ in counts if config != _DEFAULT_PARTITION})
        )
        if named_configs:
            raise SourceValidationError(
                f"HF named configs require explicit data_files: {named_configs}"
            )
        return {key: _default_split_patterns(key[1]) for key in sorted(counts)}

    return {(_DEFAULT_PARTITION, _DEFAULT_PARTITION): ("**/*.parquet",)}


def _configured_partition_patterns(
    value: object,
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Extract config data-file patterns from normalized Dataset Card metadata."""

    if not _is_sequence(value):
        raise SourceValidationError("HF configs must be a list")

    grouped: dict[tuple[str, str], list[str]] = {}
    for config_info in value:
        if not isinstance(config_info, Mapping):
            raise SourceValidationError("HF configs entries must be objects")
        config_value = config_info.get("config_name", _DEFAULT_PARTITION)
        if not isinstance(config_value, str) or not config_value:
            raise SourceValidationError("HF config_name must be a non-empty string")
        for split, pattern in _data_file_patterns(config_info.get("data_files")):
            grouped.setdefault((config_value, split), []).append(pattern)

    return {key: tuple(patterns) for key, patterns in sorted(grouped.items())}


def _default_split_patterns(split: str) -> tuple[str, ...]:
    """Build standard split filename patterns for the default config."""

    if "/" in split or "\\" in split:
        raise SourceValidationError("HF split requires explicit data_files when nested")
    escaped_split = escape_glob(split)
    return (
        f"**/{escaped_split}-*.parquet",
        f"**/{escaped_split}.parquet",
    )


def _data_file_patterns(value: object) -> tuple[tuple[str, str], ...]:
    """Normalize supported Dataset Card data_files forms into split patterns."""

    if isinstance(value, str):
        return ((_DEFAULT_PARTITION, value),)

    patterns: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for split, paths in value.items():
            if not isinstance(split, str) or not split:
                raise SourceValidationError("HF data_files split must be a string")
            for path in _string_values(paths, "HF data_files path"):
                patterns.append((split, path))
        return tuple(patterns)

    if not _is_sequence(value):
        return ()

    if all(isinstance(entry, str) for entry in value):
        return tuple(
            (_DEFAULT_PARTITION, path)
            for path in _string_values(value, "HF data_files path")
        )

    for entry in value:
        if not isinstance(entry, Mapping):
            raise SourceValidationError("HF data_files entries must be objects")
        split_value = entry.get("split", _DEFAULT_PARTITION)
        if not isinstance(split_value, str) or not split_value:
            raise SourceValidationError("HF data_files split must be a string")
        for path in _string_values(entry.get("path"), "HF data_files path"):
            patterns.append((split_value, path))
    return tuple(patterns)


def _string_values(value: object, name: str) -> tuple[str, ...]:
    """Normalize one string or sequence of strings from card metadata."""

    if isinstance(value, str):
        values = (value,)
    elif _is_sequence(value) and all(isinstance(item, str) for item in value):
        values = tuple(value)
    else:
        raise SourceValidationError(f"{name} must be a string or string list")
    if any(not item for item in values):
        raise SourceValidationError(f"{name} must not be empty")
    return values


def _match_partition(
    snapshot: Path,
    config: str,
    split: str,
    patterns: tuple[str, ...],
) -> tuple[Path, ...]:
    """Resolve one partition's safe relative glob patterns to Parquet files."""

    matched: set[Path] = set()
    for pattern in patterns:
        portable = PurePosixPath(pattern)
        if portable.is_absolute() or ".." in portable.parts:
            raise SourceValidationError(f"unsafe HF data_files pattern: {pattern}")
        matched.update(
            path
            for path in snapshot.glob(pattern)
            if path.is_file() and path.suffix == ".parquet"
        )
    if not matched:
        raise SourceValidationError(
            "HF Parquet partition contains no shards: "
            f"config={config!r}, split={split!r}"
        )
    return tuple(sorted(matched))


def _ordered_shards(snapshot: Path, files: tuple[Path, ...]) -> tuple[Path, ...]:
    """Validate indexed shard series and return deterministic relative-path order."""

    series: dict[tuple[str, str], list[tuple[int, int, Path]]] = {}
    for path in files:
        match = _SHARD_NAME_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        parent = path.parent.relative_to(snapshot).as_posix()
        key = (parent, match.group("prefix"))
        series.setdefault(key, []).append(
            (int(match.group("index")), int(match.group("count")), path)
        )

    for (parent, prefix), entries in series.items():
        declared_counts = {count for _, count, _ in entries}
        if len(declared_counts) != 1:
            raise SourceValidationError(
                f"HF Parquet shards declare inconsistent counts: {parent}/{prefix}"
            )
        declared_count = next(iter(declared_counts))
        indices = sorted(index for index, _, _ in entries)
        if indices != list(range(declared_count)):
            raise SourceValidationError(
                f"HF Parquet shard sequence is incomplete: {parent}/{prefix}"
            )

    return tuple(sorted(files, key=lambda path: path.relative_to(snapshot).as_posix()))


def _is_sequence(value: object) -> bool:
    """Return whether a metadata value is a non-string sequence."""

    return isinstance(value, Sequence) and not isinstance(
        value,
        str | bytes | bytearray,
    )
