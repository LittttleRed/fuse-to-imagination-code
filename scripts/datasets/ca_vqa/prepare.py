#!/usr/bin/env python3
"""Incrementally materialize a balanced, scene-sparse CA-VQA subset."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import tempfile
import time

import requests
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import Message
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "data/.cache/data/CA-VQA"
DEFAULT_MANIFEST_ROOT = ROOT_DIR / "data/.cache/data/CA-VQA/.manifests"
DEFAULT_REUSE_SHARD_ROOT = ROOT_DIR / "data/.cache/data/CA-VQA/.shards"
MANIFEST_URL = (
    "https://raw.githubusercontent.com/apple-aiml-research/"
    "ml-cubifyanything/main/data/cavqa/train_{task}.txt"
)
TASKS = ("binary", "cardinality", "multichoice")
DEFAULT_TASK_MIX = {
    "binary": 0.20,
    "cardinality": 0.30,
    "multichoice": 0.50,
}
MULTICHOICE_FAMILIES = (
    "count",
    "relation",
    "presence",
    "object_distance",
    "camera_distance",
    "relative_position",
)
DEFAULT_MULTICHOICE_MIX = {
    "count": 0.15,
    "relation": 0.20,
    "presence": 0.05,
    "object_distance": 0.20,
    "camera_distance": 0.15,
    "relative_position": 0.25,
}
CARDINALITY_BUCKET_MIX = {
    "0": 0.30,
    "1": 0.30,
    "2": 0.20,
    "3": 0.10,
    "4+": 0.10,
}
SCHEMA_VERSION = "ca_vqa/incremental_scene_sparse/v1"
DEFAULT_SEED = 20260923
DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
DOWNLOAD_PROGRESS_WIDTH = 24
DOWNLOAD_PROGRESS_INTERVAL_SECONDS = 0.2
DOWNLOAD_LOG_INTERVAL_SECONDS = 30.0
MIN_IMAGES = 2
MAX_IMAGES = 5
MAX_TASKS_PER_VISUAL_GROUP = 3
OPTION_PATTERN = re.compile(r"(?m)^\s*([A-F])\s*[.)]\s*(.+?)\s*$")

FeatureValue = list[bytes] | list[float] | list[int]
FeatureMap = dict[str, FeatureValue]


def _parse_args() -> argparse.Namespace:
    """Parse and validate incremental sampling arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-total",
        type=int,
        required=True,
        help=(
            "Desired total retained QA count. Reusing an output root only appends "
            "the missing records, for example 10000 followed by 50000 adds 40000."
        ),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument(
        "--reuse-shard-root",
        type=Path,
        default=DEFAULT_REUSE_SHARD_ROOT,
        help="Optional existing category/shard cache checked before downloading.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    parser.add_argument(
        "--max-shards-per-run",
        type=int,
        default=0,
        help="Stop cleanly after this many new shards; zero runs until the target.",
    )
    parser.add_argument(
        "--keep-downloaded-shards",
        action="store_true",
        help="Keep complete shards downloaded into the output root after commit.",
    )
    parser.add_argument(
        "--refresh-manifests",
        action="store_true",
        help="Refresh the three small official manifest files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print target quotas and current progress without downloading shards.",
    )
    args = parser.parse_args()
    if args.target_total <= 0:
        parser.error("--target-total must be positive")
    if not 1 <= args.jpeg_quality <= 95:
        parser.error("--jpeg-quality must be between 1 and 95")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.retries <= 0:
        parser.error("--retries must be positive")
    if args.min_free_gb < 0:
        parser.error("--min-free-gb must not be negative")
    if args.max_shards_per_run < 0:
        parser.error("--max-shards-per-run must not be negative")
    return args


def _build_example_class() -> type[Message]:
    """Build the TensorFlow Example protobuf schema without TensorFlow."""

    descriptor = descriptor_pb2.FileDescriptorProto()
    descriptor.name = "tensorflow/core/example/example.proto"
    descriptor.package = "tensorflow"
    descriptor.syntax = "proto3"

    def add_list_message(name: str, field_type: int, *, packed: bool = False) -> None:
        message = descriptor.message_type.add()
        message.name = name
        field = message.field.add()
        field.name = "value"
        field.number = 1
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
        field.type = field_type
        if packed:
            field.options.packed = True

    add_list_message("BytesList", descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)
    add_list_message(
        "FloatList", descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT, packed=True
    )
    add_list_message(
        "Int64List", descriptor_pb2.FieldDescriptorProto.TYPE_INT64, packed=True
    )

    feature = descriptor.message_type.add()
    feature.name = "Feature"
    feature.oneof_decl.add().name = "kind"
    for number, (name, type_name) in enumerate(
        (
            ("bytes_list", ".tensorflow.BytesList"),
            ("float_list", ".tensorflow.FloatList"),
            ("int64_list", ".tensorflow.Int64List"),
        ),
        start=1,
    ):
        field = feature.field.add()
        field.name = name
        field.number = number
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
        field.type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
        field.type_name = type_name
        field.oneof_index = 0

    features = descriptor.message_type.add()
    features.name = "Features"
    entry = features.nested_type.add()
    entry.name = "FeatureEntry"
    entry.options.map_entry = True
    key = entry.field.add()
    key.name = "key"
    key.number = 1
    key.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    key.type = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    value = entry.field.add()
    value.name = "value"
    value.number = 2
    value.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    value.type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    value.type_name = ".tensorflow.Feature"
    field = features.field.add()
    field.name = "feature"
    field.number = 1
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    field.type_name = ".tensorflow.Features.FeatureEntry"

    example = descriptor.message_type.add()
    example.name = "Example"
    field = example.field.add()
    field.name = "features"
    field.number = 1
    field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    field.type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    field.type_name = ".tensorflow.Features"

    pool = descriptor_pool.DescriptorPool()
    pool.Add(descriptor)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName("tensorflow.Example")
    )


EXAMPLE_CLASS = _build_example_class()


def _decode_example(payload: bytes) -> FeatureMap:
    """Decode one serialized tf.train.Example into plain values."""

    example = EXAMPLE_CLASS()
    example.ParseFromString(payload)
    decoded: FeatureMap = {}
    for name, feature in example.features.feature.items():
        kind = feature.WhichOneof("kind")
        if kind == "bytes_list":
            decoded[name] = list(feature.bytes_list.value)
        elif kind == "float_list":
            decoded[name] = list(feature.float_list.value)
        elif kind == "int64_list":
            decoded[name] = list(feature.int64_list.value)
    return decoded


def _normalized_key(name: str) -> str:
    """Normalize a serialized feature key for tolerant matching."""

    return name.lower().replace("-", "_").strip("/")


def _extract_texts(features: FeatureMap, candidates: Sequence[str]) -> list[str]:
    """Extract UTF-8 strings from the best matching feature."""

    expected = {_normalized_key(candidate) for candidate in candidates}
    ranked: list[tuple[int, str, FeatureValue]] = []
    for name, values in features.items():
        normalized = _normalized_key(name)
        tail = normalized.rsplit("/", maxsplit=1)[-1]
        if normalized in expected:
            ranked.append((0, name, values))
        elif tail in expected:
            ranked.append((1, name, values))
    for _, _, values in sorted(ranked):
        if not values or not isinstance(values[0], bytes):
            continue
        decoded: list[str] = []
        for value in values:
            if not isinstance(value, bytes):
                continue
            try:
                text = value.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue
            if text:
                decoded.append(text)
        if decoded:
            return decoded
    return []


def _extract_images(features: FeatureMap) -> tuple[bytes, ...]:
    """Extract ordered RGB image blobs while excluding depth features."""

    candidates: list[tuple[int, str, list[bytes]]] = []
    for name, values in features.items():
        normalized = _normalized_key(name)
        if "image" not in normalized or "depth" in normalized:
            continue
        byte_values = [value for value in values if isinstance(value, bytes)]
        if not byte_values:
            continue
        tail = normalized.rsplit("/", maxsplit=1)[-1]
        priority = 0 if tail in {"images", "image", "encoded"} else 1
        candidates.append((priority, name, byte_values))
    for _, _, values in sorted(candidates):
        return tuple(values)
    return ()


def _extract_numbers(features: FeatureMap, expected_name: str) -> list[float]:
    """Extract one exact numeric feature as normalized floats."""

    expected = _normalized_key(expected_name)
    for name, values in features.items():
        if _normalized_key(name).rsplit("/", maxsplit=1)[-1] != expected:
            continue
        if all(isinstance(value, int | float) for value in values):
            return [float(value) for value in values]
    return []


def _iter_tfrecord(path: Path) -> Iterable[tuple[int, bytes]]:
    """Yield record indices and payloads from one raw TFRecord shard."""

    with path.open("rb") as file:
        record_index = 0
        while True:
            length_bytes = file.read(8)
            if not length_bytes:
                return
            if len(length_bytes) != 8 or len(file.read(4)) != 4:
                raise ValueError(f"truncated TFRecord header in {path}")
            (length,) = struct.unpack("<Q", length_bytes)
            payload = file.read(length)
            if len(payload) != length or len(file.read(4)) != 4:
                raise ValueError(f"truncated TFRecord payload in {path}")
            yield record_index, payload
            record_index += 1


def _canonical_json(value: object) -> bytes:
    """Serialize one deterministic JSON value with a trailing newline."""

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
    """Atomically replace one generated file and flush its bytes."""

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


def _atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Atomically replace a deterministic JSONL file."""

    _atomic_write(path, b"".join(_canonical_json(row) for row in rows))


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    """Load one generated JSONL file with line-aware validation."""

    if not path.is_file():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(row)
    return rows


def _sha256_text(value: str) -> str:
    """Return a stable SHA-256 digest for text."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _score(*parts: object) -> str:
    """Return a deterministic sortable pseudo-random score."""

    return _sha256_text("\x1f".join(str(part) for part in parts))


def _visual_group_id(images: Sequence[bytes]) -> str:
    """Hash an ordered RGB frame sequence without decoding it."""

    digest = hashlib.sha256()
    digest.update(struct.pack("<I", len(images)))
    for image in images:
        digest.update(struct.pack("<Q", len(image)))
        digest.update(image)
    return digest.hexdigest()


def _allocate(total: int, weights: Mapping[str, float]) -> dict[str, int]:
    """Allocate an exact integer total using deterministic largest remainders."""

    if total < 0 or not weights or any(weight < 0 for weight in weights.values()):
        raise ValueError("allocation requires a non-negative total and weights")
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("allocation weights must sum to a positive value")
    exact = {key: total * weight / weight_sum for key, weight in weights.items()}
    result = {key: int(value) for key, value in exact.items()}
    remainder = total - sum(result.values())
    order = sorted(weights, key=lambda key: (-(exact[key] - result[key]), key))
    for key in order[:remainder]:
        result[key] += 1
    return result


def _options(question: str) -> tuple[tuple[str, str], ...]:
    """Parse lettered choices from a CA-VQA multiple-choice prompt."""

    return tuple(
        (match.group(1).upper(), match.group(2).strip())
        for match in OPTION_PATTERN.finditer(question)
    )


def _yes_no_options(options: Sequence[tuple[str, str]]) -> bool:
    """Return whether choices are exactly a yes/no pair in either order."""

    return len(options) == 2 and {text.lower().rstrip(".") for _, text in options} == {
        "yes",
        "no",
    }


def _multichoice_family(question: str) -> str | None:
    """Classify only the six accepted CA-VQA multiple-choice templates."""

    first_line = question.splitlines()[0].strip()
    lowered = first_line.lower()
    options = _options(question)
    if lowered.startswith("how many ") and len(options) == 4:
        return "count"
    if lowered.startswith("is there ") and _yes_no_options(options):
        return "presence"
    if lowered.startswith("is ") and _yes_no_options(options):
        return "relation"
    if (
        lowered.startswith("estimate the real-world distances between objects")
        and "which object is closer to" in lowered
        and len(options) == 2
    ):
        return "object_distance"
    if lowered.startswith("which object is closer to the camera") and len(options) == 2:
        return "camera_distance"
    if (
        lowered.startswith("considering the relative positions")
        and "located with respect to" in lowered
        and len(options) == 2
    ):
        return "relative_position"
    return None


def _cardinality_bucket(answer: str) -> str | None:
    """Map a non-negative integer cardinality answer to a sampling bucket."""

    try:
        value = int(answer.strip())
    except ValueError:
        return None
    if value < 0:
        return None
    return str(value) if value <= 3 else "4+"


def _candidate_stratum(task: str, question: str, answer: str) -> str | None:
    """Return the balancing stratum for one valid task-specific QA."""

    if task == "binary":
        normalized = answer.strip().lower()
        return normalized if normalized in {"yes", "no"} else None
    if task == "cardinality":
        return _cardinality_bucket(answer)
    if task == "multichoice":
        family = _multichoice_family(question)
        valid_answers = {letter for letter, _ in _options(question)}
        normalized = answer.strip().upper()
        if family is None or normalized not in valid_answers:
            return None
        return family
    raise ValueError(f"unsupported CA-VQA task: {task}")


def _config(seed: int, jpeg_quality: int) -> dict[str, object]:
    """Build the immutable sampling configuration excluding target size."""

    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "task_mix": DEFAULT_TASK_MIX,
        "multichoice_mix": DEFAULT_MULTICHOICE_MIX,
        "cardinality_bucket_mix": CARDINALITY_BUCKET_MIX,
        "accepted_multichoice_families": list(MULTICHOICE_FAMILIES),
        "image_count_range": [MIN_IMAGES, MAX_IMAGES],
        "jpeg_quality": jpeg_quality,
        "sampling_unit": "at_most_one_qa_per_task_per_visual_group",
        "max_tasks_per_visual_group": MAX_TASKS_PER_VISUAL_GROUP,
        "shard_order": "seeded_permutation",
        "record_order": "seeded_hash_over_complete_shard",
        "qa_selection": "seeded_hash_with_stratum_deficit_balancing",
    }


def _config_digest(config: Mapping[str, object]) -> str:
    """Hash the immutable sampling configuration."""

    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return _sha256_text(encoded)


def _build_session() -> requests.Session:
    """Build an HTTP session that inherits proxy environment variables."""

    session = requests.Session()
    session.headers.update({"User-Agent": "ca-vqa-incremental-sampler/1.0"})
    session.trust_env = True
    return session


def _format_bytes(value: float) -> str:
    """Format a byte count for compact download progress output."""

    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    unit = units[0]
    for unit in units:
        if abs(amount) < 1024.0 or unit == units[-1]:
            break
        amount /= 1024.0
    precision = 0 if unit == "B" else 1
    return f"{amount:.{precision}f} {unit}"


def _response_total_bytes(response: requests.Response, existing: int) -> int:
    """Resolve full download size from range or content-length headers."""

    content_range = response.headers.get("Content-Range", "")
    match = re.search(r"/(\d+)$", content_range)
    if match is not None:
        return int(match.group(1))
    remaining = int(response.headers.get("Content-Length", "0"))
    return existing + remaining if response.status_code == 206 else remaining


class _DownloadProgress:
    """Render bounded download progress for terminals and captured logs."""

    def __init__(self, name: str, *, initial: int, total: int) -> None:
        self._name = name if len(name) <= 42 else f"{name[:19]}...{name[-20:]}"
        self._initial = initial
        self._downloaded = initial
        self._total = total
        self._started = time.monotonic()
        self._last_rendered = 0.0
        self._interactive = sys.stderr.isatty()
        if self._interactive:
            self._render(force=True)

    @property
    def downloaded(self) -> int:
        """Return the current full-file byte offset."""

        return self._downloaded

    def advance(self, byte_count: int) -> None:
        """Record newly persisted response bytes and render when due."""

        self._downloaded += byte_count
        self._render(force=False)

    def close(self, *, completed: bool) -> None:
        """Finish the current progress line before success or retry output."""

        self._render(force=True)
        suffix = " done" if completed else " interrupted"
        if self._interactive:
            sys.stderr.write(f"{suffix}\033[K\n")
            sys.stderr.flush()
        else:
            print(f"{self._line()}{suffix}", file=sys.stderr, flush=True)

    def _render(self, *, force: bool) -> None:
        now = time.monotonic()
        interval = (
            DOWNLOAD_PROGRESS_INTERVAL_SECONDS
            if self._interactive
            else DOWNLOAD_LOG_INTERVAL_SECONDS
        )
        if not force and now - self._last_rendered < interval:
            return
        self._last_rendered = now
        if self._interactive:
            sys.stderr.write(f"\r{self._line()}\033[K")
            sys.stderr.flush()
        elif not force:
            print(self._line(), file=sys.stderr, flush=True)

    def _line(self) -> str:
        elapsed = max(time.monotonic() - self._started, 1e-6)
        rate = max(self._downloaded - self._initial, 0) / elapsed
        if self._total > 0:
            fraction = min(max(self._downloaded / self._total, 0.0), 1.0)
            filled = min(
                DOWNLOAD_PROGRESS_WIDTH,
                int(fraction * DOWNLOAD_PROGRESS_WIDTH),
            )
            bar = "#" * filled + "-" * (DOWNLOAD_PROGRESS_WIDTH - filled)
            size = f"{_format_bytes(self._downloaded)}/{_format_bytes(self._total)}"
            progress = f"[{bar}] {fraction:6.1%} {size}"
        else:
            progress = f"[{_format_bytes(self._downloaded)}]"
        return f"download {self._name} {progress} {_format_bytes(rate)}/s"


def _download(
    session: requests.Session,
    url: str,
    destination: Path,
    *,
    timeout: float,
    retries: int,
    min_free_gb: float,
) -> None:
    """Download one file with retries and resumable partial content."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        progress: _DownloadProgress | None = None
        try:
            existing = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing else {}
            with session.get(
                url, headers=headers, stream=True, timeout=(30.0, timeout)
            ) as response:
                if existing and response.status_code == 200:
                    existing = 0
                    partial.unlink(missing_ok=True)
                response.raise_for_status()
                remaining = int(response.headers.get("Content-Length", "0"))
                total = _response_total_bytes(response, existing)
                free = shutil.disk_usage(destination.parent).free
                reserve = int(min_free_gb * 1024**3)
                if remaining and free - remaining < reserve:
                    raise OSError(
                        f"insufficient free space for {destination.name}: "
                        f"need {remaining / 1024**3:.2f} GiB plus "
                        f"{min_free_gb:.2f} GiB reserve"
                    )
                mode = "ab" if existing and response.status_code == 206 else "wb"
                progress = _DownloadProgress(
                    destination.name,
                    initial=existing,
                    total=total,
                )
                with partial.open(mode) as file:
                    for chunk in response.iter_content(DOWNLOAD_CHUNK_BYTES):
                        if chunk:
                            file.write(chunk)
                            progress.advance(len(chunk))
                    if total and progress.downloaded != total:
                        raise OSError(
                            f"incomplete download for {destination.name}: "
                            f"received {progress.downloaded} of {total} bytes"
                        )
                    file.flush()
                    os.fsync(file.fileno())
            partial.replace(destination)
            progress.close(completed=True)
            return
        except (OSError, requests.RequestException) as error:
            if progress is not None:
                progress.close(completed=False)
            last_error = error
            if attempt >= retries:
                break
            delay = min(3.0 * attempt, 30.0)
            print(
                f"download attempt {attempt}/{retries} failed: {error}; "
                f"retry in {delay:.0f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"failed to download {url}") from last_error


def _load_manifest(
    session: requests.Session,
    task: str,
    root: Path,
    *,
    refresh: bool,
    timeout: float,
    retries: int,
) -> list[str]:
    """Load one official task manifest, downloading the small text if needed."""

    path = root / f"train_{task}.txt"
    if refresh or not path.is_file():
        _download(
            session,
            MANIFEST_URL.format(task=task),
            path,
            timeout=timeout,
            retries=retries,
            min_free_gb=0.0,
        )
    urls = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if ".tfrecord-" in line
    ]
    if not urls:
        raise ValueError(f"manifest contains no TFRecord shards: {path}")
    return urls


def _manifest_digest(urls: Sequence[str]) -> str:
    """Hash the normalized ordered shard URL list."""

    return _sha256_text("\n".join(urls) + "\n")


def _shard_order(urls: Sequence[str], task: str, seed: int) -> list[str]:
    """Return the stable pseudo-random shard order for one task."""

    shuffled = list(urls)
    random.Random(f"{seed}:{task}:shards").shuffle(shuffled)
    return shuffled


def _find_reusable_shard(root: Path, task: str, name: str) -> Path | None:
    """Find an already downloaded shard in the known category cache layouts."""

    candidates = (root / task / name, root / name)
    return next((path for path in candidates if path.is_file()), None)


def _best_candidates_for_record(
    task: str,
    shard_url: str,
    record_index: int,
    questions: Sequence[str],
    answers: Sequence[str],
    seed: int,
) -> dict[tuple[str, str], dict[str, object]]:
    """Keep one hash-dispersed QA candidate for each record stratum and answer."""

    selected: dict[tuple[str, str], tuple[str, dict[str, object]]] = {}
    for qa_index, (question, answer) in enumerate(zip(questions, answers, strict=True)):
        stratum = _candidate_stratum(task, question, answer)
        if stratum is None:
            continue
        answer_key = answer.strip().upper()
        key = (stratum, answer_key)
        score = _score(seed, task, shard_url, record_index, qa_index, question)
        candidate = {
            "answer": answer.strip(),
            "qa_index": qa_index,
            "question": question.strip(),
            "stratum": stratum,
        }
        if key not in selected or score < selected[key][0]:
            selected[key] = (score, candidate)
    return {key: candidate for key, (_, candidate) in selected.items()}


def _scan_shard(
    path: Path,
    task: str,
    shard_url: str,
    *,
    seed: int,
) -> tuple[list[dict[str, object]], Counter[str]]:
    """Scan a complete shard and retain bounded metadata per visual record."""

    records: list[dict[str, object]] = []
    rejected: Counter[str] = Counter()
    for record_index, payload in _iter_tfrecord(path):
        features = _decode_example(payload)
        questions = _extract_texts(features, ("questions", "question"))
        answers = _extract_texts(features, ("answers", "answer"))
        images = _extract_images(features)
        if not questions or len(questions) != len(answers):
            rejected["invalid_qa_arrays"] += 1
            continue
        if not MIN_IMAGES <= len(images) <= MAX_IMAGES:
            rejected["image_count_out_of_range"] += 1
            continue
        candidates = _best_candidates_for_record(
            task,
            shard_url,
            record_index,
            questions,
            answers,
            seed,
        )
        if not candidates:
            rejected["no_accepted_question"] += 1
            continue
        visual_id = _visual_group_id(images)
        records.append(
            {
                "candidates": list(candidates.values()),
                "record_index": record_index,
                "record_score": _score(seed, task, shard_url, record_index, visual_id),
                "visual_group_id": visual_id,
            }
        )
    records.sort(key=lambda row: str(row["record_score"]))
    return records, rejected


def _choose_candidate(
    candidates: Sequence[Mapping[str, object]],
    task: str,
    task_targets: Mapping[str, int],
    multichoice_targets: Mapping[str, int],
    family_counts: Counter[str],
    answer_counts: Counter[tuple[str, str, str]],
    cardinality_counts: Counter[str],
) -> Mapping[str, object] | None:
    """Choose a candidate using hard family and soft answer-balance deficits."""

    if task == "multichoice":
        eligible = [
            candidate
            for candidate in candidates
            if family_counts[str(candidate["stratum"])]
            < multichoice_targets[str(candidate["stratum"])]
        ]
        if not eligible:
            return None

        def mc_rank(candidate: Mapping[str, object]) -> tuple[float, int, str]:
            family = str(candidate["stratum"])
            target = multichoice_targets[family]
            deficit = (target - family_counts[family]) / max(target, 1)
            answer = str(candidate["answer"]).strip().upper()
            answer_count = answer_counts[("multichoice", family, answer)]
            return (-deficit, answer_count, str(candidate["qa_index"]))

        return min(eligible, key=mc_rank)

    if task == "binary":
        return min(
            candidates,
            key=lambda candidate: (
                answer_counts[
                    (
                        "binary",
                        str(candidate["stratum"]),
                        str(candidate["answer"]).strip().upper(),
                    )
                ],
                int(candidate["qa_index"]),
            ),
        )

    if task == "cardinality":
        target = task_targets["cardinality"]

        def cardinality_rank(candidate: Mapping[str, object]) -> tuple[float, str]:
            bucket = str(candidate["stratum"])
            desired = max(target * CARDINALITY_BUCKET_MIX[bucket], 1.0)
            return (cardinality_counts[bucket] / desired, str(candidate["qa_index"]))

        return min(candidates, key=cardinality_rank)
    raise ValueError(f"unsupported task: {task}")


def _select_shard_candidates(
    scanned: Sequence[Mapping[str, object]],
    task: str,
    rows: list[dict[str, object]],
    task_targets: Mapping[str, int],
    multichoice_targets: Mapping[str, int],
    visual_task_sets: Mapping[str, set[str]],
) -> list[dict[str, object]]:
    """Select at most one task QA per dispersed visual record."""

    task_count = sum(row.get("task") == task for row in rows)
    task_remaining = task_targets[task] - task_count
    if task_remaining <= 0:
        return []
    selected: list[dict[str, object]] = []
    local_tasks = {key: set(value) for key, value in visual_task_sets.items()}
    family_counts = Counter(
        str(row["stratum"]) for row in rows if row.get("task") == "multichoice"
    )
    answer_counts: Counter[tuple[str, str, str]] = Counter(
        (
            str(row["task"]),
            str(row["stratum"]),
            str(row["answer"]).strip().upper(),
        )
        for row in rows
    )
    cardinality_counts = Counter(
        str(row["stratum"]) for row in rows if row.get("task") == "cardinality"
    )
    for record in scanned:
        if len(selected) >= task_remaining:
            break
        visual_id = str(record["visual_group_id"])
        used_tasks = local_tasks.setdefault(visual_id, set())
        if task in used_tasks or len(used_tasks) >= MAX_TASKS_PER_VISUAL_GROUP:
            continue
        candidate = _choose_candidate(
            record["candidates"],
            task,
            task_targets,
            multichoice_targets,
            family_counts,
            answer_counts,
            cardinality_counts,
        )
        if candidate is None:
            continue
        selection = {
            **candidate,
            "record_index": int(record["record_index"]),
            "visual_group_id": visual_id,
        }
        selected.append(selection)
        stratum = str(selection["stratum"])
        answer = str(selection["answer"]).strip().upper()
        family_counts[stratum] += task == "multichoice"
        cardinality_counts[stratum] += task == "cardinality"
        answer_counts[(task, stratum, answer)] += 1
        used_tasks.add(task)
    return selected


def _save_image(blob: bytes, path: Path, quality: int) -> None:
    """Normalize one source frame to a compact, atomic JPEG."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.jpg")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            image.convert("RGB").save(
                temporary, format="JPEG", quality=quality, optimize=True
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_camera_metadata(
    features: FeatureMap,
    path: Path,
    *,
    visual_group_id: str,
    image_count: int,
) -> None:
    """Persist compact source intrinsics and poses once per visual group."""

    intrinsics = _extract_numbers(features, "intrinsics")
    poses = _extract_numbers(features, "poses")
    if len(intrinsics) != image_count * 9:
        raise ValueError(
            f"visual group {visual_group_id} has {len(intrinsics)} intrinsic values; "
            f"expected {image_count * 9}"
        )
    if len(poses) != image_count * 16:
        raise ValueError(
            f"visual group {visual_group_id} has {len(poses)} pose values; "
            f"expected {image_count * 16}"
        )
    payload = _canonical_json(
        {
            "image_count": image_count,
            "intrinsics": [
                intrinsics[index : index + 9] for index in range(0, len(intrinsics), 9)
            ],
            "poses": [poses[index : index + 16] for index in range(0, len(poses), 16)],
            "visual_group_id": visual_group_id,
        }
    )
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"camera metadata conflict for {visual_group_id}")
        return
    _atomic_write(path, payload)


def _materialize_selected(
    path: Path,
    task: str,
    shard_url: str,
    selections: Sequence[Mapping[str, object]],
    output_root: Path,
    *,
    jpeg_quality: int,
    starting_ordinal: int,
) -> list[dict[str, object]]:
    """Read selected records again, deduplicate frames, and build JSONL rows."""

    if not selections:
        return []
    by_record = {int(row["record_index"]): row for row in selections}
    result: list[dict[str, object]] = []
    shard_name = Path(shard_url).name
    for record_index, payload in _iter_tfrecord(path):
        selection = by_record.get(record_index)
        if selection is None:
            continue
        features = _decode_example(payload)
        images = _extract_images(features)
        visual_id = str(selection["visual_group_id"])
        if _visual_group_id(images) != visual_id:
            raise ValueError(f"visual hash changed during second pass: {shard_name}")
        relative_dir = Path("images") / visual_id[:2] / visual_id
        camera_relative = Path("camera") / visual_id[:2] / f"{visual_id}.json"
        _save_camera_metadata(
            features,
            output_root / camera_relative,
            visual_group_id=visual_id,
            image_count=len(images),
        )
        image_paths: list[str] = []
        for image_index, blob in enumerate(images):
            relative = relative_dir / f"frame-{image_index:02d}.jpg"
            destination = output_root / relative
            if not destination.is_file():
                _save_image(blob, destination, jpeg_quality)
            image_paths.append(relative.as_posix())
        qa_index = int(selection["qa_index"])
        sample_id = f"{task}:{shard_name}:{record_index:06d}:{qa_index:08d}"
        result.append(
            {
                "answer": str(selection["answer"]),
                "camera_metadata": camera_relative.as_posix(),
                "id": sample_id,
                "image_count": len(image_paths),
                "images": image_paths,
                "ordinal": starting_ordinal + len(result),
                "question": str(selection["question"]),
                "source": {
                    "qa_index": qa_index,
                    "record_index": record_index,
                    "shard": shard_name,
                    "shard_url": shard_url,
                },
                "stratum": str(selection["stratum"]),
                "task": task,
                "visual_group_id": visual_id,
            }
        )
        if len(result) == len(selections):
            break
    if len(result) != len(selections):
        raise RuntimeError(
            f"only materialized {len(result)}/{len(selections)} selections from {path}"
        )
    result.sort(key=lambda row: int(row["ordinal"]))
    return result


def _visual_task_sets(rows: Sequence[Mapping[str, object]]) -> dict[str, set[str]]:
    """Return retained official task categories for every visual group."""

    result: dict[str, set[str]] = {}
    for row in rows:
        result.setdefault(str(row["visual_group_id"]), set()).add(str(row["task"]))
    return result


def _visual_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build one compact row per deduplicated visual group."""

    result: dict[str, dict[str, object]] = {}
    for row in rows:
        visual_id = str(row["visual_group_id"])
        entry = result.setdefault(
            visual_id,
            {
                "id": visual_id,
                "camera_metadata": str(row["camera_metadata"]),
                "image_count": int(row["image_count"]),
                "images": list(row["images"]),
                "tasks": [],
            },
        )
        tasks = entry["tasks"]
        if isinstance(tasks, list) and row["task"] not in tasks:
            tasks.append(row["task"])
            tasks.sort()
    return list(result.values())


def _counts(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize retained task, family, answer, and visual-group counts."""

    task = Counter(str(row["task"]) for row in rows)
    multichoice = Counter(
        str(row["stratum"]) for row in rows if row.get("task") == "multichoice"
    )
    answers = Counter(
        f"{row['task']}:{row['stratum']}:{str(row['answer']).upper()}" for row in rows
    )
    visual_counts = Counter(str(row["visual_group_id"]) for row in rows)
    return {
        "answers": dict(sorted(answers.items())),
        "multichoice_families": dict(sorted(multichoice.items())),
        "records": len(rows),
        "records_per_visual_group": dict(
            sorted(Counter(visual_counts.values()).items())
        ),
        "tasks": dict(sorted(task.items())),
        "visual_groups": len(visual_counts),
    }


def _state_payload(
    *,
    config: Mapping[str, object],
    manifest_digests: Mapping[str, str],
    processed_shards: Mapping[str, Sequence[str]],
    rows: Sequence[Mapping[str, object]],
    target_total: int,
) -> dict[str, object]:
    """Build the resumable state file after one committed shard."""

    return {
        "config": config,
        "config_sha256": _config_digest(config),
        "counts": _counts(rows),
        "last_requested_target_total": target_total,
        "manifest_sha256": dict(manifest_digests),
        "processed_shards": {
            task: list(processed_shards.get(task, ())) for task in TASKS
        },
        "schema_version": SCHEMA_VERSION,
    }


def _write_report(
    path: Path,
    *,
    rows: Sequence[Mapping[str, object]],
    task_targets: Mapping[str, int],
    multichoice_targets: Mapping[str, int],
    target_total: int,
) -> None:
    """Write a concise human-readable progress report."""

    current = _counts(rows)
    task_counts = Counter(str(row["task"]) for row in rows)
    family_counts = Counter(
        str(row["stratum"]) for row in rows if row.get("task") == "multichoice"
    )
    lines = [
        "# CA-VQA 增量抽样进度",
        "",
        f"目标总题数：`{target_total}`；当前题数：`{len(rows)}`；"
        f"去重视觉组：`{current['visual_groups']}`。",
        "",
        "## 官方类别",
        "",
        "| 类别 | 当前 | 目标 |",
        "| --- | ---: | ---: |",
    ]
    for task in TASKS:
        lines.append(f"| `{task}` | {task_counts[task]} | {task_targets[task]} |")
    lines.extend(
        [
            "",
            "## 多选子类",
            "",
            "| 子类 | 当前 | 目标 |",
            "| --- | ---: | ---: |",
        ]
    )
    for family in MULTICHOICE_FAMILIES:
        lines.append(
            f"| `{family}` | {family_counts[family]} | {multichoice_targets[family]} |"
        )
    lines.extend(
        [
            "",
            "抽样约束：每个官方类别在同一视觉组中最多保留一道题；同一视觉组跨三类最多三道题；"
            "每个 shard 完整扫描后按确定性哈希打散 record 与 QA，不截取相邻题。",
            "",
        ]
    )
    _atomic_write(path, "\n".join(lines).encode("utf-8"))


def _validate_resume(
    state: Mapping[str, object] | None,
    config: Mapping[str, object],
    manifest_digests: Mapping[str, str],
    rows: Sequence[Mapping[str, object]],
    target_total: int,
) -> None:
    """Reject incompatible or shrinking incremental runs."""

    if len(rows) > target_total:
        raise ValueError(
            f"output already contains {len(rows)} records; "
            f"--target-total={target_total} cannot shrink it"
        )
    if state is None:
        if rows:
            raise ValueError("records.jsonl exists without sampling-state.json")
        return
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("existing state uses an incompatible schema version")
    if state.get("config_sha256") != _config_digest(config):
        raise ValueError(
            "existing output uses a different seed or sampling configuration; "
            "choose another --output-root"
        )
    if state.get("manifest_sha256") != dict(manifest_digests):
        raise ValueError("official shard manifests changed since the previous run")
    state_count = (
        state.get("counts", {}).get("records")
        if isinstance(state.get("counts"), Mapping)
        else None
    )
    if not isinstance(state_count, int) or state_count > len(rows):
        raise ValueError("sampling state is ahead of records.jsonl")


def _target_compatibility(
    rows: Sequence[Mapping[str, object]],
    task_targets: Mapping[str, int],
    multichoice_targets: Mapping[str, int],
) -> None:
    """Ensure a larger target never asks to remove previously retained rows."""

    task_counts = Counter(str(row["task"]) for row in rows)
    family_counts = Counter(
        str(row["stratum"]) for row in rows if row.get("task") == "multichoice"
    )
    for task, count in task_counts.items():
        if count > task_targets[task]:
            raise ValueError(f"new target would reduce {task} from {count}")
    for family, count in family_counts.items():
        if count > multichoice_targets[family]:
            raise ValueError(
                f"new target would reduce multichoice/{family} from {count}"
            )


def _next_task(
    rows: Sequence[Mapping[str, object]], task_targets: Mapping[str, int]
) -> str | None:
    """Choose the official task with the largest normalized deficit."""

    counts = Counter(str(row["task"]) for row in rows)
    candidates = [task for task in TASKS if counts[task] < task_targets[task]]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda task: (
            (task_targets[task] - counts[task]) / max(task_targets[task], 1),
            -TASKS.index(task),
        ),
    )


def _load_state(path: Path) -> dict[str, object] | None:
    """Load a previous sampling state when present."""

    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"state must be a JSON object: {path}")
    return value


def _processed_shards(state: Mapping[str, object] | None) -> dict[str, list[str]]:
    """Restore committed shard URLs from state."""

    result = {task: [] for task in TASKS}
    if state is None:
        return result
    raw = state.get("processed_shards")
    if not isinstance(raw, Mapping):
        raise ValueError("sampling state lacks processed_shards")
    for task in TASKS:
        value = raw.get(task)
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(f"invalid processed_shards entry for {task}")
        result[task] = list(value)
    return result


def _merge_committed_row_shards(
    processed: dict[str, list[str]], rows: Sequence[Mapping[str, object]]
) -> None:
    """Recover a shard commit when records landed just before state publication."""

    for row in rows:
        task = str(row.get("task"))
        source = row.get("source")
        if task not in processed or not isinstance(source, Mapping):
            raise ValueError("records.jsonl contains invalid task/source provenance")
        shard_url = source.get("shard_url")
        if not isinstance(shard_url, str) or not shard_url:
            raise ValueError("records.jsonl row lacks source.shard_url")
        if shard_url not in processed[task]:
            processed[task].append(shard_url)


def _publish(
    output_root: Path,
    rows: Sequence[Mapping[str, object]],
    *,
    state: Mapping[str, object],
    task_targets: Mapping[str, int],
    multichoice_targets: Mapping[str, int],
    target_total: int,
) -> None:
    """Publish records, visual index, state, and report after a shard commit."""

    _atomic_write_jsonl(output_root / "records.jsonl", rows)
    _atomic_write_jsonl(output_root / "visual-groups.jsonl", _visual_rows(rows))
    _atomic_write(output_root / "sampling-state.json", _canonical_json(state))
    _write_report(
        output_root / "sampling-report.md",
        rows=rows,
        task_targets=task_targets,
        multichoice_targets=multichoice_targets,
        target_total=target_total,
    )


def main() -> None:
    """Grow one deterministic CA-VQA subset to the requested total size."""

    args = _parse_args()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    session = _build_session()
    manifests = {
        task: _load_manifest(
            session,
            task,
            args.manifest_root.expanduser().resolve(),
            refresh=args.refresh_manifests,
            timeout=args.timeout,
            retries=args.retries,
        )
        for task in TASKS
    }
    manifest_digests = {
        task: _manifest_digest(urls) for task, urls in manifests.items()
    }
    config = _config(args.seed, args.jpeg_quality)
    records_path = output_root / "records.jsonl"
    state_path = output_root / "sampling-state.json"
    rows = _load_jsonl(records_path)
    state = _load_state(state_path)
    _validate_resume(state, config, manifest_digests, rows, args.target_total)
    task_targets = _allocate(args.target_total, DEFAULT_TASK_MIX)
    multichoice_targets = _allocate(
        task_targets["multichoice"], DEFAULT_MULTICHOICE_MIX
    )
    _target_compatibility(rows, task_targets, multichoice_targets)
    processed = _processed_shards(state)
    _merge_committed_row_shards(processed, rows)
    ordered_shards = {
        task: _shard_order(urls, task, args.seed) for task, urls in manifests.items()
    }

    print(f"output_root={output_root}")
    print(f"current={len(rows)} target={args.target_total}")
    print(f"task_targets={task_targets}")
    print(f"multichoice_targets={multichoice_targets}")
    if args.dry_run:
        return
    if len(rows) == args.target_total:
        repaired_state = _state_payload(
            config=config,
            manifest_digests=manifest_digests,
            processed_shards=processed,
            rows=rows,
            target_total=args.target_total,
        )
        _publish(
            output_root,
            rows,
            state=repaired_state,
            task_targets=task_targets,
            multichoice_targets=multichoice_targets,
            target_total=args.target_total,
        )
        return

    shards_this_run = 0
    while len(rows) < args.target_total:
        if args.max_shards_per_run and shards_this_run >= args.max_shards_per_run:
            print(
                f"stopped after {shards_this_run} shards; "
                f"resume with the same command ({len(rows)}/{args.target_total})",
                flush=True,
            )
            return
        task = _next_task(rows, task_targets)
        if task is None:
            break
        already_processed = set(processed[task])
        shard_url = next(
            (url for url in ordered_shards[task] if url not in already_processed), None
        )
        if shard_url is None:
            raise RuntimeError(
                f"exhausted all {task} shards before reaching its target"
            )
        shard_name = Path(shard_url).name
        reusable = _find_reusable_shard(
            args.reuse_shard_root.expanduser().resolve(), task, shard_name
        )
        downloaded = reusable is None
        shard_path = reusable or output_root / ".shards" / task / shard_name
        if downloaded and not shard_path.is_file():
            print(f"[{task}] download {shard_name}", flush=True)
            _download(
                session,
                shard_url,
                shard_path,
                timeout=args.timeout,
                retries=args.retries,
                min_free_gb=args.min_free_gb,
            )
        else:
            print(f"[{task}] reuse {shard_path}", flush=True)

        committed = False
        try:
            scanned, rejected = _scan_shard(shard_path, task, shard_url, seed=args.seed)
            selected = _select_shard_candidates(
                scanned,
                task,
                rows,
                task_targets,
                multichoice_targets,
                _visual_task_sets(rows),
            )
            materialized = _materialize_selected(
                shard_path,
                task,
                shard_url,
                selected,
                output_root,
                jpeg_quality=args.jpeg_quality,
                starting_ordinal=len(rows),
            )
            rows.extend(materialized)
            processed[task].append(shard_url)
            state = _state_payload(
                config=config,
                manifest_digests=manifest_digests,
                processed_shards=processed,
                rows=rows,
                target_total=args.target_total,
            )
            _publish(
                output_root,
                rows,
                state=state,
                task_targets=task_targets,
                multichoice_targets=multichoice_targets,
                target_total=args.target_total,
            )
            committed = True
            shards_this_run += 1
            print(
                f"[{task}] {shard_name}: records={len(scanned)} "
                f"selected={len(materialized)} rejected={dict(rejected)} "
                f"total={len(rows)}/{args.target_total}",
                flush=True,
            )
        finally:
            if committed and downloaded and not args.keep_downloaded_shards:
                shard_path.unlink(missing_ok=True)

    if len(rows) != args.target_total:
        raise RuntimeError(
            f"sampler stopped at {len(rows)} records before target {args.target_total}"
        )
    print(f"complete: {len(rows)} records in {output_root}")


if __name__ == "__main__":
    main()
