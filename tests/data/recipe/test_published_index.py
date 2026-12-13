"""Focused checks for committed source-selection contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import pytest

from data.pipeline.error import SourceValidationError
from data.recipe import mindcube, mv_stride
from data.recipe.published_index import (
    PUBLISHED_INDEX_FORMAT,
    read_published_manifest,
    validate_published_source,
)
from data.recipe.mindcube.reader import MindCubeReader
from data.recipe.mindcube.source import MindCubeSource
from data.recipe.mv_stride.reader import MVStrideReader
from data.recipe.mv_stride.source import MVStrideSource
from scripts.datasets.install_published_indexes import dataset_root, install
from scripts.datasets.download_published_sources import _extract_if_needed


def _json_bytes(value: object) -> bytes:
    """Encode a fixture using the release manifest's canonical JSON form."""

    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _fixture(index_root: Path, dataset: str) -> None:
    """Create a tiny, valid published index/manifest pair."""

    index_root.mkdir(parents=True, exist_ok=True)
    rows = b'{"id":"sample"}\n'
    (index_root / f"{dataset}.jsonl").write_bytes(rows)
    manifest = {
        "dataset": dataset,
        "format": PUBLISHED_INDEX_FORMAT,
        "index": {
            "byte_size": len(rows),
            "file": f"processed/{dataset}.jsonl",
            "records": 1,
            "sha256": hashlib.sha256(rows).hexdigest(),
        },
        "media": [],
        "required_files": [
            {
                "file": "raw/source.txt",
                "byte_size": 3,
                "sha256": hashlib.sha256(b"raw").hexdigest(),
            }
        ],
    }
    manifest["revision"] = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    (index_root / f"{dataset}.manifest.json").write_bytes(_json_bytes(manifest) + b"\n")


def _publish_fixture(root: Path, dataset: str, old_index: Path) -> None:
    """Install a published selection over an existing synthetic source tree."""

    processed = root / "processed"
    processed.mkdir(exist_ok=True)
    index = processed / f"{dataset}.jsonl"
    shutil.copyfile(old_index, index)
    payload = index.read_bytes()
    manifest = {
        "dataset": dataset,
        "format": PUBLISHED_INDEX_FORMAT,
        "index": {
            "byte_size": len(payload),
            "file": f"processed/{dataset}.jsonl",
            "records": len(payload.splitlines()),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "media": [],
        "required_files": [],
    }
    if dataset == "MV-STRIDE":
        old_manifest = json.loads(old_index.with_suffix(".manifest.json").read_text())
        manifest["source_files"] = old_manifest["source_files"]
    manifest["revision"] = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    (processed / f"{dataset}.manifest.json").write_bytes(_json_bytes(manifest) + b"\n")


@pytest.mark.parametrize("dataset", ["MV-STRIDE", "MindCube", "SPAR-7M-RGBD"])
def test_installed_selection_validates_native_layout(tmp_path: Path, dataset: str) -> None:
    """Install beside the native raw layout, not in the snapshot wrapper."""

    index_root = tmp_path / "index"
    data_root = tmp_path / "data"
    _fixture(index_root, dataset)
    root = dataset_root(data_root, dataset)
    (root / "raw").mkdir(parents=True)
    (root / "raw/source.txt").write_bytes(b"raw")

    install(index_root, data_root, dataset)
    install(index_root, data_root, dataset)
    revision, index_file = validate_published_source(
        root, f"processed/{dataset}.manifest.json", dataset, strict=True
    )
    assert len(revision) == 64
    assert index_file == f"processed/{dataset}.jsonl"

    (root / "raw/source.txt").write_bytes(b"bad")
    with pytest.raises(SourceValidationError, match="checksum changed"):
        validate_published_source(
            root, f"processed/{dataset}.manifest.json", dataset, strict=True
        )


def test_manifest_rejects_content_change(tmp_path: Path) -> None:
    """A published manifest cannot be edited without changing its revision."""

    _fixture(tmp_path, "MV-STRIDE")
    path = tmp_path / "MV-STRIDE.manifest.json"
    manifest = json.loads(path.read_text())
    manifest["index"]["records"] = 2
    path.write_bytes(_json_bytes(manifest))
    with pytest.raises(SourceValidationError, match="revision changed"):
        read_published_manifest(path, "MV-STRIDE")


def test_mv_stride_recipe_reads_published_selection(mv_stride_source_root: Path) -> None:
    """The default recipe path must choose the installed release selection."""

    root = mv_stride_source_root
    _publish_fixture(root, "MV-STRIDE", root / "processed/MV_STRIDE_level23_120k.jsonl")
    source = MVStrideSource.from_path(root)
    assert source.selection_file == "processed/MV-STRIDE.jsonl"
    spec = mv_stride.build_spec(source, (), code_revision="a" * 40, target_bytes=1024)
    assert spec.inputs[0].mappings[0]["format"] == PUBLISHED_INDEX_FORMAT
    batch = next(MVStrideReader(source, batch_size=1).read(source.resolve()))
    assert batch[0].id == "infinigen:000000"


def test_mindcube_recipe_reads_published_selection(mindcube_source_root: Path) -> None:
    """MindCube retains its upstream data/ wrapper beneath the release root."""

    root = mindcube_source_root / "data"
    _publish_fixture(root, "MindCube", root / "processed/MindCube_train_selection.jsonl")
    source = MindCubeSource.from_path(root)
    assert source.selection_file == "processed/MindCube.jsonl"
    spec = mindcube.build_spec(source, (), code_revision="a" * 40, target_bytes=1024)
    mapping = spec.inputs[0].mappings[0]
    assert mapping["format"] == PUBLISHED_INDEX_FORMAT
    assert "excluded_index" not in mapping
    batch = next(MindCubeReader(source, batch_size=1).read(source.resolve()))
    assert batch[0].id == "among_group001_q0_1_1"


def test_downloader_extracts_nested_mindcube_archive(tmp_path: Path) -> None:
    """The downloader supports archives located inside MindCube/data."""

    downloaded = tmp_path / "MindCube"
    source = downloaded / "data"
    (source / "raw").mkdir(parents=True)
    (source / "raw/MindCube.jsonl").write_text("{}\n")
    (source / "raw/MindCube_tinybench.jsonl").write_text("{}\n")
    with zipfile.ZipFile(source / "images.zip", "w") as archive:
        archive.writestr("other_all_image/among/first.jpg", b"image")
    _extract_if_needed("MindCube", downloaded, source)
    assert (source / "other_all_image/among/first.jpg").read_bytes() == b"image"
