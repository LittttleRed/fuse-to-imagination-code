"""Download one upstream dataset and install its committed selection index."""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile
import tempfile
from typing import Final
import zipfile

from data.recipe.published_index import validate_published_source
from scripts.datasets.install_published_indexes import (
    DATASETS,
    PROJECT_ROOT,
    dataset_root,
    install,
)


REPOSITORIES: Final[dict[str, tuple[str, str]]] = {
    "MV-STRIDE": ("co1dspring/MV-STRIDE", "13548b6e341927d57c27ce86ecb6368f1d108f20"),
    "MindCube": ("MLL-Lab/MindCube", "main"),
    "SPAR-7M-RGBD": ("jasonzhango/SPAR-7M-RGBD", "main"),
    "SpatialLadder": ("hongxingli/SpatialLadder-26k", "41d36f87a67ff676d438417b5a09079add8de866"),
}
SOURCE_MARKERS: Final[dict[str, tuple[str, ...]]] = {
    "MV-STRIDE": ("annotations/infinigen", "annotations/scannetpp", "images"),
    "MindCube": ("raw/MindCube.jsonl", "raw/MindCube_tinybench.jsonl", "other_all_image"),
    "SPAR-7M-RGBD": (
        "scannet/qa_jsonl",
        "scannet/images",
        "scannetpp/qa_jsonl",
        "scannetpp/images",
        "structured3d/qa_jsonl",
        "structured3d/images",
    ),
    "SpatialLadder": ("spld_spatial_data.jsonl", "images"),
    "CA-VQA": ("records.jsonl", "images"),
}


def _complete(root: Path, dataset: str) -> bool:
    """Check the small set of native-layout markers before installing an index."""

    return all((root / name).exists() for name in SOURCE_MARKERS[dataset])


def _safe_path(root: Path, name: str) -> Path:
    """Reject archive members that escape the selected dataset directory."""

    logical = PurePosixPath(name)
    if logical.is_absolute() or not logical.parts or any(
        part in {"", ".", ".."} for part in logical.parts
    ):
        raise ValueError(f"unsafe archive member: {name!r}")
    path = root.joinpath(*logical.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"archive member leaves dataset root: {name!r}")
    return path


def _extract_zip(path: Path, root: Path) -> None:
    """Extract a zip incrementally without replacing existing raw files."""

    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = _safe_path(root, member.filename)
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"archive contains a symlink: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                if target.stat().st_size != member.file_size:
                    raise FileExistsError(f"different extracted file exists: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    with archive.open(member) as source:
                        while chunk := source.read(1024 * 1024):
                            output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
            os.replace(temporary, target)


def _extract_archive(path: Path, root: Path) -> None:
    """Extract one supported archive while constraining members to the root."""

    if path.suffix == ".zip":
        _extract_zip(path, root)
        return
    with tarfile.open(path) as archive:
        for member in archive:
            target = _safe_path(root, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"unsupported archive member: {member.name}")
            if target.exists():
                if target.stat().st_size != member.size:
                    raise FileExistsError(f"different extracted file exists: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read archive member: {member.name}")
            with source, tempfile.NamedTemporaryFile(
                dir=target.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                try:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
            os.replace(temporary, target)


def _extract_if_needed(dataset: str, downloaded: Path, source: Path) -> None:
    """Unpack upstream archives only when the native source tree is missing."""

    if _complete(source, dataset):
        return
    roots = (downloaded, source) if source != downloaded and source.is_dir() else (downloaded,)
    archives = sorted(
        path
        for root in roots
        for path in root.iterdir()
        if path.is_file()
        and path.name.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz"))
    )
    for archive in archives:
        print(f"extracting {archive}", flush=True)
        _extract_archive(archive, archive.parent)
        if _complete(source, dataset):
            return
    if not _complete(source, dataset):
        raise FileNotFoundError(
            f"{dataset} source tree is incomplete below {source}; "
            "check the upstream archive layout"
        )


def download(dataset: str, data_root: Path, revision: str | None) -> None:
    """Download one HF snapshot or materialize the CA-VQA official subset."""

    destination = data_root / dataset
    destination.mkdir(parents=True, exist_ok=True)
    if dataset == "CA-VQA":
        if revision is not None:
            raise ValueError("CA-VQA downloads from official shard manifests, not HF revisions")
        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "ca_vqa/prepare.py"),
             "--target-total", "10000", "--output-root", str(destination)],
            check=True,
        )
        return
    from huggingface_hub import snapshot_download

    repository, default_revision = REPOSITORIES[dataset]
    snapshot_download(
        repo_id=repository,
        repo_type="dataset",
        revision=revision or default_revision,
        local_dir=destination,
    )
    _extract_if_needed(dataset, destination, dataset_root(data_root, dataset))


def main() -> None:
    """Fetch, install and validate exactly one published source selection."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--revision", help="Override the pinned/default HF revision")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/.cache/data")
    parser.add_argument("--index-root", type=Path, default=PROJECT_ROOT / "data/.cache/index")
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded raw files")
    parser.add_argument("--strict", action="store_true", help="Hash every referenced raw file")
    args = parser.parse_args()
    if not args.skip_download:
        download(args.dataset, args.data_root, args.revision)
    root = dataset_root(args.data_root, args.dataset)
    if not _complete(root, args.dataset):
        raise FileNotFoundError(f"{args.dataset} source tree is incomplete: {root}")
    install(args.index_root, args.data_root, args.dataset)
    validate_published_source(
        root,
        f"processed/{args.dataset}.manifest.json",
        args.dataset,
        strict=args.strict,
    )
    print(f"validated {args.dataset} under {root}", flush=True)


if __name__ == "__main__":
    main()
