"""Copy the committed selection indexes into downloaded dataset roots."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Final

from data.recipe.published_index import (
    read_published_manifest,
    validate_published_index_file,
)


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DATASETS: Final[tuple[str, ...]] = (
    "MV-STRIDE",
    "MindCube",
    "SPAR-7M-RGBD",
    "SpatialLadder",
    "CA-VQA",
)
NESTED_DATA_ROOTS: Final[dict[str, str]] = {
    "MindCube": "data",
    "SPAR-7M-RGBD": "spar",
}


def dataset_root(data_root: Path, dataset: str) -> Path:
    """Return the source root within one downloaded dataset directory."""

    root = data_root / dataset
    nested = NESTED_DATA_ROOTS.get(dataset)
    return root / nested if nested else root


def _sha256(path: Path) -> str:
    """Hash one file with bounded memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_file(source: Path, destination: Path) -> None:
    """Copy one immutable release file without replacing different user data."""

    if destination.exists():
        if (
            destination.stat().st_size != source.stat().st_size
            or _sha256(destination) != _sha256(source)
        ):
            raise FileExistsError(f"different installed index already exists: {destination}")
        return
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, file, length=1024 * 1024)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, destination)


def install(index_root: Path, data_root: Path, dataset: str) -> None:
    """Validate and install one index/manifest pair beside downloaded data."""

    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    source_index = index_root / f"{dataset}.jsonl"
    source_manifest = index_root / f"{dataset}.manifest.json"
    manifest = read_published_manifest(source_manifest, dataset)
    validate_published_index_file(source_index, manifest, dataset)
    processed = dataset_root(data_root, dataset) / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    _install_file(source_index, processed / source_index.name)
    _install_file(source_manifest, processed / source_manifest.name)
    print(f"installed {dataset}: {manifest['index']['records']} rows", flush=True)


def main() -> None:
    """Install one or all published indexes after source-data download."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index-root", type=Path, default=PROJECT_ROOT / "data/.cache/index"
    )
    parser.add_argument(
        "--data-root", type=Path, default=PROJECT_ROOT / "data/.cache/data"
    )
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        install(args.index_root, args.data_root, dataset)


if __name__ == "__main__":
    main()
