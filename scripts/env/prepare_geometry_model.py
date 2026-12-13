"""Install pinned local geometry model sources or fetch their exact weights."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from provider.model_versions import (  # noqa: E402
    DINOV2_LARGE_REVISION,
    ORIENT_ANYTHING_MODEL_REVISION,
    ORIENT_ANYTHING_SOURCE_REVISION,
    SAM2_CHECKPOINT_SHA256,
    SAM2_CHECKPOINT_URL,
    SAM2_SOURCE_REVISION,
    VGGT_MODEL_REVISION,
    VGGT_SOURCE_REVISION,
)


SOURCES: dict[str, tuple[str, Path, str]] = {
    "vggt": (
        "https://github.com/facebookresearch/vggt.git",
        ROOT / "tools/third_party/vggt",
        VGGT_SOURCE_REVISION,
    ),
    "sam2": (
        "https://github.com/facebookresearch/sam2.git",
        ROOT / "tools/third_party/sam2",
        SAM2_SOURCE_REVISION,
    ),
    "orientanything": (
        "https://github.com/SpatialVision/Orient-Anything.git",
        ROOT / "tools/third_party/Orient-Anything",
        ORIENT_ANYTHING_SOURCE_REVISION,
    ),
}

EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "vggt": ("einops==0.8.2", "wheel==0.47.0"),
    "sam2": (
        "hydra-core==1.3.6",
        "iopath==0.1.10",
        "omegaconf==2.3.1",
        "antlr4-python3-runtime==4.9.3",
        "portalocker==4.3.0",
        "wheel==0.47.0",
    ),
    "orientanything": (),
}

SAM2_CHECKPOINT = ROOT / "checkpoints/SAM2/sam2.1_hiera_large.pt"


def _run(*command: str) -> str:
    """Run one install command and return its trimmed stdout."""

    result = subprocess.run(command, check=True, text=True, capture_output=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return result.stdout.strip()


def ensure_source(name: str) -> Path:
    """Check out a pinned source without overwriting tracked local changes."""

    url, path, revision = SOURCES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if path.is_symlink():
            raise RuntimeError(f"Broken source symlink: {path}")
        # Populate the worktree before checking for tracked local changes.
        # A --no-checkout clone reports the missing files as staged deletions.
        _run("git", "clone", "--depth=1", url, str(path))
    if _run("git", "-C", str(path), "rev-parse", "--is-inside-work-tree") != "true":
        raise RuntimeError(f"Not a Git checkout: {path}")
    if _run("git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(
            f"Refusing to change a modified third-party checkout: {path}"
        )
    head = _run("git", "-C", str(path), "rev-parse", "HEAD")
    if head != revision:
        if path.is_symlink():
            raise RuntimeError(f"Refusing to change external source symlink: {path}")
        _run("git", "-C", str(path), "fetch", "--depth=1", "origin", revision)
        _run("git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD")
    actual = _run("git", "-C", str(path), "rev-parse", "HEAD")
    if actual != revision:
        raise RuntimeError(f"Source revision mismatch: {path}: {actual} != {revision}")
    print(f"{name} source: {actual} ({path})")
    return path


def install_source(name: str, *, uv: str, python: Path) -> None:
    """Install only the dependencies used by the project's provider wrapper."""

    source = ensure_source(name)
    common = (
        uv,
        "pip",
        "install",
        "--no-config",
        "--default-index",
        "https://pypi.org/simple",
        "--python",
        str(python),
        "--no-deps",
    )
    if EXTRA_PACKAGES[name]:
        _run(*common, *EXTRA_PACKAGES[name])
    if name in {"vggt", "sam2"}:
        environment = os.environ.copy()
        if name == "sam2":
            environment["SAM2_BUILD_CUDA"] = "0"
        subprocess.run(
            (*common, "--no-build-isolation", "-e", str(source)),
            check=True,
            env=environment,
        )
    elif not (source / "vision_tower.py").is_file():
        raise RuntimeError(f"Orient Anything source lacks vision_tower.py: {source}")


def _sha256(path: Path) -> str:
    """Hash a file without loading the checkpoint into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_sam2_checkpoint() -> None:
    """Download the one used SAM2 checkpoint and verify its fixed digest."""

    path = SAM2_CHECKPOINT
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        actual = _sha256(path)
        if actual != SAM2_CHECKPOINT_SHA256:
            raise RuntimeError(f"SAM2 checkpoint hash mismatch: {path}: {actual}")
        print(f"SAM2 checkpoint verified: {path}")
        return
    if path.is_symlink():
        raise RuntimeError(f"Broken SAM2 checkpoint symlink: {path}")

    legacy = ROOT / "tools/third_party/sam2/checkpoints/sam2.1_hiera_large.pt"
    if legacy.is_file() and _sha256(legacy) == SAM2_CHECKPOINT_SHA256:
        path.symlink_to(os.path.relpath(legacy, path.parent))
        print(f"Reusing verified SAM2 checkpoint: {path}")
        return

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".sam2-checkpoint-", delete=False
        ) as output:
            temporary = Path(output.name)
            with urlopen(SAM2_CHECKPOINT_URL, timeout=120) as response:
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    output.write(chunk)
        actual = _sha256(temporary)
        if actual != SAM2_CHECKPOINT_SHA256:
            raise RuntimeError(f"Downloaded SAM2 checkpoint hash mismatch: {actual}")
        os.replace(temporary, path)
        temporary = None
        print(f"SAM2 checkpoint verified: {path}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fetch_weights(name: str) -> None:
    """Populate only the required pinned files in the standard HF cache."""

    if name == "sam2":
        _fetch_sam2_checkpoint()
        return

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if name == "vggt":
        for filename in ("config.json", "model.safetensors"):
            path = hf_hub_download(
                repo_id="facebook/VGGT-1B",
                filename=filename,
                revision=VGGT_MODEL_REVISION,
            )
            print(f"VGGT {filename}: {path}")
        return

    head = hf_hub_download(
        repo_id="Viglong/Orient-Anything",
        filename="ronormsigma1/dino_weight.pt",
        revision=ORIENT_ANYTHING_MODEL_REVISION,
    )
    print(f"Orient Anything head: {head}")
    for filename in ("config.json", "preprocessor_config.json"):
        path = hf_hub_download(
            repo_id="facebook/dinov2-large",
            filename=filename,
            revision=DINOV2_LARGE_REVISION,
        )
        print(f"DINOv2 {filename}: {path}")


def main() -> None:
    """Prepare one local model phase requested by the Makefile."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(SOURCES))
    parser.add_argument("phase", choices=("source", "weights"))
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    args = parser.parse_args()
    if args.phase == "source":
        if not args.python.is_file():
            parser.error(f"Project Python not found: {args.python}")
        install_source(args.name, uv=args.uv, python=args.python)
    else:
        fetch_weights(args.name)


if __name__ == "__main__":
    main()
