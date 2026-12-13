"""Focused checks for pinned geometry-model bootstrap behavior."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

from provider.model_versions import (
    DINOV2_LARGE_REVISION,
    ORIENT_ANYTHING_MODEL_REVISION,
    VGGT_MODEL_REVISION,
)
from provider.orient_anything import OrientAnythingConfig
from provider.sam2 import SAM2Config
from provider.vggt import VGGTConfig


def _load_script() -> ModuleType:
    """Load the standalone installer without running its CLI."""

    path = Path(__file__).resolve().parents[2] / "scripts/env/prepare_geometry_model.py"
    spec = importlib.util.spec_from_file_location("prepare_geometry_model", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_provider_defaults_use_pinned_weight_revisions() -> None:
    """Providers must load exactly the model revisions fetched by make."""

    assert VGGTConfig().model_revision == VGGT_MODEL_REVISION
    assert VGGTConfig.from_mapping({}).model_revision == VGGT_MODEL_REVISION
    orient = OrientAnythingConfig()
    assert orient.model_revision == ORIENT_ANYTHING_MODEL_REVISION
    assert orient.backbone_revision == DINOV2_LARGE_REVISION
    assert SAM2Config().checkpoint.as_posix() == (
        "checkpoints/SAM2/sam2.1_hiera_large.pt"
    )


def test_sam2_download_verifies_before_publication(tmp_path: Path, monkeypatch) -> None:
    """A failed digest must not publish a checkpoint or retain a partial file."""

    installer = _load_script()
    checkpoint = tmp_path / "checkpoints/SAM2/sam2.1_hiera_large.pt"
    monkeypatch.setattr(installer, "ROOT", tmp_path)
    monkeypatch.setattr(installer, "SAM2_CHECKPOINT", checkpoint)
    monkeypatch.setattr(installer, "SAM2_CHECKPOINT_SHA256", "0" * 64)
    monkeypatch.setattr(
        installer, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"wrong")
    )

    with pytest.raises(RuntimeError, match="hash mismatch"):
        installer._fetch_sam2_checkpoint()

    assert not checkpoint.exists()
    assert list(checkpoint.parent.iterdir()) == []


def test_sam2_reuses_matching_legacy_checkpoint(tmp_path: Path, monkeypatch) -> None:
    """A verified old weight is linked instead of downloaded a second time."""

    installer = _load_script()
    legacy = tmp_path / "tools/third_party/sam2/checkpoints/sam2.1_hiera_large.pt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"existing checkpoint")
    checkpoint = tmp_path / "checkpoints/SAM2/sam2.1_hiera_large.pt"
    monkeypatch.setattr(installer, "ROOT", tmp_path)
    monkeypatch.setattr(installer, "SAM2_CHECKPOINT", checkpoint)
    monkeypatch.setattr(
        installer,
        "SAM2_CHECKPOINT_SHA256",
        hashlib.sha256(legacy.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        installer, "urlopen", lambda *_args, **_kwargs: pytest.fail("downloaded")
    )

    installer._fetch_sam2_checkpoint()

    assert checkpoint.is_symlink()
    assert checkpoint.resolve() == legacy


def test_source_checkout_refuses_tracked_modifications(
    tmp_path: Path, monkeypatch
) -> None:
    """Bootstrap must not overwrite edits inside an existing upstream checkout."""

    installer = _load_script()
    source = tmp_path / "source"
    subprocess.run(["git", "init", str(source)], check=True, capture_output=True)
    tracked = source / "file.txt"
    tracked.write_text("initial", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "file.txt"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-m",
            "initial",
        ],
        check=True,
        capture_output=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.setitem(installer.SOURCES, "vggt", ("unused", source, revision))
    assert installer.ensure_source("vggt") == source

    tracked.write_text("user edit", encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified third-party checkout"):
        installer.ensure_source("vggt")
    assert tracked.read_text(encoding="utf-8") == "user edit"
