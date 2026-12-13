"""Tests for Combine-BEV image-generation adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

import data.combine_bev.engine.generator as generator_module
from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.generator import SeedreamBevImageGenerator
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from provider.seedream import SeedreamConfig, SeedreamTransportConfig


class _SeedreamInvoker:
    """Record Seedream calls and return deterministic images."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str | Path, ...]]] = []

    async def __call__(
        self,
        prompt: str,
        image_sources: Sequence[str | Path],
    ) -> Image.Image:
        self.calls.append((prompt, tuple(image_sources)))
        return Image.new("RGB", (2, 1), (1, 2, 3))


def _manifest() -> CombineBevManifest:
    """Create one manifest with three source images."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
            CombineBevImage(image_id="3", media_id="m3"),
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record with inline media."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("m1", "jpg", "image/jpeg", b"image-1"),
            MediaInput("m2", "jpg", "image/jpeg", b"image-2"),
            MediaInput("m3", "jpg", "image/jpeg", b"image-3"),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _context(image_pool) -> BevTrajectoryContext:
    """Build one generation context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=tuple(image_pool),
        attempts=(),
    )


def _guide_artifacts(
    store: LocalArtifactStore,
    selected_image_ids: tuple[str, ...],
) -> GeometryGuideArtifacts:
    """Persist one deterministic Stage6-style guide artifact bundle."""

    annotated = tuple(
        store.put_bytes(
            f"annotated-{index}-{image_id}",
            f"annotated-{image_id}".encode("ascii"),
            artifact_type="image/png",
            suffix=".png",
            metadata={"image_id": image_id},
        )
        for index, image_id in enumerate(selected_image_ids, start=1)
    )
    guide = store.put_bytes(
        "guide",
        b"marked-guide-image",
        artifact_type="image/png",
        suffix=".png",
    )
    clean_guide = store.put_bytes(
        "clean-guide",
        b"unannotated-guide-image",
        artifact_type="image/png",
        suffix=".png",
    )
    markers = store.put_json(
        "markers",
        {"markers": []},
    )
    return GeometryGuideArtifacts(
        geometry_guide=guide,
        unannotated_geometry_guide=clean_guide,
        annotated_selected_images=annotated,
        key_object_markers=markers,
    )


def test_seedream_generator_sends_annotations_then_both_guides(
    tmp_path,
) -> None:
    """Send selected annotations, the marked guide, and its clean counterpart."""

    store = LocalArtifactStore(tmp_path)
    guide_artifacts = _guide_artifacts(store, ("2", "1"))
    invoker = _SeedreamInvoker()
    generator = SeedreamBevImageGenerator(
        artifact_store=store,
        invoke_image=invoker,
    )

    artifact = asyncio.run(
        generator.generate(
            _record(),
            _manifest(),
            {"status": "ready"},
            _context(source_image_pool(_manifest())),
            ("2", "1"),
            guide_artifacts,
            attempt_index=4,
        )
    )

    assert artifact.uri == "artifacts/sample/fusion-0004.png"
    assert (tmp_path / "sample" / "fusion-0004.png").exists()
    with Image.open(tmp_path / "sample" / "fusion-0004.png") as opened:
        assert opened.size == (768, 576)
    prompt, image_sources = invoker.calls[0]
    assert "The first 2 input images are the currently selected scene images." in prompt
    assert image_sources[0] == tmp_path / "annotated-1-2.png"
    assert image_sources[1] == tmp_path / "annotated-2-1.png"
    assert image_sources[2] == tmp_path / "guide.png"
    assert image_sources[3] == tmp_path / "clean-guide.png"
    assert artifact.metadata["selected_image_ids"] == ("2", "1")
    assert artifact.metadata["seedream_output_resize"] == {
        "source_size": (2, 1),
        "output_size": (768, 576),
        "resampling": "lanczos",
        "source_persisted": False,
    }
    assert [
        item["artifact_id"] for item in artifact.metadata["annotated_selected_images"]
    ] == ["annotated-1-2", "annotated-2-1"]


def test_seedream_generator_uses_annotations_for_generated_pool_images(
    tmp_path,
) -> None:
    """Generated selections also use their Stage3 annotation artifacts."""

    store = LocalArtifactStore(tmp_path)
    helper = store.put_bytes(
        "helper",
        b"helper-image",
        artifact_type="image/png",
        suffix=".png",
    )
    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=helper,
    )
    guide_artifacts = _guide_artifacts(store, ("4", "3"))
    invoker = _SeedreamInvoker()
    generator = SeedreamBevImageGenerator(
        artifact_store=store,
        invoke_image=invoker,
    )

    asyncio.run(
        generator.generate(
            _record(),
            _manifest(),
            {"status": "ready"},
            _context(pool),
            ("4", "3"),
            guide_artifacts,
            attempt_index=1,
        )
    )

    _, image_sources = invoker.calls[0]
    assert image_sources[0] == tmp_path / "annotated-1-4.png"
    assert image_sources[1] == tmp_path / "annotated-2-3.png"
    assert image_sources[2] == tmp_path / "guide.png"
    assert image_sources[3] == tmp_path / "clean-guide.png"


def test_seedream_generator_build_config_records_effective_provider_config(
    tmp_path,
) -> None:
    """Provider-backed build identity includes non-secret Seedream config."""

    store = LocalArtifactStore(tmp_path)
    generator = SeedreamBevImageGenerator(
        artifact_store=store,
        seedream_config=SeedreamConfig(
            api_key="secret",
            base_url="https://seedream.example/api/v3",
            model="seedream-model",
        ),
    )

    config = generator.build_config()

    assert config["seedream_config"] == {
        "base_url": "https://seedream.example/api/v3",
        "model": "seedream-model",
        "size": "1280x960",
        "response_format": "b64_json",
        "n": 1,
        "extra_body": {},
        "max_concurrency": 8,
        "transport": SeedreamTransportConfig().to_dict(),
    }
    assert config["request_overrides"]["size"] == "1280x960"
    assert config["request_overrides"]["extra_body"] == {"watermark": False}
    assert config["output_image"] == {
        "size": [768, 576],
        "resize_method": "lanczos",
        "original_seedream_output_persisted": False,
    }


def test_seedream_generator_sends_stage6_request_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Send the Stage6 size and watermark policy to the shared provider."""

    captured: dict[str, object] = {}

    async def fake_invoke_seedream_async(prompt: str, **kwargs: object) -> Image.Image:
        """Capture provider arguments without making a network request."""

        captured["prompt"] = prompt
        captured.update(kwargs)
        return Image.new("RGB", (2, 1), (1, 2, 3))

    monkeypatch.setattr(
        generator_module,
        "invoke_seedream_async",
        fake_invoke_seedream_async,
    )
    store = LocalArtifactStore(tmp_path)
    generator = SeedreamBevImageGenerator(
        artifact_store=store,
        seedream_config=SeedreamConfig(api_key="secret"),
    )
    guide_artifacts = _guide_artifacts(store, ("1", "2"))

    asyncio.run(
        generator.generate(
            _record(),
            _manifest(),
            {"status": "ready"},
            _context(source_image_pool(_manifest())),
            ("1", "2"),
            guide_artifacts,
            attempt_index=1,
        )
    )

    assert captured["image_sources"] == (
        tmp_path / "annotated-1-1.png",
        tmp_path / "annotated-2-2.png",
        tmp_path / "guide.png",
        tmp_path / "clean-guide.png",
    )
    assert captured["size"] == "1280x960"
    assert captured["extra_body"] == {"watermark": False}


def test_seedream_generator_rejects_annotation_count_mismatch(tmp_path) -> None:
    """Fail before generation when annotations do not cover the selection."""

    store = LocalArtifactStore(tmp_path)
    generator = SeedreamBevImageGenerator(
        artifact_store=store,
        invoke_image=_SeedreamInvoker(),
    )

    with pytest.raises(ValueError, match="annotated selected image count"):
        asyncio.run(
            generator.generate(
                _record(),
                _manifest(),
                {"status": "ready"},
                _context(source_image_pool(_manifest())),
                ("1", "2", "3"),
                _guide_artifacts(store, ("1", "2")),
                attempt_index=1,
            )
        )


def test_seedream_generator_requires_explicit_config_for_provider_path(
    tmp_path,
) -> None:
    """Do not let production image generation depend on ambient env vars."""

    with pytest.raises(ValueError, match="seedream_config is required"):
        SeedreamBevImageGenerator(artifact_store=LocalArtifactStore(tmp_path))
