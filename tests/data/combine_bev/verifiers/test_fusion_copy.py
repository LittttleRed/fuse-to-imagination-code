"""Tests for Seedream selected-input copy verification."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.verifiers import fusion_copy
from data.combine_bev.verifiers.fusion_copy import SeedreamFusionCopyVerifier
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


class _FakeReconstructor:
    """Return scripted overlap payloads while recording ordered image pairs."""

    name = "fake_fusion_copy_vggt"
    version = "v1"

    def __init__(self, scores: Sequence[float]) -> None:
        """Store one symmetric-overlap score for each expected call."""

        self._scores = iter(scores)
        self.calls: list[tuple[Path | bytes, ...]] = []

    def reconstruct(
        self,
        image_sources: Sequence[Path | bytes],
    ) -> dict[str, object]:
        """Return one metric payload consumed by the patched CPU scorer."""

        self.calls.append(tuple(image_sources))
        score = next(self._scores)
        return {
            "reference_to_current": score,
            "current_to_reference": score,
            "symmetric_minimum": score,
        }


def test_two_source_fusion_rejects_copy_of_either_input(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Apply the established pairwise overlap rule to both two-image sources."""

    monkeypatch.setattr(fusion_copy, "_overlap_metrics", lambda result: result)
    store = LocalArtifactStore(tmp_path / "artifacts")
    reconstructor = _FakeReconstructor((0.96, 0.20))
    verifier = SeedreamFusionCopyVerifier(reconstructor, store)
    generated = store.put_pil_image(
        "generated",
        Image.new("RGB", (8, 8), "red"),
    )

    summary = asyncio.run(
        verifier.verify(
            _record(2),
            _manifest(2),
            {},
            _context(2),
            ("1", "2"),
            _artifact("guide"),
            generated,
            1,
        )
    )

    assert summary.passed is False
    assert [check["reference_image_id"] for check in summary.metrics["checks"]] == [
        "1",
        "2",
    ]
    assert [check["reference_kind"] for check in summary.metrics["checks"]] == [
        "source",
        "source",
    ]
    assert [call[0] for call in reconstructor.calls] == [b"image-1", b"image-2"]
    assert verifier.terminal_on_failure is False
    assert verifier.build_config()["retry_on_rejection"] is True


def test_three_source_fusion_checks_every_original_input(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Apply the same copy rule to all three direct-annotation source images."""

    monkeypatch.setattr(fusion_copy, "_overlap_metrics", lambda result: result)
    store = LocalArtifactStore(tmp_path / "artifacts")
    reconstructor = _FakeReconstructor((0.20, 0.30, 0.40))
    verifier = SeedreamFusionCopyVerifier(reconstructor, store)
    generated = store.put_pil_image(
        "generated",
        Image.new("RGB", (8, 8), "red"),
    )

    summary = asyncio.run(
        verifier.verify(
            _record(3),
            _manifest(3),
            {},
            _context(3),
            ("1", "2", "3"),
            _artifact("guide"),
            generated,
            1,
        )
    )

    assert summary.passed is True
    assert [check["reference_image_id"] for check in summary.metrics["checks"]] == [
        "1",
        "2",
        "3",
    ]
    assert len(reconstructor.calls) == 3


def test_multistep_fusion_compares_only_selected_prior_fusions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Preserve the hard-case rule without comparing newly added source images."""

    monkeypatch.setattr(fusion_copy, "_overlap_metrics", lambda result: result)
    store = LocalArtifactStore(tmp_path / "artifacts")
    prior = store.put_pil_image("prior", Image.new("RGB", (8, 8), "blue"))
    generated = store.put_pil_image(
        "generated",
        Image.new("RGB", (8, 8), "red"),
    )
    image_pool = register_generated_image(
        source_image_pool(_manifest(4)),
        selected_image_ids=("1", "2"),
        artifact=prior,
        image_id="5",
    )
    context = BevTrajectoryContext(step_index=2, image_pool=image_pool, attempts=())
    reconstructor = _FakeReconstructor((0.30,))
    verifier = SeedreamFusionCopyVerifier(reconstructor, store)

    summary = asyncio.run(
        verifier.verify(
            _record(4),
            _manifest(4),
            {},
            context,
            ("5", "3", "4"),
            _artifact("guide"),
            generated,
            2,
        )
    )

    assert summary.passed is True
    assert [check["reference_image_id"] for check in summary.metrics["checks"]] == ["5"]
    assert summary.metrics["checks"][0]["reference_kind"] == "prior_fusion"
    assert len(reconstructor.calls) == 1


def _record(image_count: int) -> ProcessedRecord:
    """Create one record with deterministic source payloads."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="jpg",
                mime_type="image/jpeg",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, image_count + 1)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _manifest(image_count: int) -> CombineBevManifest:
    """Create one configurable source-image manifest."""

    return CombineBevManifest(
        question="Where is the object?",
        answer="A",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, image_count + 1)
        ),
    )


def _context(image_count: int) -> BevTrajectoryContext:
    """Create one initial source-only trajectory context."""

    return BevTrajectoryContext(
        step_index=1,
        image_pool=source_image_pool(_manifest(image_count)),
        attempts=(),
    )


def _artifact(artifact_id: str) -> ArtifactRef:
    """Create one portable placeholder artifact reference."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifact://{artifact_id}.png",
        sha256="0" * 64,
        metadata={},
    )
