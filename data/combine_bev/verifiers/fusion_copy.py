"""Reject Seedream outputs that copy one selected input image."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import (
    ImagePoolEntry,
    VerifierComponent,
    VerifierSummary,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.vggt import _extract_views, overlap_rate
from data.combine_bev.engine.vggt_execution import run_vggt_reconstruction
from data.combine_bev.engine.vggt_utils import estimate_scene_scale
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


CONFIDENCE_PERCENTILE = 70.0
DISTANCE_THRESHOLD_RATIO = 0.02
REJECTION_THRESHOLD = 0.95
MAX_POINTS_PER_VIEW = 30_000


class FusionCopyReconstructor(Protocol):
    """VGGT surface required by one pairwise input-copy check."""

    name: str

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> object:
        """Reconstruct one selected reference and the current clean output."""


@dataclass(frozen=True)
class SeedreamFusionCopyVerifier:
    """Reject copies of prior fusions or one source in a simple fusion."""

    reconstructor: FusionCopyReconstructor
    artifact_store: LocalArtifactStore
    name: str = "seedream_fusion_copy_verifier"
    version: str = "v2"
    terminal_on_failure: bool = False

    def build_config(self) -> dict[str, object]:
        """Return the fixed audit-selected copy policy."""

        return {
            "reference_policy": {
                "selection_with_generated_input": "each_selected_previous_clean",
                "two_or_three_source_selection": "each_selected_original",
                "other_selection": "not_applicable",
            },
            "comparison_metric": "symmetric_minimum",
            "confidence_percentile": CONFIDENCE_PERCENTILE,
            "distance_threshold_ratio": DISTANCE_THRESHOLD_RATIO,
            "rejection_threshold": REJECTION_THRESHOLD,
            "threshold_comparison": ">=",
            "max_points_per_view": MAX_POINTS_PER_VIEW,
            "retry_on_rejection": True,
            "reconstructor": provider_identity(self.reconstructor),
            "artifact_store": self.artifact_store.to_dict(),
        }

    def preflight(self) -> None:
        """Validate the shared VGGT runtime without loading model weights."""

        preflight = getattr(self.reconstructor, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("reconstructor.preflight must be callable")
        if preflight() is not None:
            raise TypeError("reconstructor.preflight must return None")

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        geometry_guide: ArtifactRef,
        generated_image: ArtifactRef,
        attempt_index: int,
    ) -> VerifierSummary:
        """Compare the current clean output with every applicable input reference."""

        del manifest, estimated_evidence, geometry_guide
        references = _copy_references(
            record,
            context.image_pool,
            selected_image_ids,
            self.artifact_store,
        )
        checks: list[dict[str, object]] = []
        current_clean = _clean_fusion_path(self.artifact_store, generated_image)
        for reference, reference_source in references:
            reconstruction = await run_vggt_reconstruction(
                self.reconstructor,
                (reference_source, current_clean),
            )
            metrics = await run_cpu_bound(
                _overlap_metrics,
                reconstruction,
                task_name="combine_bev.verify_fusion_copy_overlap",
            )
            score = float(metrics["symmetric_minimum"])
            checks.append(
                {
                    "reference_image_id": reference.image_id,
                    "reference_kind": (
                        "prior_fusion" if reference.kind == "generated" else "source"
                    ),
                    "current_attempt_index": attempt_index,
                    "score": score,
                    "rejected": score >= REJECTION_THRESHOLD,
                    "metrics": metrics,
                }
            )
        rejected = next((check for check in checks if bool(check["rejected"])), None)
        passed = rejected is None
        payload = {
            "schema_version": "combine_bev/seedream_fusion_copy/v2",
            "passed": passed,
            "decision": (
                "not_applicable_no_copy_reference"
                if not checks
                else ("accept_changed_fusion" if passed else "reject_copied_input")
            ),
            "selected_image_ids": list(selected_image_ids),
            "checks": checks,
            "config": self.build_config(),
        }
        artifact = await run_io_bound(
            self.artifact_store.scoped(record.id).put_json,
            f"seedream-fusion-copy-{attempt_index:04d}",
            payload,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "combine-bev-seedream-fusion-copy+json"
            ),
            metadata={"provider": self.name, "version": self.version},
            task_name="combine_bev.persist_fusion_copy_verification",
        )
        score = float(rejected["score"]) if rejected is not None else None
        return VerifierSummary(
            verifier_name=self.name,
            passed=passed,
            metrics=payload,
            artifact=artifact,
            components=(
                VerifierComponent(
                    name="selected_input_copy_overlap",
                    signal_class="estimated",
                    passed=passed,
                    score=score,
                    threshold=REJECTION_THRESHOLD,
                    diagnostics={
                        "comparison": "reject_when_score_greater_than_or_equal",
                        "check_count": len(checks),
                    },
                ),
            ),
        )


def _copy_references(
    record: ProcessedRecord,
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
    artifact_store: LocalArtifactStore,
) -> tuple[tuple[ImagePoolEntry, Path | bytes], ...]:
    """Resolve prior-fusion or direct two/three-source copy references."""

    pool_by_id = {entry.image_id: entry for entry in image_pool}
    selected_entries: list[ImagePoolEntry] = []
    for image_id in selected_image_ids:
        entry = pool_by_id.get(image_id)
        if entry is None:
            raise ValueError(f"selected image is unknown: {image_id}")
        selected_entries.append(entry)

    generated_entries = tuple(
        entry for entry in selected_entries if entry.kind == "generated"
    )
    if generated_entries:
        reference_entries = generated_entries
    elif len(selected_entries) in (2, 3) and all(
        entry.kind == "source" for entry in selected_entries
    ):
        reference_entries = tuple(selected_entries)
    else:
        reference_entries = ()

    return tuple(
        (
            entry,
            _copy_reference_source(record, entry, artifact_store),
        )
        for entry in reference_entries
    )


def _copy_reference_source(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    artifact_store: LocalArtifactStore,
) -> Path | bytes:
    """Resolve one original source or pre-Qwen generated fusion reference."""

    if entry.kind == "source":
        return _media_payload(_media_by_id(record, entry.media_id))
    if entry.artifact is None:
        raise ValueError("generated fusion reference requires an artifact")
    return _clean_fusion_path(artifact_store, entry.artifact)


def _media_by_id(record: ProcessedRecord, media_id: str | None) -> MediaInput:
    """Return one source media item by id."""

    if media_id is None:
        raise ValueError("source image reference requires media_id")
    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _media_payload(media: MediaInput) -> Path | bytes:
    """Return one local VGGT-readable source payload."""

    if isinstance(media.payload, Path | bytes):
        return media.payload
    raise TypeError("media payload must be pathlib.Path or bytes")


def _clean_fusion_path(
    artifact_store: LocalArtifactStore,
    artifact: ArtifactRef,
) -> Path:
    """Resolve the pre-Qwen clean image retained by the generation artifact."""

    postprocess = artifact.metadata.get("postprocess")
    if isinstance(postprocess, Mapping) and bool(postprocess.get("qwen_invoked")):
        condition = artifact.metadata.get("seedream_condition")
        if not isinstance(condition, Mapping):
            raise ValueError("Qwen-processed fusion lacks its Seedream condition")
        return artifact_store.path_for(ArtifactRef.from_mapping(condition))
    return artifact_store.path_for(artifact)


def _overlap_metrics(reconstruction: object) -> dict[str, object]:
    """Measure deterministic bidirectional overlap at the accepted threshold."""

    views = _extract_views(
        reconstruction,
        image_ids=("selected_reference", "current_clean"),
        conf_percentile=CONFIDENCE_PERCENTILE,
        max_points_per_view=MAX_POINTS_PER_VIEW,
    )
    scene_scale = estimate_scene_scale(
        [point for view in views for point in view.points]
    )
    distance_threshold = scene_scale * DISTANCE_THRESHOLD_RATIO
    reference_to_current = overlap_rate(
        views[0].points,
        views[1].points,
        distance_threshold,
    )
    current_to_reference = overlap_rate(
        views[1].points,
        views[0].points,
        distance_threshold,
    )
    return {
        "scene_scale": scene_scale,
        "distance_threshold": distance_threshold,
        "selected_reference_to_current": reference_to_current,
        "current_to_selected_reference": current_to_reference,
        "symmetric_minimum": min(reference_to_current, current_to_reference),
    }
