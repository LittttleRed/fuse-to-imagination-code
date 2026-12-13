"""Compose target point-cloud guides, precheck, and candidate artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from PIL import Image

from data.pipeline.record import ProcessedRecord
from data.target_view.contracts.candidate import (
    TargetViewCandidatePrecheck,
    TargetViewObjectVisibility,
    TargetViewResolvedCamera,
)
from data.target_view.contracts.config import (
    TargetViewCandidateConfig,
)
from data.target_view.contracts.planner import SelectTargetViewCameraPose
from data.target_view.engine.candidate_camera import resolve_target_view_camera
from data.target_view.engine.candidate_guides import (
    RenderedTargetViewGuides,
    precheck_target_view_guide,
    render_target_view_guides,
)
from data.target_view.engine.color_cleanup import clean_target_view_lab_outliers
from data.target_view.engine.object_visibility import (
    build_target_view_object_visibility,
    render_target_view_object_markers,
)
from data.target_view.engine.projection import (
    prepare_target_view_candidate_point_cloud,
)
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.path import validate_path_segment


_REQUIRED_CANDIDATE_ARTIFACTS = {
    "resolved_camera",
    "depth_guide",
    "point_guide_raw",
    "point_guide_cleaned",
    "point_guide",
    "lab_cleanup_mask",
    "object_visibility",
    "candidate_manifest",
}


@dataclass(frozen=True)
class PreparedTargetViewCandidate:
    """One fully rendered candidate ready for generation or planner retry."""

    camera: TargetViewResolvedCamera
    precheck: TargetViewCandidatePrecheck
    object_visibility: tuple[TargetViewObjectVisibility, ...]
    artifacts: Mapping[str, ArtifactRef]

    def __post_init__(self) -> None:
        """Validate candidate identity, artifact coverage, and frozen mappings."""

        if not isinstance(self.camera, TargetViewResolvedCamera):
            raise TypeError("camera must be TargetViewResolvedCamera")
        if not isinstance(self.precheck, TargetViewCandidatePrecheck):
            raise TypeError("precheck must be TargetViewCandidatePrecheck")
        if self.precheck.candidate_id != self.camera.candidate_id:
            raise ValueError("precheck and camera candidate IDs must match")
        for item in self.object_visibility:
            if not isinstance(item, TargetViewObjectVisibility):
                raise TypeError("object_visibility contains an invalid value")
            if item.candidate_id != self.camera.candidate_id:
                raise ValueError("object visibility must match candidate ID")
        artifact_map = dict(self.artifacts)
        missing = sorted(_REQUIRED_CANDIDATE_ARTIFACTS - artifact_map.keys())
        if missing:
            raise ValueError(f"candidate artifacts are missing: {missing}")
        if not all(isinstance(item, ArtifactRef) for item in artifact_map.values()):
            raise TypeError("candidate artifacts must contain ArtifactRef values")
        object.__setattr__(self, "artifacts", MappingProxyType(artifact_map))

    @property
    def candidate_id(self) -> str:
        """Return the stable candidate identity."""

        return self.camera.candidate_id

    def to_dict(self) -> dict[str, object]:
        """Return a portable candidate summary for the outer state machine."""

        return {
            "candidate_id": self.candidate_id,
            "status": (
                "precheck_passed"
                if self.precheck.status == "passed"
                else "precheck_failed"
            ),
            "requested_camera": self.camera.to_dict(),
            "precheck": self.precheck.to_dict(),
            "object_visibility": [item.to_dict() for item in self.object_visibility],
            "artifacts": {
                name: artifact.to_dict()
                for name, artifact in sorted(self.artifacts.items())
            },
        }


@dataclass(frozen=True)
class TargetViewCandidatePreparer:
    """Build one candidate from a pose without mutating frozen scene evidence."""

    artifact_store: LocalArtifactStore
    candidate_config: TargetViewCandidateConfig = field(
        default_factory=TargetViewCandidateConfig
    )
    name: str = "target_view_candidate_preparer"
    version: str = "v5"

    def __post_init__(self) -> None:
        """Validate artifact and algorithm configuration ownership."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.candidate_config, TargetViewCandidateConfig):
            raise TypeError("candidate_config must be TargetViewCandidateConfig")
        for value, name in ((self.name, "name"), (self.version, "version")):
            validate_path_segment(value, name)

    def build_config(self) -> dict[str, object]:
        """Return complete credential-free candidate preparation identity."""

        return {
            "name": self.name,
            "version": self.version,
            "candidate": self.candidate_config.to_dict(),
            "artifact_store": self.artifact_store.to_dict(),
            "execution_order": [
                "resolve_camera",
                "prepare_raw_candidate_points",
                "render_rgb_and_depth_guides",
                "clean_rgb_guide",
                "evaluate_object_anchor_visibility",
                "render_visible_object_markers",
                "strict_blank_precheck_on_cleaned_guide",
                "persist_candidate_manifest",
            ],
            "final_verifier_claim": False,
        }

    def prepare(
        self,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        action: SelectTargetViewCameraPose,
        *,
        candidate_id: str,
    ) -> PreparedTargetViewCandidate:
        """Render and persist one candidate from the immutable frozen scene."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        if not isinstance(scene, FrozenTargetViewScene):
            raise TypeError("scene must be FrozenTargetViewScene")
        validate_path_segment(candidate_id, "candidate_id")
        camera = resolve_target_view_camera(
            action,
            scene.evidence,
            candidate_id=candidate_id,
            config=self.candidate_config,
        )
        point_cloud = prepare_target_view_candidate_point_cloud(
            scene.reconstruction,
            config=self.candidate_config,
        )
        guides = render_target_view_guides(
            point_cloud,
            camera,
            scene_scale=scene.evidence.coordinate_frame.scene_scale,
            config=self.candidate_config,
        )
        cleanup = clean_target_view_lab_outliers(
            guides.rgb_image,
            config=self.candidate_config.lab_cleanup,
            mask_dilation_radius=self.candidate_config.point_radius,
            white_threshold=self.candidate_config.white_threshold,
        )
        object_visibility = build_target_view_object_visibility(
            scene.evidence,
            guides,
            config=self.candidate_config,
        )
        annotated_guide = render_target_view_object_markers(
            cleanup.image,
            object_visibility,
        )
        precheck = precheck_target_view_guide(
            cleanup.image,
            camera,
            config=self.candidate_config,
        )
        artifacts = self._persist_candidate(
            record=record,
            scene=scene,
            camera=camera,
            guides=guides,
            cleanup_image=cleanup.image,
            cleanup_mask=cleanup.outlier_mask,
            cleanup_diagnostics=cleanup.to_diagnostics(),
            annotated_guide=annotated_guide,
            object_visibility=object_visibility,
            precheck=precheck,
        )
        return PreparedTargetViewCandidate(
            camera=camera,
            precheck=precheck,
            object_visibility=object_visibility,
            artifacts=artifacts,
        )

    def _persist_candidate(
        self,
        *,
        record: ProcessedRecord,
        scene: FrozenTargetViewScene,
        camera: TargetViewResolvedCamera,
        guides: RenderedTargetViewGuides,
        cleanup_image: Image.Image,
        cleanup_mask: Image.Image,
        cleanup_diagnostics: Mapping[str, object],
        annotated_guide: Image.Image,
        object_visibility: tuple[TargetViewObjectVisibility, ...],
        precheck: TargetViewCandidatePrecheck,
    ) -> Mapping[str, ArtifactRef]:
        """Persist candidate images and one sidecar manifest with frozen lineage."""

        if not isinstance(guides, RenderedTargetViewGuides):
            raise TypeError("guides must be RenderedTargetViewGuides")
        for image, name in (
            (cleanup_image, "cleanup_image"),
            (cleanup_mask, "cleanup_mask"),
            (annotated_guide, "annotated_guide"),
        ):
            if not isinstance(image, Image.Image):
                raise TypeError(f"{name} must be a PIL image")
        scope = self.artifact_store.scoped(record.id)
        metadata = {
            "component": self.name,
            "version": self.version,
            "record_id": record.record_id,
            "candidate_id": camera.candidate_id,
            "reconstruction_id": camera.reconstruction_id,
            "coordinate_frame_id": camera.coordinate_frame_id,
        }
        artifacts: dict[str, ArtifactRef] = {
            "resolved_camera": scope.put_json(
                f"{camera.candidate_id}-resolved-camera",
                camera.to_dict(),
                artifact_type=(
                    "application/vnd.unified-spatial-reasoning.target-camera+json"
                ),
                metadata=metadata,
            ),
            "depth_guide": _put_png(
                scope,
                f"{camera.candidate_id}-depth-guide",
                guides.depth_image,
                metadata,
            ),
            "point_guide_raw": _put_png(
                scope,
                f"{camera.candidate_id}-point-guide-raw",
                guides.rgb_image,
                metadata,
            ),
            "point_guide_cleaned": _put_png(
                scope,
                f"{camera.candidate_id}-point-guide-cleaned",
                cleanup_image,
                metadata,
            ),
            "point_guide": _put_png(
                scope,
                f"{camera.candidate_id}-point-guide",
                annotated_guide,
                metadata,
            ),
            "lab_cleanup_mask": _put_png(
                scope,
                f"{camera.candidate_id}-lab-cleanup-mask",
                cleanup_mask,
                metadata,
            ),
            "object_visibility": scope.put_json(
                f"{camera.candidate_id}-object-visibility",
                {
                    "schema_version": "target_view/object_visibility/v2",
                    "candidate_id": camera.candidate_id,
                    "claim": "anchor_neighborhood_visibility_only",
                    "objects": [item.to_dict() for item in object_visibility],
                },
                artifact_type=(
                    "application/vnd.unified-spatial-reasoning."
                    "target-object-visibility+json"
                ),
                metadata=metadata,
            ),
        }
        manifest_payload = {
            "schema_version": "target_view/candidate/v4",
            "candidate_id": camera.candidate_id,
            "status": (
                "precheck_passed" if precheck.status == "passed" else "precheck_failed"
            ),
            "dependencies": {
                "reconstruction": scene.evidence.reconstruction_artifact.to_dict(),
                "coordinate_frame": (
                    scene.evidence.coordinate_frame_artifact.to_dict()
                ),
                "source_image_ids": list(scene.evidence.source_image_ids),
                "accepted_bev_helper_ids": list(scene.evidence.accepted_bev_helper_ids),
            },
            "resolved_camera": camera.to_dict(),
            "rendering": guides.to_diagnostics(),
            "lab_cleanup": cleanup_diagnostics,
            "object_visibility": [item.to_dict() for item in object_visibility],
            "precheck": precheck.to_dict(),
            "artifacts": {
                name: artifact.to_dict() for name, artifact in sorted(artifacts.items())
            },
        }
        artifacts["candidate_manifest"] = scope.put_json(
            f"{camera.candidate_id}-manifest",
            manifest_payload,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning.target-candidate+json"
            ),
            metadata=metadata,
        )
        return artifacts


def _put_png(
    scope: ScopedArtifactStore,
    artifact_name: str,
    image: Image.Image,
    metadata: Mapping[str, object],
) -> ArtifactRef:
    """Persist one validated PIL image as a PNG artifact."""

    if not isinstance(image, Image.Image):
        raise TypeError("candidate artifact image must be a PIL image")
    return scope.put_pil_image(
        artifact_name,
        image,
        image_format="PNG",
        artifact_type="image/png",
        suffix=".png",
        metadata=metadata,
    )
