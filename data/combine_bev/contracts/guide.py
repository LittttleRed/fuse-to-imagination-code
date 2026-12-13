"""Portable artifact bundle produced by Combine-BEV geometry guidance."""

from __future__ import annotations

from dataclasses import dataclass

from data.utils.artifacts import ArtifactRef


@dataclass(frozen=True)
class GeometryGuideArtifacts:
    """Persisted annotated and clean guides plus key-object evidence."""

    geometry_guide: ArtifactRef
    unannotated_geometry_guide: ArtifactRef
    annotated_selected_images: tuple[ArtifactRef, ...]
    key_object_markers: ArtifactRef

    def __post_init__(self) -> None:
        """Require one annotated artifact for every multi-image selection."""

        if len(self.annotated_selected_images) < 2:
            raise ValueError(
                "geometry guide artifacts require at least two annotated images"
            )
        annotated_ids = [
            artifact.artifact_id for artifact in self.annotated_selected_images
        ]
        if len(annotated_ids) != len(set(annotated_ids)):
            raise ValueError("annotated selected image artifact ids must be unique")
        artifact_ids = [
            self.geometry_guide.artifact_id,
            self.unannotated_geometry_guide.artifact_id,
            *annotated_ids,
            self.key_object_markers.artifact_id,
        ]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("geometry guide artifact bundle ids must be unique")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "geometry_guide": self.geometry_guide.to_dict(),
            "unannotated_geometry_guide": (
                self.unannotated_geometry_guide.to_dict()
            ),
            "annotated_selected_images": [
                artifact.to_dict() for artifact in self.annotated_selected_images
            ],
            "key_object_markers": self.key_object_markers.to_dict(),
        }
