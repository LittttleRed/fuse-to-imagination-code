"""Local WorldStereo generation for one prechecked target-view candidate."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.config import (
    TARGET_VIEW_IMAGE_SIZE,
    TargetViewCandidateConfig,
    TargetViewGenerationConfig,
)
from data.target_view.contracts.generation import TargetViewGenerationResult
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.qwen_postprocess import (
    QwenTargetViewPostprocessResult,
)
from data.target_view.engine.source_support import (
    persist_target_view_source_support,
    source_observable_mask,
)
from data.target_view.engine.worldstereo_scene import prepare_vggt_scene
from data.target_view.prompts.builders import (
    TARGET_VIEW_GENERATION_PROMPT_VERSION,
    build_target_view_generation_prompt,
    target_view_generation_template_text,
)
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.path import validate_path_segment
from provider.worldstereo import WorldStereoRenderResult


class TargetViewWorldStereoRenderer(Protocol):
    """Narrow local-video generation surface owned by this transform."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable renderer identity."""

    async def render_async(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Generate one target trajectory from a prepared scene."""


class TargetViewQwenPostprocessor(Protocol):
    """Narrow white-region postprocessing surface owned by this transform."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable postprocessor identity."""

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_prefix: str,
        source: Image.Image,
        synthesis_mask: np.ndarray,
        metadata: Mapping[str, object],
    ) -> QwenTargetViewPostprocessResult:
        """Edit unsupported pixels and preserve known pixels exactly."""


@dataclass(frozen=True)
class WorldStereoTargetViewGenerator:
    """Prepare VGGT conditions and persist one WorldStereo target-view video."""

    artifact_store: LocalArtifactStore
    renderer: TargetViewWorldStereoRenderer
    postprocessor: TargetViewQwenPostprocessor
    candidate_config: TargetViewCandidateConfig = field(
        default_factory=TargetViewCandidateConfig
    )
    config: TargetViewGenerationConfig = field(
        default_factory=TargetViewGenerationConfig
    )
    base_seed: int = 1024
    name: str = "worldstereo_target_view_generator"
    version: str = "v7"

    def __post_init__(self) -> None:
        """Validate provider ownership and deterministic scene configuration."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        component_identity(self.renderer, label="renderer")
        component_identity(self.postprocessor, label="postprocessor")
        if not isinstance(self.candidate_config, TargetViewCandidateConfig):
            raise TypeError("candidate_config must be TargetViewCandidateConfig")
        if not isinstance(self.config, TargetViewGenerationConfig):
            raise TypeError("config must be TargetViewGenerationConfig")
        if type(self.base_seed) is not int or self.base_seed < 0:
            raise ValueError("base_seed must be a nonnegative integer")
        validate_path_segment(self.name, "name")
        validate_path_segment(self.version, "version")

    def build_config(self) -> dict[str, object]:
        """Return complete scene-adapter, prompt, and renderer identity."""

        template = target_view_generation_template_text()
        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "candidate_geometry": {
                "point_radius": self.candidate_config.point_radius,
                "near_camera_cone_enabled": (
                    self.candidate_config.near_camera_cone_enabled
                ),
                "near_camera_cone_half_angle_degrees": (
                    self.candidate_config.near_camera_cone_half_angle_degrees
                ),
                "near_camera_cone_depth_ratio": (
                    self.candidate_config.near_camera_cone_depth_ratio
                ),
            },
            "input_policy": (
                "reference_video_then_camera_trajectory_then_trajectory_render_"
                "then_mask"
            ),
            "renderer": component_identity(self.renderer),
            "postprocessor": component_identity(self.postprocessor),
            "prompt": {
                "version": TARGET_VIEW_GENERATION_PROMPT_VERSION,
                "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
                "answer_visible": False,
            },
            "base_seed": self.base_seed,
            "artifact_store": self.artifact_store.to_dict(),
        }

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        *,
        attempt_index: int,
    ) -> TargetViewGenerationResult:
        """Run one attempt and persist only durable training and review assets."""

        self._validate_request(
            record,
            manifest,
            scene,
            candidate,
            attempt_index=attempt_index,
        )
        prompt = build_target_view_generation_prompt(manifest, candidate.camera)
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        seed = _attempt_seed(
            self.base_seed,
            record.id,
            candidate.candidate_id,
            attempt_index,
        )
        scope = self.artifact_store.scoped(record.id)
        artifact_prefix = f"{candidate.candidate_id}-generation-{attempt_index:02d}"
        reconstruction_artifact = (
            getattr(
                scene,
                "reconstruction_bundle_artifact",
                None,
            )
            or scene.evidence.reconstruction_artifact
        )
        reconstruction_manifest = self.artifact_store.path_for(reconstruction_artifact)
        resolved_camera = self.artifact_store.path_for(
            candidate.artifacts["resolved_camera"]
        )
        with tempfile.TemporaryDirectory(prefix="target-view-worldstereo-") as root:
            temporary_root = Path(root)
            scene_path = temporary_root / "scene"
            adapter_manifest = await run_cpu_bound(
                prepare_vggt_scene,
                reconstruction_dir=reconstruction_manifest.parent,
                resolved_camera_path=resolved_camera,
                output_scene=scene_path,
                prompt=prompt,
                include_bev_helpers=self.config.include_bev_helpers,
                confidence_percentile=(self.config.point_confidence_percentile),
                max_points=self.config.max_scene_points,
                trajectory_frames=self.config.trajectory_frames,
                render_size=(
                    self.config.render_width,
                    self.config.render_height,
                ),
                point_radius=self.candidate_config.point_radius,
                near_cone_half_angle_degrees=(
                    self.candidate_config.near_camera_cone_half_angle_degrees
                ),
                near_cone_scene_scale_ratio=(
                    self.candidate_config.near_camera_cone_depth_ratio
                    if self.candidate_config.near_camera_cone_enabled
                    else 0.0
                ),
                task_name="target_view.prepare_worldstereo_scene",
            )
            generated = await self.renderer.render_async(
                scene_path=scene_path,
                output_path=temporary_root / "output",
                seed=seed,
            )
            aligned_frame = await run_cpu_bound(
                _validate_worldstereo_frame,
                generated.final_frame,
                native_size=(self.config.render_width, self.config.render_height),
                output_size=TARGET_VIEW_IMAGE_SIZE,
                task_name="target_view.validate_worldstereo_frame",
            )
            worldstereo_video_artifact = await run_io_bound(
                _persist_worldstereo_video,
                scope,
                artifact_prefix=artifact_prefix,
                generated=generated,
                metadata=_artifact_metadata(
                    candidate.candidate_id,
                    attempt_index,
                    self.name,
                    self.version,
                ),
                task_name="target_view.persist_worldstereo_video",
            )
            trajectory_path = scene_path / "target_view" / "traj0"
            synthesis_mask = await run_cpu_bound(
                _load_synthesis_mask,
                trajectory_path / "render_mask_last_frame.png",
                aligned_frame.size,
                task_name="target_view.prepare_qwen_mask",
            )
            source_support = await run_cpu_bound(
                persist_target_view_source_support,
                scope,
                artifact_prefix=artifact_prefix,
                generated_frame=aligned_frame,
                observable_mask=np.logical_not(synthesis_mask),
                metadata=_artifact_metadata(
                    candidate.candidate_id,
                    attempt_index,
                    self.name,
                    self.version,
                ),
                task_name="target_view.persist_source_support",
            )
            qwen_postprocess = await self.postprocessor.process(
                scope,
                artifact_prefix=artifact_prefix,
                source=aligned_frame,
                synthesis_mask=synthesis_mask,
                metadata=_artifact_metadata(
                    candidate.candidate_id,
                    attempt_index,
                    self.name,
                    self.version,
                ),
            )
            worldstereo_provenance = await run_cpu_bound(
                _worldstereo_provenance,
                generated,
                task_name="target_view.collect_worldstereo_provenance",
            )

        provider_identity = {
            "worldstereo": component_identity(self.renderer),
            "qwen_postprocess": component_identity(self.postprocessor),
            "generator": {"name": self.name, "version": self.version},
        }
        generation_manifest = {
            "schema_version": "target_view/generation/v10",
            "status": "complete",
            "candidate_id": candidate.candidate_id,
            "attempt_index": attempt_index,
            "requested_camera": candidate.camera.to_dict(),
            "seed": seed,
            "answer_visible_to_generator": False,
            "input_policy": {
                "persistence": "ephemeral",
                "roles": [
                    "reference_video",
                    "camera_trajectory",
                    "trajectory_render",
                    "trajectory_mask",
                ],
            },
            "dependencies": {
                "reconstruction": scene.evidence.reconstruction_artifact.to_dict(),
                "resolved_camera": candidate.artifacts["resolved_camera"].to_dict(),
            },
            "scene_adapter": adapter_manifest,
            "prompt": {
                "version": TARGET_VIEW_GENERATION_PROMPT_VERSION,
                "sha256": prompt_sha256,
            },
            "provider": provider_identity,
            "worldstereo": worldstereo_provenance,
            "qwen_postprocess": qwen_postprocess.to_dict(),
            "source_support": source_support.to_dict(),
            "artifacts": {
                "generated_image": qwen_postprocess.materialized_image.to_dict(),
                "worldstereo_video": worldstereo_video_artifact.to_dict(),
                "qwen_generated_raw": (
                    qwen_postprocess.generated_raw.to_dict()
                    if qwen_postprocess.generated_raw is not None
                    else None
                ),
                "source_observable_mask": source_support.observable_mask.to_dict(),
                "source_support_field": source_support.support_field.to_dict(),
            },
            "registers_to_image_pool": False,
        }
        manifest_artifact = await run_io_bound(
            scope.put_json,
            f"{artifact_prefix}-manifest",
            generation_manifest,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning.target-generation+json"
            ),
            metadata=_artifact_metadata(
                candidate.candidate_id,
                attempt_index,
                self.name,
                self.version,
            ),
            task_name="target_view.persist_generation_manifest",
        )
        return TargetViewGenerationResult(
            candidate_id=candidate.candidate_id,
            attempt_index=attempt_index,
            requested_camera=candidate.camera,
            prompt_version=TARGET_VIEW_GENERATION_PROMPT_VERSION,
            prompt_sha256=prompt_sha256,
            provider_identity=provider_identity,
            generated_image=qwen_postprocess.materialized_image,
            worldstereo_video_artifact=worldstereo_video_artifact,
            qwen_generated_raw_artifact=qwen_postprocess.generated_raw,
            source_observable_mask_artifact=source_support.observable_mask,
            source_support_field_artifact=source_support.support_field,
            manifest_artifact=manifest_artifact,
        )

    def _validate_request(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        scene: FrozenTargetViewScene,
        candidate: PreparedTargetViewCandidate,
        *,
        attempt_index: int,
    ) -> None:
        """Reject invalid generation work before scene preparation or GPU use."""

        if not isinstance(record, ProcessedRecord):
            raise TypeError("record must be ProcessedRecord")
        if not isinstance(manifest, SpatialInterleaveManifest):
            raise TypeError("manifest must be SpatialInterleaveManifest")
        if not isinstance(scene, FrozenTargetViewScene):
            raise TypeError("scene must be FrozenTargetViewScene")
        if not isinstance(candidate, PreparedTargetViewCandidate):
            raise TypeError("candidate must be PreparedTargetViewCandidate")
        if candidate.precheck.status != "passed":
            raise ValueError("cannot generate from a candidate that failed precheck")
        if (
            type(attempt_index) is not int
            or not 1 <= attempt_index <= self.config.max_attempts
        ):
            raise ValueError("attempt_index exceeds the target-view generation budget")


def _load_synthesis_mask(
    render_mask_path: Path,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Load the trajectory mask and return the unchanged completion region."""

    with Image.open(render_mask_path) as opened_mask:
        render_mask = opened_mask.convert("RGB").copy()
    return np.logical_not(
        source_observable_mask(
            render_mask,
            output_size=output_size,
        )
    )


def _persist_worldstereo_video(
    scope: ScopedArtifactStore,
    *,
    artifact_prefix: str,
    generated: WorldStereoRenderResult,
    metadata: Mapping[str, object],
) -> ArtifactRef:
    """Persist the one WorldStereo artifact selected for human review."""

    return scope.put_bytes(
        f"{artifact_prefix}-worldstereo-video",
        generated.generated_video_path.read_bytes(),
        artifact_type="video/mp4",
        suffix=".mp4",
        metadata={
            **metadata,
            **dict(generated.diagnostics),
            "artifact_role": "human_review_worldstereo_video",
        },
    )


def _worldstereo_provenance(
    generated: WorldStereoRenderResult,
) -> dict[str, object]:
    """Collect small worker sidecars before its temporary directory is removed."""

    return {
        "diagnostics": dict(generated.diagnostics),
        "reference_selection": _load_json_value(generated.reference_selection_path),
        "reference_camera": _load_json_value(generated.reference_camera_path),
        "runtime": _load_json_value(generated.runtime_manifest_path),
    }


def _load_json_value(path: Path) -> object:
    """Load one worker JSON sidecar before its temporary directory is removed."""

    return json.loads(path.read_text(encoding="utf-8"))


def _validate_worldstereo_frame(
    frame: Image.Image,
    *,
    native_size: tuple[int, int],
    output_size: tuple[int, int],
) -> Image.Image:
    """Validate one native WorldStereo frame on the canonical output canvas."""

    if not isinstance(frame, Image.Image):
        raise TypeError("frame must be a PIL image")
    if native_size != output_size:
        raise ValueError(
            "WorldStereo must render directly at the canonical output size: "
            f"native {native_size[0]}x{native_size[1]}, "
            f"canonical {output_size[0]}x{output_size[1]}"
        )
    if frame.size != native_size:
        raise ValueError(
            "WorldStereo frame size does not match its configured native size: "
            f"expected {native_size[0]}x{native_size[1]}, "
            f"got {frame.width}x{frame.height}"
        )
    return frame.convert("RGB").copy()


def _attempt_seed(
    base_seed: int,
    record_id: str,
    candidate_id: str,
    attempt_index: int,
) -> int:
    """Derive an order-independent local seed for one candidate attempt."""

    digest = hashlib.sha256(
        f"{record_id}\0{candidate_id}\0{attempt_index}".encode("utf-8")
    ).digest()
    offset = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return (base_seed + offset) % (2**31)


def _artifact_metadata(
    candidate_id: str,
    attempt_index: int,
    component: str,
    version: str,
) -> dict[str, object]:
    """Return common local provenance metadata for one generation attempt."""

    return {
        "candidate_id": candidate_id,
        "attempt_index": attempt_index,
        "component": component,
        "version": version,
    }
