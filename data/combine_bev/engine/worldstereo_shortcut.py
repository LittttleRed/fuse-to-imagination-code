"""WorldStereo shortcut and deterministic routing for two-view BEV fusion."""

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

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.engine.generation_policy import (
    CONTENT_VERIFICATION_REQUIRED,
    DIRECT_ACCEPT,
    SEEDREAM_GENERATION_ROUTE,
    WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE,
    attach_generation_acceptance_policy,
)
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.vggt_utils import as_numpy_array
from data.combine_bev.engine.worldstereo_camera import (
    WorldStereoBevShortcutConfig,
    build_information_weighted_bev_camera,
    homogeneous_extrinsics,
    is_worldstereo_angle_eligible,
    source_forward_angle_degrees,
    worldstereo_camera_payload,
)
from data.pipeline.record import ProcessedRecord
from data.target_view.contracts.config import TARGET_VIEW_IMAGE_SIZE
from data.target_view.engine.qwen_postprocess import (
    QwenTargetViewPostprocessResult,
)
from data.target_view.engine.source_support import source_observable_mask
from data.target_view.engine.worldstereo_scene import prepare_vggt_scene
from data.target_view.prompts.builders import (
    TARGET_VIEW_GENERATION_PROMPT_VERSION,
    target_view_generation_template_text,
)
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore, ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.component import component_identity
from data.utils.json import normalize_json
from provider.worldstereo import WorldStereoRenderResult


class BevImageGeneratorLike(Protocol):
    """Generation surface shared by the routed WorldStereo and Seedream paths."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable component configuration."""

    def preflight(self) -> None:
        """Validate external dependencies without loading model weights."""

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts | None,
        attempt_index: int,
    ) -> ArtifactRef:
        """Generate one helper image."""


class WorldStereoBevRenderer(Protocol):
    """Narrow WorldStereo surface consumed by Combine-BEV."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable renderer configuration."""

    def preflight(self) -> None:
        """Validate the worker runtime without loading weights."""

    async def render_async(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Generate one camera trajectory."""


class WorldStereoBevPostprocessor(Protocol):
    """Narrow Qwen image-completion surface reused from target-view."""

    name: str
    version: str

    def build_config(self) -> Mapping[str, object]:
        """Return portable postprocessor configuration."""

    def preflight(self) -> None:
        """Validate the Qwen worker runtime."""

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_prefix: str,
        source: Image.Image,
        synthesis_mask: np.ndarray,
        metadata: Mapping[str, object],
        force_completion: bool = False,
    ) -> QwenTargetViewPostprocessResult:
        """Complete unsupported pixels while preserving the tested mask policy."""


@dataclass(frozen=True)
class WorldStereoBevImageGenerator:
    """Generate one two-view fusion through WorldStereo and Qwen completion."""

    artifact_store: LocalArtifactStore
    renderer: WorldStereoBevRenderer
    postprocessor: WorldStereoBevPostprocessor
    reconstruction_cache: AttemptReconstructionCache
    config: WorldStereoBevShortcutConfig = field(
        default_factory=WorldStereoBevShortcutConfig
    )
    base_seed: int = 1024
    name: str = "worldstereo_bev_image_generator"
    version: str = "v3"

    def __post_init__(self) -> None:
        """Validate injected providers and the deterministic seed."""

        if not isinstance(self.artifact_store, LocalArtifactStore):
            raise TypeError("artifact_store must be LocalArtifactStore")
        if not isinstance(self.reconstruction_cache, AttemptReconstructionCache):
            raise TypeError("reconstruction_cache must be AttemptReconstructionCache")
        if not isinstance(self.config, WorldStereoBevShortcutConfig):
            raise TypeError("config must be WorldStereoBevShortcutConfig")
        component_identity(self.renderer, label="renderer")
        component_identity(self.postprocessor, label="postprocessor")
        if type(self.base_seed) is not int or self.base_seed < 0:
            raise ValueError("base_seed must be a nonnegative integer")

    def build_config(self) -> dict[str, object]:
        """Return the complete local shortcut identity."""

        prompt = target_view_generation_template_text()
        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "renderer": component_identity(self.renderer),
            "postprocessor": component_identity(self.postprocessor),
            "reconstruction_cache": self.reconstruction_cache.to_dict(),
            "prompt": {
                "version": TARGET_VIEW_GENERATION_PROMPT_VERSION,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "answer_visible": False,
            },
            "qwen_completion": "forced_for_every_worldstereo_shortcut",
            "base_seed": self.base_seed,
            "artifact_store": self.artifact_store.to_dict(),
        }

    def preflight(self) -> None:
        """Validate WorldStereo and Qwen runtimes without loading weights."""

        self.renderer.preflight()
        self.postprocessor.preflight()

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts | None,
        attempt_index: int,
    ) -> ArtifactRef:
        """Render and complete the approved two-view intermediate camera."""

        del estimated_evidence, context, guide_artifacts
        _validate_two_source_selection(manifest, selected_image_ids)
        cached = self.reconstruction_cache.peek(
            record_id=record.record_id,
            attempt_index=attempt_index,
        )
        if cached.ordered_image_ids != selected_image_ids:
            raise RuntimeError(
                "WorldStereo shortcut requires the cached source order to match "
                "the selected two-image order"
            )
        reconstruction = cached.reconstruction
        camera, camera_diagnostics = await run_cpu_bound(
            build_information_weighted_bev_camera,
            reconstruction,
            config=self.config,
            task_name="combine_bev.prepare_worldstereo_camera",
        )
        source_angle = float(camera_diagnostics["source_forward_angle_degrees"])
        if not is_worldstereo_angle_eligible(
            source_angle,
            threshold_degrees=self.config.source_angle_threshold_degrees,
        ):
            raise ValueError(
                "WorldStereo shortcut received an ineligible source-camera angle"
            )

        prompt = target_view_generation_template_text()
        seed = _attempt_seed(self.base_seed, record.record_id, attempt_index)
        artifact_id = f"fusion-{attempt_index:04d}"
        artifact_prefix = f"{artifact_id}-worldstereo-midpoint"
        scope = self.artifact_store.scoped(record.id)
        metadata = {
            "provider": self.name,
            "version": self.version,
            "attempt_index": attempt_index,
            "selected_image_ids": list(selected_image_ids),
            "generation_route": WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE,
            "source_forward_angle_degrees": source_angle,
            "source_angle_threshold_degrees": (
                self.config.source_angle_threshold_degrees
            ),
            "source_angle_comparison": "strictly_less_than",
            "max_horizontal_fov_degrees": self.config.max_horizontal_fov_degrees,
            "effective_horizontal_fov_degrees": camera.horizontal_fov_degrees,
        }

        with tempfile.TemporaryDirectory(prefix="combine-bev-worldstereo-") as root:
            temporary_root = Path(root)
            reconstruction_root = temporary_root / "reconstruction"
            camera_path = temporary_root / "resolved-camera.json"
            scene_path = temporary_root / "scene"
            await run_cpu_bound(
                _persist_reconstruction_bundle,
                reconstruction_root,
                reconstruction,
                selected_image_ids,
                task_name="combine_bev.persist_ephemeral_worldstereo_bundle",
            )
            await run_io_bound(
                _write_json,
                camera_path,
                worldstereo_camera_payload(
                    camera,
                    image_size=self.config.render_size,
                ),
                task_name="combine_bev.write_ephemeral_worldstereo_camera",
            )
            adapter_manifest = await run_cpu_bound(
                prepare_vggt_scene,
                reconstruction_dir=reconstruction_root,
                resolved_camera_path=camera_path,
                output_scene=scene_path,
                prompt=prompt,
                reference_indices=(0, 1),
                include_bev_helpers=False,
                confidence_percentile=self.config.confidence_percentile,
                max_points=self.config.max_scene_points,
                trajectory_frames=self.config.trajectory_frames,
                render_size=self.config.render_size,
                point_radius=self.config.point_radius,
                near_cone_half_angle_degrees=(self.config.near_cone_half_angle_degrees),
                near_cone_scene_scale_ratio=(self.config.near_cone_scene_scale_ratio),
                task_name="combine_bev.prepare_worldstereo_scene",
            )
            generated = await self.renderer.render_async(
                scene_path=scene_path,
                output_path=temporary_root / "output",
                seed=seed,
            )
            aligned_frame = await run_cpu_bound(
                _validate_worldstereo_frame,
                generated.final_frame,
                output_size=TARGET_VIEW_IMAGE_SIZE,
                task_name="combine_bev.validate_worldstereo_frame",
            )
            trajectory_path = scene_path / "target_view" / "traj0"
            synthesis_mask = await run_cpu_bound(
                _load_synthesis_mask,
                trajectory_path / "render_mask_last_frame.png",
                aligned_frame.size,
                task_name="combine_bev.prepare_worldstereo_qwen_mask",
            )
            video_artifact = await run_io_bound(
                _persist_worldstereo_video,
                scope,
                artifact_prefix=artifact_prefix,
                generated=generated,
                metadata=metadata,
                task_name="combine_bev.persist_worldstereo_video",
            )
            qwen_result = await self.postprocessor.process(
                scope,
                artifact_prefix=artifact_prefix,
                source=aligned_frame,
                synthesis_mask=synthesis_mask,
                metadata={
                    **metadata,
                    "seed": seed,
                    "worldstereo_video": video_artifact.to_dict(),
                    "camera": camera_diagnostics,
                    "scene_adapter": adapter_manifest,
                },
                force_completion=True,
            )
        return qwen_result.materialized_image


@dataclass(frozen=True)
class RoutedBevImageGenerator:
    """Route eligible two-source-image records to WorldStereo, else Seedream."""

    seedream_generator: BevImageGeneratorLike
    worldstereo_generator: WorldStereoBevImageGenerator
    reconstruction_cache: AttemptReconstructionCache
    config: WorldStereoBevShortcutConfig = field(
        default_factory=WorldStereoBevShortcutConfig
    )
    worldstereo_fallback: bool = True
    name: str = "routed_bev_image_generator"
    version: str = "v2"

    def __post_init__(self) -> None:
        """Validate the optional WorldStereo fusion route."""

        if type(self.worldstereo_fallback) is not bool:
            raise TypeError("worldstereo_fallback must be a boolean")

    @property
    def postprocessor(self) -> object:
        """Expose the existing Seedream postprocessor for compatibility."""

        return getattr(self.seedream_generator, "postprocessor", None)

    def build_config(self) -> dict[str, object]:
        """Return deterministic route and provider identities."""

        return {
            "name": self.name,
            "version": self.version,
            "routing": {
                **self.config.to_dict(),
                "worldstereo_fallback": self.worldstereo_fallback,
            },
            "acceptance_policy": {
                SEEDREAM_GENERATION_ROUTE: CONTENT_VERIFICATION_REQUIRED,
                WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE: DIRECT_ACCEPT,
            },
            "seedream": component_identity(self.seedream_generator),
            "worldstereo": component_identity(self.worldstereo_generator),
            "reconstruction_cache": self.reconstruction_cache.to_dict(),
        }

    def preflight(self) -> None:
        """Validate only the generation routes enabled for this transform."""

        self.seedream_generator.preflight()
        if self.worldstereo_fallback:
            self.worldstereo_generator.preflight()

    def requires_geometry_guide(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        selected_image_ids: tuple[str, ...],
        attempt_index: int,
    ) -> bool:
        """Skip guide rendering only for the eligible WorldStereo shortcut."""

        return not self._use_worldstereo(
            record,
            manifest,
            selected_image_ids,
            attempt_index=attempt_index,
        )

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts | None,
        attempt_index: int,
    ) -> ArtifactRef:
        """Select the local shortcut only for eligible original two-view records."""

        if self._use_worldstereo(
            record,
            manifest,
            selected_image_ids,
            attempt_index=attempt_index,
        ):
            artifact = await self.worldstereo_generator.generate(
                record,
                manifest,
                estimated_evidence,
                context,
                selected_image_ids,
                guide_artifacts,
                attempt_index,
            )
            return attach_generation_acceptance_policy(
                artifact,
                route=WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE,
                policy=DIRECT_ACCEPT,
            )
        if guide_artifacts is None:
            raise RuntimeError("Seedream route requires rendered geometry guidance")
        artifact = await self.seedream_generator.generate(
            record,
            manifest,
            estimated_evidence,
            context,
            selected_image_ids,
            guide_artifacts,
            attempt_index,
        )
        return attach_generation_acceptance_policy(
            artifact,
            route=SEEDREAM_GENERATION_ROUTE,
            policy=CONTENT_VERIFICATION_REQUIRED,
        )

    def _use_worldstereo(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        selected_image_ids: tuple[str, ...],
        *,
        attempt_index: int,
    ) -> bool:
        """Return whether the strict two-view route predicate is satisfied."""

        if not self.worldstereo_fallback:
            return False
        source_ids = tuple(image.image_id for image in manifest.images)
        if len(source_ids) != 2 or selected_image_ids != source_ids:
            return False
        cached = self.reconstruction_cache.peek(
            record_id=record.record_id,
            attempt_index=attempt_index,
        )
        if cached.ordered_image_ids != source_ids:
            return False
        angle = source_forward_angle_degrees(
            getattr(cached.reconstruction, "extrinsic")
        )
        return is_worldstereo_angle_eligible(
            angle,
            threshold_degrees=self.config.source_angle_threshold_degrees,
        )


def _validate_two_source_selection(
    manifest: CombineBevManifest,
    selected_image_ids: tuple[str, ...],
) -> None:
    """Require the exact original image order for the WorldStereo route."""

    source_ids = tuple(image.image_id for image in manifest.images)
    if len(source_ids) != 2 or selected_image_ids != source_ids:
        raise ValueError(
            "WorldStereo BEV shortcut requires exactly two original source images"
        )


def _persist_reconstruction_bundle(
    root: Path,
    reconstruction: object,
    image_ids: tuple[str, str],
) -> None:
    """Write the transient reconstruction contract consumed by WorldStereo."""

    root.mkdir(parents=True, exist_ok=True)
    arrays = {
        "world_points": as_numpy_array(getattr(reconstruction, "world_points")),
        "world_points_conf": as_numpy_array(
            getattr(reconstruction, "world_points_conf")
        ),
        "extrinsic": homogeneous_extrinsics(getattr(reconstruction, "extrinsic")),
        "intrinsic": as_numpy_array(getattr(reconstruction, "intrinsic")),
        "image_tensor": as_numpy_array(getattr(reconstruction, "image_tensor")),
        "depth": as_numpy_array(getattr(reconstruction, "depth")),
        "depth_conf": as_numpy_array(getattr(reconstruction, "depth_conf")),
    }
    for name, array in arrays.items():
        if array.shape[0] != 2:
            raise ValueError(f"{name} must contain exactly two source views")
    files: dict[str, object] = {}
    for name, array in arrays.items():
        path = root / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        files[name] = {"path": path.name}
    transform_info = normalize_json(getattr(reconstruction, "transform_info"))
    transform_path = root / "transform-info.json"
    _write_json(transform_path, transform_info)
    files["transform_info"] = {"path": transform_path.name}
    _write_json(
        root / "manifest.json",
        {
            "schema_version": "combine_bev/worldstereo_reconstruction/v1",
            "image_order": list(image_ids),
            "pointcloud_source_policy": "both_original_source_views",
            "pointcloud_view_indices": [0, 1],
            "inputs": [
                {"kind": "source", "image_id": image_id} for image_id in image_ids
            ],
            "files": files,
        },
    )


def _write_json(path: Path, payload: object) -> None:
    """Write one temporary JSON document."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(normalize_json(payload), ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_worldstereo_frame(
    frame: Image.Image,
    *,
    output_size: tuple[int, int],
) -> Image.Image:
    """Validate the actual worker frame against canonical helper geometry."""

    if not isinstance(frame, Image.Image):
        raise TypeError("frame must be a PIL image")
    frame_rgb = frame.convert("RGB")
    if frame_rgb.size != output_size:
        raise ValueError(
            "WorldStereo must render directly at the canonical helper size: "
            f"expected {output_size[0]}x{output_size[1]}, "
            f"got {frame_rgb.width}x{frame_rgb.height}"
        )
    return frame_rgb.copy()


def _load_synthesis_mask(
    render_mask_path: Path,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Load WorldStereo's trajectory mask as the Qwen editable region."""

    with Image.open(render_mask_path) as opened:
        render_mask = opened.convert("RGB").copy()
    return np.logical_not(source_observable_mask(render_mask, output_size=output_size))


def _persist_worldstereo_video(
    scope: ScopedArtifactStore,
    *,
    artifact_prefix: str,
    generated: WorldStereoRenderResult,
    metadata: Mapping[str, object],
) -> ArtifactRef:
    """Persist the WorldStereo video retained for human review."""

    return scope.put_bytes(
        f"{artifact_prefix}-video",
        generated.generated_video_path.read_bytes(),
        artifact_type="video/mp4",
        suffix=".mp4",
        metadata={
            **dict(metadata),
            **dict(generated.diagnostics),
            "artifact_role": "human_review_worldstereo_video",
        },
    )


def _attempt_seed(base_seed: int, record_id: str, attempt_index: int) -> int:
    """Derive one order-independent WorldStereo seed."""

    digest = hashlib.sha256(
        f"{record_id}\0combine_bev\0{attempt_index}".encode("utf-8")
    ).digest()
    return (base_seed + int.from_bytes(digest[:8], "big")) % (2**31)
