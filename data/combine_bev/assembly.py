"""Production assembly for Combine-BEV visual trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from data.combine_bev.engine.generator import SeedreamBevImageGenerator
from data.combine_bev.engine.guide import CombineBevGeometryGuideRenderer
from data.combine_bev.engine.hard_case_planner import OpenAIJsonHardCaseBevPlanner
from data.combine_bev.engine.key_object_lineage import (
    LineageCachingBevKeyObjectAnnotator,
)
from data.combine_bev.engine.loop import BevTrajectoryLoop, BevTrajectoryLoopConfig
from data.combine_bev.engine.plan_post_verifier import (
    FusionPlanPostVerifier,
    FusionPlanPostVerifierConfig,
)
from data.combine_bev.engine.planner import (
    OpenAIJsonBevKeyObjectAnnotator,
    OpenAIJsonBevPlanner,
    local_artifact_image_uri_resolver,
    local_artifact_uri_resolver,
)
from data.combine_bev.engine.qwen_postprocess import QwenBevFusionPostprocessor
from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache
from data.combine_bev.engine.source_lineage_guide import (
    SourceLineageGeometryGuideRenderer,
)
from data.combine_bev.engine.vggt import (
    CombineBevVGGTEvidenceProvider,
    VGGTEvidenceProviderConfig,
)
from data.combine_bev.engine.vggt_geometry_guide import (
    VGGTGeometryGuideBackend,
    VGGTGeometryGuideConfig,
)
from data.combine_bev.engine.worldstereo_camera import (
    WorldStereoBevShortcutConfig,
)
from data.combine_bev.engine.worldstereo_shortcut import (
    RoutedBevImageGenerator,
    WorldStereoBevImageGenerator,
)
from data.combine_bev.factory import CombineBevProviders
from data.combine_bev.verifiers.object_geometry import (
    ObjectGeometryVerifier,
    ObjectGeometryVerifierConfig,
)
from data.combine_bev.verifiers.fusion_copy import SeedreamFusionCopyVerifier
from data.combine_bev.verifiers.vggt_confidence import (
    VGGTConfidenceVerifier,
    VGGTConfidenceVerifierConfig,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.json import freeze_json
from data.target_view.engine.qwen_postprocess import QwenTargetViewPostprocessor
from provider.execution import (
    DeviceExecutionGate,
    execution_memory_reservation_gib,
    normalized_torch_device_key,
    subprocess_cuda_device_key,
)
from provider.qwen_image import QwenImageCompleter, QwenImageConfig
from provider.seedream import SeedreamConfig, load_seedream_config
from provider.vggt import VGGTConfig, VGGTReconstructor
from provider.vlm import (
    VLMConfig,
    load_annotation_vlm_config,
    load_hard_case_planner_vlm_config,
    load_planner_vlm_config,
    load_write_vlm_config,
)
from provider.worldstereo import WorldStereoConfig, WorldStereoRendererPool


@dataclass(frozen=True)
class CombineBevProviderConfig:
    """Runtime configuration for the default Combine-BEV provider bundle."""

    artifact_root: Path
    artifact_uri_prefix: str = "artifacts"
    artifact_metadata: Mapping[str, object] = field(default_factory=dict)
    vggt: VGGTConfig = field(default_factory=VGGTConfig)
    vggt_evidence: VGGTEvidenceProviderConfig = field(
        default_factory=VGGTEvidenceProviderConfig
    )
    geometry_guide: VGGTGeometryGuideConfig = field(
        default_factory=VGGTGeometryGuideConfig
    )
    vggt_confidence: VGGTConfidenceVerifierConfig = field(
        default_factory=VGGTConfidenceVerifierConfig
    )
    object_geometry: ObjectGeometryVerifierConfig = field(
        default_factory=ObjectGeometryVerifierConfig
    )
    fusion_plan_verifier: FusionPlanPostVerifierConfig = field(
        default_factory=FusionPlanPostVerifierConfig
    )
    loop: BevTrajectoryLoopConfig = field(default_factory=BevTrajectoryLoopConfig)
    planner_vlm: VLMConfig | None = None
    planner_temperature: float = 0.0
    hard_case_planner_vlm: VLMConfig | None = None
    hard_case_planner_temperature: float = 0.0
    annotation_vlm: VLMConfig | None = None
    annotation_vlm_temperature: float = 0.0
    write_vlm: VLMConfig | None = None
    write_vlm_temperature: float = 0.0
    seedream: SeedreamConfig | None = None
    qwen_image: QwenImageConfig = field(default_factory=QwenImageConfig)
    worldstereo: WorldStereoConfig = field(default_factory=WorldStereoConfig)
    worldstereo_shortcut: WorldStereoBevShortcutConfig = field(
        default_factory=WorldStereoBevShortcutConfig
    )
    worldstereo_fallback: bool = True

    def __post_init__(self) -> None:
        """Normalize artifact paths and metadata."""

        if not self.artifact_uri_prefix:
            raise ValueError("artifact_uri_prefix must not be empty")
        metadata = freeze_json(self.artifact_metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("artifact_metadata must be a JSON object")
        object.__setattr__(self, "artifact_root", Path(self.artifact_root))
        object.__setattr__(self, "artifact_metadata", metadata)
        if not isinstance(self.qwen_image, QwenImageConfig):
            raise TypeError("qwen_image must be QwenImageConfig")
        if not isinstance(self.worldstereo, WorldStereoConfig):
            raise TypeError("worldstereo must be WorldStereoConfig")
        if not isinstance(self.worldstereo_shortcut, WorldStereoBevShortcutConfig):
            raise TypeError("worldstereo_shortcut must be WorldStereoBevShortcutConfig")
        if type(self.worldstereo_fallback) is not bool:
            raise TypeError("worldstereo_fallback must be a boolean")


def build_combine_bev_providers(
    config: CombineBevProviderConfig,
    *,
    vggt_reconstructor: VGGTReconstructor | None = None,
    artifact_store: LocalArtifactStore | None = None,
    qwen_image_completer: QwenImageCompleter | None = None,
    worldstereo_renderer: WorldStereoRendererPool | None = None,
) -> CombineBevProviders:
    """Build the default two-transform provider bundle for Combine-BEV."""

    if artifact_store is None:
        artifact_store = LocalArtifactStore(
            config.artifact_root,
            uri_prefix=config.artifact_uri_prefix,
            metadata=config.artifact_metadata,
        )
    else:
        _validate_artifact_store(artifact_store, config)
    reconstruction_cache = AttemptReconstructionCache()
    source_guide_reconstruction_cache = AttemptReconstructionCache()
    planner_vlm = config.planner_vlm or load_planner_vlm_config()
    hard_case_planner_vlm = (
        config.hard_case_planner_vlm or load_hard_case_planner_vlm_config()
    )
    annotation_vlm = config.annotation_vlm or load_annotation_vlm_config()
    write_vlm = config.write_vlm or load_write_vlm_config()
    seedream = config.seedream or load_seedream_config()
    local_device_gates: dict[str, DeviceExecutionGate] = {}

    def device_gate(device_key: str, *, workload: str) -> DeviceExecutionGate:
        """Return one weighted workload view over a shared device budget."""

        root_gate = local_device_gates.get(device_key)
        if root_gate is None:
            root_gate = DeviceExecutionGate(device_key)
            local_device_gates[device_key] = root_gate
        return root_gate.for_workload(
            workload,
            reservation_gib=execution_memory_reservation_gib(workload),
        )

    qwen_completer = qwen_image_completer or QwenImageCompleter(
        config.qwen_image,
        execution_gate=(
            device_gate(
                subprocess_cuda_device_key(config.qwen_image.cuda_visible_devices),
                workload="qwen_image",
            )
            if config.qwen_image.device == "cuda"
            else None
        ),
    )
    if vggt_reconstructor is None:
        vggt_reconstructor = VGGTReconstructor(
            config.vggt,
            execution_gate=device_gate(
                normalized_torch_device_key(config.vggt.device),
                workload="vggt",
            ),
        )
    elif vggt_reconstructor.config != config.vggt:
        raise ValueError(
            "injected VGGT reconstructor config must match Combine-BEV config"
        )
    if qwen_completer.config != config.qwen_image:
        raise ValueError(
            "injected Qwen image completer config must match Combine-BEV config"
        )
    if worldstereo_renderer is None:
        worldstereo_renderer = WorldStereoRendererPool(
            config.worldstereo,
            execution_gates={
                device: device_gate(
                    subprocess_cuda_device_key(device),
                    workload="worldstereo",
                )
                for device in config.worldstereo.worker_cuda_visible_devices
            },
        )
    elif worldstereo_renderer.config != config.worldstereo:
        raise ValueError(
            "injected WorldStereo renderer config must match Combine-BEV config"
        )

    seedream_generator = SeedreamBevImageGenerator(
        artifact_store=artifact_store,
        seedream_config=seedream,
        postprocessor=QwenBevFusionPostprocessor(
            completer=qwen_completer,
            minimum_opaque_fraction=(config.qwen_image.minimum_opaque_fraction),
        ),
    )
    worldstereo_generator = WorldStereoBevImageGenerator(
        artifact_store=artifact_store,
        renderer=worldstereo_renderer,
        postprocessor=QwenTargetViewPostprocessor(
            completer=qwen_completer,
            minimum_opaque_fraction=config.qwen_image.minimum_opaque_fraction,
        ),
        reconstruction_cache=reconstruction_cache,
        config=config.worldstereo_shortcut,
        base_seed=config.worldstereo.seed,
    )
    key_object_annotator = LineageCachingBevKeyObjectAnnotator(
        annotator=OpenAIJsonBevKeyObjectAnnotator(
            image_uri_resolver=local_artifact_image_uri_resolver(artifact_store),
            vlm_config=annotation_vlm,
            temperature=config.annotation_vlm_temperature,
        ),
        artifact_store=artifact_store,
    )
    verifier_guide_renderer = CombineBevGeometryGuideRenderer(
        backend=VGGTGeometryGuideBackend(
            reconstructor=vggt_reconstructor,
            reconstruction_cache=reconstruction_cache,
            config=config.geometry_guide,
        ),
        artifact_store=artifact_store,
    )
    source_guide_renderer = CombineBevGeometryGuideRenderer(
        backend=VGGTGeometryGuideBackend(
            reconstructor=vggt_reconstructor,
            reconstruction_cache=source_guide_reconstruction_cache,
            config=config.geometry_guide,
        ),
        artifact_store=artifact_store,
    )

    return CombineBevProviders(
        estimated_evidence=CombineBevVGGTEvidenceProvider(
            reconstructor=vggt_reconstructor,
            artifact_store=artifact_store,
            config=config.vggt_evidence,
        ),
        visual_trajectory=BevTrajectoryLoop(
            planner=OpenAIJsonBevPlanner(
                image_uri_resolver=local_artifact_image_uri_resolver(artifact_store),
                artifact_uri_resolver=local_artifact_uri_resolver(artifact_store),
                vlm_config=planner_vlm,
                temperature=config.planner_temperature,
            ),
            hard_case_planner=OpenAIJsonHardCaseBevPlanner(
                max_plan_steps=min(config.loop.max_planner_steps, 4),
                vlm_config=hard_case_planner_vlm,
                temperature=config.hard_case_planner_temperature,
            ),
            fusion_plan_verifier=FusionPlanPostVerifier(
                reconstructor=vggt_reconstructor,
                artifact_store=artifact_store,
                config=config.fusion_plan_verifier,
            ),
            key_object_annotator=key_object_annotator,
            guide_renderer=SourceLineageGeometryGuideRenderer(
                verifier_renderer=verifier_guide_renderer,
                source_renderer=source_guide_renderer,
                key_object_annotator=key_object_annotator,
                artifact_store=artifact_store,
            ),
            image_generator=RoutedBevImageGenerator(
                seedream_generator=seedream_generator,
                worldstereo_generator=worldstereo_generator,
                reconstruction_cache=reconstruction_cache,
                config=config.worldstereo_shortcut,
                worldstereo_fallback=config.worldstereo_fallback,
            ),
            verifiers=(
                SeedreamFusionCopyVerifier(
                    reconstructor=vggt_reconstructor,
                    artifact_store=artifact_store,
                ),
                VGGTConfidenceVerifier(
                    reconstructor=vggt_reconstructor,
                    artifact_store=artifact_store,
                    reconstruction_cache=reconstruction_cache,
                    config=config.vggt_confidence,
                ),
                ObjectGeometryVerifier(
                    reconstruction_cache=reconstruction_cache,
                    artifact_store=artifact_store,
                    vlm_config=write_vlm,
                    temperature=config.write_vlm_temperature,
                    config=config.object_geometry,
                ),
            ),
            artifact_store=artifact_store,
            config=config.loop,
        ),
    )


def _validate_artifact_store(
    artifact_store: LocalArtifactStore,
    config: CombineBevProviderConfig,
) -> None:
    """Require an injected store to match the complete assembly policy."""

    if Path(artifact_store.root) != config.artifact_root:
        raise ValueError("injected artifact store root must match Combine-BEV config")
    if artifact_store.uri_prefix != config.artifact_uri_prefix:
        raise ValueError(
            "injected artifact store URI prefix must match Combine-BEV config"
        )
    if artifact_store.metadata != config.artifact_metadata:
        raise ValueError(
            "injected artifact store metadata must match Combine-BEV config"
        )
