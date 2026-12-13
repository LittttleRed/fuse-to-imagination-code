"""Production assembly for the target-view construction transform."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from data.target_view.contracts.config import TARGET_VIEW_FOV_DEGREES, TargetViewConfig
from data.target_view.engine.candidate_preparation import TargetViewCandidatePreparer
from data.target_view.engine.entry_filter import OpenAIJsonTargetViewEntryFilter
from data.target_view.engine.generator import WorldStereoTargetViewGenerator
from data.target_view.engine.key_objects import OpenAIJsonTargetViewKeyObjectSelector
from data.target_view.engine.loop import TargetViewConstructionEngine
from data.target_view.engine.orientation import SAM2OrientAnythingInspector
from data.target_view.engine.planner import OpenAIJsonTargetViewPlanner
from data.target_view.engine.planning_loop import TargetViewPlannerLoop
from data.target_view.engine.scene_evidence import TargetViewSceneEvidencePreparer
from data.target_view.engine.xz_planner_map import (
    XZPlannerMapConfig,
    XZPlannerMapRenderer,
    XZPlannerMapScenePreparer,
)
from data.target_view.engine.qwen_postprocess import (
    QwenTargetViewWallFramePostprocessor,
)
from data.target_view.engine.verifier import DenseReconstructionTargetViewVerifier
from data.target_view.engine.vlm_context import (
    local_target_view_artifact_image_uri_resolver,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.json import freeze_json
from provider.execution import (
    DeviceExecutionGate,
    execution_memory_reservation_gib,
    normalized_torch_device_key,
    subprocess_cuda_device_key,
)
from provider.orient_anything import OrientAnythingConfig, OrientAnythingEstimator
from provider.qwen_image import QwenImageCompleter, QwenImageConfig
from provider.sam2 import SAM2BoxSegmenter, SAM2Config
from provider.vggt import VGGTConfig, VGGTReconstructor
from provider.vlm import (
    VLMConfig,
    load_annotation_vlm_config,
    load_planner_vlm_config,
)
from provider.worldstereo import WorldStereoConfig, WorldStereoRendererPool


@dataclass(frozen=True)
class TargetViewAssemblyConfig:
    """Runtime dependencies and portable algorithms for one target-view build."""

    artifact_root: Path
    artifact_uri_prefix: str = "artifacts"
    artifact_metadata: Mapping[str, object] = field(default_factory=dict)
    algorithm: TargetViewConfig = field(default_factory=TargetViewConfig)
    xz_planner_map: XZPlannerMapConfig = field(default_factory=XZPlannerMapConfig)
    vggt: VGGTConfig = field(default_factory=VGGTConfig)
    sam2: SAM2Config = field(default_factory=SAM2Config)
    orient_anything: OrientAnythingConfig = field(default_factory=OrientAnythingConfig)
    worldstereo: WorldStereoConfig = field(default_factory=WorldStereoConfig)
    qwen_image: QwenImageConfig = field(default_factory=QwenImageConfig)
    planner_vlm: VLMConfig | None = None
    annotation_vlm: VLMConfig | None = None

    def __post_init__(self) -> None:
        """Normalize local paths and validate all component configurations."""

        if not self.artifact_uri_prefix:
            raise ValueError("artifact_uri_prefix must not be empty")
        metadata = freeze_json(self.artifact_metadata)
        if not isinstance(metadata, Mapping):
            raise TypeError("artifact_metadata must be a JSON object")
        for value, expected_type, name in (
            (self.algorithm, TargetViewConfig, "algorithm"),
            (self.xz_planner_map, XZPlannerMapConfig, "xz_planner_map"),
            (self.vggt, VGGTConfig, "vggt"),
            (self.sam2, SAM2Config, "sam2"),
            (self.orient_anything, OrientAnythingConfig, "orient_anything"),
            (self.worldstereo, WorldStereoConfig, "worldstereo"),
            (self.qwen_image, QwenImageConfig, "qwen_image"),
        ):
            if not isinstance(value, expected_type):
                raise TypeError(f"{name} must be {expected_type.__name__}")
        for value, expected_type, name in (
            (self.planner_vlm, VLMConfig, "planner_vlm"),
            (self.annotation_vlm, VLMConfig, "annotation_vlm"),
        ):
            if value is not None and not isinstance(value, expected_type):
                raise TypeError(f"{name} must be {expected_type.__name__} or None")
        if self.qwen_image.device == "cuda":
            qwen_device = self.qwen_image.cuda_visible_devices
            if qwen_device is None:
                raise ValueError(
                    "CUDA Qwen-Image requires one explicit cuda_visible_devices "
                    "selector so it can share the physical-device execution gate"
                )
        if self.algorithm.candidate.fov_degrees != TARGET_VIEW_FOV_DEGREES:
            raise ValueError(
                "production Target View FOV must remain fixed at "
                f"{TARGET_VIEW_FOV_DEGREES:g} degrees"
            )
        object.__setattr__(self, "artifact_root", Path(self.artifact_root))
        object.__setattr__(self, "artifact_metadata", metadata)


def build_target_view_engine(
    config: TargetViewAssemblyConfig,
    *,
    artifact_store: LocalArtifactStore | None = None,
    vggt_reconstructor: VGGTReconstructor | None = None,
    sam2_segmenter: SAM2BoxSegmenter | None = None,
    orientation_estimator: OrientAnythingEstimator | None = None,
    worldstereo_renderer: WorldStereoRendererPool | None = None,
    qwen_image_completer: QwenImageCompleter | None = None,
) -> TargetViewConstructionEngine:
    """Build the production target-view state machine and narrow providers."""

    if not isinstance(config, TargetViewAssemblyConfig):
        raise TypeError("config must be TargetViewAssemblyConfig")
    if artifact_store is None:
        artifact_store = LocalArtifactStore(
            config.artifact_root,
            uri_prefix=config.artifact_uri_prefix,
            metadata=config.artifact_metadata,
        )
    else:
        _validate_artifact_store(artifact_store, config)
    planner_vlm = config.planner_vlm or load_planner_vlm_config()
    annotation_vlm = config.annotation_vlm or load_annotation_vlm_config()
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

    reconstructor = vggt_reconstructor or VGGTReconstructor(
        config.vggt,
        execution_gate=device_gate(
            normalized_torch_device_key(config.vggt.device),
            workload="vggt",
        ),
    )
    segmenter = sam2_segmenter or SAM2BoxSegmenter(
        config.sam2,
        execution_gate=device_gate(
            normalized_torch_device_key(config.sam2.device),
            workload="sam2",
        ),
    )
    estimator = orientation_estimator or OrientAnythingEstimator(
        config.orient_anything,
        execution_gate=device_gate(
            normalized_torch_device_key(config.orient_anything.device),
            workload="orient_anything",
        ),
    )
    renderer = worldstereo_renderer or WorldStereoRendererPool(
        config.worldstereo,
        execution_gates={
            device: device_gate(
                subprocess_cuda_device_key(device),
                workload="worldstereo",
            )
            for device in config.worldstereo.worker_cuda_visible_devices
        },
    )
    completer = qwen_image_completer or QwenImageCompleter(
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
    _require_matching_config(reconstructor, config.vggt, "vggt_reconstructor")
    _require_matching_config(segmenter, config.sam2, "sam2_segmenter")
    _require_matching_config(
        estimator,
        config.orient_anything,
        "orientation_estimator",
    )
    _require_matching_config(renderer, config.worldstereo, "worldstereo_renderer")
    _require_matching_config(completer, config.qwen_image, "qwen_image_completer")
    key_object_selector = OpenAIJsonTargetViewKeyObjectSelector(
        vlm_config=annotation_vlm,
        config=config.algorithm.key_objects,
    )
    artifact_image_uri_resolver = local_target_view_artifact_image_uri_resolver(
        artifact_store
    )
    orientation_inspector = SAM2OrientAnythingInspector(
        segmenter=segmenter,
        orientation_estimator=estimator,
        artifact_store=artifact_store,
        config=config.algorithm.orientation,
    )
    planner = OpenAIJsonTargetViewPlanner(
        artifact_image_uri_resolver=artifact_image_uri_resolver,
        vlm_config=planner_vlm,
        config=config.algorithm.planner,
    )
    base_scene_preparer = TargetViewSceneEvidencePreparer(
        key_object_selector=key_object_selector,
        reconstructor=reconstructor,
        artifact_store=artifact_store,
        config=config.algorithm.scene_evidence,
    )
    return TargetViewConstructionEngine(
        entry_filter=OpenAIJsonTargetViewEntryFilter(
            vlm_config=planner_vlm,
            config=config.algorithm.entry_filter,
        ),
        scene_preparer=XZPlannerMapScenePreparer(
            base=base_scene_preparer,
            map_renderer=XZPlannerMapRenderer(
                artifact_store=artifact_store,
                config=config.xz_planner_map,
            ),
        ),
        planner_loop=TargetViewPlannerLoop(
            planner=planner,
            orientation_inspector=orientation_inspector,
            config=config.algorithm.planner,
        ),
        candidate_preparer=TargetViewCandidatePreparer(
            artifact_store=artifact_store,
            candidate_config=config.algorithm.candidate,
        ),
        generator=WorldStereoTargetViewGenerator(
            artifact_store=artifact_store,
            renderer=renderer,
            postprocessor=QwenTargetViewWallFramePostprocessor(
                completer=completer,
            ),
            candidate_config=config.algorithm.candidate,
            config=config.algorithm.generation,
            base_seed=config.worldstereo.seed,
        ),
        verifier=DenseReconstructionTargetViewVerifier(
            reconstructor=reconstructor,
            artifact_store=artifact_store,
            config=config.algorithm.verification,
        ),
        preflight_components=(
            reconstructor,
            segmenter,
            estimator,
            renderer,
            completer,
        ),
        config=config.algorithm,
    )


def _require_matching_config(
    provider: object,
    expected: object,
    field_name: str,
) -> None:
    """Reject injected resources whose runtime identity differs from assembly."""

    actual = getattr(provider, "config", None)
    if actual != expected:
        raise ValueError(f"injected {field_name} config must match assembly config")


def _validate_artifact_store(
    artifact_store: LocalArtifactStore,
    config: TargetViewAssemblyConfig,
) -> None:
    """Require an injected store to match the complete assembly policy."""

    if Path(artifact_store.root) != config.artifact_root:
        raise ValueError("injected artifact store root must match target-view config")
    if artifact_store.uri_prefix != config.artifact_uri_prefix:
        raise ValueError(
            "injected artifact store URI prefix must match target-view config"
        )
    if artifact_store.metadata != config.artifact_metadata:
        raise ValueError(
            "injected artifact store metadata must match target-view config"
        )
