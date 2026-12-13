"""Tests for production target-view component assembly."""

from __future__ import annotations

import json
from pathlib import Path

from data.target_view.assembly import (
    TargetViewAssemblyConfig,
    build_target_view_engine,
)
from data.target_view.engine.loop import TargetViewConstructionEngine
from data.target_view.engine.qwen_postprocess import (
    QwenTargetViewWallFramePostprocessor,
)
from data.target_view.engine.xz_planner_map import XZPlannerMapScenePreparer
from provider.qwen_image import QwenImageConfig
from provider.vggt import VGGTReconstructor
from provider.vlm import VLMConfig
from provider.worldstereo import WorldStereoRendererPool


def test_assembly_shares_models_store_and_credential_free_identity(
    tmp_path: Path,
) -> None:
    """Compose the enabled Stage7 path without loading model weights."""

    planner_vlm = VLMConfig(
        api_key="planner-secret",
        base_url="https://planner.example/v1",
        model="planner-model",
    )
    annotation_vlm = VLMConfig(
        api_key="annotation-secret",
        base_url="https://annotation.example/v1",
        model="annotation-model",
    )
    engine = build_target_view_engine(
        TargetViewAssemblyConfig(
            artifact_root=tmp_path / "private-artifacts",
            artifact_uri_prefix="target-sidecars",
            artifact_metadata={"run": "test"},
            planner_vlm=planner_vlm,
            annotation_vlm=annotation_vlm,
            qwen_image=QwenImageConfig(device="cpu"),
        )
    )

    assert isinstance(engine, TargetViewConstructionEngine)
    assert isinstance(engine.scene_preparer, XZPlannerMapScenePreparer)
    assert isinstance(engine.scene_preparer.reconstructor, VGGTReconstructor)
    assert engine.scene_preparer.reconstructor is engine.verifier.reconstructor
    store = engine.scene_preparer.artifact_store
    assert engine.candidate_preparer.artifact_store is store
    assert engine.generator.artifact_store is store
    assert isinstance(engine.generator.renderer, WorldStereoRendererPool)
    assert isinstance(
        engine.generator.postprocessor,
        QwenTargetViewWallFramePostprocessor,
    )
    assert engine.verifier.artifact_store is store
    assert engine.planner_loop.orientation_inspector is not None
    assert engine.planner_loop.orientation_inspector.artifact_store is store
    assert engine.scene_preparer.key_object_selector.vlm_config is annotation_vlm
    assert engine.entry_filter.vlm_config is planner_vlm
    assert engine.planner_loop.planner.vlm_config is planner_vlm

    payload = engine.build_config()
    encoded = json.dumps(payload, sort_keys=True)
    assert payload["config"]["verification"] == {
        "camera_full_rotation_threshold_degrees": 30.0,
        "camera_position_threshold_scene_ratio": 0.1,
    }
    assert "planner-model" in encoded
    assert "annotation-model" in encoded
    assert "worldstereo-memory-dmd" in encoded
    assert "planner-secret" not in encoded
    assert "annotation-secret" not in encoded
    assert "Qwen/Qwen-Image-2.1" in encoded
    assert str(tmp_path) not in encoded
    assert "source_collage" not in encoded
    assert "full_helper_images" not in encoded
    assert "stage5" not in encoded
    assert "disabled_components" not in encoded


def test_assembly_defaults_place_dual_b1_workers_and_other_models(
    tmp_path: Path,
) -> None:
    """Use both H200s while keeping small geometry models on GPU 1."""

    config = TargetViewAssemblyConfig(artifact_root=tmp_path / "artifacts")

    assert config.worldstereo.worker_cuda_visible_devices == ("0", "1")
    assert config.qwen_image.cuda_visible_devices == "0"
    assert config.vggt.device == "cuda:1"
    assert config.sam2.device == "cuda:1"
    assert config.orient_anything.device == "cuda:1"
