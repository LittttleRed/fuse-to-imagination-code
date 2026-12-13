"""Tests for production Combine-BEV provider role wiring."""

from __future__ import annotations

from pathlib import Path

from data.combine_bev.assembly import (
    CombineBevProviderConfig,
    build_combine_bev_providers,
)
from data.combine_bev.engine.loop import BevTrajectoryLoop
from data.combine_bev.engine.hard_case_planner import OpenAIJsonHardCaseBevPlanner
from data.combine_bev.engine.key_object_lineage import (
    LineageCachingBevKeyObjectAnnotator,
)
from data.combine_bev.engine.planner import OpenAIJsonBevKeyObjectAnnotator
from data.combine_bev.engine.qwen_postprocess import QwenBevFusionPostprocessor
from data.combine_bev.engine.worldstereo_shortcut import RoutedBevImageGenerator
from data.combine_bev.verifiers.object_geometry import ObjectGeometryVerifier
from data.target_view.engine.qwen_postprocess import QwenTargetViewPostprocessor
from provider.seedream import SeedreamConfig
from provider.vlm import VLMConfig


def test_assembly_keeps_planner_annotation_and_write_vlm_roles_separate(
    tmp_path: Path,
) -> None:
    """Wire distinct provider endpoints to planning and object verification."""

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
    hard_case_planner_vlm = VLMConfig(
        api_key="hard-planner-secret",
        base_url="https://hard-planner.example/v1",
        model="gpt-6-sol",
    )
    write_vlm = VLMConfig(
        api_key="write-secret",
        base_url="https://write.example/v1",
        model="write-model",
    )

    providers = build_combine_bev_providers(
        CombineBevProviderConfig(
            artifact_root=tmp_path,
            planner_vlm=planner_vlm,
            hard_case_planner_vlm=hard_case_planner_vlm,
            annotation_vlm=annotation_vlm,
            write_vlm=write_vlm,
            seedream=SeedreamConfig(api_key="seedream-secret"),
        )
    )

    loop = providers.visual_trajectory
    assert isinstance(loop, BevTrajectoryLoop)
    assert loop.planner.vlm_config is planner_vlm
    assert isinstance(loop.hard_case_planner, OpenAIJsonHardCaseBevPlanner)
    assert loop.hard_case_planner.vlm_config is hard_case_planner_vlm
    assert isinstance(loop.key_object_annotator, LineageCachingBevKeyObjectAnnotator)
    assert isinstance(
        loop.key_object_annotator.annotator,
        OpenAIJsonBevKeyObjectAnnotator,
    )
    assert loop.key_object_annotator.annotator.vlm_config is annotation_vlm
    assert isinstance(loop.image_generator, RoutedBevImageGenerator)
    assert isinstance(loop.image_generator.postprocessor, QwenBevFusionPostprocessor)
    assert isinstance(
        loop.image_generator.worldstereo_generator.postprocessor,
        QwenTargetViewPostprocessor,
    )
    assert (
        loop.image_generator.worldstereo_generator.postprocessor.completer
        is loop.image_generator.postprocessor.completer
    )
    object_verifier = next(
        verifier
        for verifier in loop.verifiers
        if isinstance(verifier, ObjectGeometryVerifier)
    )
    assert object_verifier.vlm_config is write_vlm
    build_config = loop.build_config()
    assert "worldmirror" not in str(build_config).lower()
    assert "planner-secret" not in str(build_config)
    assert "hard-planner-secret" not in str(build_config)
    assert "annotation-secret" not in str(build_config)
    assert "write-secret" not in str(build_config)
