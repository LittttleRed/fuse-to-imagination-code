"""Spatial interleave reasoning recipe registry contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

from data.recipe import create_source_reader, spatial_interleave_reasoning
from data.recipe.registry import recipe_names
from data.recipe.spatial_interleave_reasoning.reader import (
    SpatialInterleaveJsonlReader,
)
from data.recipe.spatial_interleave_reasoning.source import (
    SpatialInterleaveJsonlSource,
)
from data.spatial_interleave.transforms import (
    INTERLEAVE_REASONING_TRANSFORM_NAME,
    STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
)
from data.target_view.transforms import TARGET_VIEW_TRANSFORM_NAME
from provider.seedream import SeedreamConfig
from provider.vlm import VLMConfig


def _source_root(tmp_path: Path) -> Path:
    """Create a minimal local JSONL source."""

    (tmp_path / "left.jpg").write_bytes(b"left")
    (tmp_path / "right.jpg").write_bytes(b"right")
    (tmp_path / "records.jsonl").write_text(
        json.dumps(
            {
                "question": "Q",
                "answer": "A",
                "images": [
                    {"path": "left.jpg"},
                    {"path": "right.jpg"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_recipe_is_registered_and_binds_explicit_local_source(tmp_path: Path) -> None:
    """Expose the recipe through the CLI registry and source hook."""

    source, reader = create_source_reader(
        spatial_interleave_reasoning,
        _source_root(tmp_path),
        batch_size=4,
    )

    assert "spatial_interleave_reasoning" in recipe_names()
    assert isinstance(source, SpatialInterleaveJsonlSource)
    assert isinstance(reader, SpatialInterleaveJsonlReader)
    assert reader.batch_size == 4


def test_recipe_exposes_transform_names_and_requires_artifact_roots() -> None:
    """Advertise BEV transforms followed by target-view and reasoning stages."""

    names = spatial_interleave_reasoning.transform_names()

    assert names[:3] == (
        STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        "prepare_vggt_evidence",
        "plan_bev_trajectory",
    )
    assert TARGET_VIEW_TRANSFORM_NAME in names
    assert INTERLEAVE_REASONING_TRANSFORM_NAME in names
    assert names.index(TARGET_VIEW_TRANSFORM_NAME) < names.index(
        INTERLEAVE_REASONING_TRANSFORM_NAME
    )
    with pytest.raises(ValueError, match="artifact_root"):
        spatial_interleave_reasoning.resolve_transform(
            TARGET_VIEW_TRANSFORM_NAME,
            {},
        )
    with pytest.raises(ValueError, match="artifact_root"):
        spatial_interleave_reasoning.resolve_transform("prepare_vggt_evidence", {})
    with pytest.raises(ValueError, match="artifact_root"):
        spatial_interleave_reasoning.resolve_transform(
            INTERLEAVE_REASONING_TRANSFORM_NAME,
            {},
        )


@pytest.mark.parametrize(
    ("configured", "expected"),
    ((None, True), (True, True), (False, False)),
)
def test_recipe_passes_worldstereo_fallback_to_fusion_router(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    configured: bool | None,
    expected: bool,
) -> None:
    """Bind the fusion route flag from the transform JSON."""

    from data.combine_bev import assembly as combine_assembly
    from data.combine_bev.factory import CombineBevProviders

    captured: list[combine_assembly.CombineBevProviderConfig] = []

    def fake_build_combine_bev_providers(
        config: combine_assembly.CombineBevProviderConfig,
        **resources: object,
    ) -> CombineBevProviders:
        """Capture the route policy without initializing model runtimes."""

        del resources
        captured.append(config)
        return CombineBevProviders(
            estimated_evidence=SimpleNamespace(name="vggt"),
            visual_trajectory=SimpleNamespace(name="trajectory"),
        )

    monkeypatch.setattr(
        combine_assembly,
        "build_combine_bev_providers",
        fake_build_combine_bev_providers,
    )
    config: dict[str, object] = {"artifact_root": str(tmp_path / "artifacts")}
    if configured is not None:
        config["worldstereo_fallback"] = configured

    transform = spatial_interleave_reasoning.resolve_transform(
        "plan_bev_trajectory", config
    )

    assert transform.name == "plan_bev_trajectory"
    assert captured[0].worldstereo_fallback is expected


def test_recipe_rejects_non_boolean_worldstereo_fallback(tmp_path: Path) -> None:
    """Do not treat string-valued flags as truthy route decisions."""

    with pytest.raises(TypeError, match="worldstereo_fallback must be a boolean"):
        spatial_interleave_reasoning.resolve_transform(
            "plan_bev_trajectory",
            {
                "artifact_root": str(tmp_path / "artifacts"),
                "worldstereo_fallback": "false",
            },
        )


def test_recipe_resolves_static_scene_classifier_with_explicit_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind provider/model/prompt identity without exposing credentials."""

    monkeypatch.setattr(
        spatial_interleave_reasoning,
        "load_planner_vlm_config",
        lambda: VLMConfig(
            api_key="secret",
            base_url="https://vlm.example/v1",
            model="default-model",
        ),
    )

    transform = spatial_interleave_reasoning.resolve_transform(
        STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        {
            "model": "classifier-model",
            "request_timeout_seconds": 45.0,
            "temperature": 0.1,
        },
    )

    assert transform.name == STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME
    provider = transform.build_config()["provider"]
    assert isinstance(provider, Mapping)
    effective_config = provider["effective_config"]
    assert isinstance(effective_config, Mapping)
    assert effective_config["model_override"] == "classifier-model"
    assert effective_config["temperature"] == 0.1
    assert effective_config["request_timeout_seconds"] == 45.0
    assert "secret" not in json.dumps(transform.build_config())


def test_recipe_disables_static_scene_classifier_without_loading_vlm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow trusted static datasets to bypass the gate without credentials."""

    def unexpected_config_load() -> VLMConfig:
        """Fail if the disabled transform tries to initialize its provider."""

        raise AssertionError("disabled static filter must not load VLM config")

    monkeypatch.setattr(
        spatial_interleave_reasoning,
        "load_planner_vlm_config",
        unexpected_config_load,
    )

    transform = spatial_interleave_reasoning.resolve_transform(
        STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        {"enabled": False},
    )

    assert transform.build_config()["config"]["enabled"] is False
    assert transform.build_config()["provider"] is None


def test_recipe_rejects_unknown_static_scene_classifier_config() -> None:
    """Fail before provider construction for undefined semantic fields."""

    with pytest.raises(ValueError, match="unknown transform config fields"):
        spatial_interleave_reasoning.resolve_transform(
            STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
            {"unsupported": True},
        )


def test_recipe_resolves_reasoning_writer_with_write_vlm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bind replay, retry, prompt, and writer endpoint without its key."""

    monkeypatch.setattr(
        spatial_interleave_reasoning,
        "load_write_vlm_config",
        lambda: VLMConfig(
            api_key="write-secret",
            base_url="https://write.example/v1",
            model="qwen3.8-max",
        ),
    )

    transform = spatial_interleave_reasoning.resolve_transform(
        INTERLEAVE_REASONING_TRANSFORM_NAME,
        {
            "artifact_root": str(tmp_path / "artifacts"),
            "model": "reasoning-writer",
            "temperature": 0.2,
            "request_timeout_seconds": 90.0,
            "max_response_validation_attempts": 2,
            "rewrite_existing_accepted_only": True,
            "json_retry": {
                "max_attempts": 4,
                "initial_delay_seconds": 3.0,
                "backoff_multiplier": 1.5,
            },
        },
    )

    build = transform.build_config()
    assert transform.rewrite_existing_accepted_only is True
    assert build["config"]["rewrite_existing_accepted_only"] is True
    provider = build["provider"]
    assert isinstance(provider, Mapping)
    effective = provider["effective_config"]
    assert isinstance(effective, Mapping)
    assert effective["vlm_role"] == "write"
    assert effective["model_override"] == "reasoning-writer"
    assert effective["response_validation"] == {
        "max_attempts": 2,
        "answer_validation": "canonical_manifest",
    }
    assert effective["answer_policy"] == {
        "ground_truth_visible_to_vlm": True,
        "final_answer_source": "canonical_manifest",
        "model_answer_verification": False,
    }
    assert effective["action_replay"]["target_view_model_visible_fields"] == [
        "camera_intent"
    ]
    assert effective["json_retry_policy"]["max_attempts"] == 4
    assert "write-secret" not in json.dumps(build)


def test_recipe_rejects_unknown_reasoning_writer_config(tmp_path: Path) -> None:
    """Reject undefined reasoning semantics before loading credentials."""

    with pytest.raises(ValueError, match="unknown transform config fields"):
        spatial_interleave_reasoning.resolve_transform(
            INTERLEAVE_REASONING_TRANSFORM_NAME,
            {
                "artifact_root": str(tmp_path / "artifacts"),
                "camera_pose_visible": True,
            },
        )


def test_recipe_rejects_unknown_target_view_config() -> None:
    """Reject undefined target-view fields before constructing the engine."""

    with pytest.raises(ValueError, match="unknown transform config fields"):
        spatial_interleave_reasoning.resolve_transform(
            TARGET_VIEW_TRANSFORM_NAME,
            {"unsupported": True},
        )


def test_recipe_passes_target_view_config_to_production_assembly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resolve the recipe path through the production assembly boundary."""

    from data.target_view import assembly as target_view_assembly
    from data.target_view.assembly import TargetViewAssemblyConfig
    from data.target_view.engine.scaffold import TargetViewScaffoldEngine

    captured: list[TargetViewAssemblyConfig] = []

    def fake_build_target_view_engine(
        config: TargetViewAssemblyConfig,
        **resources: object,
    ) -> TargetViewScaffoldEngine:
        """Capture the assembly input without loading providers or models."""

        captured.append(config)
        assert set(resources) == {
            "artifact_store",
            "vggt_reconstructor",
            "sam2_segmenter",
            "orientation_estimator",
            "worldstereo_renderer",
            "qwen_image_completer",
        }
        return TargetViewScaffoldEngine()

    monkeypatch.setattr(
        target_view_assembly,
        "build_target_view_engine",
        fake_build_target_view_engine,
    )

    transform = spatial_interleave_reasoning.resolve_transform(
        TARGET_VIEW_TRANSFORM_NAME,
        {
            "artifact_root": str(tmp_path / "artifacts"),
            "artifact_uri_prefix": "target-sidecars",
            "vggt": {
                "device": "cpu",
                "cache_dir": "tools/checkpoints/vggt",
            },
            "sam2": {"device": "cuda:1"},
            "orient_anything": {"device": "cuda:1"},
            "worldstereo": {
                "model_type": "worldstereo-memory",
                "compile_transformer": True,
                "max_references": 6,
                "worker_cuda_visible_devices": ["0", "1"],
            },
            "qwen_image": {
                "device": "cpu",
                "num_inference_steps": 24,
            },
            "planner": {"max_planner_steps": 3},
            "verification": {
                "camera_full_rotation_threshold_degrees": 30.0,
            },
        },
    )

    assert transform.name == TARGET_VIEW_TRANSFORM_NAME
    assert len(captured) == 1
    assert captured[0].artifact_root == tmp_path / "artifacts"
    assert captured[0].artifact_uri_prefix == "target-sidecars"
    assert captured[0].vggt.device == "cpu"
    assert captured[0].vggt.cache_dir == Path("tools/checkpoints/vggt")
    assert captured[0].sam2.device == "cuda:1"
    assert captured[0].orient_anything.device == "cuda:1"
    assert captured[0].worldstereo.model_type == "worldstereo-memory"
    assert captured[0].worldstereo.compile_transformer is True
    assert captured[0].worldstereo.max_references == 6
    assert captured[0].worldstereo.worker_cuda_visible_devices == ("0", "1")
    assert captured[0].qwen_image.device == "cpu"
    assert captured[0].qwen_image.num_inference_steps == 24
    assert captured[0].algorithm.planner.max_planner_steps == 3
    assert (
        captured[0].algorithm.verification.camera_full_rotation_threshold_degrees
        == 30.0
    )


def test_transform_resolver_shares_heavy_resources_across_complete_chain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Share matching model and artifact resources across the complete chain."""

    from data.combine_bev import assembly as combine_assembly
    from data.target_view import assembly as target_assembly

    planner = VLMConfig("planner", "https://planner.example/v1", "planner")
    annotation = VLMConfig(
        "annotation",
        "https://annotation.example/v1",
        "annotation",
    )
    seedream = SeedreamConfig(api_key="seedream")
    monkeypatch.setattr(combine_assembly, "load_planner_vlm_config", lambda: planner)
    monkeypatch.setattr(
        combine_assembly,
        "load_hard_case_planner_vlm_config",
        lambda: planner,
    )
    monkeypatch.setattr(
        combine_assembly,
        "load_annotation_vlm_config",
        lambda: annotation,
    )
    monkeypatch.setattr(
        combine_assembly,
        "load_write_vlm_config",
        lambda: annotation,
    )
    monkeypatch.setattr(combine_assembly, "load_seedream_config", lambda: seedream)
    monkeypatch.setattr(target_assembly, "load_planner_vlm_config", lambda: planner)
    monkeypatch.setattr(
        target_assembly,
        "load_annotation_vlm_config",
        lambda: annotation,
    )
    monkeypatch.setattr(
        spatial_interleave_reasoning,
        "load_write_vlm_config",
        lambda: annotation,
    )
    resolver = spatial_interleave_reasoning.create_transform_resolver()
    common = {
        "artifact_root": str(tmp_path / "artifacts"),
        "vggt": {"device": "cpu"},
    }
    evidence = resolver.resolve_transform("prepare_vggt_evidence", common)
    trajectory = resolver.resolve_transform("plan_bev_trajectory", common)
    target = resolver.resolve_transform(TARGET_VIEW_TRANSFORM_NAME, common)
    reasoning = resolver.resolve_transform(
        INTERLEAVE_REASONING_TRANSFORM_NAME,
        {"artifact_root": common["artifact_root"]},
    )

    reconstructor = evidence.provider.reconstructor
    artifact_store = evidence.provider.artifact_store
    assert (
        trajectory.provider.guide_renderer.verifier_renderer.backend.reconstructor
        is reconstructor
    )
    assert (
        trajectory.provider.guide_renderer.source_renderer.backend.reconstructor
        is reconstructor
    )
    assert trajectory.provider.artifact_store is artifact_store
    assert target.engine.scene_preparer.reconstructor is reconstructor
    assert target.engine.verifier.reconstructor is reconstructor
    assert target.engine.scene_preparer.artifact_store is artifact_store
    assert target.engine.generator.postprocessor.completer is not None
    assert (
        trajectory.provider.image_generator.postprocessor.completer
        is target.engine.generator.postprocessor.completer
    )
    assert (
        trajectory.provider.image_generator.worldstereo_generator.renderer
        is target.engine.generator.renderer
    )
    assert reasoning.provider.artifact_store is artifact_store


def test_recipe_rejects_removed_target_view_reconstruction_backend(
    tmp_path: Path,
) -> None:
    """Reject the removed backend selector because target-view is VGGT-only."""

    with pytest.raises(ValueError, match="reconstruction_backend"):
        spatial_interleave_reasoning.resolve_transform(
            TARGET_VIEW_TRANSFORM_NAME,
            {
                "artifact_root": str(tmp_path / "artifacts"),
                "reconstruction_backend": "unknown",
            },
        )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"temperature": 2.1}, "temperature"),
        ({"request_timeout_seconds": 0}, "request_timeout_seconds"),
    ],
)
def test_recipe_rejects_invalid_static_scene_classifier_config_before_env(
    config: Mapping[str, object],
    message: str,
) -> None:
    """Validate numeric ranges before attempting to load VLM credentials."""

    with pytest.raises(ValueError, match=message):
        spatial_interleave_reasoning.resolve_transform(
            STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
            config,
        )
