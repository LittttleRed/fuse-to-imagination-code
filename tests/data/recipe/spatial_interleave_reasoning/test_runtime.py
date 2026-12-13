"""Tests for process-local spatial recipe model ownership."""

from __future__ import annotations

from pathlib import Path

from data.recipe.spatial_interleave_reasoning.runtime import (
    SpatialInterleaveRuntimeResources,
)
from provider.orient_anything import OrientAnythingConfig
from provider.qwen_image import QwenImageConfig
from provider.sam2 import SAM2Config
from provider.vggt import VGGTConfig
from provider.worldstereo import WorldStereoConfig


def test_runtime_reuses_each_complete_heavy_provider_config() -> None:
    """Create one provider instance per matching immutable configuration."""

    resources = SpatialInterleaveRuntimeResources()
    vggt = VGGTConfig(device="cpu")
    sam2 = SAM2Config(device="cpu")
    orientation = OrientAnythingConfig(device="cpu")
    worldstereo = WorldStereoConfig()
    qwen_image = QwenImageConfig(device="cpu")

    assert resources.vggt(vggt) is resources.vggt(vggt)
    assert resources.sam2(sam2) is resources.sam2(sam2)
    assert resources.orient_anything(orientation) is resources.orient_anything(
        orientation
    )
    assert resources.worldstereo(worldstereo) is resources.worldstereo(worldstereo)
    assert resources.qwen_image(qwen_image) is resources.qwen_image(qwen_image)


def test_runtime_separates_different_vggt_devices() -> None:
    """Do not share providers whose device placement differs."""

    resources = SpatialInterleaveRuntimeResources()

    assert resources.vggt(VGGTConfig(device="cpu")) is not resources.vggt(
        VGGTConfig(device="cuda:1")
    )


def test_runtime_shares_one_gate_across_geometry_models_on_same_device() -> None:
    """Prevent local geometry models from overlapping on one logical GPU."""

    resources = SpatialInterleaveRuntimeResources()
    vggt = resources.vggt(VGGTConfig(device="cuda:1"))
    sam2 = resources.sam2(SAM2Config(device="cuda:1"))
    orientation = resources.orient_anything(OrientAnythingConfig(device="cuda:1"))

    assert vggt._execution_gate.budget_identity == (  # noqa: SLF001
        sam2._execution_gate.budget_identity  # noqa: SLF001
    )
    assert sam2._execution_gate.budget_identity == (  # noqa: SLF001
        orientation._execution_gate.budget_identity  # noqa: SLF001
    )
    assert vggt._execution_gate.workload == "vggt"  # noqa: SLF001
    assert sam2._execution_gate.workload == "sam2"  # noqa: SLF001


def test_runtime_shares_gates_for_dual_b1_device_placement() -> None:
    """Serialize colocated providers while allowing the two GPUs to overlap."""

    resources = SpatialInterleaveRuntimeResources()
    worldstereo = resources.worldstereo(WorldStereoConfig())
    qwen_image = resources.qwen_image(QwenImageConfig())
    vggt = resources.vggt(VGGTConfig(device="cuda:1"))

    worker_zero, worker_one = worldstereo._workers  # noqa: SLF001
    assert worker_zero._execution_gate.device_key == "cuda:0"  # noqa: SLF001
    assert worker_one._execution_gate.device_key == "cuda:1"  # noqa: SLF001
    assert qwen_image._execution_gate.budget_identity == (  # noqa: SLF001
        worker_zero._execution_gate.budget_identity  # noqa: SLF001
    )
    assert vggt._execution_gate.budget_identity == (  # noqa: SLF001
        worker_one._execution_gate.budget_identity  # noqa: SLF001
    )


def test_runtime_shares_artifact_store_and_manifest_lock(
    tmp_path: Path,
) -> None:
    """Use one manifest lock for all stages writing one artifact root."""

    resources = SpatialInterleaveRuntimeResources()
    root = tmp_path / "artifacts"
    store = resources.artifact_store(
        root,
        uri_prefix="artifacts",
        metadata={"run": "test"},
    )

    assert (
        resources.artifact_store(
            root,
            uri_prefix="artifacts",
            metadata={"run": "test"},
        )
        is store
    )
    different = resources.artifact_store(
        root,
        uri_prefix="different",
        metadata={"run": "test"},
    )
    assert different is not store
    assert different._manifest_lock is store._manifest_lock  # noqa: SLF001
