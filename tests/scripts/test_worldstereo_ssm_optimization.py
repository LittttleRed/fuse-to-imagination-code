"""Tests for the worker-local WorldStereo SSM patch installer."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from scripts.worldstereo_ssm_optimization import (
    install_worldstereo_ssm_optimization,
)


class _Attention:
    """Minimal sparse-spatial attention with a replaceable processor."""

    def __init__(self) -> None:
        self.processor: object = SimpleNamespace(sp_size=1)

    def set_processor(self, processor: object) -> None:
        """Store the installed processor."""

        self.processor = processor


class _Block:
    """Minimal transformer block accepted by the installer."""

    def __init__(self) -> None:
        self.attn1 = _Attention()

    def forward(self, *_args: object, **_kwargs: object) -> tuple[object, object]:
        """Provide a bound fallback method without executing model math."""

        return object(), object()


def _worldstereo(block_count: int) -> Any:
    """Build a minimal loaded-model object with the requested block count."""

    blocks = [_Block() for _ in range(block_count)]
    transformer = SimpleNamespace(blocks=blocks)
    return SimpleNamespace(pipeline=SimpleNamespace(transformer=transformer))


def test_installer_patches_every_elementwise_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install one fused processor and forward method on every SSM block."""

    models = ModuleType("models")
    models.attention = SimpleNamespace(FLASH_ATTN_AVAILABLE=True)
    monkeypatch.setitem(sys.modules, "models", models)
    worldstereo = _worldstereo(3)
    original_forwards = [
        block.forward for block in worldstereo.pipeline.transformer.blocks
    ]

    patched = install_worldstereo_ssm_optimization(worldstereo, "elementwise")

    assert patched == 3
    for block, original_forward in zip(
        worldstereo.pipeline.transformer.blocks,
        original_forwards,
        strict=True,
    ):
        assert type(block.attn1.processor).__name__ == (
            "_ElementwiseCombinedStreamProcessor"
        )
        assert block.forward != original_forward


def test_installer_supports_explicit_disable_and_rejects_unknown_mode() -> None:
    """Keep the regression switch a no-op and fail closed on misspellings."""

    worldstereo = _worldstereo(2)

    assert install_worldstereo_ssm_optimization(worldstereo, "none") == 0
    with pytest.raises(ValueError, match="unsupported WorldStereo SSM optimization"):
        install_worldstereo_ssm_optimization(worldstereo, "persistent")
