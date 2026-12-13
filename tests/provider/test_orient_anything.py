"""Tests for the local Orient Anything provider boundary."""

from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image
import pytest

from provider.orient_anything import (
    OrientAnythingConfig,
    OrientAnythingEstimator,
    OrientAnythingPrediction,
)


def test_estimator_normalizes_injected_prediction_without_model_loading() -> None:
    """Exercise the provider contract with a lightweight injected predictor."""

    observed_modes: list[tuple[str, str]] = []

    def predictor(
        object_crop: Image.Image,
        isolated_crop: Image.Image,
    ) -> list[float]:
        """Record normalized image modes and return one valid estimate."""

        observed_modes.append((object_crop.mode, isolated_crop.mode))
        return [20, -5, 45, 0.8]

    estimator = OrientAnythingEstimator(predictor=predictor)
    prediction = asyncio.run(
        estimator.estimate_async(
            Image.new("RGBA", (8, 6)),
            Image.new("L", (8, 6)),
        )
    )

    assert prediction == OrientAnythingPrediction(20.0, -5.0, 45.0, 0.8)
    assert observed_modes == [("RGB", "RGB")]
    assert estimator.build_config()["execution"]["max_concurrency"] == 1


def test_estimator_rejects_malformed_injected_prediction() -> None:
    """Fail closed when a model adapter does not return all four values."""

    estimator = OrientAnythingEstimator(predictor=lambda _left, _right: [1, 2])

    with pytest.raises(ValueError, match="four values"):
        estimator.estimate(Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4)))


def test_estimator_reports_missing_third_party_source_before_model_import() -> None:
    """Provide the exact Make target when the cloned source is unavailable."""

    estimator = OrientAnythingEstimator(
        OrientAnythingConfig(source_root=Path("tools/third_party/missing-orient"))
    )

    with pytest.raises(FileNotFoundError, match="make orientanything"):
        estimator.estimate(Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4)))


def test_config_identity_uses_portable_paths_and_deterministic_tta() -> None:
    """Expose model and TTA choices without a machine-local cache path."""

    config = OrientAnythingConfig(
        cache_dir=Path(".cache/huggingface"),
        tta_seed=17,
    )

    payload = config.to_dict()

    assert payload["source_root"] == "tools/third_party/Orient-Anything"
    assert payload["cache_dir"] == ".cache/huggingface"
    assert payload["tta"]["seed"] == 17
    assert payload["model_filename"] == "ronormsigma1/dino_weight.pt"


def test_config_parses_explicit_geometry_device() -> None:
    """Allow recipe assembly to place orientation inference on another GPU."""

    config = OrientAnythingConfig.from_mapping(
        {
            "device": "cuda:1",
            "tta_crop_count": 2,
            "tta_seed": 9,
        }
    )

    assert config.device == "cuda:1"
    assert config.tta_crop_count == 2
    assert config.tta_seed == 9


def test_config_rejects_paths_outside_project(tmp_path: Path) -> None:
    """Keep source and cache roots out of portable metadata."""

    with pytest.raises(ValueError, match="project root"):
        OrientAnythingConfig(source_root=tmp_path / "Orient-Anything")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tta_crop_count": 0},
        {"tta_min_scale": 0.96, "tta_max_scale": 0.95},
        {"tta_max_scale": 1.01},
    ],
)
def test_config_rejects_invalid_tta(kwargs: dict[str, object]) -> None:
    """Reject TTA settings that the released crop algorithm cannot execute."""

    with pytest.raises((TypeError, ValueError), match="tta|TTA"):
        OrientAnythingConfig(**kwargs)
