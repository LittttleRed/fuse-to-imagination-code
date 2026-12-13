"""Validate the five published-index pipeline launchers without starting models."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAUNCHERS = (
    ("mv_stride", "MV-STRIDE"),
    ("mindcube", "MindCube"),
    ("spar_7m_rgbd", "SPAR-7M-RGBD"),
    ("spatialladder", "SpatialLadder"),
    ("ca_vqa", "CA-VQA"),
)


@pytest.mark.parametrize(("recipe", "dataset"), LAUNCHERS)
def test_dataset_launcher_uses_published_index(
    tmp_path: Path, recipe: str, dataset: str
) -> None:
    """Keep each wrapper bound to its own installed index and shared transform chain."""

    source = tmp_path / "source"
    processed = source / "processed"
    processed.mkdir(parents=True)
    (processed / f"{dataset}.jsonl").touch()
    (processed / f"{dataset}.manifest.json").touch()
    output = tmp_path / "run"
    environment = {
        **os.environ,
        "SOURCE_ROOT": str(source),
        "RUN_ROOT": str(output),
        "DRY_RUN": "true",
        "FORCE_RESUME": "true",
        "WORLDSTEREO_DEVICES_JSON": '["0","1"]',
    }

    result = subprocess.run(
        ["bash", str(PROJECT_ROOT / f"scripts/run_{recipe}_pipeline.sh")],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    args = shlex.split(result.stdout)
    assert args[args.index("--recipe") + 1] == recipe
    assert args[args.index("--source") + 1] == str(source)
    assert args[args.index("--output") + 1] == str(output / "output-wds")
    assert args[args.index("--artifact-retention") + 1] == "sampled"
    assert "--force-resume" in args
    assert not output.exists()

    transforms = {
        args[index + 1]: json.loads(args[index + 2])
        for index, value in enumerate(args)
        if value == "--transform"
    }
    assert tuple(transforms) == (
        "classify_static_scene_compatibility",
        "prepare_vggt_evidence",
        "plan_bev_trajectory",
        "generate_target_view",
        "write_interleave_reasoning",
    )
    assert transforms["classify_static_scene_compatibility"] == {"enabled": False}
    for name in ("plan_bev_trajectory", "generate_target_view"):
        assert transforms[name]["worldstereo"]["worker_cuda_visible_devices"] == [
            "0",
            "1",
        ]


def test_dataset_launcher_rejects_missing_index(tmp_path: Path) -> None:
    """Fail before model startup when the source lacks its published index."""

    result = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts/run_mv_stride_pipeline.sh")],
        cwd=PROJECT_ROOT,
        env={**os.environ, "SOURCE_ROOT": str(tmp_path), "DRY_RUN": "true"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Missing published index" in result.stderr
