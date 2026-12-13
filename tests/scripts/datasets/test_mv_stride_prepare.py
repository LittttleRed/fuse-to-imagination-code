"""Tests for MV-STRIDE scene-capped sampling helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


ROOT_DIR = Path(__file__).resolve().parents[3]


def _module() -> ModuleType:
    """Load the standalone MV-STRIDE preparation script."""

    path = ROOT_DIR / "scripts/datasets/mv_stride/prepare.py"
    spec = importlib.util.spec_from_file_location("mv_stride_prepare", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_source_allocation_is_exact() -> None:
    """Allocate the documented 65/35 split without losing rows."""

    module = _module()

    assert module._allocate(120_000, module.SOURCE_WEIGHTS) == {
        "infinigen": 78_000,
        "scannetpp": 42_000,
    }


def test_sqrt_targets_retain_every_msr_candidate() -> None:
    """Keep rare multi-step categories before allocating ordinary categories."""

    module = _module()
    candidates = {
        "MSR_Cam": tuple(object() for _ in range(5)),
        "MSR_Cam_Obj": tuple(object() for _ in range(5)),
        "MSR_Counting": tuple(object() for _ in range(5)),
        "MSR_Obj_Obj": tuple(object() for _ in range(5)),
        "large": tuple(object() for _ in range(100)),
        "small": tuple(object() for _ in range(25)),
    }
    scan = module.SourceScan(
        source="infinigen",
        annotation_path=Path("annotation.json"),
        config_path=Path("config.json"),
        candidates_by_category=candidates,
        total_rows=145,
        rejected={},
        image_files=0,
        image_bytes=0,
    )

    targets = module._sqrt_category_targets(scan, 70)

    assert sum(targets.values()) == 70
    assert all(targets[category] == 5 for category in module.MSR_CATEGORIES)
    assert targets["large"] > targets["small"]
    assert targets["large"] < 100


def test_candidate_constraints_cap_scene_category_and_image_group() -> None:
    """Reject monotonic duplicates and each configured concentration limit."""

    module = _module()
    candidate = module.Candidate(
        source="infinigen",
        source_row=1,
        scene_name="scene",
        category="category",
        level="Level II",
        image_count=2,
        image_group_sha256="images",
        question_sha256="question",
        answer_option="A",
        priority="priority",
    )
    selected_questions = set()
    scene_counts = module.Counter()
    scene_category_counts = module.Counter()
    image_group_counts = module.Counter()

    assert module._candidate_allowed(
        candidate,
        selected_questions=selected_questions,
        scene_counts=scene_counts,
        scene_category_counts=scene_category_counts,
        image_group_counts=image_group_counts,
    )
    image_group_counts[("scene", "category", "images")] = 2
    assert not module._candidate_allowed(
        candidate,
        selected_questions=selected_questions,
        scene_counts=scene_counts,
        scene_category_counts=scene_category_counts,
        image_group_counts=image_group_counts,
    )


def test_candidate_constraints_scope_duplicate_to_image_group() -> None:
    """Allow a templated question to describe a different image group."""

    module = _module()
    candidate = module.Candidate(
        source="infinigen",
        source_row=2,
        scene_name="scene",
        category="category",
        level="Level II",
        image_count=2,
        image_group_sha256="new-images",
        question_sha256="same-question",
        answer_option=None,
        priority="priority",
    )

    assert module._candidate_allowed(
        candidate,
        selected_questions={
            ("scene", "category", "old-images", "same-question")
        },
        scene_counts=module.Counter(),
        scene_category_counts=module.Counter(),
        image_group_counts=module.Counter(),
    )


def test_candidate_constraints_can_exempt_msr_image_group_cap() -> None:
    """Retain distinct MSR questions that intentionally share one image group."""

    module = _module()
    candidate = module.Candidate(
        source="scannetpp",
        source_row=3,
        scene_name="scene",
        category="MSR_Cam",
        level="Level III",
        image_count=4,
        image_group_sha256="images",
        question_sha256="question",
        answer_option="A",
        priority="priority",
    )
    image_group_counts = module.Counter(
        {("scene", "MSR_Cam", "images"): module.IMAGE_GROUP_CATEGORY_CAP}
    )

    assert module._candidate_allowed(
        candidate,
        selected_questions=set(),
        scene_counts=module.Counter(),
        scene_category_counts=module.Counter(),
        image_group_counts=image_group_counts,
        enforce_image_group_cap=False,
    )
