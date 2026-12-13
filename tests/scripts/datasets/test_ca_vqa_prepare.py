"""Tests for deterministic CA-VQA incremental sampling policy."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType


ROOT_DIR = Path(__file__).resolve().parents[3]


def _module() -> ModuleType:
    """Load the standalone dataset preparation script as a module."""

    path = ROOT_DIR / "scripts/datasets/ca_vqa/prepare.py"
    spec = importlib.util.spec_from_file_location("ca_vqa_prepare", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_default_10k_and_50k_quotas() -> None:
    """Keep documented task and accepted multi-choice allocations exact."""

    module = _module()
    ten_k = module._allocate(10_000, module.DEFAULT_TASK_MIX)
    fifty_k = module._allocate(50_000, module.DEFAULT_TASK_MIX)

    assert ten_k == {"binary": 2_000, "cardinality": 3_000, "multichoice": 5_000}
    assert fifty_k == {
        "binary": 10_000,
        "cardinality": 15_000,
        "multichoice": 25_000,
    }
    assert module._allocate(
        ten_k["multichoice"], module.DEFAULT_MULTICHOICE_MIX
    ) == {
        "count": 750,
        "relation": 1_000,
        "presence": 250,
        "object_distance": 1_000,
        "camera_distance": 750,
        "relative_position": 1_250,
    }


def test_multichoice_classifier_accepts_only_requested_templates() -> None:
    """Recognize the six approved template families and reject nearby formats."""

    module = _module()
    cases = {
        "How many chairs are in the image?\nA. 0\nB. 1\nC. 2\nD. 3": "count",
        "Is the chair left of the table?\nA. Yes\nB. No": "relation",
        "Is there a chair in the image?\nA. No\nB. Yes": "presence",
        (
            "Estimate the real-world distances between objects in this image. "
            "Which object is closer to the table, the chair or the lamp?\n"
            "A. chair\nB. lamp"
        ): "object_distance",
        (
            "Which object is closer to the camera taking this photo, the chair "
            "or the lamp?\nA. chair\nB. lamp"
        ): "camera_distance",
        (
            "Considering the relative positions of the chair and table, where is "
            "the chair located with respect to the table?\nA. left\nB. right"
        ): "relative_position",
    }
    for question, expected in cases.items():
        assert module._multichoice_family(question) == expected

    assert module._multichoice_family(
        "How many chairs are in the image?\nA. 0\nB. 1\nC. 2"
    ) is None
    assert module._multichoice_family(
        "What is the width of the chair?\nA. 1m\nB. 2m"
    ) is None


def test_record_candidate_selection_is_hash_dispersed_and_bounded() -> None:
    """Keep one deterministic candidate per stratum and answer, not adjacent QA."""

    module = _module()
    questions = [
        f"Is object {index} left of object {index + 1}?" for index in range(100)
    ]
    answers = ["Yes" if index % 2 else "No" for index in range(100)]
    candidates = module._best_candidates_for_record(
        "binary", "shard", 7, questions, answers, 20260923
    )

    assert set(candidates) == {("yes", "YES"), ("no", "NO")}
    selected_indices = {int(candidate["qa_index"]) for candidate in candidates.values()}
    assert len(selected_indices) == 2
    assert selected_indices != {0, 1}


def test_larger_target_is_compatible_with_existing_10k_prefix() -> None:
    """Allow an existing proportional 10K set to grow to 50K without removal."""

    module = _module()
    rows = []
    rows.extend({"task": "binary", "stratum": "yes"} for _ in range(2_000))
    rows.extend(
        {"task": "cardinality", "stratum": "0"} for _ in range(3_000)
    )
    family_counts = module._allocate(5_000, module.DEFAULT_MULTICHOICE_MIX)
    for family, count in family_counts.items():
        rows.extend(
            {"task": "multichoice", "stratum": family} for _ in range(count)
        )

    module._target_compatibility(
        rows,
        module._allocate(50_000, module.DEFAULT_TASK_MIX),
        module._allocate(25_000, module.DEFAULT_MULTICHOICE_MIX),
    )
