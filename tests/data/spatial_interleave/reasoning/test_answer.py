"""Tests for deterministic reasoning-answer normalization."""

from __future__ import annotations

from data.spatial_interleave.reasoning.answer import compare_reasoning_answer


def test_option_label_and_option_text_share_one_canonical_answer() -> None:
    """Accept a label and its exact option text without semantic judging."""

    matched, predicted, reference = compare_reasoning_answer(
        "  LEFT。",
        "A",
        {"A": "Left", "B": "Right"},
    )

    assert matched is True
    assert predicted == "option:a"
    assert reference == "option:a"


def test_free_text_comparison_remains_conservative() -> None:
    """Normalize Unicode and spacing but do not accept a paraphrase."""

    matched, predicted, reference = compare_reasoning_answer(
        "the   chair",
        "Chair",
        {},
    )

    assert matched is False
    assert predicted == "text:the chair"
    assert reference == "text:chair"


def test_question_choices_canonicalize_label_and_labeled_reference() -> None:
    """Parse labels from an inline choice list."""

    matched, predicted, reference = compare_reasoning_answer(
        "B",
        "B. curtains",
        {},
        question=(
            "Which object is shared? Options: A. shelf B. curtains "
            "C. curtain D. microwave Give me the answer letter directly."
        ),
    )

    assert matched is True
    assert predicted == "option:b"
    assert reference == "option:b"


def test_question_choices_accept_exact_option_text() -> None:
    """Map a full answer text to its parsed question option label."""

    matched, predicted, reference = compare_reasoning_answer(
        "curtains",
        "B",
        {},
        question="Which object? Options: A. shelf, B. curtains, C. book, D. desk",
    )

    assert matched is True
    assert predicted == "option:b"
    assert reference == "option:b"


def test_question_choices_extract_answer_tag_from_reference_cot() -> None:
    """Ignore benchmark rationale wrappers around the final MCQ label."""

    matched, predicted, reference = compare_reasoning_answer(
        "C. bowl",
        "<think>long benchmark rationale</think> <answer>C</answer>",
        {},
        question="Choose one. Options: A. door B. chair C. bowl D. candle",
    )

    assert matched is True
    assert predicted == "option:c"
    assert reference == "option:c"


def test_question_choices_do_not_require_options_marker() -> None:
    """Recognize the benchmark's inline ordered A-D choice format."""

    matched, predicted, reference = compare_reasoning_answer(
        "D",
        "D. Southeast",
        {},
        question=(
            "Where is the object? A. Southwest B. Northwest "
            "C. Northeast D. Southeast Give me the answer letter directly."
        ),
    )

    assert matched is True
    assert predicted == "option:d"
    assert reference == "option:d"


def test_question_choices_accept_comma_separated_labels() -> None:
    """Recognize point-choice questions that list labels without option text."""

    matched, predicted, reference = compare_reasoning_answer(
        "A",
        "A",
        {},
        question="Which point corresponds? Options: A, B, C, D.",
    )

    assert matched is True
    assert predicted == "option:a"
    assert reference == "option:a"


def test_label_extraction_is_disabled_without_multiple_choice_evidence() -> None:
    """Keep open-ended answers on conservative text equality."""

    matched, predicted, reference = compare_reasoning_answer(
        "B",
        "B. curtains",
        {},
        question="Name the shared object.",
    )

    assert matched is False
    assert predicted == "text:b"
    assert reference == "text:b. curtains"
