"""Deterministic answer normalization for interleave trajectory filtering."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping


ANSWER_COMPARISON_POLICY = "multiple_choice_v2"
_WHITESPACE = re.compile(r"\s+")
_EDGE_PUNCTUATION = " \t\r\n.,;:!?，。；：！？()[]{}（）【】<>《》'\"`"
_OPTIONS_MARKER = re.compile(r"\boptions?\s*:\s*", re.IGNORECASE)
_OPTION_BOUNDARY = re.compile(
    r"(?<![A-Za-z0-9])([A-H])\s*[,\.\):：]\s*",
    re.IGNORECASE,
)
_ANSWER_TAG = re.compile(
    r"<answer>\s*(?:option\s*)?([A-H])\b",
    re.IGNORECASE,
)
_ANSWER_PHRASE = re.compile(
    r"\b(?:answer|option)\s*(?:is\s*)?[:：]?\s*([A-H])\b",
    re.IGNORECASE,
)
_PREFIX_OPTION = re.compile(
    r"^\s*(?:option\s*)?([A-H])(?=\s*(?:[.\):：-]|$))",
    re.IGNORECASE,
)
_TRAILING_INSTRUCTION = re.compile(
    r"\s+(?:give me\b|answer with\b|enclose\b|the best answer is\b).*$",
    re.IGNORECASE | re.DOTALL,
)


def compare_reasoning_answer(
    predicted: str,
    reference: str,
    options: Mapping[str, str],
    *,
    question: str | None = None,
) -> tuple[bool, str, str]:
    """Return exact normalized equality with option-label canonicalization."""

    predicted_normalized = canonical_answer(
        predicted,
        options,
        question=question,
    )
    reference_normalized = canonical_answer(
        reference,
        options,
        question=question,
    )
    return (
        predicted_normalized == reference_normalized,
        predicted_normalized,
        reference_normalized,
    )


def canonical_answer(
    value: str,
    options: Mapping[str, str],
    *,
    question: str | None = None,
) -> str:
    """Normalize one answer to an option label or conservative text value."""

    normalized = _normalize_text(value)
    if not normalized:
        raise ValueError("answer must not normalize to an empty string")
    aliases, labels = _option_aliases(options, question)
    if len(labels) >= 2:
        extracted_label = _extract_option_label(value, labels)
        if extracted_label is not None:
            return f"option:{extracted_label}"
    if normalized in aliases:
        return f"option:{aliases[normalized]}"
    return f"text:{normalized}"


def _option_aliases(
    options: Mapping[str, str],
    question: str | None,
) -> tuple[dict[str, str], set[str]]:
    """Collect exact option aliases and labels from metadata or question text."""

    aliases: dict[str, str] = {}
    labels: set[str] = set()
    for label, text in options.items():
        if not isinstance(label, str) or not label:
            raise TypeError("option labels must be non-empty strings")
        if not isinstance(text, str) or not text:
            raise TypeError("option values must be non-empty strings")
        canonical_label = _normalize_text(label)
        for alias in (canonical_label, _normalize_text(text)):
            existing = aliases.get(alias)
            if existing is not None and existing != canonical_label:
                raise ValueError("options contain ambiguous normalized aliases")
            aliases[alias] = canonical_label
        labels.add(canonical_label)
    for label, text in _question_options(question).items():
        canonical_label = _normalize_text(label)
        labels.add(canonical_label)
        aliases.setdefault(canonical_label, canonical_label)
        if text:
            alias = _normalize_text(text)
            existing = aliases.get(alias)
            if existing is not None and existing != canonical_label:
                raise ValueError("question contains ambiguous normalized options")
            aliases[alias] = canonical_label
    return aliases, labels


def _question_options(question: str | None) -> dict[str, str]:
    """Parse conventional lettered choices after an explicit Options marker."""

    if question is None:
        return {}
    if not isinstance(question, str):
        raise TypeError("question must be a string when provided")
    markers = tuple(_OPTIONS_MARKER.finditer(question))
    suffix = question[markers[-1].end() :] if markers else question
    matches = tuple(_OPTION_BOUNDARY.finditer(suffix))
    labels = [match.group(1).upper() for match in matches]
    expected_labels = [chr(ord("A") + index) for index in range(len(labels))]
    if len(labels) < 2 or labels != expected_labels:
        return {}
    parsed: dict[str, str] = {}
    for index, match in enumerate(matches):
        label = match.group(1).upper()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(suffix)
        text = suffix[match.end() : end]
        text = _TRAILING_INSTRUCTION.sub("", text)
        text = text.strip(_EDGE_PUNCTUATION)
        if label in parsed:
            raise ValueError(f"question contains duplicate option label: {label}")
        parsed[label] = text
    return parsed


def _extract_option_label(value: str, labels: set[str]) -> str | None:
    """Extract one explicit answer label only for a detected multiple choice task."""

    for pattern in (_ANSWER_TAG, _PREFIX_OPTION):
        match = pattern.search(value)
        if match is not None:
            label = match.group(1).casefold()
            if label in labels:
                return label
    phrase_matches = tuple(_ANSWER_PHRASE.finditer(value))
    for match in reversed(phrase_matches):
        label = match.group(1).casefold()
        if label in labels:
            return label
    return None


def _normalize_text(value: str) -> str:
    """Apply Unicode, whitespace, case, and edge-punctuation normalization."""

    if not isinstance(value, str):
        raise TypeError("answer must be a string")
    normalized = unicodedata.normalize("NFKC", value)
    normalized = _WHITESPACE.sub(" ", normalized).strip(_EDGE_PUNCTUATION)
    return normalized.casefold()
