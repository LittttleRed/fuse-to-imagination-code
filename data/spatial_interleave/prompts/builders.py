"""Prompt template loaders for spatial interleave task classification."""

from __future__ import annotations

from pathlib import Path

from data.utils.text_resource import read_text_resource


_PROMPTS_ROOT = Path(__file__).resolve().parent
_DEFAULT_STATIC_SCENE_SYSTEM_TEMPLATE = (
    _PROMPTS_ROOT / "templates" / "static_scene_compatibility_system.txt"
)
INTERLEAVE_REASONING_PROMPT_VERSION = "v8"
_DEFAULT_INTERLEAVE_REASONING_SYSTEM_TEMPLATE = (
    _PROMPTS_ROOT / "templates" / "interleave_reasoning_system.txt"
)


def build_static_scene_compatibility_system_prompt(
    template_path: Path | str | None = None,
) -> str:
    """Load the strict binary static-scene compatibility system prompt."""

    prompt = read_text_resource(
        template_path or _DEFAULT_STATIC_SCENE_SYSTEM_TEMPLATE,
        strip=True,
    )
    if not prompt:
        raise ValueError("static-scene compatibility prompt must not be empty")
    return prompt


def build_interleave_reasoning_system_prompt(
    template_path: Path | str | None = None,
) -> str:
    """Load the prefix-valid verified-action replay system prompt."""

    prompt = read_text_resource(
        template_path or _DEFAULT_INTERLEAVE_REASONING_SYSTEM_TEMPLATE,
        strip=True,
    )
    if not prompt:
        raise ValueError("interleave reasoning prompt must not be empty")
    return prompt
