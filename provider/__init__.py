"""External model providers used by offline data construction."""

from __future__ import annotations

from importlib import import_module


_LAZY_EXPORT_MODULES: dict[str, str] = {
    "invoke_seedream": "provider.seedream",
    "invoke_seedream_async": "provider.seedream",
    "invoke_vlm_json": "provider.vlm",
    "invoke_vlm_json_async": "provider.vlm",
    "load_annotation_vlm_config": "provider.vlm",
    "load_hard_case_planner_vlm_config": "provider.vlm",
    "load_planner_vlm_config": "provider.vlm",
    "load_write_vlm_config": "provider.vlm",
    "load_vlm_config": "provider.vlm",
    "VLMConfig": "provider.vlm",
    "VLMJsonRetryPolicy": "provider.vlm",
    "vlm_json_request_options": "provider.vlm",
}


__all__ = list(_LAZY_EXPORT_MODULES)


def __getattr__(name: str) -> object:
    """Load public provider helpers without importing unrelated backends."""

    module_name = _LAZY_EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in interactive module discovery."""

    return sorted(set(globals()) | set(__all__))
