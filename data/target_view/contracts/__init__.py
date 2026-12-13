"""Target-view configuration and result contracts."""

from data.target_view.contracts.config import TargetViewConfig
from data.target_view.contracts.result import (
    TARGET_VIEW_RESULT_SCHEMA,
    TargetViewResult,
)

__all__ = [
    "TARGET_VIEW_RESULT_SCHEMA",
    "TargetViewConfig",
    "TargetViewResult",
]
