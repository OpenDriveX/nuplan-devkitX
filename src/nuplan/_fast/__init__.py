"""Dual-mode Pareto-optimal acceleration package for nuplan-devkitX.

Modes (controlled by ``NUPLAN_MATH_MODE`` or ``math_mode(...)``):
  - ``"algo_exact"`` (default): Pareto-optimal upstream-equivalent acceleration
    preserving original algorithms, physics models, discrete rules, and metric definitions.
  - ``"math_exact"``: continuous mathematical/physical theoretical value mode
    with Pareto-optimal C++20 solvers.

Runtime switches:
  - ``NUPLAN_FAST`` (default ``"1"``; set ``"0"`` for strict vanilla fallback)
  - ``NUPLAN_FAST_CPP`` (default ``"1"``; set ``"0"`` for pure-Python fallback)
  - ``NUPLAN_SKIP_METRIC_SUMMARY`` (default ``"0"``; set ``"1"`` to skip summary PDF)
"""

from typing import Any

from nuplan._fast.config import (
    MATH_MODE_ALGO_EXACT,
    MATH_MODE_BIT_EXACT,
    MATH_MODE_EXACT,
    MATH_MODE_MATH_EXACT,
    get_math_mode,
    is_algo_exact_mode,
    is_bit_exact_mode,
    is_exact_math_mode,
    is_fast_cpp_enabled,
    is_fast_enabled,
    is_math_exact_mode,
    is_metric_summary_skipped,
    math_mode,
    normalize_math_mode,
)
from nuplan._fast.yaml_loader import enable_fast_yaml_loader, fast_yaml_safe_load

if is_fast_enabled():
    enable_fast_yaml_loader()


def __getattr__(name: str) -> Any:
    if name == "get_fast_sim_cpp":
        from nuplan._fast.geometry_cpp import get_fast_sim_cpp

        globals()["get_fast_sim_cpp"] = get_fast_sim_cpp
        return get_fast_sim_cpp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MATH_MODE_ALGO_EXACT",
    "MATH_MODE_BIT_EXACT",
    "MATH_MODE_EXACT",
    "MATH_MODE_MATH_EXACT",
    "enable_fast_yaml_loader",
    "fast_yaml_safe_load",
    "get_fast_sim_cpp",
    "get_math_mode",
    "is_algo_exact_mode",
    "is_bit_exact_mode",
    "is_exact_math_mode",
    "is_fast_cpp_enabled",
    "is_fast_enabled",
    "is_math_exact_mode",
    "is_metric_summary_skipped",
    "math_mode",
    "normalize_math_mode",
]
