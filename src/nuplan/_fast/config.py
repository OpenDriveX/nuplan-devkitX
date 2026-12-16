"""Runtime feature and math-mode switches for nuplan-devkitX.

Environment variables:
  - ``NUPLAN_MATH_MODE``: selects numerical semantics when ``NUPLAN_FAST`` is
    enabled. Defaults to ``"algo_exact"`` (Pareto-optimal upstream-equivalent
    acceleration preserving original algorithms, physics models, discrete rules,
    and metric definitions; aliases: ``""``, ``"algo-exact"``, ``"bit_exact"``,
    ``"bit-exact"``, ``"upstream"``, ``"parity"``, ``"legacy"``, ``"compat"``,
    ``"default"``). Set to ``"math_exact"`` (aliases: ``"math-exact"``,
    ``"exact"``, ``"theoretical"``) for continuous mathematical/physical
    theoretical value mode with Pareto-optimal C++20 solvers.
  - ``NUPLAN_FAST``: enabled by default when unset (``"1"``). Set to ``"0"`` to
    force strict vanilla upstream Python code paths.
  - ``NUPLAN_FAST_CPP``: enabled by default when unset (``"1"``). Set to ``"0"``
    to disable the optional C++20 extension and use the pure-Python fast path.
  - ``NUPLAN_SKIP_METRIC_SUMMARY``: disabled by default when unset (``"0"``) so
    ``summary.pdf`` is generated just like upstream. Set to ``"1"`` (while
    ``NUPLAN_FAST`` is enabled) to skip ``MetricSummaryCallback``.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Iterator, Optional

MATH_MODE_ALGO_EXACT = "algo_exact"
MATH_MODE_MATH_EXACT = "math_exact"
MATH_MODE_EXACT = MATH_MODE_MATH_EXACT  # Backwards-compatible alias
MATH_MODE_BIT_EXACT = MATH_MODE_ALGO_EXACT  # Backwards-compatible alias

_MATH_EXACT_ALIASES = frozenset({"math_exact", "math-exact", "exact", "theoretical"})
_ALGO_EXACT_ALIASES = frozenset(
    {"", "algo_exact", "algo-exact", "bit_exact", "bit-exact", "upstream", "parity", "legacy", "compat", "default"}
)

_MATH_MODE_OVERRIDE: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "nuplan_math_mode_override", default=None
)
_OVERRIDE_DEPTH: int = 0

_ENV_DATA = getattr(os.environ, "_data", None)
_ENV_ENCODEKEY = getattr(os.environ, "encodekey", None)
_ENV_DATA_IS_BYTES = (
    isinstance(_ENV_DATA, dict)
    and callable(_ENV_ENCODEKEY)
    and isinstance(_ENV_ENCODEKEY("A"), bytes)
)

_KEY_FAST_B = b"NUPLAN_FAST"
_KEY_FAST_CPP_B = b"NUPLAN_FAST_CPP"
_KEY_MATH_MODE_B = b"NUPLAN_MATH_MODE"
_KEY_SKIP_SUMMARY_B = b"NUPLAN_SKIP_METRIC_SUMMARY"
_ZERO_B = b"0"
_ONE_B = b"1"
_ALGO_EXACT_B = b"algo_exact"
_BIT_EXACT_B = b"bit_exact"
_MATH_EXACT_B = b"math_exact"
_EXACT_B = b"exact"


def normalize_math_mode(mode: str) -> str:
    """Normalize a user-supplied math mode string to ``"algo_exact"`` or ``"math_exact"``."""
    key = mode.strip().lower()
    if key in _ALGO_EXACT_ALIASES:
        return MATH_MODE_ALGO_EXACT
    if key in _MATH_EXACT_ALIASES:
        return MATH_MODE_MATH_EXACT
    raise ValueError(
        f"Invalid NUPLAN_MATH_MODE={mode!r}; expected 'algo_exact' (default) or 'math_exact'."
    )


if _ENV_DATA_IS_BYTES:
    _ENV_GET = _ENV_DATA.get

    def is_fast_enabled(_env_get=_ENV_GET) -> bool:
        """Return True unless ``NUPLAN_FAST`` is explicitly set to ``"0"``."""
        raw = _env_get(_KEY_FAST_B)
        if raw is None or raw == _ONE_B:
            return True
        return raw != _ZERO_B and raw.strip() != _ZERO_B

    def is_fast_cpp_enabled(_env_get=_ENV_GET) -> bool:
        """Return True unless ``NUPLAN_FAST_CPP`` is explicitly set to ``"0"``."""
        raw = _env_get(_KEY_FAST_CPP_B)
        if raw is None or raw == _ONE_B:
            return True
        return raw != _ZERO_B and raw.strip() != _ZERO_B

    def get_math_mode(_env_get=_ENV_GET) -> str:
        """Return active math mode: ``"algo_exact"`` (default) or ``"math_exact"``."""
        if _OVERRIDE_DEPTH:
            override = _MATH_MODE_OVERRIDE.get()
            if override is not None:
                return override
        raw = _env_get(_KEY_MATH_MODE_B)
        if raw is None or raw == _ALGO_EXACT_B or raw == _BIT_EXACT_B:
            return MATH_MODE_ALGO_EXACT
        if raw == _MATH_EXACT_B or raw == _EXACT_B:
            return MATH_MODE_MATH_EXACT
        return normalize_math_mode(raw.decode("utf-8", errors="replace"))

    def is_math_exact_mode(_env_get=_ENV_GET) -> bool:
        """Return True when ``NUPLAN_FAST`` is enabled and active math mode is ``"math_exact"``."""
        raw_fast = _env_get(_KEY_FAST_B)
        if raw_fast is not None and raw_fast != _ONE_B and (raw_fast == _ZERO_B or raw_fast.strip() == _ZERO_B):
            return False
        if _OVERRIDE_DEPTH:
            override = _MATH_MODE_OVERRIDE.get()
            if override is not None:
                return override == MATH_MODE_MATH_EXACT
        raw_mode = _env_get(_KEY_MATH_MODE_B)
        if raw_mode is None or raw_mode == _ALGO_EXACT_B or raw_mode == _BIT_EXACT_B:
            return False
        if raw_mode == _MATH_EXACT_B or raw_mode == _EXACT_B:
            return True
        return normalize_math_mode(raw_mode.decode("utf-8", errors="replace")) == MATH_MODE_MATH_EXACT

    def is_metric_summary_skipped(_env_get=_ENV_GET) -> bool:
        """Return True iff ``NUPLAN_SKIP_METRIC_SUMMARY=1`` (opt-in; default False)."""
        raw = _env_get(_KEY_SKIP_SUMMARY_B)
        if raw is None or raw == _ZERO_B:
            return False
        return raw == _ONE_B or raw.strip() == _ONE_B

else:

    def is_fast_enabled() -> bool:
        """Return True unless ``NUPLAN_FAST`` is explicitly set to ``"0"``."""
        return os.environ.get("NUPLAN_FAST", "1").strip() != "0"

    def is_fast_cpp_enabled() -> bool:
        """Return True unless ``NUPLAN_FAST_CPP`` is explicitly set to ``"0"``."""
        return os.environ.get("NUPLAN_FAST_CPP", "1").strip() != "0"

    def get_math_mode() -> str:
        """Return active math mode: ``"algo_exact"`` (default) or ``"math_exact"``."""
        override = _MATH_MODE_OVERRIDE.get()
        if override is not None:
            return override
        raw = os.environ.get("NUPLAN_MATH_MODE")
        if raw is None:
            return MATH_MODE_ALGO_EXACT
        return normalize_math_mode(raw)

    def is_math_exact_mode() -> bool:
        """Return True when ``NUPLAN_FAST`` is enabled and active math mode is ``"math_exact"``."""
        return is_fast_enabled() and get_math_mode() == MATH_MODE_MATH_EXACT

    def is_metric_summary_skipped() -> bool:
        """Return True iff ``NUPLAN_SKIP_METRIC_SUMMARY=1`` (opt-in; default False)."""
        return os.environ.get("NUPLAN_SKIP_METRIC_SUMMARY", "0").strip() == "1"


is_exact_math_mode = is_math_exact_mode


def is_algo_exact_mode() -> bool:
    """Return True when upstream-equivalent ``algo_exact`` semantics are active."""
    return not is_math_exact_mode()


is_bit_exact_mode = is_algo_exact_mode


@contextlib.contextmanager
def math_mode(mode: str) -> Iterator[str]:
    """Thread- and async-safe context manager overriding ``NUPLAN_MATH_MODE``."""
    global _OVERRIDE_DEPTH
    canonical = normalize_math_mode(mode)
    _OVERRIDE_DEPTH += 1
    token = _MATH_MODE_OVERRIDE.set(canonical)
    try:
        yield canonical
    finally:
        _MATH_MODE_OVERRIDE.reset(token)
        _OVERRIDE_DEPTH -= 1
