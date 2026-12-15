"""Tests for runtime feature switches in nuplan._fast.config and callback gating."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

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
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.planning.script.builders.main_callback_builder import build_main_multi_callback
from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback


def test_nuplan_fast_default_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST", raising=False)
    assert is_fast_enabled() is True

    monkeypatch.setenv("NUPLAN_FAST", "1")
    assert is_fast_enabled() is True

    monkeypatch.setenv("NUPLAN_FAST", "0")
    assert is_fast_enabled() is False

    monkeypatch.setenv("NUPLAN_FAST", " 0 ")
    assert is_fast_enabled() is False


def test_nuplan_fast_cpp_default_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST_CPP", raising=False)
    assert is_fast_cpp_enabled() is True

    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    assert is_fast_cpp_enabled() is False
    assert get_fast_sim_cpp() is None

    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    assert is_fast_cpp_enabled() is True


def test_metric_summary_skip_switch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NUPLAN_SKIP_METRIC_SUMMARY", raising=False)
    assert is_metric_summary_skipped() is False

    monkeypatch.setenv("NUPLAN_SKIP_METRIC_SUMMARY", "0")
    assert is_metric_summary_skipped() is False

    monkeypatch.setenv("NUPLAN_SKIP_METRIC_SUMMARY", "1")
    assert is_metric_summary_skipped() is True

    cfg: Any = OmegaConf.create(
        {
            "main_callback": {
                "metric_summary_callback": {
                    "_target_": "nuplan.planning.simulation.main_callback.metric_summary_callback.MetricSummaryCallback",
                    "metric_save_path": str(tmp_path / "metrics"),
                    "metric_aggregator_save_path": str(tmp_path / "aggregator"),
                    "summary_output_path": str(tmp_path / "summary"),
                    "pdf_file_name": "summary.pdf",
                }
            }
        }
    )

    # Default (NUPLAN_FAST=1, NUPLAN_SKIP_METRIC_SUMMARY=0): keep MetricSummaryCallback for upstream parity.
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.delenv("NUPLAN_SKIP_METRIC_SUMMARY", raising=False)
    multi_default = build_main_multi_callback(cfg)
    assert any(isinstance(cb, MetricSummaryCallback) for cb in multi_default._main_callbacks)

    # Opt-in skip (NUPLAN_FAST=1, NUPLAN_SKIP_METRIC_SUMMARY=1): skip MetricSummaryCallback.
    monkeypatch.setenv("NUPLAN_SKIP_METRIC_SUMMARY", "1")
    multi_skipped = build_main_multi_callback(cfg)
    assert not any(isinstance(cb, MetricSummaryCallback) for cb in multi_skipped._main_callbacks)

    # Strict vanilla fallback (NUPLAN_FAST=0): always keep MetricSummaryCallback even if skip var is set.
    monkeypatch.setenv("NUPLAN_FAST", "0")
    multi_vanilla = build_main_multi_callback(cfg)
    assert any(isinstance(cb, MetricSummaryCallback) for cb in multi_vanilla._main_callbacks)


def test_math_mode_default_aliases_and_context_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST", raising=False)
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)

    # Default mode is Pareto-optimal upstream-equivalent ("algo_exact")
    assert MATH_MODE_ALGO_EXACT == "algo_exact"
    assert MATH_MODE_BIT_EXACT == MATH_MODE_ALGO_EXACT
    assert MATH_MODE_MATH_EXACT == "math_exact"
    assert MATH_MODE_EXACT == MATH_MODE_MATH_EXACT
    assert get_math_mode() == MATH_MODE_ALGO_EXACT
    assert is_math_exact_mode() is False
    assert is_exact_math_mode() is False
    assert is_algo_exact_mode() is True
    assert is_bit_exact_mode() is True

    # Aliases for math_exact and algo_exact
    for alias in ("math_exact", "MATH_EXACT", "math-exact", "exact", "EXACT", " theoretical "):
        monkeypatch.setenv("NUPLAN_MATH_MODE", alias)
        assert get_math_mode() == MATH_MODE_MATH_EXACT
        assert is_math_exact_mode() is True
        assert is_algo_exact_mode() is False

    for alias in ("algo_exact", "algo-exact", "bit_exact", "bit-exact", "UPSTREAM", " parity ", "legacy", "compat", "default", ""):
        monkeypatch.setenv("NUPLAN_MATH_MODE", alias)
        assert get_math_mode() == MATH_MODE_ALGO_EXACT
        assert is_math_exact_mode() is False
        assert is_algo_exact_mode() is True

    # NUPLAN_FAST=0 forces strict vanilla upstream regardless of NUPLAN_MATH_MODE
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    monkeypatch.setenv("NUPLAN_FAST", "0")
    assert is_math_exact_mode() is False
    assert is_algo_exact_mode() is True

    # Context manager overrides env var and restores cleanly (including nesting)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    with math_mode("algo_exact") as m1:
        assert m1 == MATH_MODE_ALGO_EXACT
        assert is_math_exact_mode() is False
        assert is_algo_exact_mode() is True
        with math_mode("math_exact") as m2:
            assert m2 == MATH_MODE_MATH_EXACT
            assert is_math_exact_mode() is True
        assert is_algo_exact_mode() is True
    assert is_math_exact_mode() is True

    # Invalid values fail loudly
    monkeypatch.setenv("NUPLAN_MATH_MODE", "approx_bogus")
    with pytest.raises(ValueError, match="NUPLAN_MATH_MODE"):
        get_math_mode()
    with pytest.raises(ValueError, match="NUPLAN_MATH_MODE"):
        with math_mode("approx_bogus"):
            pass
