"""Parity and edge-case tests for MetricFileCallback, MetricAggregatorCallback, and C++ list packing."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.metrics import MetricFileFastAggregator
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback


def test_pack_numeric_list_col_c_types_and_fallbacks() -> None:
    """Verify C++ numeric list packer produces Arrow-identical ListArrays and falls back safely."""
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    pack_fn = cpp.pack_numeric_list_col_c

    # 1. Pure int64 lists with empty sublist and None outer entry
    col_i64 = [[10, 20, 30], [], None, [-5, 42]]
    packed = pack_fn(col_i64)
    assert packed is not None
    offs, vals, mask = packed
    arr = pa.ListArray.from_arrays(pa.array(offs, type=pa.int32()), pa.array(vals), mask=pa.array(mask))
    assert arr.equals(pa.array(col_i64))

    # 2. Pure float64 lists (finite & inf)
    col_f64 = [[1.5, float("inf")], [2.25, -3.5, 0.0]]
    packed_f = pack_fn(col_f64)
    assert packed_f is not None
    offs_f, vals_f, mask_f = packed_f
    assert mask_f is None
    arr_f = pa.ListArray.from_arrays(pa.array(offs_f, type=pa.int32()), pa.array(vals_f))
    assert arr_f.type == pa.list_(pa.float64())
    assert arr_f.equals(pa.array(col_f64))

    # NaN in float lists returns None so caller falls back to pandas/pyarrow from_pandas=True semantics
    assert pack_fn([[1.5, float("nan")], [2.0]]) is None
    assert pack_fn([[float("nan")], [float("nan")]]) is None
    assert pack_fn(None) is None

    # 3. Mixed int + float promotes cleanly to float64
    col_mix = [[1, 2], [3.5, 4]]
    packed_m = pack_fn(col_mix)
    assert packed_m is not None
    offs_m, vals_m, _ = packed_m
    arr_m = pa.ListArray.from_arrays(pa.array(offs_m, type=pa.int32()), pa.array(vals_m))
    assert arr_m.equals(pa.array(col_mix))

    # 4. Unsafe / edge inputs must return None so caller falls back cleanly to pa.array
    assert pack_fn([]) is None
    assert pack_fn([[], []]) is None
    assert pack_fn([[True, False]]) is None
    assert pack_fn([[1 << 80]]) is None
    assert pack_fn([["a", "b"]]) is None
    assert pack_fn([[1, None]]) is None
    assert pack_fn("not_a_list") is None


def _assert_parquet_frames_equal(df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    assert list(df1.columns) == list(df2.columns)
    assert df1.dtypes.equals(df2.dtypes), f"{df1.dtypes.to_dict()} != {df2.dtypes.to_dict()}"
    assert df1.index.equals(df2.index)
    for c in df1.columns:
        s1, s2 = df1[c], df2[c]
        if s1.dtype == object:
            for a, b in zip(s1, s2):
                if isinstance(a, np.ndarray):
                    assert isinstance(b, np.ndarray) and np.array_equal(a, b, equal_nan=True)
                else:
                    assert (pd.isna(a) and pd.isna(b)) or a == b
        else:
            assert s1.equals(s2), f"Column {c!r} mismatch"


def test_metric_file_and_aggregator_callbacks_full_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MetricFileCallback and MetricAggregatorCallback match NUPLAN_FAST=0 across standard & edge-case metrics."""
    src_dir = tmp_path / "scenario_metrics"
    src_dir.mkdir()

    # Build 20 realistic scenario pickle files covering:
    # - standard time-series metrics (direct PyArrow + C++ list packer)
    # - nullable string & float columns
    # - schema-evolution metric (fallback to pandas DataFrame)
    # - rollback case (multi-row record after single-row records)
    for i in range(20):
        scen_name = f"scen_{i:04d}"
        scen_type = "following_lane" if i % 2 == 0 else "changing_lane"
        records: List[Dict[str, Any]] = [
            {
                "log_name": f"log_{i % 3}",
                "scenario_name": scen_name,
                "scenario_type": scen_type,
                "planner_name": "IDMPlanner",
                "metric_computator": "drivable_area_compliance",
                "metric_statistics_name": "drivable_area_compliance",
                "metric_category": "Planning",
                "metric_score": float(i % 2),
                "metric_score_unit": "boolean",
                "stat_bool": True if i % 2 == 0 else False,
                "stat_int": i * 10,
                "nullable_str": None if i % 5 == 0 else f"tag_{i}",
                "nullable_flt": None if i % 4 == 0 else float(i) * 0.25,
                "time_series_unit": "meters",
                "time_series_timestamps": [[1_000_000 + t * 50_000 for t in range(15)]],
                "time_series_values": [[float(t) * 0.1 + i for t in range(15)]],
                "time_series_selected_frames": [None],
            },
            {
                "log_name": f"log_{i % 3}",
                "scenario_name": scen_name,
                "scenario_type": scen_type,
                "planner_name": "IDMPlanner",
                "metric_computator": "ego_progress",
                "metric_statistics_name": "ego_progress",
                "metric_category": "Planning",
                "metric_score": 0.5 + 0.02 * i,
                "metric_score_unit": "ratio",
                "time_series_unit": "ratio",
                "time_series_timestamps": [[1_000_000 + t * 50_000 for t in range(10)]],
                "time_series_values": [[0.1 * t for t in range(10)]],
                "time_series_selected_frames": [None],
            },
            # Schema-evolution metric: extra column appears only on odd scenarios
            {
                "log_name": f"log_{i % 3}",
                "scenario_name": scen_name,
                "scenario_type": scen_type,
                "planner_name": "IDMPlanner",
                "metric_computator": "schema_evo",
                "metric_statistics_name": "schema_evo",
                "metric_category": "Planning",
                "metric_score": 0.8,
                "metric_score_unit": "float",
                "time_series_values": [[float(i)]],
                **({"extra_col": float(i) * 2.0} if i % 2 == 1 else {}),
            },
        ]
        if i == 10:
            # Trigger try_append_fast rollback with a 2-row record
            records.append(
                {
                    "log_name": f"log_{i % 3}",
                    "scenario_name": scen_name,
                    "scenario_type": scen_type,
                    "planner_name": "IDMPlanner",
                    "metric_computator": "ego_progress",
                    "metric_statistics_name": "ego_progress",
                    "metric_category": "Planning",
                    "metric_score": 0.9,
                    "metric_score_unit": "ratio",
                    "time_series_unit": "ratio",
                    "time_series_timestamps": [[1, 2], [3, 4]],
                    "time_series_values": [[0.1, 0.2], [0.3, 0.4]],
                    "time_series_selected_frames": [None, None],
                }
            )
        with open(src_dir / f"{scen_type}_{scen_name}_IDMPlanner.pickle.temp", "wb") as f:
            pickle.dump(records, f)

    out_ref = tmp_path / "mfc_ref"
    out_fast = tmp_path / "mfc_fast"
    agg_ref = tmp_path / "agg_ref"
    agg_fast = tmp_path / "agg_fast"

    monkeypatch.setenv("NUPLAN_FAST", "0")
    MetricFileCallback(str(out_ref), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()

    monkeypatch.setenv("NUPLAN_FAST", "1")
    MetricFileCallback(str(out_fast), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()

    ref_parquets = sorted(out_ref.glob("*.parquet"))
    fast_parquets = sorted(out_fast.glob("*.parquet"))
    assert [p.name for p in ref_parquets] == [p.name for p in fast_parquets]
    for rp, fp in zip(ref_parquets, fast_parquets):
        _assert_parquet_frames_equal(pd.read_parquet(rp), pd.read_parquet(fp))

    # Aggregator callback parity
    weights = {"ego_progress": 5.0, "schema_evo": 2.0, "default": 1.0}
    mult = ["drivable_area_compliance"]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    wa_ref = WeightedAverageMetricAggregator("wa", weights, "wa.parquet", agg_ref, mult)
    MetricAggregatorCallback(str(out_ref), [wa_ref]).on_run_simulation_end()

    monkeypatch.setenv("NUPLAN_FAST", "1")
    wa_fast = WeightedAverageMetricAggregator("wa", weights, "wa.parquet", agg_fast, mult)
    MetricAggregatorCallback(str(out_fast), [wa_fast]).on_run_simulation_end()

    df_a1 = pd.read_parquet(agg_ref / "wa.parquet")
    df_a2 = pd.read_parquet(agg_fast / "wa.parquet")
    assert df_a1.equals(df_a2)

    # Subclass of WeightedAverageMetricAggregator must receive ALL columns (no column pruning)
    seen_cols: List[List[str]] = []

    class _InspectingAggregator(WeightedAverageMetricAggregator):
        def __call__(self, metric_dataframes: Dict[str, MetricStatisticsDataFrame]) -> None:
            for mdf in metric_dataframes.values():
                seen_cols.append(list(mdf.metric_statistics_dataframe.columns))
            super().__call__(metric_dataframes)

    agg_sub = tmp_path / "agg_sub"
    sub = _InspectingAggregator("sub", weights, "sub.parquet", agg_sub, mult)
    MetricAggregatorCallback(str(out_fast), [sub]).on_run_simulation_end()
    assert any("time_series_values" in cols for cols in seen_cols)

    # Single-planner query_scenarios fast-path & multi-planner fallback
    mdf = MetricStatisticsDataFrame.load_parquet(out_fast / "drivable_area_compliance.parquet")
    assert mdf.query_scenarios(planner_names=("IDMPlanner",)) is mdf.metric_statistics_dataframe
    assert mdf.query_scenarios(planner_names=("OtherPlanner",)).empty

    # Corrupted parquet file & custom parquet missing optional scenario_name column are handled gracefully
    (out_fast / "corrupt.parquet").write_bytes(b"not a parquet file")
    pd.DataFrame(
        {
            "metric_statistics_name": ["no_scen_name"],
            "scenario_type": ["following_lane"],
            "log_name": ["log_0"],
            "planner_name": ["IDMPlanner"],
            "metric_score": [1.0],
        }
    ).to_parquet(out_fast / "no_scen_name.parquet")
    agg_edge = tmp_path / "agg_edge"
    wa_edge = WeightedAverageMetricAggregator("wa_edge", weights, "wa_edge.parquet", agg_edge, mult)
    MetricAggregatorCallback(str(out_fast), [wa_edge]).on_run_simulation_end()
    assert (agg_edge / "wa_edge.parquet").exists()

    # Verify prepare_parquet_payloads rollback safety directly
    agg_buf = MetricFileFastAggregator()
    agg_buf.add_records(
        [
            {"metric_statistics_name": "m", "a": [1], "b": [1.0]},
            {"metric_statistics_name": "m", "a": 2, "b": [2.0, 3.0]},  # triggers rollback + flush
        ]
    )
    res_df = agg_buf.finalize()["m"]
    assert len(res_df) == 3
    assert list(res_df["b"]) == [1.0, 2.0, 3.0]
