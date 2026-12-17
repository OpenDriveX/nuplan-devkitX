"""Regression tests for all adversarial review findings (Blocking #1-#4 and Minor #1-#6)."""

from __future__ import annotations

import concurrent.futures
import pickle
import sqlite3
import sys
import types
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import DictConfig, OmegaConf

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.hardware import _read_text, detect_hardware_profile
from nuplan._fast.hydra_fast import fast_has_key
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.script.builders.simulation_builder import build_simulations
from nuplan.planning.script.builders.simulation_callback_builder import build_callbacks_worker
from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.utils.multithreading.worker_sequential import Sequential


# ---------------------------------------------------------------------------
# Blocking #1 + Minor #5: int64->float64 precision bounds & None arg in pack_numeric_list_col_c
# ---------------------------------------------------------------------------
def test_pack_numeric_list_col_c_precision_and_none_arg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ints outside +/-(1<<53) mixed with floats must fall back (never silently truncate); None returns None."""
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    pack_fn = cpp.pack_numeric_list_col_c

    # Minor #5: None cleanly returns None instead of TypeError
    assert pack_fn(None) is None

    # Exact boundary +/-(1<<53) is exact in IEEE-754 float64
    exact_hi = 1 << 53
    exact_lo = -(1 << 53)
    assert pack_fn([[1.0, exact_hi], [exact_lo, 2.5]]) is not None
    assert pack_fn([[exact_hi, 1.0]]) is not None

    # Blocking #1: outside +/-(1<<53) must return None in BOTH float-first (mode 2) and int-first (mode 1->2)
    assert pack_fn([[1.0, exact_hi + 1]]) is None
    assert pack_fn([[1.0, exact_lo - 1]]) is None
    assert pack_fn([[1.0, 1 << 80]]) is None
    assert pack_fn([[exact_hi + 1, 1.0]]) is None
    assert pack_fn([[exact_lo - 1, 1.0]]) is None

    # End-to-end MetricFileCallback parity: NUPLAN_FAST=1 raises ArrowInvalid identically to NUPLAN_FAST=0
    src_dir = tmp_path / "prec_src"
    src_dir.mkdir()
    rec = [
        {
            "metric_statistics_name": "prec_m",
            "metric_score": 1.0,
            "time_series_values": [[1.0, exact_hi + 1]],
        }
    ]
    with open(src_dir / "s0.pickle.temp", "wb") as f:
        pickle.dump(rec, f)

    for fast_val in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        out_dir = tmp_path / f"prec_out_{fast_val}"
        with pytest.raises(pa.ArrowInvalid):
            MetricFileCallback(str(out_dir), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()


# ---------------------------------------------------------------------------
# Blocking #2: Parquet read-back dtype/value parity on NaN float lists & scalar float null_count
# ---------------------------------------------------------------------------
def test_metric_parquet_nan_lists_and_scalar_null_counts_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All-NaN/mixed-NaN float lists and nullable/NaN scalar floats match NUPLAN_FAST=0 schema & null_count."""
    src_dir = tmp_path / "nan_src"
    src_dir.mkdir()

    cases: List[Dict[str, Any]] = [
        {
            "metric_statistics_name": "all_nan_list",
            "metric_score": float("nan"),
            "nullable_flt": None,
            "time_series_values": [[float("nan")]],
        },
        {
            "metric_statistics_name": "all_nan_list",
            "metric_score": float("nan"),
            "nullable_flt": 1.25,
            "time_series_values": [[float("nan")]],
        },
        {
            "metric_statistics_name": "nan_and_none_list",
            "metric_score": 1.0,
            "nullable_flt": None,
            "time_series_values": [[float("nan")]],
        },
        {
            "metric_statistics_name": "nan_and_none_list",
            "metric_score": 2.0,
            "nullable_flt": 3.5,
            "time_series_values": [None],
        },
        {
            "metric_statistics_name": "empty_and_nan_list",
            "metric_score": 0.5,
            "nullable_flt": float("nan"),
            "time_series_values": [[]],
        },
        {
            "metric_statistics_name": "empty_and_nan_list",
            "metric_score": 0.75,
            "nullable_flt": 2.0,
            "time_series_values": [[float("nan")]],
        },
        {
            "metric_statistics_name": "mixed_finite_nan_list",
            "metric_score": 0.25,
            "nullable_flt": None,
            "time_series_values": [[1.5, float("nan")]],
        },
        {
            "metric_statistics_name": "mixed_finite_nan_list",
            "metric_score": 0.5,
            "nullable_flt": 4.25,
            "time_series_values": [[2.0, 3.0]],
        },
        # Pure finite float lists (hits C++ fast path) WITH nullable/NaN scalar float columns
        {
            "metric_statistics_name": "fast_list_nullable_scalar",
            "metric_score": float("nan"),
            "nullable_flt": None,
            "time_series_values": [[1.0, 2.0]],
        },
        {
            "metric_statistics_name": "fast_list_nullable_scalar",
            "metric_score": float("nan"),
            "nullable_flt": 1.25,
            "time_series_values": [[3.0, 4.0]],
        },
    ]
    for idx, rec in enumerate(cases):
        with open(src_dir / f"r{idx:02d}.pickle.temp", "wb") as f:
            pickle.dump([rec], f)

    out_ref = tmp_path / "nan_ref"
    out_fast = tmp_path / "nan_fast"

    monkeypatch.setenv("NUPLAN_FAST", "0")
    MetricFileCallback(str(out_ref), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()

    monkeypatch.setenv("NUPLAN_FAST", "1")
    MetricFileCallback(str(out_fast), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()

    ref_files = sorted(out_ref.glob("*.parquet"))
    fast_files = sorted(out_fast.glob("*.parquet"))
    assert [p.name for p in ref_files] == [p.name for p in fast_files]

    for rp, fp in zip(ref_files, fast_files):
        t_ref = pq.read_table(rp)
        t_fast = pq.read_table(fp)
        assert t_ref.column_names == t_fast.column_names
        for col in t_ref.column_names:
            c_ref = t_ref.column(col)
            c_fast = t_fast.column(col)
            assert c_ref.type == c_fast.type, f"{rp.name}.{col}: {c_ref.type} != {c_fast.type}"
            assert c_ref.null_count == c_fast.null_count, (
                f"{rp.name}.{col}: null_count {c_ref.null_count} != {c_fast.null_count}"
            )

        df_ref = pd.read_parquet(rp)
        df_fast = pd.read_parquet(fp)
        assert df_ref.dtypes.equals(df_fast.dtypes), f"{rp.name} dtypes mismatch"
        for col in df_ref.columns:
            s1, s2 = df_ref[col], df_fast[col]
            if s1.dtype == object:
                for a, b in zip(s1, s2):
                    if isinstance(a, np.ndarray):
                        assert isinstance(b, np.ndarray)
                        assert a.dtype == b.dtype
                        assert len(a) == len(b)
                        for xa, xb in zip(a, b):
                            assert (pd.isna(xa) and pd.isna(xb)) or xa == xb
                    else:
                        assert (pd.isna(a) and pd.isna(b)) or a == b
            else:
                assert s1.equals(s2), f"{rp.name}.{col} value mismatch"


# ---------------------------------------------------------------------------
# Blocking #3: Corrupt / partial-schema SQLite DBs must raise identically to NUPLAN_FAST=0
# ---------------------------------------------------------------------------
def test_discovery_raises_on_corrupt_and_partial_schema_dbs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Corrupt files and partial-schema DBs must never silently return [] in NUPLAN_FAST=1."""
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"definitely not a sqlite database header!!")

    # Partial schema: has log & lidar (empty!), missing lidar_pc/scene/scenario_tag/ego_pose/image
    partial_empty_log = tmp_path / "partial_empty_log.db"
    conn = sqlite3.connect(str(partial_empty_log))
    conn.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, map_version TEXT);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT);
        """
    )
    conn.commit()
    conn.close()

    # Partial schema: has log/lidar/scene/lidar_pc/scenario_tag, missing ego_pose & image
    partial_no_ep_img = tmp_path / "partial_no_ep_img.db"
    conn = sqlite3.connect(str(partial_no_ep_img))
    conn.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, map_version TEXT);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, name TEXT, goal_ego_pose_token BLOB);
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, timestamp INTEGER, lidar_token BLOB, scene_token BLOB, ego_pose_token BLOB
        );
        CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT);
        """
    )
    conn.commit()
    conn.close()

    filter_cases = [
        ([], None, None, True, False),
        (None, [], None, True, False),
        (None, None, [], True, False),
        (None, None, ["no_such_map"], True, False),
        ([b"\x00" * 16], None, None, True, False),
        (None, ["some_type"], None, True, False),
    ]
    for f_toks_raw, f_types, f_maps, inc_inv, inc_cam in filter_cases:
        f_toks = [t.hex() for t in f_toks_raw] if f_toks_raw is not None else None
        for db_p, expected_exc in (
            (corrupt_db, sqlite3.DatabaseError),
            (partial_empty_log, sqlite3.OperationalError),
        ):
            for mode in ("0", "1"):
                monkeypatch.setenv("NUPLAN_FAST", mode)
                with pytest.raises(expected_exc):
                    list(get_scenarios_from_db(str(db_p), f_toks, f_types, f_maps, inc_inv, inc_cam))

    # Missing ego_pose when include_invalid_mission_goals=False, and missing image when include_cameras=True
    for inc_inv, inc_cam in ((False, False), (True, True)):
        for mode in ("0", "1"):
            monkeypatch.setenv("NUPLAN_FAST", mode)
            with pytest.raises(sqlite3.OperationalError):
                list(get_scenarios_from_db(str(partial_no_ep_img), None, None, ["no_such_map"], inc_inv, inc_cam))

    # NuPlanScenarioBuilder.get_scenarios must also propagate the error (not silently return [])
    builder = NuPlanScenarioBuilder(
        data_root=str(tmp_path),
        map_root=str(tmp_path),
        sensor_root="",
        db_files=[str(corrupt_db)],
        map_version="v1",
        verbose=False,
    )
    flt = ScenarioFilter(
        scenario_types=None,
        scenario_tokens=[],
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=None,
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=None,
        ego_start_speed_threshold=None,
        ego_stop_speed_threshold=None,
        speed_noise_tolerance=None,
        expand_scenarios=False,
        remove_invalid_goals=False,
        shuffle=False,
    )
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with pytest.raises(sqlite3.DatabaseError):
        builder.get_scenarios(flt, Sequential())


# ---------------------------------------------------------------------------
# Blocking #4: Metrics I/O ThreadPools must respect NUPLAN_MAX_WORKERS (no hard floor of 8)
# ---------------------------------------------------------------------------
def test_metric_callbacks_respect_low_worker_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MetricFileCallback and MetricAggregatorCallback must not floor ThreadPoolExecutor max_workers to 8."""
    src_dir = tmp_path / "io_src"
    src_dir.mkdir()
    for i in range(4):
        recs = [
            {
                "log_name": "log_0",
                "scenario_name": f"sc_{i}",
                "scenario_type": "t0",
                "planner_name": "IDMPlanner",
                "metric_computator": f"m_{m}",
                "metric_statistics_name": f"m_{m}",
                "metric_category": "Planning",
                "metric_score": 1.0,
                "metric_score_unit": "float",
                "time_series_values": [[1.0, 2.0]],
            }
            for m in range(12)
        ]
        with open(src_dir / f"s{i}.pickle.temp", "wb") as f:
            pickle.dump(recs, f)

    seen_max_workers: List[int] = []
    orig_tpe = concurrent.futures.ThreadPoolExecutor

    class _TrackingTPE(orig_tpe):  # type: ignore[misc,valid-type]
        def __init__(self, max_workers: Any = None, *args: Any, **kwargs: Any) -> None:
            seen_max_workers.append(int(max_workers))
            super().__init__(max_workers=max_workers, *args, **kwargs)

    # NUPLAN_MAX_WORKERS=2 -> max_workers MUST be 2 (never 8!)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "2")
    out_2 = tmp_path / "mfc_2"
    agg_2 = tmp_path / "agg_2"
    with mock.patch("concurrent.futures.ThreadPoolExecutor", _TrackingTPE):
        MetricFileCallback(str(out_2), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
        wa = WeightedAverageMetricAggregator("wa", {"default": 1.0}, "wa.parquet", agg_2, [])
        MetricAggregatorCallback(str(out_2), [wa]).on_run_simulation_end()

    assert seen_max_workers == [2, 2], f"Expected [2, 2] pool workers, got {seen_max_workers}"

    # NUPLAN_MAX_WORKERS=1 -> runs sequentially with ZERO ThreadPoolExecutor spawns
    seen_max_workers.clear()
    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "1")
    out_1 = tmp_path / "mfc_1"
    agg_1 = tmp_path / "agg_1"
    with mock.patch("concurrent.futures.ThreadPoolExecutor", _TrackingTPE):
        MetricFileCallback(str(out_1), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
        wa1 = WeightedAverageMetricAggregator("wa", {"default": 1.0}, "wa.parquet", agg_1, [])
        MetricAggregatorCallback(str(out_1), [wa1]).on_run_simulation_end()

    assert seen_max_workers == [], f"Expected 0 thread pools when NUPLAN_MAX_WORKERS=1, got {seen_max_workers}"


# ---------------------------------------------------------------------------
# Minor #1: Corrupt non-UTF-8 sysfs/cgroup file must not crash _read_text / detect_hardware_profile
# ---------------------------------------------------------------------------
def test_hardware_read_text_handles_non_utf8(tmp_path: Path) -> None:
    """Corrupt non-UTF-8 sysfs/cgroup files must return None cleanly."""
    bad_file = tmp_path / "bad_utf8"
    bad_file.write_bytes(b"\xff\xfe\x80\x81invalid")
    assert _read_text(bad_file) is None

    # Corrupt cpu.max and thread_siblings_list must fall back cleanly
    sysfs = tmp_path / "sys_cpu"
    topo = sysfs / "cpu0" / "topology"
    topo.mkdir(parents=True)
    (topo / "thread_siblings_list").write_bytes(b"\xff\xfe")
    cg = tmp_path / "cgroup"
    cg.mkdir()
    (cg / "cpu.max").write_bytes(b"\x80\xff")
    (cg / "memory.max").write_bytes(b"\x80\xff")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_bytes(b"\xff\xfe")

    prof = detect_hardware_profile(sysfs_cpu_root=sysfs, cgroup_root=cg, proc_cgroup_path=proc_cg)
    assert prof.effective_physical_cpus >= 1


# ---------------------------------------------------------------------------
# Minor #2: simulation_builder handles empty scenarios and None callback/planner/observation
# ---------------------------------------------------------------------------
def test_build_simulations_empty_scenarios_with_none_sections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """build_simulations with 0 scenarios and None callback/planner/observation returns [] cleanly."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_SIMULATION_ALLOW_ANY_BUILDER", "1")
    cfg = OmegaConf.create(
        {
            "scenario_builder": {"_target_": "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder.NuPlanScenarioBuilder"},
            "output_dir": str(tmp_path),
            "distributed_timeout_seconds": 10,
            "distributed_mode": "SINGLE_NODE",
            "run_metric": False,
            "callback": None,
            "planner": None,
            "observation": None,
            "ego_controller": None,
            "simulation_time_controller": None,
        }
    )
    with mock.patch(
        "nuplan.planning.script.builders.simulation_builder.DistributedScenarioFilter.get_scenarios",
        return_value=[],
    ):
        runners = build_simulations(cfg=cfg, worker=Sequential(), callbacks=[])
    assert runners == []


# ---------------------------------------------------------------------------
# Minor #3: build_callbacks_worker clamps to >= 1 on 1-core hosts
# ---------------------------------------------------------------------------
def test_build_callbacks_worker_single_core_host() -> None:
    """On a 1-core host, build_callbacks_worker must clamp to >= 1 instead of crashing with max_workers=0."""
    cfg = DictConfig(
        {
            "worker": {"_target_": "nuplan.planning.utils.multithreading.worker_sequential.Sequential"},
            "number_of_cpus_allocated_per_simulation": 1,
            "max_callback_workers": "auto",
            "disable_callback_parallelization": False,
        }
    )
    with mock.patch(
        "nuplan.planning.utils.multithreading.worker_pool.WorkerResources.current_node_cpu_count",
        return_value=1,
    ):
        pool = build_callbacks_worker(cfg)
    assert pool is not None
    assert pool.number_of_threads == 1


# ---------------------------------------------------------------------------
# Minor #4: worker_ray restores torch.get_num_threads() in driver after ray.init
# ---------------------------------------------------------------------------
def test_worker_ray_restores_driver_torch_num_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """initialize_ray must restore driver's torch.set_num_threads() in finally even when ray.init raises."""
    thread_state = {"n": 8, "calls": []}

    fake_torch = types.ModuleType("torch")
    fake_torch_cuda = types.ModuleType("torch.cuda")
    fake_torch_cuda.is_available = lambda: False  # type: ignore[attr-defined]
    fake_torch_cuda.device_count = lambda: 0  # type: ignore[attr-defined]
    fake_torch.cuda = fake_torch_cuda  # type: ignore[attr-defined]
    fake_torch.get_num_threads = lambda: thread_state["n"]  # type: ignore[attr-defined]

    def _set_num_threads(val: int) -> None:
        thread_state["calls"].append(val)
        thread_state["n"] = val

    fake_torch.set_num_threads = _set_num_threads  # type: ignore[attr-defined]

    fake_ray = types.ModuleType("ray")
    fake_ray.ObjectRef = object  # type: ignore[attr-defined]
    fake_ray.init = mock.MagicMock(side_effect=RuntimeError("simulated ray init error"))  # type: ignore[attr-defined]
    fake_ray.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_ray_exc = types.ModuleType("ray.exceptions")
    fake_ray_exc.RayTaskError = RuntimeError  # type: ignore[attr-defined]
    fake_ray_rf = types.ModuleType("ray.remote_function")
    fake_ray_rf.RemoteFunction = object  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.cuda", fake_torch_cuda)
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.exceptions", fake_ray_exc)
    monkeypatch.setitem(sys.modules, "ray.remote_function", fake_ray_rf)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delitem(sys.modules, "nuplan.planning.utils.multithreading.worker_ray", raising=False)

    from nuplan.planning.utils.multithreading.worker_ray import initialize_ray

    with pytest.raises(RuntimeError, match="simulated ray init error"):
        initialize_ray(threads_per_node=2, use_distributed=False, single_thread_blas=True)

    # Driver thread count was lowered to 1 during ray.init and restored to 8 in finally!
    assert thread_state["calls"] == [1, 8]
    assert thread_state["n"] == 8


# ---------------------------------------------------------------------------
# Minor #6: fast_has_key matches OmegaConf on Enum-keyed DictConfigs
# ---------------------------------------------------------------------------
def test_fast_has_key_enum_dictconfig_parity() -> None:
    """fast_has_key must match `key in cfg` for structured and unstructured Enum-keyed DictConfigs."""

    class Color(Enum):
        FOO = 1
        BAR = 2

    class IntColor(IntEnum):
        FOO = 1

    class StrColor(str, Enum):
        FOO = "FOO"

    cfgs = [
        DictConfig({Color.FOO: 1}, key_type=Color),
        OmegaConf.create({Color.FOO: 1}),
        OmegaConf.create({IntColor.FOO: 1}),
        OmegaConf.create({StrColor.FOO: 1}),
        DictConfig({StrColor.FOO: 1}, key_type=StrColor),
    ]
    for cfg in cfgs:
        for key in ("FOO", "BAR", "MISSING", Color.FOO, Color.BAR, IntColor.FOO, StrColor.FOO):
            try:
                expected = key in cfg
            except Exception:
                continue
            assert fast_has_key(cfg, key) == expected, f"Mismatch for cfg={cfg!r}, key={key!r}"
