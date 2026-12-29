"""Comprehensive R15 tests for native C++20 closed-loop evaluation, metric handoff, and lazy imports."""

from __future__ import annotations

import os
import pathlib
import pickle
import sqlite3
import subprocess
import sys
import types
from typing import Any, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nuplan._fast.hardware import HardwareProfile, WorkerPlan
from nuplan._fast.metric_handoff import (
    PROJECTED_AGG_COLUMNS,
    consume_pending_metric_handoff,
    is_metric_file_handoff_active,
    is_parquet_handoff_active,
    lookup_written_metric_parquets,
    metric_file_handoff_context,
    publish_written_metric_parquets,
    submit_metric_file_records,
    submit_metric_file_tables,
)
from nuplan._fast.native_eval import (
    _has_callable_instance_override,
    _resolve_native_threads,
    try_fast_execute_nuplan_runners,
)
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential


def test_zero_heavy_imports_on_eval_entrypoints() -> None:
    """Core eval entrypoints must not eagerly import ray, torch, scipy, geopandas, or pyproj."""
    code = (
        "import sys\n"
        "from nuplan.common.utils.seed import seed_everything\n"
        "from nuplan.common.maps.maps_datatypes import SemanticMapLayer\n"
        "from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB\n"
        "from nuplan.database.utils.measure import angle_diff\n"
        "from nuplan.planning.script.builders.simulation_builder import build_simulations\n"
        "from nuplan.planning.script.builders.simulation_callback_builder import (\n"
        "    build_callbacks_worker, build_simulation_callbacks\n"
        ")\n"
        "from nuplan.planning.script.utils import run_runners, set_up_common_builder\n"
        "bad = [m for m in ('ray', 'torch', 'scipy', 'geopandas', 'pyproj') if m in sys.modules]\n"
        "assert not bad, f'Unexpected eager heavy imports: {bad}'\n"
        "assert abs(angle_diff(0.2, -0.1, 2 * 3.141592653589793) - 0.3) < 1e-12\n"
        "# PEP-562 lazy VectorLayer resolution must still work on demand:\n"
        "from nuplan.common.maps.maps_datatypes import VectorLayer\n"
        "import geopandas as gpd\n"
        "assert VectorLayer is gpd.GeoDataFrame\n"
        "print('ZERO_IMPORT_OK')\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ZERO_IMPORT_OK" in proc.stdout


def test_metric_handoff_scoping_and_disk_invalidation(tmp_path: pathlib.Path) -> None:
    """Metric handoff is strictly run-scoped, cleans up on exit, and invalidates on any disk change."""
    mdir = tmp_path / "metric_temp"
    odir = tmp_path / "metrics_out"
    mdir.mkdir()
    odir.mkdir()

    # Inactive outside context
    assert not is_metric_file_handoff_active(mdir)
    assert not is_parquet_handoff_active(odir)
    dummy_tbl = pa.table({"metric_score": [1.0]})
    assert not submit_metric_file_tables(mdir, {"m1": dummy_tbl})
    assert not submit_metric_file_records(mdir, [[{"metric_score": 1.0}]])

    # Active inside context (including nested refcounting)
    with metric_file_handoff_context([mdir], [odir]):
        assert is_metric_file_handoff_active(mdir)
        assert is_parquet_handoff_active(odir)
        with metric_file_handoff_context([mdir], [odir]):
            assert submit_metric_file_tables(mdir, {"m1": dummy_tbl})
            assert submit_metric_file_records(mdir, [[{"metric_score": 2.0}]])
        # Still active in outer context
        assert is_metric_file_handoff_active(mdir)
        tables, recs = consume_pending_metric_handoff(mdir)
        assert "m1" in tables and len(tables["m1"]) == 1
        assert len(recs) == 1

        # Disk-stamped parquet handoff validation
        pq_path = odir / "ego_is_comfortable.parquet"
        df = pd.DataFrame(
            {
                "metric_statistics_name": ["ego_is_comfortable"],
                "scenario_name": ["s0"],
                "scenario_type": ["t0"],
                "log_name": ["l0"],
                "planner_name": ["IDMPlanner"],
                "metric_score": [1.0],
            }
        )
        df.to_parquet(pq_path)
        st = os.stat(pq_path)
        publish_written_metric_parquets(
            odir,
            {os.path.realpath(str(pq_path)): (st.st_mtime_ns, st.st_size, "ego_is_comfortable", df)},
        )
        hit = lookup_written_metric_parquets(odir, [pq_path], PROJECTED_AGG_COLUMNS)
        assert hit is not None and "ego_is_comfortable" in hit

        # Extra untracked file invalidates handoff
        extra = odir / "extra.parquet"
        df.to_parquet(extra)
        assert lookup_written_metric_parquets(odir, [pq_path, extra], PROJECTED_AGG_COLUMNS) is None
        extra.unlink()

        # File size mutation invalidates handoff
        df2 = pd.DataFrame(
            {
                "metric_statistics_name": ["ego_is_comfortable", "ego_is_comfortable"],
                "scenario_name": ["s0", "s1_mutated_scenario_name"],
                "scenario_type": ["t0", "t1_other_type"],
                "log_name": ["l0", "l1_other_log"],
                "planner_name": ["IDMPlanner", "OtherPlanner"],
                "metric_score": [1.0, 0.25],
            }
        )
        df2.to_parquet(pq_path)
        assert lookup_written_metric_parquets(odir, [pq_path], PROJECTED_AGG_COLUMNS) is None

        # Re-publish and verify mtime-only mutation also invalidates handoff
        st2 = os.stat(pq_path)
        publish_written_metric_parquets(
            odir,
            {os.path.realpath(str(pq_path)): (st2.st_mtime_ns, st2.st_size, "ego_is_comfortable", df2)},
        )
        assert lookup_written_metric_parquets(odir, [pq_path], PROJECTED_AGG_COLUMNS) is not None
        os.utime(pq_path, ns=(st2.st_atime_ns, st2.st_mtime_ns + 1_000_000))
        assert lookup_written_metric_parquets(odir, [pq_path], PROJECTED_AGG_COLUMNS) is None

    # Exited context -> completely cleared, zero cross-run state
    assert not is_metric_file_handoff_active(mdir)
    assert not is_parquet_handoff_active(odir)
    assert lookup_written_metric_parquets(odir, [pq_path], PROJECTED_AGG_COLUMNS) is None


def test_native_eval_eligibility_and_thread_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify env toggles, manual thread overrides, and strict subclass/override rejection."""
    # 1. Empty runners -> None
    assert try_fast_execute_nuplan_runners([], worker=Sequential()) is None

    # 2. Env toggles -> None
    dummy_runner = MagicMock()
    for var in ("NUPLAN_FAST", "NUPLAN_FAST_CPP", "NUPLAN_FAST_NATIVE_EVAL"):
        monkeypatch.setenv(var, "0")
        assert try_fast_execute_nuplan_runners([dummy_runner], worker=Sequential()) is None
        monkeypatch.delenv(var, raising=False)

    # 3. Instance callable override detection
    class _Plain:
        def __init__(self) -> None:
            self.x = 1

        def method(self) -> int:
            return self.x

    p = _Plain()
    assert not _has_callable_instance_override(p)
    p.method = lambda: 2  # type: ignore[method-assign]
    assert _has_callable_instance_override(p)

    # 4. Thread resolution respects Sequential, manual max_workers, num_cpus, and auto physical cores
    assert _resolve_native_threads(Sequential(), num_cpus=None, n_specs=100) == 1

    # Custom worker pool -> None (defer to Layer A)
    assert _resolve_native_threads(object(), num_cpus=None, n_specs=10) is None

    # Manual max_workers must be honored verbatim (not bumped up to effective_physical_cpus)
    w_manual = SingleMachineParallelExecutor(use_process_pool=False, max_workers=3)
    assert _resolve_native_threads(w_manual, num_cpus=None, n_specs=100) == 3
    assert _resolve_native_threads(w_manual, num_cpus=None, n_specs=2) == 2

    # Auto mode scales up to effective_physical_cpus and respects num_cpus
    w_auto = SingleMachineParallelExecutor(use_process_pool=False, max_workers=4)
    w_auto._worker_plan = WorkerPlan(
        max_workers=4,
        use_process_pool=False,
        mp_start_method=None,
        single_thread_blas=True,
        city_grouped=False,
        cpu_ceiling=16,
        ram_ceiling=16,
        worker_env={},
        manual_max_workers=False,
        profile=HardwareProfile(
            logical_cpus=32,
            physical_cpus=16,
            cgroup_cpu_quota=None,
            effective_physical_cpus=16.0,
            host_total_ram_bytes=64 << 30,
            host_available_ram_bytes=48 << 30,
            cgroup_memory_limit_bytes=None,
            available_ram_bytes=48 << 30,
            affinity_cpus=tuple(range(16)),
        ),
    )
    assert _resolve_native_threads(w_auto, num_cpus=None, n_specs=100) == 16
    assert _resolve_native_threads(w_auto, num_cpus=2, n_specs=100) == 8
    assert _resolve_native_threads(w_auto, num_cpus=None, n_specs=5) == 5


def test_sqlite_wal_and_corrupt_db_fallback(tmp_path: pathlib.Path) -> None:
    """WAL-mode DBs and corrupt DBs must fall back cleanly to sqlite3 without crashing."""
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    # 1. Corrupt DB file -> must not crash (returns empty or raises clean Python exception)
    bad_db = tmp_path / "corrupt.db"
    bad_db.write_bytes(b"not a real sqlite database file at all" * 200)
    disc_fn = getattr(cpp, "discover_scenarios_batch_c", None)
    if disc_fn is not None:
        try:
            res = disc_fn([str(bad_db)], None, None, None, False, False, 1)
            assert isinstance(res, list) and len(res) == 0
        except Exception:
            pass  # clean SQLite error is also acceptable

    # 2. WAL-mode minimal DB with full nuPlan schema -> mmap reader detects -wal and falls back to sqlite3
    wal_db = tmp_path / "wal_test.db"
    conn = sqlite3.connect(str(wal_db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, map_version TEXT);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, name TEXT, goal_ego_pose_token BLOB);
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT);
        CREATE TABLE image (token BLOB PRIMARY KEY, ego_pose_token BLOB, camera_token BLOB, timestamp INTEGER);
        """
    )
    conn.execute("INSERT INTO log VALUES (X'0102030405060708', 'us-nv-las-vegas-strip')")
    conn.execute("INSERT INTO lidar VALUES (X'1112131415161718', X'0102030405060708', 'MergedPointCloud')")
    conn.execute("INSERT INTO ego_pose VALUES (X'c1c2c3c4c5c6c7c8', 1000000, 1,2,0, 1,0,0,0, 0,0,0, 0,0,0)")
    # nuPlan excludes the first 2 and last 2 scenes by name; insert 5 scenes and put WAL row in scene-02
    for si in range(5):
        st = (si + 1).to_bytes(8, "big")
        conn.execute("INSERT INTO scene VALUES (?, ?, X'c1c2c3c4c5c6c7c8')", (st, f"scene-{si:02d}"))
    conn.commit()
    # Write scenario row into WAL (uncheckpointed while conn stays open)
    conn.execute(
        "INSERT INTO lidar_pc VALUES (X'a1a2a3a4a5a6a7a8', NULL, NULL, "
        "X'c1c2c3c4c5c6c7c8', X'1112131415161718', ?, '', 1000000)",
        ((3).to_bytes(8, "big"),),
    )
    conn.execute("INSERT INTO scenario_tag VALUES (X'd1d2d3d4d5d6d7d8', X'a1a2a3a4a5a6a7a8', 'following_lane_with_lead')")
    conn.commit()
    try:
        if disc_fn is not None:
            per_db = disc_fn([str(wal_db)], None, None, None, True, False, 1)
            assert isinstance(per_db, list) and len(per_db) == 1
            rows = per_db[0]
            assert rows is not None and len(rows) == 1
            tok_val = rows[0][0]
            tok_hex = tok_val if isinstance(tok_val, str) else bytes(tok_val).hex()
            assert tok_hex == "a1a2a3a4a5a6a7a8"
            assert rows[0][3] == "following_lane_with_lead"
    finally:
        conn.close()


def test_native_eval_empty_batch_and_nan_corridor_safe() -> None:
    """Empty native eval batch and NaN AABB corridor queries must succeed cleanly without UB."""
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    run_fn = getattr(cpp, "run_native_eval_batch_c", None)
    assert run_fn is not None
    empty_res = run_fn([], {"compute_metrics": False}, False, 1)
    assert empty_res["ok"] is True
    assert empty_res["all_succeeded"] is True
    assert empty_res["reports"] == []

    # Test NaN AABB strict-weak-ordering safety in exact corridor query
    cache = cpp.exact_corridor_cache_create_c()
    q_fn = getattr(cpp, "planner_corridor_query_nearest_path_exact_c", None)
    assert q_fn is not None
    prog = np.array([0.0, 10.0], dtype=np.float64)
    xy = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    aabbs = np.array(
        [
            [np.nan, np.nan, np.nan, np.nan],
            [4.0, -1.0, 6.0, 1.0],
            [np.nan, 0.0, np.nan, 1.0],
            [7.0, -1.0, 9.0, 1.0],
        ],
        dtype=np.float64,
    )
    kinds = np.zeros(4, dtype=np.uint8)
    cx = np.array([np.nan, 5.0, np.nan, 8.0], dtype=np.float64)
    cy = np.array([np.nan, 0.0, np.nan, 0.0], dtype=np.float64)
    hx = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    hy = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ux = np.ones(4, dtype=np.float64)
    uy = np.zeros(4, dtype=np.float64)
    ehw = np.zeros(4, dtype=np.float64)
    ids = ["nan0", "ok1", "nan2", "ok3"]
    state_tuple = (
        aabbs, kinds, cx, cy, hx, hy, ux, uy, [None] * 4, ehw,
        ids, [None] * 4, [None] * 4, None,
    )
    res = q_fn(
        prog, xy, 0.0, 10.0, 1.0,
        0.0, 0.0, 0.0, 2.0, 2.0,
        4, state_tuple, None, cache,
    )
    assert res is not None
    assert res[0] == "ok1"
    assert abs(res[2] - 3.0) < 1e-12


def _find_local_nuplan_mini() -> tuple[str, str] | None:
    """Locate nuPlan DB + maps from NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT env vars for optional real-data parity."""
    data_root = os.environ.get("NUPLAN_DATA_ROOT", "")
    maps_root = os.environ.get("NUPLAN_MAPS_ROOT", "")
    if not data_root or not maps_root:
        return None
    if not (os.path.isdir(maps_root) and os.path.isfile(os.path.join(maps_root, "nuplan-maps-v1.0.json"))):
        return None
    if os.path.isdir(data_root) and any(f.endswith(".db") for f in os.listdir(data_root)):
        return data_root, maps_root
    for sub in ("nuplan-v1.1/splits/mini", "nuplan-v1.1/splits/val", "splits/mini", "splits/val"):
        cand = os.path.join(data_root, sub)
        if os.path.isdir(cand) and any(f.endswith(".db") for f in os.listdir(cand)):
            return cand, maps_root
    return None


@pytest.mark.parametrize("reactive", [False, True])
@pytest.mark.parametrize("math_mode", ["algo_exact", "math_exact"])
def test_native_eval_end_to_end_real_db_parity_and_fallbacks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    reactive: bool,
    math_mode: str,
) -> None:
    """End-to-end parity of C++ native eval vs Python fast path on real nuPlan scenarios, plus fallback guards."""
    loc = _find_local_nuplan_mini()
    if loc is None:
        pytest.skip("Local nuPlan dataset/maps not mounted")
    data_root, maps_root = loc
    # Pick 1 deterministic .db file so the test finishes in ~2s
    db_files = sorted(f for f in os.listdir(data_root) if f.endswith(".db"))
    first_db = os.path.join(data_root, db_files[0])

    import hydra

    from nuplan.common.utils.seed import seed_everything
    from nuplan.planning.script.builders.simulation_builder import build_simulations
    from nuplan.planning.script.builders.simulation_callback_builder import (
        build_callbacks_worker,
        build_simulation_callbacks,
    )
    from nuplan.planning.script.utils import run_runners, set_up_common_builder
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.runner.executor import execute_runners

    sim_exp = "closed_loop_reactive_agents" if reactive else "closed_loop_nonreactive_agents"

    def _run_cfg(out_sub: str, native_flag: str, extra_overrides: List[str] | None = None) -> pathlib.Path:
        import nuplan._fast.native_eval as ne_mod

        out_dir = tmp_path / out_sub / sim_exp
        overrides = [
            f"+simulation={sim_exp}",
            "planner=idm_planner",
            "scenario_builder=nuplan",
            f"scenario_builder.data_root={first_db}",
            f"scenario_builder.map_root={maps_root}",
            "scenario_filter=all_scenarios",
            "scenario_filter.limit_total_scenarios=2",
            "worker=single_machine_thread_pool",
            "worker.max_workers=2",
            "~callback.simulation_log_callback",
            "~main_callback.metric_summary_callback",
            f"output_dir={out_dir}",
            f"experiment_name={out_sub}",
        ]
        if extra_overrides:
            overrides.extend(extra_overrides)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", math_mode)
        monkeypatch.setenv("NUPLAN_FAST_NATIVE_EVAL", native_flag)
        monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
        with hydra.initialize_config_module(
            config_module="nuplan.planning.script.config.simulation", version_base=None
        ):
            cfg = hydra.compose(config_name="default_simulation", overrides=overrides)
        seed_everything(cfg.seed, workers=True)
        cb = set_up_common_builder(cfg=cfg, profiler_name="building_simulation")
        cb_worker = build_callbacks_worker(cfg)
        callbacks = build_simulation_callbacks(cfg=cfg, output_dir=cb.output_dir, worker=cb_worker)
        runners = build_simulations(cfg=cfg, callbacks=callbacks, worker=cb.worker, callbacks_worker=cb_worker)
        assert len(runners) >= 1

        native_hits: List[bool] = []
        orig_try = ne_mod.try_fast_execute_nuplan_runners

        def _spy_try(*args: Any, **kwargs: Any) -> Any:
            out = orig_try(*args, **kwargs)
            native_hits.append(out is not None)
            return out

        monkeypatch.setattr(ne_mod, "try_fast_execute_nuplan_runners", _spy_try)
        cb.multi_main_callback.on_run_simulation_start()
        run_runners(runners=runners, common_builder=cb, profiler_name="running_simulation", cfg=cfg)
        monkeypatch.setattr(ne_mod, "try_fast_execute_nuplan_runners", orig_try)
        if native_flag == "1":
            assert native_hits == [True], f"Expected native C++ eval hit, got {native_hits}"
        else:
            assert native_hits == [False], f"Expected native C++ eval bypass, got {native_hits}"
        return out_dir

    dir_ref = _run_cfg(f"ref_{math_mode}_{int(reactive)}", "0")
    dir_nat = _run_cfg(f"nat_{math_mode}_{int(reactive)}", "1")

    # 1. All 16 metric parquets must exist with matching column sets and dtypes
    m_ref = sorted((dir_ref / "metrics").glob("*.parquet"))
    m_nat = sorted((dir_nat / "metrics").glob("*.parquet"))
    assert [p.name for p in m_ref] == [p.name for p in m_nat]
    assert len(m_nat) == 16
    for pr, pn in zip(m_ref, m_nat):
        sr = {f.name: str(f.type) for f in pq.read_schema(pr)}
        sn = {f.name: str(f.type) for f in pq.read_schema(pn)}
        assert sr == sn, f"Schema mismatch in {pr.name}: {sr} vs {sn}"

    # 2. Aggregator scores & discrete metrics must agree tightly
    agg_ref = pd.read_parquet(next((dir_ref / "aggregator_metric").glob("*.parquet"))).set_index("scenario")
    agg_nat = pd.read_parquet(next((dir_nat / "aggregator_metric").glob("*.parquet"))).set_index("scenario")
    assert set(agg_ref.index) == set(agg_nat.index)
    score_diff = (agg_ref["score"] - agg_nat["score"]).abs().max()
    assert score_diff < 1e-6, f"Score diff too large ({math_mode}, reactive={reactive}): {score_diff}"
    for col in (
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "driving_direction_compliance",
        "ego_is_making_progress",
        "ego_is_comfortable",
        "time_to_collision_within_bound",
    ):
        assert (agg_ref[col] - agg_nat[col]).abs().max() == 0.0

    # 3. Extra guard checks on one config: custom planner subclass & standalone execute_runners without handoff
    if not reactive and math_mode == "algo_exact":
        out_sa = tmp_path / "standalone"
        overrides = [
            f"+simulation={sim_exp}",
            "planner=idm_planner",
            "scenario_builder=nuplan",
            f"scenario_builder.data_root={first_db}",
            f"scenario_builder.map_root={maps_root}",
            "scenario_filter=all_scenarios",
            "scenario_filter.limit_total_scenarios=1",
            "worker=sequential",
            "~callback.simulation_log_callback",
            "~main_callback.metric_summary_callback",
            f"output_dir={out_sa}",
            "experiment_name=standalone",
        ]
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        monkeypatch.setenv("NUPLAN_FAST_NATIVE_EVAL", "1")
        monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
        with hydra.initialize_config_module(
            config_module="nuplan.planning.script.config.simulation", version_base=None
        ):
            cfg = hydra.compose(config_name="default_simulation", overrides=overrides)
        cb = set_up_common_builder(cfg=cfg, profiler_name="building_simulation")
        cb_worker = build_callbacks_worker(cfg)
        callbacks = build_simulation_callbacks(cfg=cfg, output_dir=cb.output_dir, worker=cb_worker)
        runners = build_simulations(cfg=cfg, callbacks=callbacks, worker=cb.worker, callbacks_worker=cb_worker)

        # Subclass planner must decline native eval
        class _CustomIDM(IDMPlanner):
            pass

        orig_cls = runners[0].planner.__class__
        runners[0].planner.__class__ = _CustomIDM
        assert try_fast_execute_nuplan_runners(runners, worker=cb.worker) is None
        runners[0].planner.__class__ = orig_cls

        # Instance method override must decline native eval
        runners[0].planner.compute_planner_trajectory = types.MethodType(  # type: ignore[method-assign]
            lambda self, cur: orig_cls.compute_planner_trajectory(self, cur), runners[0].planner
        )
        assert try_fast_execute_nuplan_runners(runners, worker=cb.worker) is None
        del runners[0].planner.__dict__["compute_planner_trajectory"]

        # Stopped simulation must decline native eval
        runners[0].simulation._is_simulation_running = False
        assert try_fast_execute_nuplan_runners(runners, worker=cb.worker) is None
        runners[0].simulation._is_simulation_running = True

        # Standalone execute_runners (no run_runners handoff) must invoke native eval & write *.pickle.temp to disk
        import nuplan._fast.native_eval as ne_mod

        sa_hits: List[bool] = []
        orig_sa_try = ne_mod.try_fast_execute_nuplan_runners

        def _spy_sa(*args: Any, **kwargs: Any) -> Any:
            out = orig_sa_try(*args, **kwargs)
            sa_hits.append(out is not None)
            return out

        monkeypatch.setattr(ne_mod, "try_fast_execute_nuplan_runners", _spy_sa)
        reports = execute_runners(runners=runners, worker=cb.worker, num_gpus=0, num_cpus=1)
        monkeypatch.setattr(ne_mod, "try_fast_execute_nuplan_runners", orig_sa_try)
        assert sa_hits == [True]
        assert len(reports) == 1 and reports[0].succeeded
        temp_files = list(out_sa.rglob("*.pickle.temp"))
        assert len(temp_files) == 1
        loaded = pickle.loads(temp_files[0].read_bytes())
        assert isinstance(loaded, list) and len(loaded) == 16
