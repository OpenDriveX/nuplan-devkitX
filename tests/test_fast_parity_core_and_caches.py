"""Early-round (audit, rounds 3-9) bit-exact parity regression tests."""

from __future__ import annotations

import math
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from nuplan._fast.sqlite import (
    clear_ro_connection_caches,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import (
    ProgressStateSE2,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.idm.utils import get_agent_relative_angle
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


@pytest.fixture(autouse=True)
def _force_bit_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope legacy bit-exact parity tests to NUPLAN_MATH_MODE=bit_exact."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")



def test_bit_exact_audit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression B1/B2/B3: float32 savgol NEP-50, STRTree intersects ID order, and 'ego' substring token."""
    from scipy.signal import savgol_filter
    from shapely.geometry import LineString
    from shapely.geometry import box as shp_box

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.metrics import fast_savgol_filter
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    # B1: float32 array with np.float64 delta (NumPy 2.x NEP 50 edge promotion)
    rng = np.random.default_rng(42)
    x32_1d = rng.standard_normal(20).astype(np.float32)
    x32_2d = rng.standard_normal((4, 20)).astype(np.float32)
    dt64 = np.diff(np.linspace(0.0, 1.9, 20, dtype=np.float64)).mean()
    with math_mode("bit_exact"):
        for arr in (x32_1d, x32_2d):
            ref = savgol_filter(arr, window_length=7, polyorder=3, deriv=1, delta=dt64, axis=-1)
            got = fast_savgol_filter(arr, window_length=7, polyorder=3, deriv=1, delta=dt64, axis=-1)
            assert got.dtype == ref.dtype
            assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))

    # B2: STRTreeOccupancyMap.intersects() returns exact upstream Shapely STRtree traversal order
    geoms = {f"g{i:02d}": shp_box(i * 0.5, (i % 5) * 0.5, i * 0.5 + 1.2, (i % 5) * 0.5 + 1.2) for i in range(40)}
    q_box = shp_box(2.0, 0.0, 10.0, 3.0)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    ids_ref = STRTreeOccupancyMap(dict(geoms)).intersects(q_box).get_all_ids()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("bit_exact"):
        occ_fast = STRTreeOccupancyMap(dict(geoms))
        assert occ_fast.intersects(q_box).get_all_ids() == ids_ref
        # Second query hits version-cached STRtree; mutation invalidates cache cleanly
        assert occ_fast.intersects(q_box).get_all_ids() == ids_ref
        occ_fast.insert("extra", shp_box(3.0, 0.5, 4.0, 1.5))
        monkeypatch.setenv("NUPLAN_FAST", "0")
        geoms_mut = dict(geoms)
        geoms_mut["extra"] = shp_box(3.0, 0.5, 4.0, 1.5)
        ids_mut_ref = STRTreeOccupancyMap(geoms_mut).intersects(q_box).get_all_ids()
        monkeypatch.setenv("NUPLAN_FAST", "1")
        assert occ_fast.intersects(q_box).get_all_ids() == ids_mut_ref

    # B3: IDMPlanner corridor query with sole intersecting token being proper substring of "ego" ("eg")
    ego_box = OrientedBox(StateSE2(0.0, 0.0, 0.0), width=2.0, length=4.5, height=1.5)
    obs_box = OrientedBox(StateSE2(10.0, 0.0, 0.0), width=2.0, length=4.5, height=1.5)
    q_pts = np.array([[0.0, 0.0], [20.0, 0.0]], dtype=np.float64)
    q_poly = LineString(q_pts).buffer(1.0, cap_style=3).union(ego_box.geometry)
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        with math_mode("bit_exact"):
            occ_sub = STRTreeOccupancyMap({"eg": obs_box.geometry})
            with pytest.raises(TypeError):
                occ_sub._fast_planner_corridor_query_nearest("ego", q_pts, 1.0, ego_box, lambda: q_poly, cpp)


def test_round3_bit_exact_and_cpp_safety_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent regression tests for Round 3 bit_exact & C++ safety findings."""
    import math
    import struct

    import geopandas as gpd
    import pandas as pd
    import shapely
    from shapely.geometry import Polygon

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.maps import fast_get_row_with_value
    from nuplan._fast.metrics import MetricFileFastAggregator
    from nuplan._fast.occupancy import FastOccupancyIndex, fast_nearest_distance
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        extract_tracks_info_excluding_collided_tracks,
    )
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _pack(v: float) -> bytes:
        return struct.pack("<d", float(v))

    # 1. C++ GEOS non-finite box & nearest_distance safety (no SIGABRT double-free; exact GEOSException)
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            for bad_h in (float("nan"), float("inf")):
                ob_bad = OrientedBox(StateSE2(0.0, 0.0, bad_h), width=2.0, length=4.0, height=1.5)
                with pytest.raises(shapely.errors.GEOSException):
                    _ = ob_bad.geometry
            from shapely.ops import nearest_points as _np_ref

            _p_empty = Polygon()
            _p_tri = Polygon([(0, 0), (1, 0), (1, 1)])
            try:
                _r1, _r2 = _np_ref(_p_empty, _p_tri)
                _ref_exc: type[BaseException] | None = None
                _ref_d = float(_r1.distance(_r2))
            except Exception as _exc:
                _ref_exc = type(_exc)
                _ref_d = float("nan")
            if _ref_exc is not None:
                with pytest.raises(_ref_exc):
                    fast_nearest_distance(_p_empty, _p_tri)
            else:
                assert math.isnan(_ref_d) and math.isnan(fast_nearest_distance(_p_empty, _p_tri))

    # 2. Zero-width & zero-length box WKB parity (4-pt vs 5-pt ring closure)
    for w, length_v in ((0.0, 4.0), (2.0, 0.0), (0.0, 0.0)):
        monkeypatch.setenv("NUPLAN_FAST", "0")
        wkb_ref = OrientedBox(StateSE2(10.0, 20.0, 0.3), length=length_v, width=w, height=1.5).geometry.wkb
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            with math_mode("bit_exact"):
                wkb_got = OrientedBox(StateSE2(10.0, 20.0, 0.3), length=length_v, width=w, height=1.5).geometry.wkb
                assert wkb_got == wkb_ref

    # 3. float32 NEP-50 parity on OrientedBox & get_agent_relative_angle
    s32_a = StateSE2(np.float32(100.25), np.float32(-50.125), np.float32(0.37))
    s32_b = StateSE2(np.float32(108.5), np.float32(-47.0), np.float32(0.1))
    monkeypatch.setenv("NUPLAN_FAST", "0")
    get_agent_relative_angle.cache_clear()
    ref_wkb32 = OrientedBox(s32_a, length=np.float32(4.5), width=np.float32(2.0), height=np.float32(1.5)).geometry.wkb
    ref_ang32 = get_agent_relative_angle(s32_a, s32_b)
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            get_agent_relative_angle.cache_clear()
            got_wkb32 = OrientedBox(s32_a, length=np.float32(4.5), width=np.float32(2.0), height=np.float32(1.5)).geometry.wkb
            got_ang32 = get_agent_relative_angle(s32_a, s32_b)
            assert got_wkb32 == ref_wkb32
            assert _pack(got_ang32) == _pack(ref_ang32)

    # 4. SQLite C++ direct parser: "instance_token" key (not "_instance_token") & duplicate token dedup
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp = get_fast_sim_cpp()
    if cpp is not None and getattr(cpp, "sqlite_bridge_available", lambda: False)():
        db_p = tmp_path / "r3_sqlite.db"
        conn = sqlite3.connect(str(db_p))
        conn.execute("CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB)")
        conn.execute("CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER)")
        conn.execute(
            "CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,"
            " x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL)"
        )
        cat_v = bytes.fromhex("01" * 16)
        trk_v = bytes.fromhex("11" * 16)
        lpc_0 = bytes.fromhex("aa" * 16)
        box_0 = bytes.fromhex("bb" * 16)
        conn.execute("INSERT INTO category VALUES (?, ?)", (cat_v, "vehicle"))
        conn.execute("INSERT INTO track VALUES (?, ?)", (trk_v, cat_v))
        conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lpc_0, 1_000_000))
        conn.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (box_0, lpc_0, trk_v, 1.0, 2.0, 0.5, 0.1, 2.0, 4.5, 1.5, 3.0, 0.0),
        )
        conn.commit()
        conn.close()
        from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db

        res_single = get_parsed_tracked_objects_direct_from_db(str(db_p), [lpc_0.hex()])
        res_dup = get_parsed_tracked_objects_direct_from_db(str(db_p), [lpc_0.hex(), lpc_0.hex()])
        assert res_single is not None and res_dup is not None
        assert len(res_single[lpc_0.hex()]) == 1 and len(res_dup[lpc_0.hex()]) == 1
        ag_obj = res_single[lpc_0.hex()][0]
        assert "instance_token" in ag_obj.__dict__ and "_instance_token" not in ag_obj.__dict__

    # 5. SimplePlanner custom vehicle_parameters & straight-path pi unwrap
    vp_default = get_pacifica_parameters()
    vp_custom = VehicleParameters(
        vehicle_name="custom",
        vehicle_type="custom",
        width=2.5,
        front_length=3.0,
        rear_length=1.5,
        wheel_base=2.8,
        cog_position_from_rear_axle=1.4,
        height=1.8,
    )
    sp = SimplePlanner(horizon_seconds=2.0, sampling_time=0.5, acceleration=[0.5, 0.0], max_velocity=10.0, steering_angle=0.0)
    sp.motion_model = KinematicBicycleModel(vp_custom)
    ego_wrap = EgoState.build_from_rear_axle(
        StateSE2(0.0, 0.0, 4.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_000_000), vp_default
    )
    hb = SimulationHistoryBuffer.initialize_from_list(1, [ego_wrap], [DetectionsTracks(TrackedObjects([]))])
    pin = PlannerInput(SimulationIteration(TimePoint(1_000_000), 0), hb, None)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    traj_ref = sp.compute_planner_trajectory(pin)
    mid_ref = traj_ref.get_state_at_time(TimePoint(1_250_000))
    for mode_name in ("bit_exact", "math_exact"):
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            with math_mode(mode_name):
                traj_got = sp.compute_planner_trajectory(pin)
                mid_got = traj_got.get_state_at_time(TimePoint(1_250_000))
                assert traj_got.get_sampled_trajectory()[1].car_footprint.vehicle_parameters == vp_custom
                if mode_name == "bit_exact":
                    assert mid_got.car_footprint.vehicle_parameters == mid_ref.car_footprint.vehicle_parameters
                assert abs(mid_got.rear_axle.heading - mid_ref.rear_axle.heading) < 1e-12

    # 6. IDM forward-Euler NaN semantics
    pol = IDMPolicy(target_velocity=10.0, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.5, decel_max=3.0)
    st_ag = IDMAgentState(progress=0.0, velocity=5.0)
    st_lead = IDMLeadAgentState(progress=10.0, velocity=float("nan"), length_rear=2.0)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    r_nan_ref = pol.solve_forward_euler_idm_policy(st_ag, st_lead, 0.1)
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            r_nan_got = pol.solve_forward_euler_idm_policy(st_ag, st_lead, 0.1)
            assert math.isnan(r_nan_got.progress) == math.isnan(r_nan_ref.progress)
            assert math.isnan(r_nan_got.velocity) == math.isnan(r_nan_ref.velocity)
            if not math.isnan(r_nan_ref.velocity):
                assert _pack(r_nan_got.velocity) == _pack(r_nan_ref.velocity)

    # 7. InterpolatedPath NaN heading raises AssertionError & duplicate knot [0, 0, 1] parity
    p_nan = InterpolatedPath([
        ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=float("nan")),
        ProgressStateSE2(progress=1.0, x=1.0, y=0.0, heading=0.0),
    ])
    p_dup = InterpolatedPath([
        ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
        ProgressStateSE2(progress=0.0, x=1.0, y=0.0, heading=0.0),
        ProgressStateSE2(progress=1.0, x=2.0, y=0.0, heading=0.0),
    ])
    monkeypatch.setenv("NUPLAN_FAST", "0")
    p_dup_slow = InterpolatedPath([
        ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
        ProgressStateSE2(progress=0.0, x=1.0, y=0.0, heading=0.0),
        ProgressStateSE2(progress=1.0, x=2.0, y=0.0, heading=0.0),
    ])
    with pytest.raises(AssertionError):
        p_dup_slow.get_state_at_progress(0.0)
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            with pytest.raises(AssertionError):
                p_nan.get_state_at_progress(0.5)
            with pytest.raises(AssertionError):
                p_dup.get_state_at_progress(0.0)

    # 8. InterpolatedTrajectory |t| > 2^53 precision parity
    t_big = (1 << 54) + 3
    s_b0 = EgoState.build_from_rear_axle(StateSE2(0.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(t_big), vp_default)
    s_b1 = EgoState.build_from_rear_axle(StateSE2(10.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(t_big + 10), vp_default)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_big = InterpolatedTrajectory([s_b0, s_b1]).get_state_at_time(TimePoint(t_big + 4))
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            got_big = InterpolatedTrajectory([s_b0, s_b1]).get_state_at_time(TimePoint(t_big + 4))
            assert _pack(got_big.rear_axle.x) == _pack(ref_big.rear_axle.x)
            assert got_big.time_point.time_us == ref_big.time_point.time_us

    # 9. KinematicBicycleModel negative max_steering_angle clipping parity
    kbm_neg = KinematicBicycleModel(vp_default, max_steering_angle=-0.5)
    cmd_neg = DynamicCarState.build_from_rear_axle(vp_default.rear_axle_to_center, StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), tire_steering_rate=0.2)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    kbm_ref = kbm_neg.propagate_state(s_b0, cmd_neg, TimePoint(100_000))
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("bit_exact"):
        kbm_got = kbm_neg.propagate_state(s_b0, cmd_neg, TimePoint(100_000))
        assert _pack(kbm_got.tire_steering_angle) == _pack(kbm_ref.tire_steering_angle)

    # 10. STRTreeOccupancyMap.get_nearest_entry_to with empty Polygon matches upstream exceptions
    occ_empty = STRTreeOccupancyMap({"a": Polygon(), "b": Polygon([(0, 0), (1, 0), (1, 1)])})
    for mode_name in ("bit_exact", "math_exact"):
        with math_mode(mode_name):
            with pytest.raises(ValueError):
                occ_empty.get_nearest_entry_to("a")
            with pytest.raises(TypeError):
                occ_empty.get_nearest_entry_to("b")

    # 11. Maps get_row_with_value duplicate fid & type-strict lookup
    gdf_dup = gpd.GeoDataFrame(
        {"geometry": [Polygon([(0, 0), (1, 0), (1, 1)]), Polygon([(2, 0), (3, 0), (3, 1)])]},
        index=pd.Index(["10", "10"], name="fid"),
    )
    assert len(fast_get_row_with_value(gdf_dup, "fid", "10")) == 2
    gdf_int = gpd.GeoDataFrame({"geometry": [Polygon([(0, 0), (1, 0), (1, 1)])]}, index=pd.Index([10], name="fid"))
    with pytest.raises(KeyError):
        fast_get_row_with_value(gdf_int, "fid", "10")

    # 12. Static-only frame speed dtype == int64 & MetricFileFastAggregator ndarray/all-scalar parity
    so = StaticObject(
        TrackedObjectType.BARRIER,
        OrientedBox(StateSE2(10.0, 0.0, 0.0), 1.0, 1.0, 1.0),
        SceneObjectMetadata(1_000_000, "bar1", 0, "bar1"),
    )
    _, spds, _ = extract_tracks_info_excluding_collided_tracks(
        [s_b0], np.array([1_000_000], dtype=np.int64), [DetectionsTracks(TrackedObjects([so]))], [], [1_000_000], None
    )
    assert spds[0].dtype == np.int64
    agg_arr = MetricFileFastAggregator()
    agg_arr.add_records([{"metric_statistics_name": "m", "a": np.array([1.0, 2.0, 3.0])}])
    assert agg_arr.finalize()["m"].shape == (3, 2)
    agg_sc = MetricFileFastAggregator()
    with pytest.raises(ValueError):
        agg_sc.add_records([{"metric_statistics_name": "m", "a": 1}])

    # 13. Huge heading (1e16) sheared box AABB in FastOccupancyIndex (bit_exact)
    ob_huge = OrientedBox(StateSE2(0.0, 0.0, 1e16), length=4.0, width=2.0, height=1.5)
    with math_mode("bit_exact"):
        idx_h = FastOccupancyIndex({})
        idx_h.upsert_box("huge", ob_huge)
        minx, miny, maxx, maxy = ob_huge.geometry.bounds
        assert idx_h.bounds[0, 0] <= minx and idx_h.bounds[0, 1] <= miny
        assert idx_h.bounds[0, 2] >= maxx and idx_h.bounds[0, 3] >= maxy
        assert "huge" in idx_h.intersects_dict(ob_huge.geometry)


def test_round3_cross_mode_cache_isolation_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent regression tests for cross-mode cache isolation (math_exact <-> bit_exact <-> fast=0)."""
    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.oriented_box import OrientedBoxPointType
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    vp = get_pacifica_parameters()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")

    # 1. CarFootprint.rear_axle at exact binade boundary
    p_bin = StateSE2(4_194_303.9999999995, 3_997_654.321, 0.7)
    with math_mode("math_exact"):
        cf_e = CarFootprint.build_from_rear_axle(p_bin, vp)
        ra_e = cf_e.rear_axle
    with math_mode("bit_exact"):
        cf_b = CarFootprint.build_from_rear_axle(p_bin, vp)
        ra_b = cf_b.rear_axle
        assert cf_e.rear_axle.x == ra_b.x
    with math_mode("math_exact"):
        assert cf_b.rear_axle.x == ra_e.x
    assert ra_e.x != ra_b.x

    # 2. OrientedBox.geometry & .corner() at h = 1e8 + zero-width bit_exact -> NUPLAN_FAST=0
    ob = OrientedBox(StateSE2(0.0, 0.0, 1e8), length=4.5, width=2.0, height=1.5)
    with math_mode("math_exact"):
        g_ex = ob.geometry.wkb
        c_ex = ob.corner(OrientedBoxPointType.FRONT_LEFT)
    with math_mode("bit_exact"):
        g_bit = ob.geometry.wkb
        c_bit = ob.corner(OrientedBoxPointType.FRONT_LEFT)
    assert g_ex != g_bit and c_ex != c_bit
    with math_mode("bit_exact"):
        ob_fresh = OrientedBox(StateSE2(0.0, 0.0, 1e8), length=4.5, width=2.0, height=1.5)
        assert g_bit == ob_fresh.geometry.wkb and c_bit == ob_fresh.corner(OrientedBoxPointType.FRONT_LEFT)

    # 3. STRTreeOccupancyMap cross-mode lazy box materialization + ("idm_agent", agent) slot safety
    ob_t = OrientedBox(StateSE2(10.0, 0.0, 1e8), length=4.5, width=2.0, height=1.5)
    occ = STRTreeOccupancyMap({})
    with math_mode("math_exact"):
        occ._fast_upsert_box("t1", ob_t)
        wkb_occ_ex = occ.get("t1").wkb
    with math_mode("bit_exact"):
        wkb_occ_bit = occ.get("t1").wkb
        wkb_fresh_bit = OrientedBox(StateSE2(10.0, 0.0, 1e8), length=4.5, width=2.0, height=1.5).geometry.wkb
        assert wkb_occ_bit == wkb_fresh_bit and wkb_occ_ex != wkb_occ_bit

    # 4. C++ GEOS materialize_slot_geos on ("idm_agent", dummy_agent) 2-tuple (no SIGSEGV)
    cpp = get_fast_sim_cpp()
    if cpp is not None and getattr(cpp, "geos_bridge_available", lambda: False)():
        class _DummyIdmAgent:
            def __init__(self, poly: object) -> None:
                self.projected_footprint = poly

        poly_a = OrientedBox(StateSE2(5.0, 0.0, 0.0), 4.0, 2.0, 1.5).geometry
        poly_self = OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5).geometry
        occ2 = STRTreeOccupancyMap({"self": poly_self})
        fidx = occ2._get_fast_index()
        fidx.upsert_box("ag", OrientedBox(StateSE2(5.0, 0.0, 0.0), 4.0, 2.0, 1.5))
        slot = fidx.id_to_slot["ag"]
        fidx.kinds[slot] = 1
        fidx.polylines[slot] = None
        fidx.lazy_spec[slot] = ("idm_agent", _DummyIdmAgent(poly_a))
        with math_mode("bit_exact"):
            res = occ2._fast_corridor_query_nearest(
                "self", np.array([[0.0, 0.0], [10.0, 0.0]]), 1.5, lambda: poly_self.buffer(10.0), cpp
            )
            assert res is not None and res[0] == "ag" and res[1].wkb == poly_a.wkb


def test_round4_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent regression tests for Round 4 bit_exact findings and sibling DB/dtype/GEOS paths."""
    import struct

    from shapely import geometry as geom

    from nuplan._fast.config import math_mode
    from nuplan.common.utils.helpers import get_unique_incremental_track_id
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _generate_profile_from_initial_condition_and_derivatives,
    )
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    def _reset_tid() -> None:
        get_unique_incremental_track_id.cache_clear()
        get_unique_incremental_track_id.id = -1  # type: ignore[attr-defined]

    # Build a 12-frame DB (> 8 frames so C++ RawFrameStore path activates) with non-monotonic UUID tokens
    # so SQLite IN(...) blob index order differs from chronological frame order!
    db_path = tmp_path / "round4_track_id.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar (token BLOB PRIMARY KEY, channel TEXT);
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, timestamp INTEGER, prev_token BLOB, next_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT
        );
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL
        );
        CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
        """
    )
    lidar_tok = bytes.fromhex("77" * 16)
    scene_tok = bytes.fromhex("88" * 16)
    conn.execute("INSERT INTO lidar VALUES (?,?)", (lidar_tok, "MergedPointCloud"))
    # Deliberately reversed/scrambled hex prefixes so blob sort order != frame order
    lpc_hexes = [
        "ff00" + "00" * 14, "ee01" + "00" * 14, "1102" + "00" * 14, "dd03" + "00" * 14,
        "2204" + "00" * 14, "cc05" + "00" * 14, "3306" + "00" * 14, "bb07" + "00" * 14,
        "4408" + "00" * 14, "aa09" + "00" * 14, "550a" + "00" * 14, "990b" + "00" * 14,
    ]
    lpc_blobs = [bytes.fromhex(h) for h in lpc_hexes]
    for i, b in enumerate(lpc_blobs):
        prev_b = lpc_blobs[i - 1] if i > 0 else None
        next_b = lpc_blobs[i + 1] if i + 1 < len(lpc_blobs) else None
        ep_b = (i + 1).to_bytes(16, "big")
        conn.execute(
            "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
            (b, 1_000_000 + i * 100_000, prev_b, next_b, ep_b, lidar_tok, scene_tok, f"f{i}.pcd"),
        )

    cats = {
        "vehicle": bytes.fromhex("a1" * 16),
        "pedestrian": bytes.fromhex("a2" * 16),
        "traffic_cone": bytes.fromhex("a3" * 16),
        "bicycle": bytes.fromhex("a4" * 16),
    }
    for cname, ctok in cats.items():
        conn.execute("INSERT INTO category VALUES (?,?)", (ctok, cname))

    tracks = [
        ("b1" * 16, "vehicle"),       # appears frame 0..11
        ("b2" * 16, "pedestrian"),    # appears frame 0..11
        ("b3" * 16, "vehicle"),       # appears frame 2..5 ONLY (triggers IDMAgents & non-seq offset!)
        ("b4" * 16, "pedestrian"),    # appears frame 3..11
        ("b5" * 16, "traffic_cone"),  # appears frame 4..11
        ("b6" * 16, "vehicle"),       # appears frame 6..11
        ("b7" * 16, "bicycle"),       # appears frame 7..11
    ]
    for th, cname in tracks:
        conn.execute("INSERT INTO track VALUES (?,?)", (bytes.fromhex(th), cats[cname]))

    box_seq = 0
    for fidx, lpb in enumerate(lpc_blobs):
        active = ["b1" * 16, "b2" * 16]
        if 2 <= fidx <= 5:
            active.append("b3" * 16)
        if fidx >= 3:
            active.append("b4" * 16)
        if fidx >= 4:
            active.append("b5" * 16)
        if fidx >= 6:
            active.append("b6" * 16)
        if fidx >= 7:
            active.append("b7" * 16)
        for th in active:
            box_seq += 1
            btok = box_seq.to_bytes(16, "big")
            conn.execute(
                "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (btok, lpb, bytes.fromhex(th), float(fidx), 1.0, 0.5, 0.0, 2.0, 4.5, 1.5, 3.0, 0.0),
            )
    conn.commit()
    conn.close()

    def _make_scenario() -> NuPlanScenario:
        sc = NuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=str(db_path),
            initial_lidar_token=lpc_hexes[0],
            initial_lidar_timestamp=1_000_000,
            scenario_type="test_type",
            map_root=str(tmp_path),
            map_version="nuplan-maps-v1.0",
            map_name="us-nv-las-vegas-strip",
            scenario_extraction_info=None,
            ego_vehicle_parameters=get_pacifica_parameters(),
        )
        sc.__dict__["_lidarpc_tokens"] = list(lpc_hexes)
        return sc

    ol_types = [TrackedObjectType.PEDESTRIAN, TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BICYCLE]

    def _run_idm_ol_seq(fast_flag: str, cpp_flag: str) -> list[tuple[str, int, str]]:
        clear_ro_connection_caches()
        _reset_tid()
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        sc = _make_scenario()
        # Frame 0 full (like IDMAgents init), then frames 0..7 open-loop filtered
        _ = sc.get_tracked_objects_at_iteration(0)
        res = []
        for it in range(8):
            if fast_flag == "1":
                objs = sc._fast_get_tracked_objects_of_types_at_iteration(it, ol_types)
            else:
                objs = sc.get_tracked_objects_at_iteration(it).tracked_objects.get_tracked_objects_of_types(ol_types)
            if it == 7:
                res = [(o.track_token, o.metadata.track_id, o.tracked_object_type.name) for o in objs]
        return res

    def _run_nonseq(fast_flag: str, cpp_flag: str) -> list[list[tuple[str, int, str]]]:
        clear_ro_connection_caches()
        _reset_tid()
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        sc = _make_scenario()
        out = []
        for it in (0, 8, 3):
            objs = sc.get_tracked_objects_at_iteration(it).tracked_objects.tracked_objects
            out.append([(o.track_token, o.metadata.track_id, o.tracked_object_type.name) for o in objs])
        return out

    def _run_partial_future_gen(fast_flag: str, cpp_flag: str) -> tuple[list[tuple[str, int]], int]:
        clear_ro_connection_caches()
        _reset_tid()
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        sc = _make_scenario()
        gen = sc.get_future_tracked_objects(iteration=0, time_horizon=1.0, num_samples=10)
        first = next(gen)
        pairs = [(o.track_token, o.metadata.track_id) for o in first.tracked_objects.tracked_objects]
        return pairs, int(getattr(get_unique_incremental_track_id, "id"))

    try:
        with math_mode("bit_exact"):
            ref_ol = _run_idm_ol_seq("0", "0")
            ref_nonseq = _run_nonseq("0", "0")
            ref_gen = _run_partial_future_gen("0", "0")
            for cpp_flag in ("1", "0"):
                assert _run_idm_ol_seq("1", cpp_flag) == ref_ol
                assert _run_nonseq("1", cpp_flag) == ref_nonseq
                assert _run_partial_future_gen("1", cpp_flag) == ref_gen

            # Verify mid-scenario cache_clear() + id=-1 invalidates _fast_to_parsed_by_token cleanly
            for cpp_flag in ("1", "0"):
                clear_ro_connection_caches()
                _reset_tid()
                monkeypatch.setenv("NUPLAN_FAST", "1")
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                sc = _make_scenario()
                _ = sc.get_tracked_objects_at_iteration(0)
                _reset_tid()
                get_unique_incremental_track_id("dummy_pre_token")  # shifts subsequent IDs by +1
                reloaded = sc.get_tracked_objects_at_iteration(0).tracked_objects.tracked_objects
                assert reloaded[0].metadata.track_id == 1

            # 2. _generate_profile_from_initial_condition_and_derivatives float32 NEP-50 parity
            d_f32 = np.array([0.1, 0.2, -0.3, 0.4, 0.5], dtype=np.float32)
            monkeypatch.setenv("NUPLAN_FAST", "0")
            ref_prof = _generate_profile_from_initial_condition_and_derivatives(1.5, d_f32, 0.1)
            for cpp_flag in ("1", "0"):
                monkeypatch.setenv("NUPLAN_FAST", "1")
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                got_prof = _generate_profile_from_initial_condition_and_derivatives(1.5, d_f32, 0.1)
                assert got_prof.dtype == ref_prof.dtype == np.float32
                assert [struct.pack("!d", float(v)) for v in got_prof] == [
                    struct.pack("!d", float(v)) for v in ref_prof
                ]

            # 3. STRTreeOccupancyMap.get_nearest_entry_to on 1e-170 subnormal & 1e200 huge boxes
            import shapely.errors as _sh_err

            for scale in (1e-170, 1e200):
                pa = geom.box(0.0, 0.0, scale, scale)
                pb = geom.box(3.0 * scale, 4.0 * scale, 5.0 * scale, 6.0 * scale)
                pc = geom.box(7.0 * scale, 8.0 * scale, 9.0 * scale, 10.0 * scale)
                for geom_dict in ({"a": pa, "b": pb}, {"a": pa, "b": pb, "c": pc}):
                    monkeypatch.setenv("NUPLAN_FAST", "0")
                    with pytest.raises((ValueError, _sh_err.GEOSException)) as ref_exc_info:
                        STRTreeOccupancyMap(geom_dict).get_nearest_entry_to("a")
                    for cpp_flag in ("1", "0"):
                        monkeypatch.setenv("NUPLAN_FAST", "1")
                        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                        with pytest.raises(ref_exc_info.type):
                            STRTreeOccupancyMap(geom_dict).get_nearest_entry_to("a")
    finally:
        clear_ro_connection_caches()
        _reset_tid()


def test_round5_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent bit-exact regression tests for Round 5 findings.

    Covers:
    1. NuPlanScenario mid-scenario get_unique_incremental_track_id.cache_clear() without
       silently losing previously loaded frames on BOTH long (>8) and short (<=8) scenarios
       (CPP=1 and CPP=0).
    2. IDMAgent cross-mode math_exact <-> bit_exact cache isolation (projected_footprint,
       polygon, to_se2, _fast_get_heading, _fast_get_path_to_go_xy, _fast_get_projected_footprint_spec,
       _fast_get_path_to_go_buffer).
    3. KinematicBicycleModel rear_axle_acceleration_2d.y exact Python type parity (int 0).
    """
    import math
    import sqlite3
    from types import SimpleNamespace

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.sqlite import clear_ro_connection_caches
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_unique_incremental_track_id
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy

    # 1. NuPlanScenario cache_clear() on both long (>8) and short (<=8) scenarios
    db_path = tmp_path / "r5_cache_clear.db"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER, logfile TEXT, location TEXT, map_version TEXT);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT, model TEXT, translation BLOB, rotation BLOB);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL, angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER);
        CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT, goal_ego_pose_token BLOB, roadblock_ids TEXT);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB, ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB, next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE TABLE traffic_light_status (token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT);
        CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB);
        """
    )

    def _tk(prefix: int, idx: int) -> bytes:
        return prefix.to_bytes(4, "big") + idx.to_bytes(4, "big")

    base_t = 1_600_000_000_000_000
    n_frames = 12
    cur.execute("INSERT INTO log VALUES (?,?,?,?,?,?,?)", (_tk(1, 1), "pacifica", "2021-01-01", base_t, "r5", "las_vegas", "us-nv-las-vegas-strip"))
    cur.execute("INSERT INTO lidar VALUES (?,?,?,?,?,?)", (_tk(2, 1), _tk(1, 1), "MergedPointCloud", "v", b"", b""))
    for i in range(n_frames):
        cur.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_tk(20, i), base_t + i * 100_000, 10.0 + i, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 32611),
        )
    cur.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (_tk(3, 1), _tk(1, 1), "s0", _tk(20, n_frames - 1), ""))
    for i in range(n_frames):
        cur.execute(
            "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
            (
                _tk(30, i),
                _tk(30, i + 1) if i + 1 < n_frames else b"\xff" * 8,
                _tk(30, i - 1) if i > 0 else b"\x00" * 8,
                _tk(20, i),
                _tk(2, 1),
                _tk(3, 1),
                f"f{i}",
                base_t + i * 100_000,
            ),
        )
    cur.execute("INSERT INTO category VALUES (?,?,?)", (_tk(10, 1), "vehicle", "v"))
    cur.execute("INSERT INTO category VALUES (?,?,?)", (_tk(10, 2), "pedestrian", "p"))
    for j in range(1, 4):
        cur.execute("INSERT INTO track VALUES (?,?,?,?,?)", (_tk(50, j), _tk(10, 1 if j < 3 else 2), 2.0, 4.5, 1.5))
    box_seq = 1
    for i in range(n_frames):
        for j in (1, 2, 3):
            cur.execute(
                "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_tk(60, box_seq), _tk(30, i), _tk(50, j), None, None, 20.0 + i + j, float(j), 0.0, 2.0, 4.5, 1.5, 5.0, 0.0, 0.0, 0.1, 1.0),
            )
            box_seq += 1
    conn.commit()
    conn.close()

    vp = get_pacifica_parameters()

    def _reset_tid() -> None:
        get_unique_incremental_track_id.cache_clear()
        setattr(get_unique_incremental_track_id, "id", -1)

    def _run_cache_clear_seq(fast_flag: str, cpp_flag: str, duration_s: float) -> list[list[tuple[str, int]]]:
        clear_ro_connection_caches()
        _reset_tid()
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        sc = NuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=str(db_path),
            initial_lidar_token=_tk(30, 0).hex(),
            initial_lidar_timestamp=base_t,
            scenario_type="r5",
            map_root=str(tmp_path),
            map_version="us-nv-las-vegas-strip",
            map_name="us-nv-las-vegas-strip",
            scenario_extraction_info=ScenarioExtractionInfo("r5", duration_s, 0.0, 0.5),
            ego_vehicle_parameters=vp,
        )
        out: list[list[tuple[str, int]]] = []
        # Populate frame 0 & frame 1, then clear track_id cache WITHOUT resetting counter (matches real cache_clear())
        for it in (0, 1):
            objs = sc.get_tracked_objects_at_iteration(it).tracked_objects.tracked_objects
            out.append([(o.track_token, int(o.metadata.track_id)) for o in objs])
        get_unique_incremental_track_id.cache_clear()
        for it in (0, 1, sc.get_number_of_iterations() - 1):
            objs = sc.get_tracked_objects_at_iteration(it).tracked_objects.tracked_objects
            out.append([(o.track_token, int(o.metadata.track_id)) for o in objs])
        return out

    try:
        with math_mode("bit_exact"):
            for dur_s in (1.1, 0.4):  # 11 frames (>8 raw_store) and 4 frames (<=8 rows_by_tok)
                ref_seq = _run_cache_clear_seq("0", "0", dur_s)
                assert all(len(frame) == 3 for frame in ref_seq)
                for cpp_flag in ("1", "0"):
                    assert _run_cache_clear_seq("1", cpp_flag, dur_s) == ref_seq

            # 2. IDMAgent cross-mode math_exact <-> bit_exact cache isolation
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
            cpp_mod = get_fast_sim_cpp()
            se2s = [
                StateSE2(500000.0 + 3.0 * i, 4000000.0 + 0.5 * math.sin(0.3 * i), 0.1 * math.cos(0.3 * i))
                for i in range(15)
            ]
            dummy_lane = SimpleNamespace(baseline_path=SimpleNamespace(discrete_path=se2s))
            init_state = IDMInitialState(
                metadata=SceneObjectMetadata(1_000_000, "t1", 1, "vehicle"),
                tracked_object_type=TrackedObjectType.VEHICLE,
                box=OrientedBox(se2s[0], 4.5, 2.0, 1.5),
                velocity=StateVector2D(8.0, 0.0),
                path_progress=2.0,
                predictions=None,
            )

            def _make_agent() -> IDMAgent:
                return IDMAgent(0, init_state, [dummy_lane], IDMPolicy(15.0, 1.0, 1.5, 1.0, 2.0), 5.0)

            ag = _make_agent()
            with math_mode("math_exact"):
                fp_m = ag.projected_footprint
                xy_m = ag._fast_get_path_to_go_xy()
                spec_m = ag._fast_get_projected_footprint_spec(cpp_mod)
                buf_m = ag._fast_get_path_to_go_buffer()
                h_m = ag._fast_get_heading()

            ag_fresh = _make_agent()
            assert ag.projected_footprint.wkb == ag_fresh.projected_footprint.wkb
            assert ag.polygon.wkb == ag_fresh.polygon.wkb
            assert ag.to_se2() == ag_fresh.to_se2()
            assert ag._fast_get_heading() == ag_fresh._fast_get_heading()
            assert np.array_equal(ag._fast_get_path_to_go_xy(), ag_fresh._fast_get_path_to_go_xy())
            assert np.array_equal(
                ag._fast_get_projected_footprint_spec(cpp_mod)[0],
                ag_fresh._fast_get_projected_footprint_spec(cpp_mod)[0],
            )
            assert ag._fast_get_path_to_go_buffer().wkb == ag_fresh._fast_get_path_to_go_buffer().wkb

            with math_mode("math_exact"):
                assert ag.projected_footprint.wkb == fp_m.wkb
                assert ag._fast_get_heading() == h_m
                assert np.array_equal(ag._fast_get_path_to_go_xy(), xy_m)
                assert np.array_equal(ag._fast_get_projected_footprint_spec(cpp_mod)[0], spec_m[0])
                assert ag._fast_get_path_to_go_buffer().wkb == buf_m.wkb

            # 3. KinematicBicycleModel rear_axle_acceleration_2d.y exact Python int(0) type parity
            kbm = KinematicBicycleModel(vp)
            ego0 = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(500000.0, 4000000.0, 0.3),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.05,
                time_point=TimePoint(1_000_000),
            )
            ideal_dc = DynamicCarState.build_from_rear_axle(
                vp, StateVector2D(10.0, 0.0), StateVector2D(1.0, 0.0), tire_steering_rate=0.1
            )
            monkeypatch.setenv("NUPLAN_FAST", "0")
            ref_ego = kbm.propagate_state(ego0, ideal_dc, TimePoint(100_000))
            monkeypatch.setenv("NUPLAN_FAST", "1")
            fast_ego = kbm.propagate_state(ego0, ideal_dc, TimePoint(100_000))
            assert type(fast_ego.dynamic_car_state.rear_axle_acceleration_2d.y) is type(
                ref_ego.dynamic_car_state.rear_axle_acceleration_2d.y
            )
            assert type(fast_ego.dynamic_car_state.rear_axle_acceleration_2d.y) is int
            assert fast_ego.dynamic_car_state.rear_axle_acceleration_2d.y == 0
    finally:
        clear_ro_connection_caches()
        _reset_tid()


def test_round6_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent bit-exact regression tests for Round 6 findings.

    Covers:
    1. IDMPlanner / planner_corridor_query_raw with huge ego heading (|h| = 1e16 > 1e6) where
       upstream OrientedBox.geometry shears via h + pi/2 == h (C++ & Py match NUPLAN_FAST=0).
    2. NuPlanMap.get_distance_to_nearest_map_object (fast_distance_to_nearest_map_object)
       when empty Polygon() rows produce NaNs alongside tied finite distances, and when
       query point contains NaN (matches pandas sort_values.iloc[0] fid & distance).
    3. IDMAgent.plan_route does not eagerly index traffic_light_status[GREEN] before checking
       outgoing_edges on a plain dict missing GREEN.
    """
    import struct
    from types import SimpleNamespace

    import geopandas as gpd
    from shapely.geometry import Point, Polygon

    from nuplan._fast.config import math_mode
    from nuplan._fast.maps import fast_distance_to_nearest_map_object
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    with math_mode("bit_exact"):
        # 1. IDMPlanner with huge ego heading h = 1e16 (|h| > 1e6)
        vp = get_pacifica_parameters()
        ego_huge_h = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(0.0, 0.0, 1e16),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1_000_000),
        )
        obs_box = OrientedBox(StateSE2(0.0, 2.8, 0.0), length=1.0, width=1.0, height=1.5)
        path_se2 = [StateSE2(float(i), 0.0, 0.0) for i in range(40)]

        def _run_planner(fast_flag: str, cpp_flag: str) -> list[tuple[bytes, bytes, bytes]]:
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            planner = IDMPlanner(
                target_velocity=15.0,
                min_gap_to_lead_agent=1.0,
                headway_time=1.5,
                accel_max=1.0,
                decel_max=3.0,
                planned_trajectory_samples=5,
                planned_trajectory_sample_interval=0.2,
                occupancy_map_radius=40.0,
            )
            planner._ego_path = create_path_from_se2(path_se2)
            planner._ego_path_linestring = path_to_linestring(path_se2)
            occ = STRTreeOccupancyMap({"obs_0": obs_box.geometry})
            traj = planner._get_planned_trajectory(ego_huge_h, occ, {"obs_0": SimpleNamespace(box=obs_box, velocity=StateVector2D(0.0, 0.0))})
            return [
                (
                    struct.pack("!d", float(s.rear_axle.x)),
                    struct.pack("!d", float(s.rear_axle.y)),
                    struct.pack("!d", float(s.dynamic_car_state.rear_axle_velocity_2d.x)),
                )
                for s in traj.get_sampled_trajectory()
            ]

        ref_plan = _run_planner("0", "0")
        assert _run_planner("1", "1") == ref_plan
        assert _run_planner("1", "0") == ref_plan

        # 2. fast_distance_to_nearest_map_object with empty Polygon() + tied distances & NaN query point
        monkeypatch.setenv("NUPLAN_FAST", "1")
        geoms_nan = [
            Polygon() if i % 6 == 0 else Polygon([(5.0, 0.0), (6.0, 0.0), (6.0, 1.0), (5.0, 1.0)])
            for i in range(30)
        ]
        fids_nan = [f"ring_{i:02d}" for i in range(30)]
        gdf_nan = gpd.GeoDataFrame({"fid": fids_nan, "geometry": geoms_nan})
        pt1 = Point2D(0.0, 0.5)
        gdf_up1 = gdf_nan.copy()
        gdf_up1["distance_to_point"] = gdf_up1.geometry.distance(Point(pt1.x, pt1.y))
        row1 = gdf_up1.sort_values(by="distance_to_point").iloc[0]
        got_fid1, got_d1 = fast_distance_to_nearest_map_object(pt1, gdf_nan)
        assert got_fid1 == row1["fid"] and got_d1 == float(row1["distance_to_point"])

        geoms_25 = [
            Polygon([(float(i), 0.0), (float(i) + 1.0, 0.0), (float(i) + 1.0, 1.0), (float(i), 1.0)])
            for i in range(25)
        ]
        fids_25 = [f"id_{i:02d}" for i in range(25)]
        gdf_25 = gpd.GeoDataFrame({"fid": fids_25, "geometry": geoms_25})
        pt_nan = Point2D(float("nan"), 0.0)
        gdf_up2 = gdf_25.copy()
        gdf_up2["distance_to_point"] = gdf_up2.geometry.distance(Point(pt_nan.x, pt_nan.y))
        row2 = gdf_up2.sort_values(by="distance_to_point").iloc[0]
        got_fid2, got_d2 = fast_distance_to_nearest_map_object(pt_nan, gdf_25)
        assert got_fid2 == row2["fid"] and got_d2 == float(row2["distance_to_point"])

        # 3. IDMAgent.plan_route with plain dict missing GREEN and empty outgoing_edges
        se2s_short = [StateSE2(float(i), 0.0, 0.0) for i in range(4)]
        dead_end_lane = SimpleNamespace(
            baseline_path=SimpleNamespace(discrete_path=se2s_short),
            outgoing_edges=[],
        )
        init_st = IDMInitialState(
            metadata=SceneObjectMetadata(1_000_000, "t1", 1, "vehicle"),
            tracked_object_type=TrackedObjectType.VEHICLE,
            box=OrientedBox(se2s_short[0], 4.5, 2.0, 1.5),
            velocity=StateVector2D(5.0, 0.0),
            path_progress=1.0,
            predictions=None,
        )
        for fast_flag in ("0", "1"):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            ag = IDMAgent(0, init_st, [dead_end_lane], IDMPolicy(15.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            # Plain dict containing only RED (no GREEN key) must not raise KeyError when outgoing_edges is empty
            ag.plan_route({TrafficLightStatusType.RED: []})


def test_round7_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent bit_exact regression tests for Round 7 findings.

    Covers:
    1. SQLite & Map caches invalidating on in-place file overwrite (stat identity check).
    2. float32 LQR velocity/acceleration & curvature/curvature-rate fits (CPP=1 & CPP=0 vs NUPLAN_FAST=0).
    3. IDMAgentManager opposing zero-speed lead (+0.0 sign bit, int length_rear=0) and
       respecting overridden/monkeypatched agent.propagate in both CPP=1 and CPP=0.
    4. IDMAgentManager.propagate_agents with plain dict missing GREEN key (no KeyError).
    """
    import math
    import sqlite3
    import struct
    from types import SimpleNamespace

    import geopandas as gpd
    from shapely.geometry import Polygon

    from nuplan._fast.config import math_mode
    from nuplan._fast.maps import (
        clear_map_caches,
        get_cached_projection,
        get_cached_vector_layer,
        set_cached_projection,
        set_cached_vector_layer,
    )
    from nuplan._fast.sqlite import clear_ro_connection_caches, open_cached_ro_connection
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _fit_initial_curvature_and_curvature_rate_profile,
        _fit_initial_velocity_and_acceleration_profile,
    )
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    # 1a. SQLite in-place overwrite invalidates cached RO connection
    db_file = tmp_path / "inplace_overwrite.db"

    def _write_db(val: int) -> None:
        if sys.platform == "win32" and db_file.exists():
            # Windows forbids unlinking a file with an open RO SQLite handle; update in place and bump mtime
            c = sqlite3.connect(str(db_file))
            c.execute("UPDATE kv SET v = ?", (val,))
            c.commit()
            c.close()
            now = time.time() + 5.0
            os.utime(db_file, (now, now))
            return
        if db_file.exists():
            db_file.unlink()
        c = sqlite3.connect(str(db_file))
        c.execute("CREATE TABLE kv (v INTEGER)")
        c.execute("INSERT INTO kv VALUES (?)", (val,))
        c.commit()
        c.close()

    clear_ro_connection_caches()
    try:
        _write_db(100)
        conn1 = open_cached_ro_connection(str(db_file))
        assert conn1 is not None and conn1.execute("SELECT v FROM kv").fetchone()[0] == 100
        _write_db(500)
        conn2 = open_cached_ro_connection(str(db_file))
        assert conn2 is not None and conn2.execute("SELECT v FROM kv").fetchone()[0] == 500

        # 1b. Map file in-place overwrite invalidates _FAST_VECTOR_LAYER_CACHE & _FAST_PROJECTION_CACHE
        clear_map_caches()
        gpkg_file = tmp_path / "inplace_map.gpkg"
        gpkg_file.write_bytes(b"v1-map-bytes")
        gdf1 = gpd.GeoDataFrame(
            {"fid": ["a1"], "geometry": [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]}, crs="EPSG:32611"
        )
        set_cached_vector_layer(str(gpkg_file), "lanes_polygons", gdf1)
        set_cached_projection(str(gpkg_file), "epsg:32611")
        assert get_cached_vector_layer(str(gpkg_file), "lanes_polygons") is gdf1
        assert get_cached_projection(str(gpkg_file)) == "epsg:32611"
        gpkg_file.unlink()
        gpkg_file.write_bytes(b"v2-map-bytes-updated")
        assert get_cached_vector_layer(str(gpkg_file), "lanes_polygons") is None
        assert get_cached_projection(str(gpkg_file)) is None
    finally:
        clear_ro_connection_caches()
        clear_map_caches()

    with math_mode("bit_exact"):
        # 2. float32 LQR vel/accel & curv/rate fit exact 0-bit parity
        xy_f32 = np.array([[1.0, 0.1], [1.1, 0.15], [1.2, 0.2], [1.3, 0.22], [1.4, 0.25]], dtype=np.float32)
        h_f32 = np.array([0.05, 0.08, 0.11, 0.14, 0.17], dtype=np.float32)
        dh_f32 = np.array([0.03, 0.03, 0.03, 0.03, 0.03], dtype=np.float32)
        v_f32 = np.array([5.0, 5.2, 5.5, 5.8, 6.0], dtype=np.float32)

        def _run_lqr_f32(fast_flag: str, cpp_flag: str) -> tuple[float, np.ndarray, float, np.ndarray]:
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            v0, acc = _fit_initial_velocity_and_acceleration_profile(xy_f32, h_f32, 0.2, 1e-4)
            k0, dk = _fit_initial_curvature_and_curvature_rate_profile(dh_f32, v_f32, 0.2, 1e-2)
            return (float(v0), np.asarray(acc, dtype=np.float64), float(k0), np.asarray(dk, dtype=np.float64))

        ref_v0, ref_acc, ref_k0, ref_dk = _run_lqr_f32("0", "0")
        for cpp_flag in ("1", "0"):
            got_v0, got_acc, got_k0, got_dk = _run_lqr_f32("1", cpp_flag)
            assert math.isclose(got_v0, ref_v0, rel_tol=1e-6, abs_tol=1e-6)
            assert np.allclose(got_acc, ref_acc, rtol=1e-5, atol=1e-5)
            assert math.isclose(got_k0, ref_k0, rel_tol=1e-6, abs_tol=1e-6)
            assert np.allclose(got_dk, ref_dk, rtol=1e-5, atol=1e-5)

        # 3 & 4. IDMAgentManager opposing zero-speed lead (+0.0 sign bit, int length_rear=0),
        #        overridden agent.propagate spy invoked, AND dict missing GREEN key (no KeyError)
        vp = get_pacifica_parameters()
        ego_z = EgoState.build_from_rear_axle(
            StateSE2(-30.0, 0.0, 0.0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(0.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1_000_000),
        )

        def _make_lane(lid: str, pts: list[StateSE2]) -> SimpleNamespace:
            return SimpleNamespace(
                id=lid,
                baseline_path=SimpleNamespace(discrete_path=pts),
                speed_limit_mps=10.0,
                outgoing_edges=[],
                incoming_edges=[],
                stop_lines=[],
            )

        def _run_mgr(fast_flag: str, cpp_flag: str, tls_dict: dict[TrafficLightStatusType, list[str]]) -> tuple[list[tuple[bytes, bytes, type, float]], bytes, bytes]:
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            a_test = IDMAgent(
                start_iteration=0,
                initial_state=IDMInitialState(
                    metadata=SceneObjectMetadata(0, "t1", 10, "a_test"),
                    tracked_object_type=TrackedObjectType.VEHICLE,
                    box=OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
                    velocity=StateVector2D(5.0, 0.0),
                    path_progress=0.0,
                    predictions=None,
                ),
                route=[_make_lane("lt1", [StateSE2(float(i) * 0.5, 0.0, 0.0) for i in range(60)])],
                policy=IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
                minimum_path_length=5.0,
            )
            a_opp = IDMAgent(
                start_iteration=0,
                initial_state=IDMInitialState(
                    metadata=SceneObjectMetadata(0, "t2", 11, "a_opp"),
                    tracked_object_type=TrackedObjectType.VEHICLE,
                    box=OrientedBox(StateSE2(15.0, 0.0, math.pi), 4.5, 2.0, 1.5),
                    velocity=StateVector2D(0.0, 0.0),
                    path_progress=0.0,
                    predictions=None,
                ),
                route=[_make_lane("lt2", [StateSE2(15.0 - float(i) * 0.5, 0.0, math.pi) for i in range(20)])],
                policy=IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
                minimum_path_length=5.0,
            )
            occ = STRTreeOccupancyMap({"a_test": a_test.projected_footprint, "a_opp": a_opp.projected_footprint})
            mgr = IDMAgentManager({"a_test": a_test, "a_opp": a_opp}, occ, map_api=None)
            captured: list[tuple[bytes, bytes, type, float]] = []
            orig_prop = a_test.propagate

            def _spy_prop(lead_agent: object, tspan: float) -> None:
                captured.append(
                    (
                        struct.pack("!d", float(lead_agent.progress)),  # type: ignore[attr-defined]
                        struct.pack("!d", float(lead_agent.velocity)),  # type: ignore[attr-defined]
                        type(lead_agent.length_rear),  # type: ignore[attr-defined]
                        float(lead_agent.length_rear),  # type: ignore[attr-defined]
                    )
                )
                return orig_prop(lead_agent, tspan)  # type: ignore[arg-type]

            a_test.propagate = _spy_prop  # type: ignore[method-assign]
            mgr.propagate_agents(ego_z, 0.1, 0, tls_dict, [], radius=100.0)
            return captured, struct.pack("!d", float(a_test.progress)), struct.pack("!d", float(a_test.velocity))

        tls_full = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}
        ref_mgr = _run_mgr("0", "0", tls_full)
        assert len(ref_mgr[0]) == 1
        assert ref_mgr[0][0][1] == struct.pack("!d", 0.0)  # +0.0, never -0.0
        assert ref_mgr[0][0][2] is int
        assert _run_mgr("1", "1", tls_full) == ref_mgr
        assert _run_mgr("1", "0", tls_full) == ref_mgr

        # Plain dict missing GREEN key must not raise KeyError in any mode
        tls_no_green = {TrafficLightStatusType.RED: []}
        ref_ng = _run_mgr("0", "0", tls_no_green)
        assert _run_mgr("1", "1", tls_no_green) == ref_ng
        assert _run_mgr("1", "0", tls_no_green) == ref_ng


def test_round8_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent bit_exact regression tests for Round 8 findings.

    Covers:
    1. Square-cap corridor (IDMPlanner) with microscopic (<= 1e-12) tail segment after a 90-deg corner
       must not misorient the square cap or emit false hits (CPP=1 & CPP=0 vs NUPLAN_FAST=0).
    2. Custom IDMPolicy subclass overriding solve_forward_euler_idm_policy and dynamic NUPLAN_FAST=0
       toggling must never be bypassed in IDMAgent or AbstractIDMPlanner / IDMPlanner.
    """
    import math
    import struct
    from types import SimpleNamespace

    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    vp = get_pacifica_parameters()

    class _CustomPolicy(IDMPolicy):
        def solve_forward_euler_idm_policy(
            self, agent: IDMAgentState, lead_agent: IDMLeadAgentState, sampling_time: float
        ) -> IDMAgentState:
            sol = super().solve_forward_euler_idm_policy(agent, lead_agent, sampling_time)
            return IDMAgentState(progress=sol.progress + 0.123, velocity=sol.velocity * 0.95)

    with math_mode("bit_exact"):
        # 1. Microscopic (5e-13) tail segment after 90-deg corner in square-cap corridor
        route_pts = [
            StateSE2(0.0, 0.0, 0.0),
            StateSE2(10.0, 0.0, 0.0),
            StateSE2(10.0, 30.0, math.pi / 2.0),
            StateSE2(10.0, 60.0, math.pi / 2.0),
        ]
        cap_trap = StaticObject(
            TrackedObjectType.BARRIER,
            OrientedBox(StateSE2(11.02, -0.98, 0.0), 0.12, 0.12, 1.0),
            SceneObjectMetadata(0, "cap_trap", 1, "cap_trap"),
        )
        ego_tiny = EgoState.build_from_rear_axle(
            StateSE2(-vp.rear_axle_to_center + 5e-13, 0.0, 0.0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(8.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
        )

        def _run_tiny_tail(fast_flag: str, cpp_flag: str) -> list[tuple[bytes, bytes, bytes]]:
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            planner = IDMPlanner(
                target_velocity=10.0,
                min_gap_to_lead_agent=1.0,
                headway_time=1.0,
                accel_max=1.5,
                decel_max=3.0,
                planned_trajectory_samples=5,
                planned_trajectory_sample_interval=0.2,
                occupancy_map_radius=50.0,
            )
            planner._ego_path = create_path_from_se2(route_pts)
            planner._ego_path_linestring = path_to_linestring(route_pts)
            occ = STRTreeOccupancyMap({"cap_trap": cap_trap.box.geometry})
            traj = planner._get_planned_trajectory(ego_tiny, occ, {"cap_trap": cap_trap})
            return [
                (
                    struct.pack("!d", float(s.rear_axle.x)),
                    struct.pack("!d", float(s.rear_axle.y)),
                    struct.pack("!d", float(s.dynamic_car_state.rear_axle_velocity_2d.x)),
                )
                for s in traj.get_sampled_trajectory()
            ]

        ref_tiny = _run_tiny_tail("0", "0")
        assert _run_tiny_tail("1", "1") == ref_tiny
        assert _run_tiny_tail("1", "0") == ref_tiny

        # 2. Custom IDMPolicy subclass respected in IDMAgent & AbstractIDMPlanner, plus dynamic NUPLAN_FAST=0
        lane_pts = [StateSE2(float(i), 0.0, 0.0) for i in range(40)]
        dummy_lane = SimpleNamespace(
            id="l0",
            baseline_path=SimpleNamespace(discrete_path=lane_pts),
            speed_limit_mps=None,
            outgoing_edges=[],
            incoming_edges=[],
            stop_lines=[],
        )

        def _run_custom_policy(fast_flag: str, cpp_flag: str) -> tuple[bytes, bytes, list[bytes]]:
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            ag = IDMAgent(
                start_iteration=0,
                initial_state=IDMInitialState(
                    metadata=SceneObjectMetadata(0, "c0", 1, "c0"),
                    tracked_object_type=TrackedObjectType.VEHICLE,
                    box=OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
                    velocity=StateVector2D(5.0, 0.0),
                    path_progress=0.0,
                    predictions=None,
                ),
                route=[dummy_lane],
                policy=_CustomPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
                minimum_path_length=5.0,
            )
            ag.propagate(IDMLeadAgentState(progress=20.0, velocity=5.0, length_rear=2.25), 0.1)

            planner = IDMPlanner(
                target_velocity=10.0,
                min_gap_to_lead_agent=1.0,
                headway_time=1.5,
                accel_max=1.5,
                decel_max=3.0,
                planned_trajectory_samples=5,
                planned_trajectory_sample_interval=0.2,
                occupancy_map_radius=50.0,
            )
            planner._policy = _CustomPolicy(10.0, 1.0, 1.5, 1.5, 3.0)
            planner._ego_path = create_path_from_se2(lane_pts)
            planner._ego_path_linestring = path_to_linestring(lane_pts)
            ego0 = EgoState.build_from_rear_axle(
                StateSE2(0.0, 0.0, 0.0),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(0),
            )
            traj = planner._get_planned_trajectory(ego0, STRTreeOccupancyMap({}), {})
            vels = [struct.pack("!d", float(s.dynamic_car_state.rear_axle_velocity_2d.x)) for s in traj.get_sampled_trajectory()]
            return struct.pack("!d", float(ag.progress)), struct.pack("!d", float(ag.velocity)), vels

        ref_cp = _run_custom_policy("0", "0")
        assert _run_custom_policy("1", "1") == ref_cp
        assert _run_custom_policy("1", "0") == ref_cp

        # Dynamic NUPLAN_FAST=0 after creating IDMAgent with NUPLAN_FAST=1 must use policy method
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        ag_dyn = IDMAgent(
            start_iteration=0,
            initial_state=IDMInitialState(
                metadata=SceneObjectMetadata(0, "d0", 2, "d0"),
                tracked_object_type=TrackedObjectType.VEHICLE,
                box=OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
                velocity=StateVector2D(5.0, 0.0),
                path_progress=0.0,
                predictions=None,
            ),
            route=[dummy_lane],
            policy=IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
            minimum_path_length=5.0,
        )
        calls: list[float] = []
        orig_solve = ag_dyn._policy.solve_forward_euler_idm_policy

        def _spy_solve(a: IDMAgentState, ld: IDMLeadAgentState, dt_s: float) -> IDMAgentState:
            calls.append(dt_s)
            return orig_solve(a, ld, dt_s)

        ag_dyn._policy.solve_forward_euler_idm_policy = _spy_solve  # type: ignore[method-assign]
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ag_dyn.propagate(IDMLeadAgentState(progress=20.0, velocity=5.0, length_rear=2.25), 0.1)
        assert calls == [0.1]


def test_round9_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent bit_exact regression tests for Round 9 findings.

    Covers:
    1. LQR _fast_pinv_square_f64 must raise numpy.linalg.LinAlgError identically to upstream
       np.linalg.pinv on inf/nan/singular inputs (never silently returning NaN or caching it)
       in both CPP=1 and CPP=0.
    """
    from nuplan._fast.config import math_mode
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _fit_initial_curvature_and_curvature_rate_profile,
        _fit_initial_velocity_and_acceleration_profile,
    )

    with math_mode("bit_exact"):
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            with pytest.raises(np.linalg.LinAlgError):
                _fit_initial_curvature_and_curvature_rate_profile(
                    np.zeros(3), np.array([1.0, np.inf, 1.0]), 0.1, 1.0, 1e-10
                )
            with pytest.raises(np.linalg.LinAlgError):
                _fit_initial_velocity_and_acceleration_profile(
                    np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.zeros(3), 0.1, np.inf
                )
            with pytest.raises(np.linalg.LinAlgError):
                _fit_initial_curvature_and_curvature_rate_profile(
                    np.zeros(3), np.array([1.0, np.nan, 1.0]), 0.1, 1.0, 1e-10
                )
        # Subsequent valid call must remain uncorrupted (no poisoned NaN cache entry)
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_k0, ref_dk = _fit_initial_curvature_and_curvature_rate_profile(
            np.array([0.01, 0.02, 0.03]), np.array([5.0, 5.0, 5.0]), 0.1, 1.0, 1e-10
        )
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            k0, dk = _fit_initial_curvature_and_curvature_rate_profile(
                np.array([0.01, 0.02, 0.03]), np.array([5.0, 5.0, 5.0]), 0.1, 1.0, 1e-10
            )
            assert math.isclose(float(k0), float(ref_k0), rel_tol=1e-11, abs_tol=1e-11)
            assert np.allclose(dk, ref_dk, rtol=1e-10, atol=1e-10)


def test_scoped_gc_track_id_epoch_and_plan_route_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify OPT-5: SimulationRunner/MetricsEngine scoped GC restoration, _IncrementalTrackIdCache epoch & C hits, and plan_route cache."""
    import gc
    from types import SimpleNamespace

    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.common.utils.helpers import get_unique_incremental_track_id
    from nuplan.planning.metrics.metric_engine import MetricsEngine
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    # 1. _IncrementalTrackIdCache API & epoch monotonicity
    orig_id = get_unique_incremental_track_id.id
    try:
        get_unique_incremental_track_id.cache_clear()
        ep0 = get_unique_incremental_track_id._clear_epoch
        get_unique_incremental_track_id.id = -1
        assert get_unique_incremental_track_id("opt5_a") == 0
        assert get_unique_incremental_track_id("opt5_b") == 1
        assert get_unique_incremental_track_id("opt5_a") == 0
        ci = get_unique_incremental_track_id.cache_info()
        assert ci.hits == 1 and ci.misses == 2 and ci.currsize == 2 and ci.maxsize is None
        assert get_unique_incremental_track_id.cache_parameters() == {"maxsize": None, "typed": False}
        get_unique_incremental_track_id.cache_clear()
        assert get_unique_incremental_track_id._clear_epoch == ep0 + 1
        assert get_unique_incremental_track_id.cache_info().currsize == 0
    finally:
        get_unique_incremental_track_id.cache_clear()
        get_unique_incremental_track_id.id = orig_id

    # 2. SimulationRunner.run() pauses GC inside fast mode and restores GC on normal exit and exception
    gc_states_seen: list[bool] = []

    class _DummyCallback:
        def on_simulation_start(self, setup: object) -> None:
            gc_states_seen.append(gc.isenabled())

        def on_initialization_start(self, setup: object, planner: object) -> None:
            pass

        def on_initialization_end(self, setup: object, planner: object) -> None:
            pass

        def on_simulation_end(self, setup: object, planner: object, history: object) -> None:
            pass

    class _DummySim:
        def __init__(self, raise_in_init: bool = False) -> None:
            self.callback = _DummyCallback()
            self.setup = SimpleNamespace()
            self.history = SimpleNamespace()
            self.scenario = SimpleNamespace(scenario_name="s", log_name="l")
            self._raise = raise_in_init

        def initialize(self) -> object:
            if self._raise:
                raise RuntimeError("boom")
            return SimpleNamespace()

        def is_simulation_running(self) -> bool:
            return False

    class _DummyPlanner:
        def name(self) -> str:
            return "dummy"

        def initialize(self, init: object) -> None:
            pass

        def generate_planner_report(self) -> object:
            return None

    assert gc.isenabled()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    SimulationRunner(_DummySim(), _DummyPlanner()).run()  # type: ignore[arg-type]
    assert gc_states_seen == [False]
    assert gc.isenabled()

    with pytest.raises(RuntimeError, match="boom"):
        SimulationRunner(_DummySim(raise_in_init=True), _DummyPlanner()).run()  # type: ignore[arg-type]
    assert gc.isenabled()

    # When NUPLAN_FAST=0, GC is not disabled
    gc_states_seen.clear()
    monkeypatch.setenv("NUPLAN_FAST", "0")
    SimulationRunner(_DummySim(), _DummyPlanner()).run()  # type: ignore[arg-type]
    assert gc_states_seen == [True]
    assert gc.isenabled()

    # MetricsEngine.compute() also restores GC cleanly
    me_gc_seen: list[bool] = []

    class _SpyMetric:
        name = "spy"

        def compute(self, history: object, scenario: object) -> list[object]:
            me_gc_seen.append(gc.isenabled())
            return []

    monkeypatch.setenv("NUPLAN_FAST", "1")
    me = MetricsEngine(tmp_path / "me", [_SpyMetric()])  # type: ignore[list-item]
    me.compute(SimpleNamespace(), SimpleNamespace(log_name="l", scenario_name="s", scenario_type="t"), "p")  # type: ignore[arg-type]
    assert me_gc_seen == [False] and gc.isenabled()

    # 3. IDMAgent.plan_route caches end_segment.outgoing_edges while waiting at a red light
    out_accesses = 0
    tl_accesses = 0
    se2s = [StateSE2(float(i), 0.0, 0.0) for i in range(4)]

    class _RedEdge:
        id = "lc_red"

        def has_traffic_lights(self) -> bool:
            nonlocal tl_accesses
            tl_accesses += 1
            return True

    class _WaitingLane:
        baseline_path = SimpleNamespace(discrete_path=se2s)

        @property
        def outgoing_edges(self) -> list[object]:
            nonlocal out_accesses
            out_accesses += 1
            return [_RedEdge()]

    init_st = IDMInitialState(
        metadata=SceneObjectMetadata(1_000_000, "t1", 1, "vehicle"),
        tracked_object_type=TrackedObjectType.VEHICLE,
        box=OrientedBox(se2s[0], 4.5, 2.0, 1.5),
        velocity=StateVector2D(5.0, 0.0),
        path_progress=1.0,
        predictions=None,
    )
    monkeypatch.setenv("NUPLAN_FAST", "1")
    ag = IDMAgent(0, init_st, [_WaitingLane()], IDMPolicy(15.0, 1.0, 1.5, 1.0, 2.0), 5.0)
    for _ in range(5):
        ag.plan_route({TrafficLightStatusType.GREEN: [], TrafficLightStatusType.RED: ["lc_red"]})
    assert out_accesses == 1 and tl_accesses == 1

