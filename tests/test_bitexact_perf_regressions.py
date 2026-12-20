"""Regression and 0-ULP parity tests for Wave 1-3 bit-exact performance optimizations."""

from __future__ import annotations

import math
import sqlite3
import struct
from pathlib import Path
from typing import Any, Dict, List

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Polygon

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


def _pack_f64(v: float) -> bytes:
    return struct.pack("<d", float(v))


def _make_synthetic_map() -> NuPlanMap:
    class _DummyMapsDB:
        def load_vector_layer(self, map_name: str, layer_name: str) -> gpd.GeoDataFrame:
            raise KeyError(layer_name)

    nmap = NuPlanMap(_DummyMapsDB(), "synthetic")  # type: ignore[arg-type]
    lane_rows = []
    lc_rows = []
    driv_polys = []
    for lane_idx in range(3):
        y0 = 3997200.0 + lane_idx * 3.7 - 1.85
        y1 = y0 + 3.7
        for seg in range(12):
            x0 = 664000.0 + seg * 40.0
            x1 = x0 + 40.0
            fid = str(1000 + lane_idx * 100 + seg)
            poly = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            lane_rows.append(
                {
                    "fid": fid,
                    "lane_fid": int(fid),
                    "lane_group_fid": 5000 + seg,
                    "speed_limit_mps": 12.0,
                    "geometry": poly,
                }
            )
            driv_polys.append({"fid": f"d_{fid}", "geometry": poly})
            if seg < 11:
                lc_id = str(9000 + lane_idx * 100 + seg)
                lc_poly = Polygon([(x1 - 2.0, y0), (x1 + 2.0, y0), (x1 + 2.0, y1), (x1 - 2.0, y1)])
                lc_rows.append(
                    {
                        "fid": lc_id,
                        "lane_connector_fid": int(lc_id),
                        "lane_group_connector_fid": 8000 + seg,
                        "exit_lane_fid": int(fid),
                        "entry_lane_fid": int(fid) + 1,
                        "speed_limit_mps": 12.0,
                        "geometry": lc_poly,
                    }
                )

    lanes_gdf = gpd.GeoDataFrame(lane_rows).set_index("fid", drop=False)
    rb_rows = [
        {
            "fid": str(5000 + seg),
            "geometry": Polygon(
                [
                    (664000.0 + seg * 40.0, 3997198.15),
                    (664040.0 + seg * 40.0, 3997198.15),
                    (664040.0 + seg * 40.0, 3997209.25),
                    (664000.0 + seg * 40.0, 3997209.25),
                ]
            ),
        }
        for seg in range(12)
    ]
    rb_gdf = gpd.GeoDataFrame(rb_rows).set_index("fid", drop=False)
    lc_gdf = gpd.GeoDataFrame(lc_rows).set_index("fid", drop=False)
    driv_gdf = gpd.GeoDataFrame(driv_polys).set_index("fid", drop=False)
    nmap._vector_map["lanes_polygons"] = lanes_gdf
    nmap._vector_map["lane_groups_polygons"] = rb_gdf
    nmap._vector_map["lane_group_connectors"] = gpd.GeoDataFrame(columns=["fid", "geometry"])
    nmap._vector_map["lane_connectors"] = lc_gdf
    nmap._vector_map["gen_lane_connectors_scaled_width_polygons"] = lc_gdf
    nmap._vector_map["drivable_area"] = driv_gdf
    nmap._vector_map["baseline_paths"] = gpd.GeoDataFrame(columns=["fid", "lane_fid", "geometry"])
    nmap._vector_map["boundaries"] = gpd.GeoDataFrame(columns=["fid", "geometry"])
    nmap._vector_map["stop_polygons"] = gpd.GeoDataFrame(columns=["fid", "geometry"])
    nmap._vector_map["intersections"] = gpd.GeoDataFrame(columns=["fid", "geometry"])
    return nmap


def test_idm_agents_analytic_corridor_and_zero_dist_tiebreak_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ultra-low error (<= 1e-6) and exact d==0 STRtree tie-break parity for dense multi-lane IDM agents."""
    vp = get_pacifica_parameters()
    t_base = 1_620_000_000_000_000
    tl_empty = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}

    def _run(fast_val: str) -> np.ndarray:
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        rng = np.random.default_rng(77)
        agents: Dict[str, IDMAgent] = {}
        occ_geoms: Dict[str, Any] = {}
        # 2 lanes x 15 cars = 30 agents (exercises both n>10 and n<=10 STRtree tie-breaks and disjoint following)
        for i in range(30):
            lane_y = 3997200.0 + (i % 2) * 3.7
            x_start = 664005.0 + (i // 2) * 12.0
            pts = [
                StateSE2(x_start + s, lane_y + 0.3 * math.sin((x_start + s - 664000.0) * 0.015), 0.0)
                for s in np.linspace(0.0, 200.0, 41)
            ]
            vel_0 = float(rng.uniform(3.5, 11.5))
            init_st = IDMInitialState(
                metadata=SceneObjectMetadata(t_base, f"ag_{i}", i + 1, f"ag_{i}", "vehicle"),
                tracked_object_type=TrackedObjectType.VEHICLE,
                box=OrientedBox(pts[0], length=4.5, width=2.0, height=1.5),
                velocity=StateVector2D(vel_0, 0.0),
                path_progress=0.0,
                predictions=None,
            )
            route = [
                type(
                    "_Seg",
                    (),
                    {
                        "id": f"seg_{i}",
                        "speed_limit_mps": 12.0,
                        "outgoing_edges": [],
                        "baseline_path": type("_BL", (), {"discrete_path": pts})(),
                    },
                )()
            ]
            ag = IDMAgent(0, init_st, route, IDMPolicy(12.0, 1.0, 1.5, 1.5, 3.0), 20.0)  # type: ignore[arg-type]
            agents[f"ag_{i}"] = ag
            occ_geoms[f"ag_{i}"] = ag.projected_footprint

        mgr = IDMAgentManager(agents, STRTreeOccupancyMap(occ_geoms), None)  # type: ignore[arg-type]
        for step in range(25):
            ego = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(664000.0 + 1.1 * step, 3997200.0 + 1.5 * math.sin(0.08 * step), 0.0),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(t_base + step * 100_000),
            )
            mgr.propagate_agents(ego, 0.1, step, tl_empty, [], 250.0)
        return np.asarray(
            [
                [float(agents[f"ag_{i}"]._state.progress), float(agents[f"ag_{i}"]._state.velocity)]
                for i in range(30)
                if f"ag_{i}" in agents
            ],
            dtype=np.float64,
        )

    ref = _run("0")
    got = _run("1")
    max_abs = float(np.max(np.abs(ref - got)))
    assert max_abs < 1e-6, f"IDM agents diverged beyond 1e-6: max_abs={max_abs}"


def test_idm_planner_zero_ulp_rollout_and_lazy_materialize_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0-ULP parity for fused C++ IDMPlanner rollout and C++ materialize_lazy_rollout_c."""
    vp = get_pacifica_parameters()
    t_base = 1_620_000_000_000_000
    nmap = _make_synthetic_map()
    lane_pts = [
        StateSE2(664000.0 + s, 3997200.0 + 0.4 * math.sin(s * 0.015), 0.4 * 0.015 * math.cos(s * 0.015))
        for s in np.linspace(0.0, 300.0, 75)
    ]

    def _run(fast_val: str) -> np.ndarray:
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        planner = IDMPlanner(12.0, 1.0, 1.5, 1.5, 3.0, 16, 0.5, 80.0)
        planner.initialize(PlannerInitialization(["5000", "5001"], StateSE2(664250.0, 3997200.0, 0.0), nmap))
        planner._ego_path = create_path_from_se2(lane_pts)
        planner._ego_path_linestring = LineString([(p.x, p.y) for p in lane_pts])
        planner._initialized = True
        rows: List[List[float]] = []
        for f in range(15):
            ego = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(664010.0 + 1.0 * f, 3997200.0, 0.0),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(9.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(t_base + f * 100_000),
            )
            obs = []
            for j in range(18):
                ox = 664012.0 + f * 0.5 + j * 11.0
                oy = 3997200.0 + (j % 3) * 3.7 + 0.4 * math.sin((ox - 664000.0) * 0.015)
                obs.append(
                    Agent(
                        TrackedObjectType.VEHICLE,
                        OrientedBox(StateSE2(ox, oy, 0.05 * math.cos(j)), 4.5, 2.0, 1.5),
                        StateVector2D(5.5, 0.0),
                        SceneObjectMetadata(t_base + f * 100_000, f"o_{j}", j + 1, f"o_{j}", "vehicle"),
                    )
                )
            buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects(obs))], 0.1)
            pin = PlannerInput(SimulationIteration(TimePoint(t_base + f * 100_000), f), buf, [])
            tr = planner.compute_planner_trajectory(pin)
            for st in tr.get_sampled_trajectory():
                rows.append(
                    [
                        float(st.time_us),
                        float(st.rear_axle.x),
                        float(st.rear_axle.y),
                        float(st.rear_axle.heading),
                        float(st.center.x),
                        float(st.center.y),
                        float(st.dynamic_car_state.rear_axle_velocity_2d.x),
                    ]
                )
        return np.asarray(rows, dtype=np.float64)

    ref = _run("0")
    got = _run("1")
    assert np.array_equal(ref, got), f"IDMPlanner diverged: max_abs={np.max(np.abs(ref - got))}"


def test_lqr_f64_banded_and_kinematic_bicycle_cpp_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify float64 banded LQRTracker parity (incl. zero-vel DD fallback) and 0-ULP C++ KinematicBicycleModel."""
    vp = get_pacifica_parameters()
    t_base = 1_620_000_000_000_000
    ref_states = []
    for k in range(50):
        ts = k * 0.1
        x = 664000.0 + 10.0 * ts
        y = 3997200.0 + 2.5 * math.sin(0.08 * ts)
        vy = 2.5 * 0.08 * math.cos(0.08 * ts)
        h = math.atan2(vy, 10.0)
        ref_states.append(
            EgoState.build_from_rear_axle(
                StateSE2(x, y, h),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(math.hypot(10.0, vy), 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(t_base + k * 100_000),
            )
        )

    # 1. Exact 0-ULP KinematicBicycleModel C++ parity across turning, wrap-around, and clamped steering
    test_cases = [
        (0.25, 0.4, 0.3, -0.5, 0.15),
        (-3.13, -0.9, -0.2, 2.5, -1.2),
        (3.13, 0.9, 0.5, -1.5, 1.8),
        (0.0, 0.0, 0.0, 0.25, 0.0),
    ]
    dt = TimePoint(100_000)
    for h0, sa0, ax0, ideal_ax, ideal_sr in test_cases:
        st0 = EgoState.build_from_rear_axle(
            StateSE2(664123.45, 3997211.75, h0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(9.3, 0.0),
            rear_axle_acceleration_2d=StateVector2D(ax0, 0.0),
            tire_steering_angle=sa0,
            time_point=TimePoint(t_base),
        )
        ideal = DynamicCarState.build_from_rear_axle(
            vp.rear_axle_to_center, StateVector2D(9.3, 0.0), StateVector2D(ideal_ax, 0.0), tire_steering_rate=ideal_sr
        )
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_next = KinematicBicycleModel(vp).propagate_state(st0, ideal, dt)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        got_next = KinematicBicycleModel(vp).propagate_state(st0, ideal, dt)
        for a, b in zip(iter(ref_next), iter(got_next)):
            assert _pack_f64(a) == _pack_f64(b)
        assert _pack_f64(ref_next.center.x) == _pack_f64(got_next.center.x)
        assert _pack_f64(ref_next.center.y) == _pack_f64(got_next.center.y)

    # 2. LQRTracker float64 O(M) banded parity vs NUPLAN_FAST=0
    def _run_lqr(fast_val: str) -> np.ndarray:
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        tracker = LQRTracker(
            q_longitudinal=[10.0],
            r_longitudinal=[1.0],
            q_lateral=[1.0, 10.0, 0.0],
            r_lateral=[1.0],
            discretization_time=0.1,
            tracking_horizon=10,
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
            stopping_proportional_gain=0.5,
            stopping_velocity=0.2,
        )
        model = KinematicBicycleModel(vp)
        cur = ref_states[0]
        traj_out = []
        for k in range(25):
            tr = InterpolatedTrajectory(ref_states[k : k + 25])
            cmd = tracker.track_trajectory(
                SimulationIteration(TimePoint(t_base + k * 100_000), k),
                SimulationIteration(TimePoint(t_base + (k + 1) * 100_000), k + 1),
                cur,
                tr,
            )
            cur = model.propagate_state(cur, cmd, dt)
            traj_out.append([cur.rear_axle.x, cur.rear_axle.y, cur.rear_axle.heading, cur.dynamic_car_state.speed])
        return np.asarray(traj_out, dtype=np.float64)

    ref_lqr = _run_lqr("0")
    got_lqr = _run_lqr("1")
    assert float(np.max(np.abs(ref_lqr - got_lqr))) < 1e-8


def test_interpolated_trajectory_direct_rear_axle_and_mode_switch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C++ InterpolatedTrajectory direct rear_axle extraction, type check, and mode switching."""
    vp = get_pacifica_parameters()
    t_base = 1_620_000_000_000_000
    # Construct fresh CarFootprints WITHOUT pre-cached rear_axle to test C++ direct center->rear_axle formula
    states = []
    for k in range(6):
        cf = CarFootprint(StateSE2(664000.0 + k * 2.0, 3997200.0 + k * 0.1, 0.2), vp)
        dyn = DynamicCarState.build_from_rear_axle(
            vp.rear_axle_to_center, StateVector2D(10.0, 0.0), StateVector2D(0.1, 0.0), tire_steering_rate=0.0
        )
        states.append(EgoState(cf, dyn, 0.0, True, TimePoint(t_base + k * 100_000)))

    monkeypatch.setenv("NUPLAN_FAST", "0")
    tr_ref = InterpolatedTrajectory(states)
    q_tp = TimePoint(t_base + 250_000)
    st_ref = tr_ref.get_state_at_time(q_tp)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
    tr_ae = InterpolatedTrajectory(states)
    st_ae = tr_ae.get_state_at_time(q_tp)
    assert _pack_f64(st_ref.rear_axle.x) == _pack_f64(st_ae.rear_axle.x)
    assert _pack_f64(st_ref.rear_axle.y) == _pack_f64(st_ae.rear_axle.y)
    assert _pack_f64(st_ref.rear_axle.heading) == _pack_f64(st_ae.rear_axle.heading)

    # Ensure heterogeneous trajectory elements still raise AssertionError in C++ fast path
    with pytest.raises(AssertionError):
        InterpolatedTrajectory([states[0], "not_an_ego_state"])  # type: ignore[list-item]


def test_nuplan_map_fast_dispatch_and_invalidation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NuPlanMap direct dispatch parity across LANE, LANE_CONNECTOR, DRIVABLE_AREA and cache invalidation."""
    nmap = _make_synthetic_map()
    pts = [
        Point2D(664015.0, 3997200.0),
        Point2D(664040.0, 3997203.7),
        Point2D(664120.5, 3997207.4),
        Point2D(664015.0, 3997190.0),
        Point2D(664080.0, 3997200.5),
    ]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_in = [nmap.is_in_layer(p, SemanticMapLayer.DRIVABLE_AREA) for p in pts]
    ref_near = [nmap.get_distance_to_nearest_map_object(p, SemanticMapLayer.DRIVABLE_AREA) for p in pts]
    ref_lanes = [[o.id for o in nmap.get_all_map_objects(p, SemanticMapLayer.LANE)] for p in pts]
    ref_lcs = [[o.id for o in nmap.get_all_map_objects(p, SemanticMapLayer.LANE_CONNECTOR)] for p in pts]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    # Run twice to exercise both cold resolve and warm _fast_dispatch / _fast_lc_dispatch hits
    for _ in range(2):
        assert [nmap.is_in_layer(p, SemanticMapLayer.DRIVABLE_AREA) for p in pts] == ref_in
        assert [nmap.get_distance_to_nearest_map_object(p, SemanticMapLayer.DRIVABLE_AREA) for p in pts] == ref_near
        assert [[o.id for o in nmap.get_all_map_objects(p, SemanticMapLayer.LANE)] for p in pts] == ref_lanes
        assert [[o.id for o in nmap.get_all_map_objects(p, SemanticMapLayer.LANE_CONNECTOR)] for p in pts] == ref_lcs

    # Mutate cached GeoDataFrames IN PLACE (df.drop(..., inplace=True) keeps df identity while replacing _mgr)
    # and verify both _fast_dispatch / _fast_lc_dispatch and _fast_map_cache invalidate cleanly.
    driv_df = nmap._vector_map["drivable_area"]
    driv_df.drop("d_1000", inplace=True)
    lc_df = nmap._vector_map["gen_lane_connectors_scaled_width_polygons"]
    lc_df.drop("9000", inplace=True)
    p_driv_dropped = Point2D(664015.0, 3997200.0)
    p_lc_dropped = Point2D(664040.0, 3997200.0)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_in_after = nmap.is_in_layer(p_driv_dropped, SemanticMapLayer.DRIVABLE_AREA)
    ref_near_after = nmap.get_distance_to_nearest_map_object(p_driv_dropped, SemanticMapLayer.DRIVABLE_AREA)
    ref_lc_after = [o.id for o in nmap.get_all_map_objects(p_lc_dropped, SemanticMapLayer.LANE_CONNECTOR)]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    assert ref_in_after is False
    assert nmap.is_in_layer(p_driv_dropped, SemanticMapLayer.DRIVABLE_AREA) is False
    assert nmap.get_distance_to_nearest_map_object(p_driv_dropped, SemanticMapLayer.DRIVABLE_AREA) == ref_near_after
    assert [o.id for o in nmap.get_all_map_objects(p_lc_dropped, SemanticMapLayer.LANE_CONNECTOR)] == ref_lc_after
    assert ref_lc_after == []

    # Mutate _vector_map entry by replacing DataFrame and verify automatic dispatch invalidation
    empty_driv = gpd.GeoDataFrame(columns=["fid", "geometry"]).set_index("fid", drop=False)
    nmap._vector_map["drivable_area"] = empty_driv
    assert nmap.is_in_layer(pts[0], SemanticMapLayer.DRIVABLE_AREA) is False


def test_sqlite_hoisted_batch_and_dim_cache_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify hoisted SQLite batch materializer preserves -0.0 sign bits, varying dims, and track_id hits."""
    from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_tracked_objects_for_lidarpc_token_from_db

    db_path = str(tmp_path / "parity.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL
        );
        CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
        """
    )
    cat_v = bytes.fromhex("aa" * 16)
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_v, "vehicle"))
    t0 = bytes.fromhex("11" * 16)
    t1 = bytes.fromhex("22" * 16)
    conn.execute("INSERT INTO track VALUES (?, ?)", (t0, cat_v))
    conn.execute("INSERT INTO track VALUES (?, ?)", (t1, cat_v))

    lp_hexes = []
    for f in range(4):
        lp = bytes.fromhex(f"{f + 1:032x}")
        lp_hexes.append(lp.hex())
        conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lp, 1_000_000 + f * 100_000))
        # Include +0.0, -0.0, repeated constant dims on t0, and changing width on t1
        conn.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (bytes.fromhex(f"a{f:031x}"), lp, t0, 10.0 + f, -0.0, 0.0, 0.0, 2.0, 4.5, 1.5, 0.0, -0.0),
        )
        conn.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (bytes.fromhex(f"b{f:031x}"), lp, t1, 20.0 + f, 1.0, 0.0, 0.1, 2.0 + 0.1 * f, 4.5, 1.5, 3.0, 0.0),
        )
    conn.commit()
    conn.close()

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_frames = {h: list(get_tracked_objects_for_lidarpc_token_from_db(db_path, h)) for h in lp_hexes}

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    fast_frames = get_parsed_tracked_objects_direct_from_db(db_path, lp_hexes)
    assert fast_frames is not None
    for h in lp_hexes:
        assert len(fast_frames[h]) == len(ref_frames[h])
        for a, b in zip(ref_frames[h], fast_frames[h]):
            assert _pack_f64(a.center.x) == _pack_f64(b.center.x)
            assert _pack_f64(a.center.y) == _pack_f64(b.center.y)
            assert _pack_f64(a.box.width) == _pack_f64(b.box.width)
            assert _pack_f64(a.box.length) == _pack_f64(b.box.length)
            assert _pack_f64(a.box.height) == _pack_f64(b.box.height)
            assert _pack_f64(a.velocity.x) == _pack_f64(b.velocity.x)
            assert _pack_f64(a.velocity.y) == _pack_f64(b.velocity.y)


def test_weighted_average_aggregator_fast_group_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify fast _group_scenario_metrics NumPy masking executes and matches upstream filtering bit-for-bit."""
    df = pd.DataFrame(
        {
            "scenario_name": ["s1", "s2", "s3", "s4", "s1", "s5"],
            "log_name": ["l1", "l1", "l2", "l2", "l1", "l3"],
            "planner_name": ["p1", "p1", "p1", "p1", "p2", "p2"],
            "scenario_type": ["type_a", "type_b", "type_a", "type_b", "type_a", "type_c"],
            "num_scenarios": [1, 1, 1, 1, 1, 1],
            "metric_score": [0.9, 0.5, 0.7, np.nan, 0.25, 0.8],
        }
    )
    mdf = MetricStatisticsDataFrame(metric_statistic_name="ego_progress", metric_statistics_dataframe=df)
    agg = WeightedAverageMetricAggregator(
        name="weighted_avg",
        metric_weights={"ego_progress": 1.0},
        file_name="weighted_avg",
        aggregator_save_path=tmp_path,
        multiple_metrics=[],
    )

    for planner, expected_len in (("p1", 4), ("p2", 2)):
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref = agg._group_scenario_metrics({"ego_progress": mdf}, planner)
        assert len(ref) == expected_len

        monkeypatch.setenv("NUPLAN_FAST", "1")
        # Verify the direct metric_statistics_dataframe NumPy fast path executes without calling query_scenarios
        def _fail_query(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("fast path unexpectedly fell back to query_scenarios")

        with monkeypatch.context() as mp:
            mp.setattr(mdf, "query_scenarios", _fail_query)
            got = agg._group_scenario_metrics({"ego_progress": mdf}, planner)

        assert len(got) == expected_len
        assert list(ref.keys()) == list(got.keys())
        for k in ref:
            assert list(ref[k].keys()) == list(got[k].keys())
            for sub_k in ref[k]:
                rv, gv = ref[k][sub_k], got[k][sub_k]
                if isinstance(rv, float) and math.isnan(rv):
                    assert isinstance(gv, float) and math.isnan(gv)
                else:
                    assert rv == gv, f"Aggregator mismatch on {planner}/{k}/{sub_k}: {rv!r} vs {gv!r}"

    # Verify single-planner full-mask branch as well
    df_single = df[df["planner_name"] == "p1"].reset_index(drop=True)
    mdf_single = MetricStatisticsDataFrame(metric_statistic_name="ego_progress", metric_statistics_dataframe=df_single)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_single = agg._group_scenario_metrics({"ego_progress": mdf_single}, "p1")
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with monkeypatch.context() as mp:
        mp.setattr(mdf_single, "query_scenarios", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fallback")))
        got_single = agg._group_scenario_metrics({"ego_progress": mdf_single}, "p1")
    assert len(got_single) == 4
    assert list(ref_single.keys()) == list(got_single.keys())
    for k in ref_single:
        for sub_k in ref_single[k]:
            rv, gv = ref_single[k][sub_k], got_single[k][sub_k]
            if isinstance(rv, float) and math.isnan(rv):
                assert isinstance(gv, float) and math.isnan(gv)
            else:
                assert rv == gv


def test_geos_layer_flat_polygon_bvh_and_batch_queries_parity() -> None:
    """Verify pure-C++ flat polygon + BVH GeosLayerIndex matches Shapely on holes, MultiPolygons, boundaries, and LineStrings."""
    from shapely.geometry import MultiPolygon

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    cpp = get_fast_sim_cpp()
    assert cpp is not None

    geoms: List[Any] = [
        # 0: Polygon with interior hole
        Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], [[(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]]),
        # 1: MultiPolygon
        MultiPolygon(
            [
                Polygon([(15.0, 0.0), (20.0, 0.0), (20.0, 5.0), (15.0, 5.0)]),
                Polygon([(22.0, 0.0), (26.0, 0.0), (26.0, 5.0), (22.0, 5.0)]),
            ]
        ),
        # 2: Non-polygon LineString (exercises clean GEOS fallback)
        LineString([(30.0, 0.0), (35.0, 5.0)]),
    ]
    # Add 80 extra polygons so n_valid > 64 triggers the flat binary BVH path
    for k in range(80):
        x0 = 40.0 + k * 6.0
        geoms.append(Polygon([(x0, 0.0), (x0 + 4.0, 0.0), (x0 + 4.0, 4.0), (x0, 4.0)]))

    cap = cpp.geos_layer_index_create_c(geoms)
    assert cap is not None

    pts = [
        (1.0, 1.0),     # inside poly 0 exterior, outside hole
        (5.0, 5.0),     # inside poly 0 hole (must be outside, dist == 2.0)
        (0.0, 5.0),     # exact boundary of poly 0 (contains=False, dist=0.0)
        (17.5, 2.5),    # inside MultiPolygon part 0
        (24.0, 2.5),    # inside MultiPolygon part 1
        (21.0, 2.5),    # between MultiPolygon parts (dist == 1.0)
        (32.5, 2.5),    # on LineString 2 (contains=False, dist=0.0)
        (32.5, 3.5),    # near LineString 2
        (40.0 + 35 * 6.0 + 2.0, 2.0),   # inside BVH polygon
        (40.0 + 35 * 6.0 + 5.0, 2.0),   # between two BVH polygons (equidistant tie -> lower index wins!)
    ]
    xs = np.asarray([p[0] for p in pts], dtype=np.float64)
    ys = np.asarray([p[1] for p in pts], dtype=np.float64)
    out_in = np.empty(len(pts), dtype=np.uint8)
    cpp.geos_layer_contains_xy_batch_c(cap, xs, ys, out_in)
    batch_idx = cpp.geos_layer_containing_indices_xy_batch_c(cap, xs, ys)
    out_dists = np.empty(len(pts), dtype=np.float64)
    cpp.geos_layer_distances_xy_batch_c(cap, xs, ys, out_dists)

    from shapely.geometry import Point

    for i, (px, py) in enumerate(pts):
        sp = Point(px, py)
        ref_hits = [gi for gi, g in enumerate(geoms) if g.contains(sp)]
        ref_in = len(ref_hits) > 0
        ref_dists = [g.distance(sp) for g in geoms]
        ref_min_d = min(ref_dists)
        ref_best_i = ref_dists.index(ref_min_d)

        assert bool(cpp.geos_layer_contains_xy_c(cap, px, py)) is ref_in
        assert bool(out_in[i]) is ref_in
        assert cpp.geos_layer_containing_indices_xy_c(cap, px, py) == ref_hits
        assert batch_idx[i] == ref_hits
        got_i, got_d = cpp.geos_layer_nearest_xy_c(cap, px, py)
        assert got_i == ref_best_i
        assert abs(got_d - ref_min_d) <= 1e-12
        assert abs(float(out_dists[i]) - ref_min_d) <= 1e-12


def test_batch_route_drivable_collision_ttc_metrics_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify batched extract_corners_route, DrivableAreaCompliance, Collision, and TTC match NUPLAN_FAST=0."""
    from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import (
        DrivableAreaComplianceStatistics,
    )
    from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
    from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
        EgoAtFaultCollisionStatistics,
    )
    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        TimeToCollisionStatistics,
    )
    from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample

    nmap = _make_synthetic_map()
    vp = get_pacifica_parameters()
    t_base = 1_620_000_000_000_000

    history = SimulationHistory(nmap, None)
    for k in range(25):
        ego = EgoState.build_from_rear_axle(
            StateSE2(664005.0 + 3.0 * k, 3997200.0 + (2.8 if k >= 18 else 0.0), 0.0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(8.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(t_base + k * 100_000),
        )
        objs = [
            Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(664026.0, 3997200.0, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(t_base + k * 100_000, f"tok_a_{k}", 1, "trk_hit", "vehicle"),
            ),
            Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(664055.0, 3997200.0, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(2.0, 0.0),
                SceneObjectMetadata(t_base + k * 100_000, f"tok_b_{k}", 2, "trk_ahead", "vehicle"),
            ),
        ]
        obs = DetectionsTracks(TrackedObjects(objs))
        it = SimulationIteration(TimePoint(t_base + k * 100_000), k)
        history.add_sample(SimulationHistorySample(it, ego, InterpolatedTrajectory([ego, ego]), obs, []))

    class _DummyScen:
        scenario_name = "r2_metrics_parity"
        scenario_type = "test"
        map_api = nmap
        database_interval = 0.1

    def _run_metrics(fast_val: str) -> tuple[Any, ...]:
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        m_lc = EgoLaneChangeStatistics("ego_lane_change", "Dynamics", max_fail_rate=0.3)
        m_col = EgoAtFaultCollisionStatistics("no_ego_at_fault_collisions", "Dynamics", m_lc)
        m_ttc = TimeToCollisionStatistics("time_to_collision_within_bound", "Dynamics", m_lc, m_col, 0.1, 3.0, 0.95)
        m_driv = DrivableAreaComplianceStatistics("drivable_area_compliance", "Dynamics", m_lc, max_violation_threshold=0.3)
        r_lc = m_lc.compute(history, _DummyScen())  # type: ignore[arg-type]
        r_col = m_col.compute(history, _DummyScen())  # type: ignore[arg-type]
        r_ttc = m_ttc.compute(history, _DummyScen())  # type: ignore[arg-type]
        r_driv = m_driv.compute(history, _DummyScen())  # type: ignore[arg-type]
        return (
            float(r_lc[0].statistics[-1].value),
            bool(r_col[0].statistics[-1].value),
            [float(v) for v in r_ttc[0].time_series.values],
            bool(r_driv[0].statistics[-1].value),
            [float(v) for v in r_driv[1].time_series.values],
        )

    assert _run_metrics("1") == _run_metrics("0")


def test_zero_import_scipy_de_boor_probe_and_gc_state_preservation(tmp_path: Path) -> None:
    """Verify scipy_interp1d_uses_de_boor avoids importing scipy.interpolate and SQLite bulk GC pause preserves GC state."""
    import gc
    import subprocess
    import sys

    script = """
import sys
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw, scipy_interp1d_uses_de_boor
mod = get_fast_sim_cpp_raw()
assert mod is not None
assert "scipy.interpolate" not in sys.modules
probe = scipy_interp1d_uses_de_boor()
assert "scipy.interpolate" not in sys.modules
# Verify source probe matches live scipy.interpolate.interp1d
import math, numpy as np
from scipy.interpolate import interp1d
x_pts = np.array([6.0, 7.5], dtype=np.float64)
y_2d = np.array([[6.0, math.sin(1.6) * 2.0], [7.5, math.sin(2.0) * 2.0]], dtype=np.float64)
got = float(interp1d(x_pts, y_2d, axis=0)(7.123)[1])
de_boor = ((7.123 - 6.0) / 1.5) * y_2d[1, 1] + ((7.5 - 7.123) / 1.5) * y_2d[0, 1]
assert probe == (got == float(de_boor))
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    # Verify SQLite ScopedBulkGcPause preserves both GC-enabled and GC-disabled caller states
    from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db

    db_path = str(tmp_path / "gc_test.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        """
    )
    c_tok = b"\x01" * 16
    t_tok = b"\x02" * 16
    lp_tok = b"\x03" * 16
    b_tok = b"\x04" * 16
    conn.execute("INSERT INTO category VALUES (?, ?)", (c_tok, "vehicle"))
    conn.execute("INSERT INTO track VALUES (?, ?, 2.0, 4.5, 1.5)", (t_tok, c_tok))
    conn.execute("INSERT INTO lidar_pc VALUES (?, NULL, NULL, NULL, NULL, NULL, '', 1000)", (lp_tok,))
    conn.execute(
        "INSERT INTO lidar_box VALUES (?, ?, ?, NULL, NULL, 1.0, 2.0, 0.0, 1.0, 2.0, 4.5, 1.5, 3.0, 0.0, 0.0, 0.1, 1.0)",
        (b_tok, lp_tok, t_tok),
    )
    conn.commit()
    conn.close()

    was_on = gc.isenabled()
    try:
        gc.enable()
        res_on = get_parsed_tracked_objects_direct_from_db(db_path, [lp_tok.hex()])
        assert res_on is not None and len(res_on[lp_tok.hex()]) == 1
        assert gc.isenabled() is True

        gc.disable()
        res_off = get_parsed_tracked_objects_direct_from_db(db_path, [lp_tok.hex()])
        assert res_off is not None and len(res_off[lp_tok.hex()]) == 1
        assert gc.isenabled() is False
    finally:
        if was_on:
            gc.enable()
        else:
            gc.disable()
