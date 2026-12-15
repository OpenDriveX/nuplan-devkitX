"""End-to-end & subsystem Pareto benchmark + accuracy audit for nuplan-devkitX.

Compares:
  1. Unmodified upstream reference (passed via ``--upstream`` or ``NUPLAN_UPSTREAM_ROOT``)
  2. ``nuplan-devkitX`` in ``algo_exact`` mode (default)
  3. ``nuplan-devkitX`` in ``math_exact`` mode
  4. Independent high-precision mathematical references (``python-flint`` / ``DOP853``) vs ``math_exact``

Usage::
    .venv/bin/python benchmarks/bench_nuplan.py --upstream /path/to/nuplan-devkit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _build_synthetic_db(db_path: str, n_frames: int = 150, n_objs: int = 100) -> Tuple[List[str], Dict[str, Any]]:
    """Create a realistic synthetic nuPlan SQLite DB (150 frames x 100 tracked objects)."""
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
        """
    )
    cats = [(bytes([i] * 16), name) for i, name in enumerate(["vehicle", "pedestrian", "bicycle", "traffic_cone"])]
    cur.executemany("INSERT INTO category VALUES (?, ?)", cats)
    rng = np.random.default_rng(12345)
    tracks = []
    for j in range(n_objs):
        ttok = j.to_bytes(16, "big")
        ctok = cats[j % 4][0]
        tracks.append((ttok, ctok, 2.0, 4.5, 1.5))
    cur.executemany("INSERT INTO track VALUES (?, ?, ?, ?, ?)", tracks)

    lp_hexes: List[str] = []
    t0 = 1_620_000_000_000_000
    boxes = []
    for f in range(n_frames):
        ts = t0 + f * 50_000
        lptok = (f + 1).to_bytes(16, "big")
        eptok = (f + 10000).to_bytes(16, "big")
        lp_hexes.append(lptok.hex())
        cur.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,1,0,0,0,10,0,0,0,0,0,0,0,0)",
            (eptok, ts, 664000.0 + f * 0.5, 3997200.0, 0.0),
        )
        cur.execute("INSERT INTO lidar_pc VALUES (?,NULL,NULL,?,NULL,NULL,'',?)", (lptok, eptok, ts))
        for j in range(n_objs):
            btok = ((f << 16) | j).to_bytes(16, "big")
            ttok = j.to_bytes(16, "big")
            x = 664000.0 + f * 0.5 + float(rng.uniform(-60, 80))
            y = 3997200.0 + float(rng.uniform(-25, 25))
            vx = float(rng.uniform(-2, 14))
            vy = float(rng.uniform(-1, 1))
            yaw = float(rng.uniform(-0.3, 0.3))
            boxes.append((btok, lptok, ttok, None, None, x, y, 0.0, 1.0, 2.0, 4.5, 1.5, vx, vy, 0.0, yaw, 1.0))
    cur.executemany("INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", boxes)
    conn.commit()
    conn.close()
    return lp_hexes, {"n_frames": n_frames, "n_objs": n_objs}


def _run_worker(mode: str, db_path: str, upstream_path: str | None) -> Dict[str, Any]:
    """Run the full workload inside the current process (called via isolated subprocess)."""
    if upstream_path is not None:
        # Inject minimal runtime shims for legacy packages removed from .venv so untouched upstream runs cleanly.
        import types

        sys.path.insert(0, upstream_path)
        if "sympy" not in sys.modules:
            sym_mod = types.ModuleType("sympy")

            class _SymPoint2D:
                def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
                    self.x = x
                    self.y = y

            sym_mod.Point2D = _SymPoint2D  # type: ignore[attr-defined]
            sys.modules["sympy"] = sym_mod
        if "pyquaternion" not in sys.modules:
            # Load pure-Python Quaternion implementation from nuplan-devkitX src tree without importing nuplan.
            import importlib.util

            q_path = Path(__file__).resolve().parents[1] / "src" / "nuplan" / "common" / "geometry" / "quaternion.py"
            spec = importlib.util.spec_from_file_location("pyquaternion", q_path)
            assert spec is not None and spec.loader is not None
            q_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(q_mod)
            sys.modules["pyquaternion"] = q_mod
        for mod_name in (
            "aiofiles",
            "aiofiles.os",
            "aioboto3",
            "boto3",
            "botocore",
            "botocore.config",
            "botocore.errorfactory",
            "botocore.exceptions",
            "cachetools",
            "nest_asyncio",
            "s3fs",
            "ujson",
            "urllib3",
            "urllib3.exceptions",
            "requests",
            "retry",
        ):
            if mod_name not in sys.modules:
                stub = types.ModuleType(mod_name)
                if mod_name in ("aiofiles", "botocore", "urllib3"):
                    stub.__path__ = []  # type: ignore[attr-defined]
                elif mod_name == "retry":
                    stub.retry = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
                elif mod_name == "ujson":
                    stub.loads = json.loads  # type: ignore[attr-defined]
                    stub.dumps = json.dumps  # type: ignore[attr-defined]
                elif mod_name in ("aioboto3", "boto3", "botocore.config", "cachetools"):
                    stub.__getattr__ = lambda _name: object  # type: ignore[attr-defined]
                elif mod_name in ("botocore.exceptions", "botocore.errorfactory", "urllib3.exceptions"):
                    stub.__getattr__ = lambda _name: Exception  # type: ignore[attr-defined]
                sys.modules[mod_name] = stub
        sys.modules["aiofiles"].os = sys.modules["aiofiles.os"]  # type: ignore[attr-defined]
        sys.modules["botocore"].config = sys.modules["botocore.config"]  # type: ignore[attr-defined]
        sys.modules["botocore"].errorfactory = sys.modules["botocore.errorfactory"]  # type: ignore[attr-defined]
        sys.modules["botocore"].exceptions = sys.modules["botocore.exceptions"]  # type: ignore[attr-defined]
        sys.modules["urllib3"].exceptions = sys.modules["urllib3.exceptions"]  # type: ignore[attr-defined]
    else:
        os.environ["NUPLAN_FAST"] = "1"
        os.environ["NUPLAN_FAST_CPP"] = "1"
        os.environ["NUPLAN_MATH_MODE"] = mode

    import geopandas as gpd
    from shapely.geometry import LineString, Polygon

    import nuplan
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_tracked_objects_for_lidarpc_token_from_db
    from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import (
        DrivableAreaComplianceStatistics,
    )
    from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
    from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_jerk import EgoLonJerkStatistics
    from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
        EgoAtFaultCollisionStatistics,
    )
    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        TimeToCollisionStatistics,
    )
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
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

    lp_hexes = [(f + 1).to_bytes(16, "big").hex() for f in range(150)]
    vp = get_pacifica_parameters()

    # Build realistic synthetic NuPlanMap (24 curved multi-lane roadblocks + 240 lanes + intersections)
    class _FakeMapsDB:
        def load_vector_layer(self, _map_name: str, layer_name: str) -> gpd.GeoDataFrame:
            return layers[layer_name]

    n_lanes = 200
    lane_rows, bl_rows, rb_rows = [], [], []
    for k in range(n_lanes):
        rb_idx = k // 4
        lane_in_rb = k % 4
        x0 = 664000.0 + rb_idx * 40.0
        y0 = 3997200.0 + lane_in_rb * 3.7
        xs = np.linspace(x0, x0 + 40.0, 12)
        ys = y0 + 0.4 * np.sin((xs - 664000.0) * 0.015)
        ls = LineString(np.column_stack([xs, ys]))
        poly = ls.buffer(1.85, cap_style=2)
        fid = str(1000 + k)
        rb_fid = str(5000 + rb_idx)
        lane_rows.append(
            {
                "fid": fid,
                "lane_fid": fid,
                "lane_group_fid": rb_fid,
                "left_boundary_fid": fid,
                "right_boundary_fid": fid,
                "speed_limit_mps": 13.5,
                "geometry": poly,
            }
        )
        bl_rows.append({"fid": fid, "lane_fid": fid, "lane_connector_fid": None, "geometry": ls})
        if lane_in_rb == 0:
            rb_poly = LineString([(x0, y0 + 5.55), (x0 + 40.0, y0 + 5.55)]).buffer(8.0, cap_style=2)
            rb_rows.append({"fid": rb_fid, "geometry": rb_poly})

    empty_gdf = gpd.GeoDataFrame({"fid": [], "geometry": []}, geometry="geometry")
    lanes_gdf = gpd.GeoDataFrame(lane_rows, geometry="geometry").set_index("fid", drop=False)
    bl_gdf = gpd.GeoDataFrame(bl_rows, geometry="geometry").set_index("fid", drop=False)
    rb_gdf = gpd.GeoDataFrame(rb_rows, geometry="geometry").set_index("fid", drop=False)
    inter_gdf = gpd.GeoDataFrame(
        [
            {"fid": "9001", "geometry": Polygon([(664080, 3997195), (664110, 3997195), (664110, 3997220), (664080, 3997220)])},
            {"fid": "9002", "geometry": Polygon([(664240, 3997195), (664270, 3997195), (664270, 3997220), (664240, 3997220)])},
        ],
        geometry="geometry",
    ).set_index("fid", drop=False)
    lc_gdf = gpd.GeoDataFrame(
        {
            "fid": [],
            "lane_connector_fid": [],
            "lane_group_connector_fid": [],
            "exit_lane_fid": [],
            "entry_lane_fid": [],
            "speed_limit_mps": [],
            "geometry": [],
        },
        geometry="geometry",
    )
    layers = {
        "lanes_polygons": lanes_gdf,
        "baseline_paths": bl_gdf,
        "lane_groups_polygons": rb_gdf,
        "intersections": inter_gdf,
        "lane_connectors": lc_gdf,
        "gen_lane_connectors_scaled_width_polygons": lc_gdf,
        "lane_group_connectors": empty_gdf,
        "stop_polygons": gpd.GeoDataFrame({"fid": [], "stop_polygon_type_fid": [], "geometry": []}, geometry="geometry"),
        "crosswalks": empty_gdf,
        "walkways": empty_gdf,
        "carpark_areas": empty_gdf,
        "generic_drivable_areas": empty_gdf,
        "boundaries": gpd.GeoDataFrame({"fid": [], "boundary_type_fid": [], "geometry": []}, geometry="geometry"),
        "road_segments": rb_gdf,
    }
    nmap = NuPlanMap(_FakeMapsDB(), "us-nv-las-vegas-strip")  # type: ignore[arg-type]

    gc.collect()
    tracemalloc.start()
    timings: Dict[str, float] = {}
    outputs: Dict[str, Any] = {"nuplan_file": nuplan.__file__}

    # 1. SQLite batch loading (150 frames x 100 objects)
    t0 = time.perf_counter()
    if upstream_path is None:
        from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db

        res_sql = get_parsed_tracked_objects_direct_from_db(db_path, lp_hexes)
        sql_count = sum(len(v) for v in res_sql.values())
    else:
        sql_count = 0
        for tok in lp_hexes:
            sql_count += sum(1 for _ in get_tracked_objects_for_lidarpc_token_from_db(db_path, tok))
    timings["sqlite_150x100_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["sqlite_count"] = sql_count

    # 2. LQRTracker + KinematicBicycleModel (200 closed-loop steps on curved UTM trajectory)
    t_base = 1_620_000_000_000_000
    ref_states = []
    for k in range(250):
        t_s = k * 0.1
        x = 664000.0 + 11.0 * t_s
        y = 3997200.0 + 3.0 * math.sin(0.06 * t_s)
        vy = 3.0 * 0.06 * math.cos(0.06 * t_s)
        h = math.atan2(vy, 11.0)
        spd = math.hypot(11.0, vy)
        ref_states.append(
            EgoState.build_from_rear_axle(
                StateSE2(x, y, h),
                StateVector2D(spd, 0.0),
                StateVector2D(0.0, 0.0),
                0.0,
                TimePoint(t_base + k * 100_000),
                vp,
            )
        )
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2, vp)
    bicycle = KinematicBicycleModel(vp)
    ego = ref_states[0]
    lqr_traj_xyhv: List[List[float]] = []

    t0 = time.perf_counter()
    for step in range(200):
        cur_it = SimulationIteration(TimePoint(t_base + step * 100_000), step)
        nxt_it = SimulationIteration(TimePoint(t_base + (step + 1) * 100_000), step + 1)
        sub_traj = InterpolatedTrajectory(ref_states[step : step + 45])
        cmd = tracker.track_trajectory(cur_it, nxt_it, ego, sub_traj)
        ego = bicycle.propagate_state(ego, cmd, TimePoint(100_000))
        lqr_traj_xyhv.append([float(ego.rear_axle.x), float(ego.rear_axle.y), float(ego.rear_axle.heading), float(ego.dynamic_car_state.speed)])
    timings["lqr_bicycle_200_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["lqr_traj"] = lqr_traj_xyhv

    # 3. IDMAgentManager (80 interacting agents x 50 steps)
    rng_a = np.random.default_rng(777)
    agents: Dict[str, IDMAgent] = {}
    occ_geoms: Dict[str, Any] = {}
    for i in range(80):
        lane_y = 3997200.0 + (i % 4) * 3.7
        x_start = 664005.0 + (i // 4) * 12.0
        pts = [
            StateSE2(x_start + s, lane_y + 0.3 * math.sin((x_start + s - 664000.0) * 0.015), 0.0)
            for s in np.linspace(0.0, 220.0, 45)
        ]
        vel_0 = float(rng_a.uniform(4.0, 11.0))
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
                {"id": f"seg_{i}", "speed_limit_mps": 12.0, "outgoing_edges": [], "baseline_path": type("_BL", (), {"discrete_path": pts})()},
            )()
        ]
        pol = IDMPolicy(12.0, 1.0, 1.5, 1.5, 3.0)
        ag = IDMAgent(0, init_st, route, pol, 20.0)  # type: ignore[arg-type]
        agents[f"ag_{i}"] = ag
        occ_geoms[f"ag_{i}"] = ag.projected_footprint
    occ_map = STRTreeOccupancyMap(occ_geoms)
    mgr = IDMAgentManager(agents, occ_map, nmap)
    tl_empty = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}

    t0 = time.perf_counter()
    for step in range(50):
        mgr.propagate_agents(ref_states[step], 0.1, step, tl_empty, [], 150.0)
    timings["idm_agents_80x50_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["idm_agents_end"] = [
        [float(agents[f"ag_{i}"]._state.progress), float(agents[f"ag_{i}"]._state.velocity)]
        for i in range(80)
        if f"ag_{i}" in agents
    ]

    # 4. IDMPlanner (50 closed-loop planning steps with 30 dynamic obstacles)
    planner = IDMPlanner(12.0, 1.0, 1.5, 1.5, 3.0, 16, 0.5, 80.0)
    route_rbs = [str(5000 + b) for b in range(12)]
    planner.initialize(PlannerInitialization(route_rbs, StateSE2(664450.0, 3997200.0, 0.0), nmap))
    # Initialize ego path directly from lane 0..11 baselines
    lane_pts = [
        StateSE2(664000.0 + s, 3997200.0 + 0.4 * math.sin(s * 0.015), 0.4 * 0.015 * math.cos(s * 0.015))
        for s in np.linspace(0.0, 480.0, 120)
    ]
    planner._ego_path = create_path_from_se2(lane_pts)
    planner._ego_path_linestring = LineString([(p.x, p.y) for p in lane_pts])
    planner._initialized = True
    obs_list = []
    for f in range(50):
        f_objs = []
        for j in range(30):
            ox = 664025.0 + f * 0.5 + j * 14.0
            oy = 3997200.0 + (j % 3) * 3.7 + 0.4 * math.sin((ox - 664000.0) * 0.015)
            f_objs.append(
                Agent(
                    TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(ox, oy, 0.0), 4.5, 2.0, 1.5),
                    StateVector2D(6.0, 0.0),
                    SceneObjectMetadata(t_base + f * 100_000, f"o_{j}", j + 1, f"o_{j}", "vehicle"),
                )
            )
        obs_list.append(DetectionsTracks(TrackedObjects(f_objs)))

    p_end_xy: List[List[float]] = []
    t0 = time.perf_counter()
    for f in range(50):
        buf = SimulationHistoryBuffer.initialize_from_list(1, [ref_states[f]], [obs_list[f]], 0.1)
        pin = PlannerInput(SimulationIteration(TimePoint(t_base + f * 100_000), f), buf, [])
        tr = planner.compute_planner_trajectory(pin)
        st_end = tr.get_sampled_trajectory()[-1]
        p_end_xy.append([float(st_end.center.x), float(st_end.center.y)])
    timings["idm_planner_50_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["idm_planner_xy"] = p_end_xy

    # 5. Map queries (1000 point queries across 200 lanes: is_in_layer + get_all_map_objects + nearest distance)
    rng_m = np.random.default_rng(999)
    q_pts = [
        Point2D(664000.0 + float(rng_m.uniform(-5, 1950)), 3997198.0 + float(rng_m.uniform(-2, 18)))
        for _ in range(1000)
    ]
    t0 = time.perf_counter()
    hits = 0
    dist_sum = 0.0
    for pt in q_pts:
        if nmap.is_in_layer(pt, SemanticMapLayer.LANE):
            hits += 1
        _ = nmap.get_all_map_objects(pt, SemanticMapLayer.LANE)
        _, d = nmap.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
        dist_sum += float(d)
    timings["map_queries_1000_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["map_hits"] = hits
    outputs["map_dist_sum"] = dist_sum

    # 6. Closed-loop metrics on 150-frame history (with close & colliding agents to exercise non-trivial TTC & collisions!)
    history = SimulationHistory(nmap, None)  # type: ignore[arg-type]
    for f in range(150):
        es = ref_states[f]
        frame_objs = []
        for j in range(40):
            # Place j==0 close ahead to generate active finite TTC values; j==1 colliding at f==110
            if j == 0:
                ox = es.center.x + 14.0
                oy = es.center.y
                ovx = 5.0
            elif j == 1 and f == 110:
                ox = es.center.x + 1.0
                oy = es.center.y
                ovx = 0.0
            else:
                ox = es.center.x + float(((j * 17) % 90) - 25)
                oy = es.center.y + float(((j % 5) - 2) * 3.8)
                ovx = 7.0
            frame_objs.append(
                Agent(
                    TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(ox, oy, es.center.heading), 4.5, 2.0, 1.5),
                    StateVector2D(ovx, 0.0),
                    SceneObjectMetadata(es.time_point.time_us, f"m_{j}", j + 1, f"m_{j}", "vehicle"),
                )
            )
        obs_f = DetectionsTracks(TrackedObjects(frame_objs))
        history.add_sample(
            SimulationHistorySample(
                SimulationIteration(es.time_point, f),
                es,
                InterpolatedTrajectory(ref_states[f : f + 5]),
                obs_f,
                [],
            )
        )

    class _DummyScenario:
        scenario_name = "bench_scen"
        scenario_type = "bench"
        map_api = nmap
        database_interval = 0.1

    scen = _DummyScenario()
    m_lc = EgoLaneChangeStatistics("ego_lane_change", "Dynamics", max_fail_rate=0.3)
    m_col = EgoAtFaultCollisionStatistics("no_ego_at_fault_collisions", "Dynamics", m_lc)
    m_ttc = TimeToCollisionStatistics("time_to_collision_within_bound", "Dynamics", m_lc, m_col, 0.1, 3.0, 0.95)
    m_comf = EgoLonJerkStatistics("ego_lon_jerk", "Dynamics", max_abs_lon_jerk=4.13)
    m_driv = DrivableAreaComplianceStatistics("drivable_area_compliance", "Dynamics", m_lc, max_violation_threshold=0.3)

    t0 = time.perf_counter()
    r_lc = m_lc.compute(history, scen)  # type: ignore[arg-type]
    timings["metric_lane_change_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_col = m_col.compute(history, scen)  # type: ignore[arg-type]
    timings["metric_collision_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_ttc = m_ttc.compute(history, scen)  # type: ignore[arg-type]
    timings["metric_ttc_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_comf = m_comf.compute(history, scen)  # type: ignore[arg-type]
    timings["metric_comfort_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    r_driv = m_driv.compute(history, scen)  # type: ignore[arg-type]
    timings["metric_drivable_ms"] = (time.perf_counter() - t0) * 1000.0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    ttc_vals = [float(v) for v in r_ttc[0].time_series.values]
    outputs["metric_scores"] = {
        "lane_change": float(r_lc[0].statistics[-1].value),
        "no_at_fault_col_pass": bool(r_col[0].statistics[-1].value),
        "n_collisions": len(m_col.all_collisions),
        "ttc_min": float(r_ttc[0].statistics[0].value),
        "ttc_pass": bool(r_ttc[0].statistics[-1].value),
        "ttc_finite_count": sum(1 for v in ttc_vals if math.isfinite(v)),
        "lon_jerk_max": float(r_comf[0].statistics[0].value),
        "drivable_pass": bool(r_driv[0].statistics[-1].value),
    }
    outputs["ttc_series"] = ttc_vals
    outputs["memory"] = {
        "tracemalloc_peak_mib": peak_bytes / (1024.0 * 1024.0),
        "max_rss_mib": rss_kb / 1024.0,
    }
    timings["total_ms"] = sum(timings.values())
    return {"mode": mode, "timings_ms": timings, "outputs": outputs}


def _audit_math_exact_vs_high_precision() -> Dict[str, Dict[str, float]]:
    """Measure math_exact error distributions against independent python-flint / DOP853 references."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import _flint_oracle as mp
    from scipy.integrate import solve_ivp

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import (
        exact_fit_vel_accel,
        exact_idm_solve,
        exact_kinematic_bicycle_step,
        exact_lateral_lqr,
        exact_obb_distance,
        exact_swept_obb_ttc,
    )
    from nuplan._fast.metrics import fast_savgol_filter

    rng = np.random.default_rng(2026)
    report: Dict[str, Dict[str, float]] = {}

    def _stats(errs: List[float]) -> Dict[str, float]:
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "median": float(np.median(arr)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }

    with math_mode("math_exact"):
        # 1. KinematicBicycleModel vs DOP853 (rtol=1e-13, atol=1e-15)
        bic_errs = []
        for _ in range(40):
            h0 = float(rng.uniform(-math.pi, math.pi))
            v0 = float(rng.uniform(2.0, 20.0))
            a0 = float(rng.uniform(-2.0, 2.0))
            sa0 = float(rng.uniform(-0.3, 0.3))
            iax = float(rng.uniform(-3.0, 2.5))
            isr = float(rng.uniform(-0.4, 0.4))
            dt = 0.1
            wb, msa, tau_a, tau_s = 3.089, 1.047, 0.2, 0.05
            dx, dy, nh, nv, na, nsa, *_ = exact_kinematic_bicycle_step(h0, v0, a0, sa0, iax, isr, dt, wb, msa, tau_a, tau_s)
            sa_tgt = max(-msa, min(msa, sa0 + isr * dt))

            def rhs(t: float, y: np.ndarray) -> List[float]:
                x, yy, th, v, a, sa = y
                return [
                    v * math.cos(th),
                    v * math.sin(th),
                    v * math.tan(sa) / wb,
                    a,
                    (iax - a) / tau_a,
                    (sa_tgt - sa) / tau_s,
                ]

            sol = solve_ivp(rhs, (0.0, dt), [0.0, 0.0, h0, v0, a0, sa0], method="DOP853", rtol=1e-13, atol=1e-15)
            rx, ry = float(sol.y[0, -1]), float(sol.y[1, -1])
            bic_errs.append(math.hypot(dx - rx, dy - ry))
        report["kinematic_bicycle_pos_err_m"] = _stats(bic_errs)

        # 2. IDM ODE vs DOP853 (rtol=1e-13, atol=1e-15) on smooth non-saturated regimes
        idm_errs = []
        for _ in range(40):
            v0 = float(rng.uniform(2.0, 14.0))
            xl = float(rng.uniform(15.0, 60.0))
            vl = float(rng.uniform(2.0, 12.0))
            tv, s0, ht, amax, dmax, dt = 14.0, 1.5, 1.5, 1.5, 3.0, 0.2
            gx, gv = exact_idm_solve(0.0, v0, xl, vl, 2.25, tv, s0, ht, amax, dmax, dt)

            def idm_rhs(_t: float, y: np.ndarray) -> List[float]:
                x, v = float(y[0]), float(y[1])
                gap = xl - x - 2.25
                s_star = s0 + v * ht + (v * (v - vl)) / (2.0 * math.sqrt(amax * dmax))
                acc = max(-dmax, amax * (1.0 - (v / tv) ** 4 - (s_star / max(gap, s0)) ** 2))
                return [v, acc]

            sol = solve_ivp(idm_rhs, (0.0, dt), [0.0, v0], method="DOP853", rtol=1e-13, atol=1e-15)
            idm_errs.append(abs(gx - float(sol.y[0, -1])))
        report["idm_ode_pos_err_m"] = _stats(idm_errs)

        # 3. LQR vel/accel & lateral LQR vs 50-digit python-flint Arb
        lqr_vel_errs, lqr_lat_errs = [], []
        for _ in range(25):
            m = 20
            dt = 0.1
            jp = 1e-4
            hdg = rng.uniform(-math.pi, math.pi, size=m)
            dxy = rng.normal(scale=0.5, size=(m, 2))
            v0, acc, vel = exact_fit_vel_accel(dxy, hdg, dt, jp)
            with mp.workdps(50):
                dt_m = mp.mpf(dt)
                A = mp.zeros(2 * m, m)
                y_m = mp.zeros(2 * m, 1)
                for k in range(m):
                    ck, sk = mp.cos(mp.mpf(float(hdg[k]))), mp.sin(mp.mpf(float(hdg[k])))
                    A[2 * k, 0] = ck * dt_m
                    A[2 * k + 1, 0] = sk * dt_m
                    for j in range(1, k + 1):
                        A[2 * k, j] = ck * dt_m * dt_m
                        A[2 * k + 1, j] = sk * dt_m * dt_m
                    y_m[2 * k, 0] = mp.mpf(float(dxy[k, 0]))
                    y_m[2 * k + 1, 0] = mp.mpf(float(dxy[k, 1]))
                G = A.T * A
                for k in range(m - 2):
                    G[k + 1, k + 1] += mp.mpf(jp)
                    G[k + 2, k + 2] += mp.mpf(jp)
                    G[k + 1, k + 2] -= mp.mpf(jp)
                    G[k + 2, k + 1] -= mp.mpf(jp)
                x_m = mp.lu_solve(G, A.T * y_m)
                ref_v0 = float(x_m[0, 0])
            lqr_vel_errs.append(abs(v0 - ref_v0) / max(1.0, abs(ref_v0)))

            # Lateral LQR ZOH vs 50-digit matrix exponential
            le, he, sa = float(rng.uniform(-1, 1)), float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2))
            vp_arr = rng.uniform(3.0, 15.0, size=10)
            cp_arr = rng.uniform(-0.05, 0.05, size=10)
            got_u = exact_lateral_lqr(le, he, sa, vp_arr, cp_arr, 0.1, 3.089, np.diag([1.0, 10.0, 0.0]), np.array([[1.0]]))
            with mp.workdps(50):
                dt_m, wb_m = mp.mpf(0.1), mp.mpf(3.089)
                Atot = mp.eye(3)
                Btot = mp.zeros(3, 1)
                gtot = mp.zeros(3, 1)
                for vk, ck in zip(vp_arr, cp_arr):
                    v_m, c_m = mp.mpf(float(vk)), mp.mpf(float(ck))
                    vd = v_m * dt_m
                    Ak = mp.matrix(
                        [
                            [1, vd, (vd * vd) / (2 * wb_m)],
                            [0, 1, vd / wb_m],
                            [0, 0, 1],
                        ]
                    )
                    Bk = mp.matrix([[(vd * vd * dt_m) / (6 * wb_m)], [(vd * dt_m) / (2 * wb_m)], [dt_m]])
                    gk = mp.matrix([[-(vd * vd * c_m) / 2], [-vd * c_m], [0]])
                    Atot = Ak * Atot
                    Btot = Ak * Btot + Bk
                    gtot = Ak * gtot + gk
                x0_m = mp.matrix([[mp.mpf(le)], [mp.mpf(he)], [mp.mpf(sa)]])
                e0 = Atot * x0_m + gtot
                Q_m = mp.matrix([[1, 0, 0], [0, 10, 0], [0, 0, 0]])
                den = (Btot.T * Q_m * Btot)[0, 0] + mp.mpf(1.0)
                num = (Btot.T * Q_m * e0)[0, 0]
                ref_u = float(-num / den)
            lqr_lat_errs.append(abs(got_u - ref_u) / max(1.0, abs(ref_u)))
        report["lqr_vel_fit_rel_err"] = _stats(lqr_vel_errs)
        report["lqr_lateral_zoh_rel_err"] = _stats(lqr_lat_errs)

        # 4. Swept OBB TTC vs 50-digit python-flint Arb
        ttc_errs = []
        for _ in range(40):
            ax, ay = 664000.0, 3997200.0
            ah = float(rng.uniform(-0.5, 0.5))
            bx = ax + float(rng.uniform(8.0, 25.0))
            by = ay + float(rng.uniform(-2.0, 2.0))
            bh = float(rng.uniform(-0.5, 0.5))
            avx, avy = 12.0 * math.cos(ah), 12.0 * math.sin(ah)
            bvx, bvy = 3.0 * math.cos(bh), 3.0 * math.sin(bh)
            got_t = exact_swept_obb_ttc(ax, ay, ah, 4.5, 2.0, avx, avy, bx, by, bh, 4.5, 2.0, bvx, bvy, 5.0)
            if got_t is None:
                continue
            with mp.workdps(50):
                uax, uay = mp.cos(mp.mpf(ah)), mp.sin(mp.mpf(ah))
                ubx, uby = mp.cos(mp.mpf(bh)), mp.sin(mp.mpf(bh))
                p0x, p0y = mp.mpf(bx) - mp.mpf(ax), mp.mpf(by) - mp.mpf(ay)
                vrx, vry = mp.mpf(bvx) - mp.mpf(avx), mp.mpf(bvy) - mp.mpf(avy)
                c_m = abs(uax * ubx + uay * uby)
                s_m = abs(uay * ubx - uax * uby)
                hl, hw = mp.mpf("2.25"), mp.mpf("1.0")
                ten, tex = mp.mpf(0), mp.inf
                for nx, ny, R in (
                    (uax, uay, hl + hl * c_m + hw * s_m),
                    (-uay, uax, hw + hl * s_m + hw * c_m),
                    (ubx, uby, hl + hl * c_m + hw * s_m),
                    (-uby, ubx, hw + hl * s_m + hw * c_m),
                ):
                    a0 = nx * p0x + ny * p0y
                    b0 = nx * vrx + ny * vry
                    lo, hi = (-R - a0) / b0, (R - a0) / b0
                    if lo > hi:
                        lo, hi = hi, lo
                    if lo > ten:
                        ten = lo
                    if hi < tex:
                        tex = hi
                ref_t = float(ten)
            ttc_errs.append(abs(got_t - ref_t))
        report["swept_obb_ttc_err_s"] = _stats(ttc_errs)

        # 5. SavGol exact cubic polynomial 2nd derivative (no input quantization)
        ts = np.arange(80, dtype=np.float64) * 0.1
        y_sig = 100.0 + 2.0 * ts + 3.0 * ts**2 + 0.5 * ts**3
        got_d2 = fast_savgol_filter(y_sig, 9, 3, deriv=2, delta=0.1)
        ref_d2 = 6.0 + 3.0 * ts
        report["savgol_d2_err"] = _stats(np.abs(got_d2 - ref_d2).tolist())

        # 6. OBB distance vs exact 50-digit python-flint analytic distance on UTM coordinates
        obb_errs = []
        for _ in range(40):
            ang = float(rng.uniform(-math.pi, math.pi))
            gap = float(rng.uniform(0.01, 20.0))
            cx, cy = 664000.0, 3997200.0
            bx = cx + (4.5 + gap) * math.cos(ang)
            by = cy + (4.5 + gap) * math.sin(ang)
            d = exact_obb_distance(cx, cy, ang, 2.0, 4.5, bx, by, ang, 2.0, 4.5)
            with mp.workdps(50):
                dx_m = mp.mpf(bx) - mp.mpf(cx)
                dy_m = mp.mpf(by) - mp.mpf(cy)
                ca, sa = mp.cos(mp.mpf(ang)), mp.sin(mp.mpf(ang))
                lx = max(mp.mpf(0), abs(dx_m * ca + dy_m * sa) - mp.mpf("4.5"))
                ly = max(mp.mpf(0), abs(-dx_m * sa + dy_m * ca) - mp.mpf("2.0"))
                ref_d = float(mp.hypot(lx, ly))
            obb_errs.append(abs(d - ref_d))
        report["obb_distance_utm_err_m"] = _stats(obb_errs)

    return report


def main() -> None:
    default_upstream = os.environ.get("NUPLAN_UPSTREAM_ROOT")
    if not default_upstream:
        sibling = Path(__file__).resolve().parents[2] / "nuplan-devkit"
        if sibling.is_dir():
            default_upstream = str(sibling)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream",
        default=default_upstream,
        help="Path to unmodified upstream motional/nuplan-devkit checkout (or set NUPLAN_UPSTREAM_ROOT).",
    )
    parser.add_argument("--worker-mode", default=None)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args()

    if args.worker_mode is not None:
        up = args.upstream if args.worker_mode == "upstream" else None
        res = _run_worker(args.worker_mode, args.db_path, up)
        print(json.dumps(res))
        return

    if not args.upstream or not Path(args.upstream).is_dir():
        raise SystemExit(
            "Upstream reference path not found. Pass --upstream /path/to/nuplan-devkit "
            "or set NUPLAN_UPSTREAM_ROOT."
        )

    with tempfile.TemporaryDirectory(prefix="nuplan_bench_") as tmpdir:
        db_path = os.path.join(tmpdir, "bench.db")
        _build_synthetic_db(db_path)

        results: Dict[str, Any] = {}
        for mode in ("upstream", "algo_exact", "math_exact"):
            proc = subprocess.run(
                [sys.executable, __file__, "--worker-mode", mode, "--db-path", db_path, "--upstream", args.upstream],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Worker mode={mode} failed:\n{proc.stderr}")
            results[mode] = json.loads(proc.stdout.strip().splitlines()[-1])

    up = results["upstream"]
    ae = results["algo_exact"]
    me = results["math_exact"]

    # Compute algo_exact vs unmodified upstream error distributions
    lqr_up = np.asarray(up["outputs"]["lqr_traj"])
    lqr_ae = np.asarray(ae["outputs"]["lqr_traj"])
    lqr_pos_err = np.hypot(lqr_ae[:, 0] - lqr_up[:, 0], lqr_ae[:, 1] - lqr_up[:, 1])
    lqr_hdg_err = np.abs(lqr_ae[:, 2] - lqr_up[:, 2])
    lqr_vel_err = np.abs(lqr_ae[:, 3] - lqr_up[:, 3])

    ag_up = np.asarray(up["outputs"]["idm_agents_end"])
    ag_ae = np.asarray(ae["outputs"]["idm_agents_end"])
    ag_prog_err = np.abs(ag_ae[:, 0] - ag_up[:, 0])
    ag_vel_err = np.abs(ag_ae[:, 1] - ag_up[:, 1])

    pl_up = np.asarray(up["outputs"]["idm_planner_xy"])
    pl_ae = np.asarray(ae["outputs"]["idm_planner_xy"])
    pl_pos_err = np.hypot(pl_ae[:, 0] - pl_up[:, 0], pl_ae[:, 1] - pl_up[:, 1])

    ttc_up = np.asarray(up["outputs"]["ttc_series"])
    ttc_ae = np.asarray(ae["outputs"]["ttc_series"])
    ttc_exact_match = float(np.mean(np.isclose(ttc_ae, ttc_up, rtol=1e-12, atol=1e-12, equal_nan=True)))

    math_audit = _audit_math_exact_vs_high_precision()

    summary = {
        "nuplan_files": {k: results[k]["outputs"]["nuplan_file"] for k in ("upstream", "algo_exact", "math_exact")},
        "timings_ms": {k: results[k]["timings_ms"] for k in ("upstream", "algo_exact", "math_exact")},
        "speedup_vs_upstream": {
            m: {
                k: round(up["timings_ms"][k] / max(results[m]["timings_ms"][k], 1e-6), 2)
                for k in up["timings_ms"]
            }
            for m in ("algo_exact", "math_exact")
        },
        "memory": {k: results[k]["outputs"]["memory"] for k in ("upstream", "algo_exact", "math_exact")},
        "algo_exact_vs_upstream": {
            "sqlite_count_match": ae["outputs"]["sqlite_count"] == up["outputs"]["sqlite_count"],
            "map_hits_match": ae["outputs"]["map_hits"] == up["outputs"]["map_hits"],
            "map_dist_sum_err": abs(ae["outputs"]["map_dist_sum"] - up["outputs"]["map_dist_sum"]),
            "lqr_200step_pos_err_m": {"median": float(np.median(lqr_pos_err)), "p99": float(np.percentile(lqr_pos_err, 99)), "max": float(np.max(lqr_pos_err))},
            "lqr_200step_hdg_err_rad": {"median": float(np.median(lqr_hdg_err)), "max": float(np.max(lqr_hdg_err))},
            "lqr_200step_vel_err_mps": {"median": float(np.median(lqr_vel_err)), "max": float(np.max(lqr_vel_err))},
            "idm_agents_80x50_prog_err_m": {"median": float(np.median(ag_prog_err)), "p99": float(np.percentile(ag_prog_err, 99)), "max": float(np.max(ag_prog_err))},
            "idm_agents_80x50_vel_err_mps": {"median": float(np.median(ag_vel_err)), "max": float(np.max(ag_vel_err))},
            "idm_planner_50step_pos_err_m": {"median": float(np.median(pl_pos_err)), "max": float(np.max(pl_pos_err))},
            "ttc_frame_agreement_rate": ttc_exact_match,
            "metric_scores_upstream": up["outputs"]["metric_scores"],
            "metric_scores_algo_exact": ae["outputs"]["metric_scores"],
            "metric_scores_math_exact": me["outputs"]["metric_scores"],
        },
        "math_exact_vs_high_precision": math_audit,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
