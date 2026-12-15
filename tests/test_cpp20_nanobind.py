"""Tests for C++20 nanobind extension, type stubs, direct libsqlite3 bridge, ExactCorridorCache, and fused exact IDMPlanner."""

from __future__ import annotations

import ast
import os
import pathlib
import sqlite3
import struct
import sys
import time
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest
from shapely.geometry import Polygon

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.occupancy import fast_propagate_idm_agents_batch_exact
from nuplan._fast.sqlite import (
    clear_ro_connection_caches,
    get_parsed_tracked_objects_direct_from_db,
)
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import extract_tracked_objects
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def test_cpp20_standard_and_type_stub() -> None:
    """Verify _fast_sim_cpp is built as C++20 with nanobind and ships a valid .pyi stub."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")
    assert getattr(cpp, "__cpp_standard__", 0) >= 202002
    assert hasattr(cpp, "sqlite_bridge_available")
    assert hasattr(cpp, "idm_propagate_agents_batch_exact_c")
    assert hasattr(cpp, "idm_planner_plan_exact_c")

    ext_path = pathlib.Path(cpp.__file__).resolve()
    stub_path = ext_path.parent / "_fast_sim_cpp.pyi"
    assert stub_path.is_file(), f"Missing nanobind stub file at {stub_path}"
    stub_src = stub_path.read_text(encoding="utf-8")
    ast.parse(stub_src)
    assert "def idm_solve_exact_c(" in stub_src
    assert "def fetch_parsed_tracked_objects_direct_c(" in stub_src


def _create_mini_nuplan_db(db_path: pathlib.Path, x_offset: float = 0.0) -> tuple[str, str]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY,
            lidar_pc_token BLOB,
            track_token BLOB,
            x REAL, y REAL, z REAL,
            yaw REAL, width REAL, length REAL, height REAL,
            vx REAL, vy REAL
        );
        """
    )
    cat_veh = bytes.fromhex("11" * 16)
    cat_ped = bytes.fromhex("22" * 16)
    cat_cone = bytes.fromhex("33" * 16)
    cur.executemany(
        "INSERT INTO category VALUES (?, ?)",
        [(cat_veh, "vehicle"), (cat_ped, "pedestrian"), (cat_cone, "traffic_cone")],
    )
    trk_v = bytes.fromhex("aa" * 16)
    trk_p = bytes.fromhex("bb" * 16)
    trk_c = bytes.fromhex("cc" * 16)
    cur.executemany(
        "INSERT INTO track VALUES (?, ?)",
        [(trk_v, cat_veh), (trk_p, cat_ped), (trk_c, cat_cone)],
    )
    lp0_hex = "01" * 16
    lp1_hex = "02" * 16
    cur.executemany(
        "INSERT INTO lidar_pc VALUES (?, ?)",
        [(bytes.fromhex(lp0_hex), 1620856840000000), (bytes.fromhex(lp1_hex), 1620856840100000)],
    )
    cur.executemany(
        "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                bytes.fromhex("b1" * 16),
                bytes.fromhex(lp0_hex),
                trk_v,
                664010.5 + x_offset,
                3997001.25,
                0.5,
                0.25,
                2.1,
                4.8,
                1.6,
                8.5,
                -0.25,
            ),
            (
                bytes.fromhex("b2" * 16),
                bytes.fromhex(lp0_hex),
                trk_p,
                664020.0,
                3997005.0,
                0.0,
                -1.2,
                0.7,
                0.8,
                1.7,
                None,
                None,
            ),
            (
                bytes.fromhex("b3" * 16),
                bytes.fromhex(lp0_hex),
                trk_c,
                664030.0,
                3997002.0,
                0.0,
                0.0,
                0.4,
                0.4,
                0.7,
                None,
                None,
            ),
            (
                bytes.fromhex("b4" * 16),
                bytes.fromhex(lp1_hex),
                trk_v,
                664011.35 + x_offset,
                3997001.225,
                0.5,
                0.25,
                2.1,
                4.8,
                1.6,
                8.5,
                -0.25,
            ),
        ],
    )
    conn.commit()
    conn.close()
    return lp0_hex, lp1_hex


def test_direct_cpp20_sqlite_bridge_bit_exact_and_freshness(tmp_path: pathlib.Path) -> None:
    """Verify C++20 libsqlite3 bridge matches vanilla extract_tracked_objects bit-for-bit and detects DB rewrites."""
    cpp = get_fast_sim_cpp()
    if cpp is None or not cpp.sqlite_bridge_available():
        pytest.skip("C++20 SQLite bridge unavailable")

    db_path = tmp_path / "mini_log.db"
    lp0_hex, lp1_hex = _create_mini_nuplan_db(db_path, x_offset=0.0)
    clear_ro_connection_caches()

    direct = get_parsed_tracked_objects_direct_from_db(str(db_path), [lp0_hex, lp1_hex])
    assert direct is not None
    assert set(direct.keys()) == {lp0_hex, lp1_hex}

    for tok_hex in (lp0_hex, lp1_hex):
        ref = extract_tracked_objects(tok_hex, str(db_path)).tracked_objects
        got = list(direct[tok_hex])
        assert len(got) == len(ref)
        for g, r in zip(got, ref):
            assert type(g) is type(r)
            assert g.tracked_object_type == r.tracked_object_type
            assert g.metadata.token == r.metadata.token
            assert g.metadata.track_token == r.metadata.track_token
            assert g.metadata.timestamp_us == r.metadata.timestamp_us
            assert g.metadata.track_id == r.metadata.track_id
            assert _f64_bits(g.box.center.x) == _f64_bits(r.box.center.x)
            assert _f64_bits(g.box.center.y) == _f64_bits(r.box.center.y)
            assert _f64_bits(g.box.center.heading) == _f64_bits(r.box.center.heading)
            assert _f64_bits(g.box.width) == _f64_bits(r.box.width)
            assert _f64_bits(g.box.length) == _f64_bits(r.box.length)
            assert _f64_bits(g.box.height) == _f64_bits(r.box.height)
            if isinstance(r, Agent):
                if r.velocity.x is None:
                    assert g.velocity.x is None
                else:
                    assert _f64_bits(g.velocity.x) == _f64_bits(r.velocity.x)
                if r.velocity.y is None:
                    assert g.velocity.y is None
                else:
                    assert _f64_bits(g.velocity.y) == _f64_bits(r.velocity.y)

    # Category filtering test
    filt = get_parsed_tracked_objects_direct_from_db(
        str(db_path), [lp0_hex, lp1_hex], allowed_cats=frozenset({"pedestrian", "traffic_cone"})
    )
    assert filt is not None
    assert len(filt[lp0_hex]) == 2
    assert len(filt[lp1_hex]) == 0

    # Rewrite DB file with shifted coordinates & bumped mtime: C++20 FileIdentity must invalidate cached handle
    if sys.platform == "win32":
        # Windows forbids unlinking an open SQLite handle; mutate in-place to test live FileIdentity invalidation
        conn_w = sqlite3.connect(str(db_path))
        conn_w.execute("UPDATE lidar_box SET x = x + 12.5")
        conn_w.commit()
        conn_w.close()
    else:
        db_path.unlink()
        _create_mini_nuplan_db(db_path, x_offset=12.5)
    now = time.time() + 5.0
    os.utime(db_path, (now, now))
    clear_ro_connection_caches()
    updated = get_parsed_tracked_objects_direct_from_db(str(db_path), [lp0_hex])
    assert updated is not None
    assert _f64_bits(updated[lp0_hex][0].box.center.x) == _f64_bits(664023.0)
    clear_ro_connection_caches()


def _make_dummy_lane(lane_id: str, xs: np.ndarray, y: float, speed_limit: float = 10.0) -> Any:
    pts = [StateSE2(float(x), y, 0.0) for x in xs]
    return SimpleNamespace(
        id=lane_id,
        speed_limit_mps=speed_limit,
        baseline_path=SimpleNamespace(discrete_path=pts),
        outgoing_edges=[],
        polygon=Polygon([(float(xs[0]), y - 1.5), (float(xs[-1]), y - 1.5), (float(xs[-1]), y + 1.5), (float(xs[0]), y + 1.5)]),
    )


def _make_idm_agent(tok: str, x: float, y: float, v: float, lane: Any) -> IDMAgent:
    box = OrientedBox(StateSE2(x, y, 0.0), length=4.5, width=2.0, height=1.5)
    meta = SceneObjectMetadata(timestamp_us=0, token=f"tok_{tok}", track_id=1, track_token=tok)
    p0 = float(x - lane.baseline_path.discrete_path[0].x)
    init = IDMInitialState(
        metadata=meta,
        tracked_object_type=TrackedObjectType.VEHICLE,
        box=box,
        velocity=StateVector2D(v, 0.0),
        path_progress=p0,
        predictions=[],
    )
    return IDMAgent(
        start_iteration=0,
        initial_state=init,
        route=[lane],
        policy=IDMPolicy(target_velocity=10.0, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.5, decel_max=3.0),
        minimum_path_length=10.0,
    )


def test_exact_corridor_cache_swap_pop_and_lazy_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ExactCorridorCache batched propagation, swap-pop remove sync, and lazy idm_agent materialization."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")

    lane = _make_dummy_lane("lane_0", np.linspace(664000.0, 664120.0, 61), 3997000.0)
    a0 = _make_idm_agent("ag_0", 664010.0, 3997000.0, 8.0, lane)
    a1 = _make_idm_agent("ag_1", 664025.0, 3997000.0, 5.0, lane)
    a2 = _make_idm_agent("ag_2", 664045.0, 3997000.0, 6.0, lane)
    agents = {"ag_0": a0, "ag_1": a1, "ag_2": a2}

    occ = STRTreeOccupancyMap({k: v.projected_footprint for k, v in agents.items()})
    occ._get_fast_index()

    batch = [
        (
            tok,
            ag,
            ag._path._progress_arr,
            ag._path._xy_arr,
            ag._path._h_unwrapped_arr,
            cpp.build_precomputed_path_segments_c(ag._path._xy_arr, ag._fast_half_w),
            ("idm_agent", ag),
        )
        for tok, ag in agents.items()
    ]
    fast_propagate_idm_agents_batch_exact(batch, agents, 0.0, 0.0, 0.1, occ, cpp)

    # Remove middle slot via single remove() to exercise exact_corridor_cache_swap_pop_c
    occ._fast_index.remove("ag_1")
    agents.pop("ag_1")
    assert "ag_2" in occ._fast_index.id_to_slot

    # Propagate ag_0 again; it must now see ag_2 via the swap-popped ExactCorridorCache slot
    p_before = a0.progress
    fast_propagate_idm_agents_batch_exact([batch[0], batch[2]], agents, 0.0, 0.0, 0.1, occ, cpp)
    assert a0.progress > p_before

    # Materialize lazy ("idm_agent", agent) slots via intersects()
    hits = occ.intersects(a0.projected_footprint)
    assert hits.contains("ag_0")


def test_idm_planner_plan_exact_matches_rollout_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused zero-STRTree idm_planner_plan_exact_c matches AbstractIDMPlanner exact rollout to <= 1e-13."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")

    xs = np.linspace(664000.0, 664150.0, 76)
    lane = _make_dummy_lane("lane_main", xs, 3997000.0, speed_limit=12.0)
    red_lc = SimpleNamespace(
        id="lc_red_1",
        polygon=Polygon([(664060.0, 3996998.0), (664068.0, 3996998.0), (664068.0, 3997002.0), (664060.0, 3997002.0)]),
    )

    class _StubMap:
        def get_map_object(self, object_id: str, layer: SemanticMapLayer) -> Any:
            if object_id == "lc_red_1" and layer == SemanticMapLayer.LANE_CONNECTOR:
                return red_lc
            return None

    planner = IDMPlanner(
        target_velocity=12.0,
        min_gap_to_lead_agent=1.5,
        headway_time=1.5,
        accel_max=1.5,
        decel_max=3.0,
        planned_trajectory_samples=16,
        planned_trajectory_sample_interval=0.5,
        occupancy_map_radius=80.0,
    )
    planner._map_api = _StubMap()  # type: ignore[assignment]
    planner._candidate_lane_edge_ids = ["lane_main", "lc_red_1"]
    planner._candidate_lane_edge_ids_set = {"lane_main", "lc_red_1"}
    planner._ego_path = create_path_from_se2(lane.baseline_path.discrete_path)
    planner._ego_path_linestring = path_to_linestring(lane.baseline_path.discrete_path)
    planner._initialized = True

    vp = get_pacifica_parameters()
    ego = EgoState.build_from_center(
        center=StateSE2(664010.0, 3997000.0, 0.0),
        center_velocity_2d=StateVector2D(9.0, 0.0),
        center_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(1620856840000000),
        vehicle_parameters=vp,
    )

    # Mix: duplicate track_token (last wins!), static object, moving lead vehicle, and out-of-radius vehicle
    objs: List[Any] = [
        Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=OrientedBox(StateSE2(664028.0, 3997000.0, 0.0), length=4.5, width=2.0, height=1.5),
            velocity=StateVector2D(4.0, 0.0),
            metadata=SceneObjectMetadata(0, "t1", 1, "dup_tok"),
        ),
        Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=OrientedBox(StateSE2(664035.0, 3997000.1, 0.02), length=4.6, width=2.0, height=1.5),
            velocity=StateVector2D(5.5, 0.1),
            metadata=SceneObjectMetadata(0, "t2", 2, "dup_tok"),
        ),
        StaticObject(
            tracked_object_type=TrackedObjectType.TRAFFIC_CONE,
            oriented_box=OrientedBox(StateSE2(664042.0, 3997004.0, 0.0), length=0.5, width=0.5, height=0.7),
            metadata=SceneObjectMetadata(0, "t3", 3, "cone_side"),
        ),
        Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=OrientedBox(StateSE2(664200.0, 3997000.0, 0.0), length=4.5, width=2.0, height=1.5),
            velocity=StateVector2D(1.0, 0.0),
            metadata=SceneObjectMetadata(0, "t4", 4, "far_tok"),
        ),
    ]
    obs = DetectionsTracks(TrackedObjects(objs))
    tl = [TrafficLightStatusData(status=TrafficLightStatusType.RED, lane_connector_id=0, timestamp=0)]
    tl[0].lane_connector_id = "lc_red_1"  # type: ignore[assignment]

    buf = SimulationHistoryBuffer.initialize_from_list(
        buffer_size=1, ego_states=[ego], observations=[obs], sample_interval=0.1
    )
    inp = PlannerInput(iteration=SimulationIteration(ego.time_point, 0), history=buf, traffic_light_data=tl)

    # 1. Fused zero-STRTree C++20 path
    traj_fused = planner.compute_planner_trajectory(inp)

    # 2. Reference AbstractIDMPlanner occupancy-map + exact rollout path
    occ, uniq = planner._construct_occupancy_map(ego, obs)
    planner._annotate_occupancy_map(tl, occ)
    traj_ref = planner._get_planned_trajectory(ego, occ, uniq)

    s_fused = traj_fused.get_sampled_trajectory()
    s_ref = traj_ref.get_sampled_trajectory()
    assert len(s_fused) == len(s_ref) == 17
    for sf, sr in zip(s_fused, s_ref):
        assert sf.time_point.time_us == sr.time_point.time_us
        assert abs(sf.center.x - sr.center.x) <= 1e-13
        assert abs(sf.center.y - sr.center.y) <= 1e-13
        assert abs(sf.center.heading - sr.center.heading) <= 1e-13
        assert abs(sf.dynamic_car_state.center_velocity_2d.x - sr.dynamic_car_state.center_velocity_2d.x) <= 1e-13


def test_cpp20_sqlite_timeline_tl_and_ego_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Verify C++20 per-DB cached timeline, traffic-light, timestamp, and ego-state queries match vanilla SQLite."""
    from nuplan._fast.sqlite import (
        get_ego_states_for_lidarpc_tokens_from_db,
        get_timestamps_for_lidarpc_tokens_from_db,
        get_traffic_light_status_for_lidarpc_tokens_from_db,
    )
    from nuplan.database.nuplan_db.nuplan_db_utils import get_lidarpc_sensor_data
    from nuplan.database.nuplan_db.nuplan_scenario_queries import (
        get_sampled_ego_states_from_db,
        get_sampled_lidarpcs_from_db,
        get_sampled_sensor_tokens_in_time_window_from_db,
        get_traffic_light_status_for_lidarpc_token_from_db,
    )

    db_path = tmp_path / "full_timeline.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar (token BLOB PRIMARY KEY, channel TEXT);
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE traffic_light_status (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT
        );
        """
    )
    lid_tok = bytes.fromhex("01" * 16)
    scene_tok = bytes.fromhex("02" * 16)
    conn.execute("INSERT INTO lidar VALUES (?, ?)", (lid_tok, "MergedPointCloud"))
    lp_blobs = [(0xA000 + i).to_bytes(16, "big") for i in range(10)]
    ep_blobs = [(0xB000 + i).to_bytes(16, "big") for i in range(10)]
    base_ts = 1_700_000_000_000_000
    for i in range(10):
        ts = base_ts + i * 50_000
        conn.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ep_blobs[i], ts, 100.0 + i, 200.0 - i, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0 + i * 0.1, 0.0, 0.0, 0.2, 0.0, 0.0),
        )
        nxt = lp_blobs[i + 1] if i + 1 < 10 else b"\xff" * 16
        prv = lp_blobs[i - 1] if i > 0 else b"\x00" * 16
        conn.execute(
            "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
            (lp_blobs[i], nxt, prv, ep_blobs[i], lid_tok, scene_tok, f"pc_{i}.pcd", ts),
        )
        statuses = ["green", "yellow", "red", "unknown_str"]
        conn.execute(
            "INSERT INTO traffic_light_status VALUES (?,?,?,?)",
            ((0xC000 + i).to_bytes(16, "big"), lp_blobs[i], 1000 + i, statuses[i % 4]),
        )
    conn.commit()
    conn.close()

    lp_hexes = [b.hex() for b in lp_blobs]
    src = get_lidarpc_sensor_data()
    clear_ro_connection_caches()

    # Compare NUPLAN_FAST=1 (C++20 cached) vs NUPLAN_FAST=0 (vanilla SQLite)
    for future in (True, False):
        for idxs in ([0, 1, 2, 5, 99, -1, 2], [0], [15], []):
            monkeypatch.setenv("NUPLAN_FAST", "0")
            ref_lps = list(get_sampled_lidarpcs_from_db(str(db_path), lp_hexes[5], src, idxs, future))
            ref_egos = list(get_sampled_ego_states_from_db(str(db_path), lp_hexes[5], src, idxs, future))
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
            fast_lps = list(get_sampled_lidarpcs_from_db(str(db_path), lp_hexes[5], src, idxs, future))
            fast_egos = list(get_sampled_ego_states_from_db(str(db_path), lp_hexes[5], src, idxs, future))
            assert fast_lps == ref_lps
            assert [(e.time_us, e.rear_axle.x, e.rear_axle.y, e.rear_axle.heading) for e in fast_egos] == [
                (e.time_us, e.rear_axle.x, e.rear_axle.y, e.rear_axle.heading) for e in ref_egos
            ]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_win = list(
        get_sampled_sensor_tokens_in_time_window_from_db(str(db_path), src, base_ts + 50_000, base_ts + 400_000, 2)
    )
    ref_tl = {tok: tuple(get_traffic_light_status_for_lidarpc_token_from_db(str(db_path), tok)) for tok in lp_hexes}
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    fast_win = list(
        get_sampled_sensor_tokens_in_time_window_from_db(str(db_path), src, base_ts + 50_000, base_ts + 400_000, 2)
    )
    assert fast_win == ref_win
    assert get_traffic_light_status_for_lidarpc_tokens_from_db(str(db_path), lp_hexes) == ref_tl
    assert get_timestamps_for_lidarpc_tokens_from_db(str(db_path), lp_hexes) == {
        lp_hexes[i]: base_ts + i * 50_000 for i in range(10)
    }
    ego_bulk = get_ego_states_for_lidarpc_tokens_from_db(str(db_path), lp_hexes)
    assert len(ego_bulk) == 10 and ego_bulk[lp_hexes[3]].rear_axle.x == 103.0

    # In-place DB update must invalidate cached traffic light & timeline caches
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE traffic_light_status SET status = 'red' WHERE lidar_pc_token = ?", (lp_blobs[0],))
    conn.commit()
    conn.close()
    tl_after = get_traffic_light_status_for_lidarpc_tokens_from_db(str(db_path), [lp_hexes[0]])
    assert tl_after[lp_hexes[0]][0].status == TrafficLightStatusType.RED

    # Duplicate timestamps fall back gracefully to vanilla SQLite without failing
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE lidar_pc SET timestamp = ? WHERE token = ?", (base_ts, lp_blobs[1]))
    conn.commit()
    conn.close()
    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_dup = list(get_sampled_sensor_tokens_in_time_window_from_db(str(db_path), src, base_ts, base_ts + 200_000, 2))
    monkeypatch.setenv("NUPLAN_FAST", "1")
    fast_dup = list(get_sampled_sensor_tokens_in_time_window_from_db(str(db_path), src, base_ts, base_ts + 200_000, 2))
    assert fast_dup == ref_dup
    clear_ro_connection_caches()


def test_sqlite_bridge_hex_cache_multithread_exit_no_sigsegv(tmp_path: Any) -> None:
    """Blocker 1 regression: worker threads exiting after SQLite bridge queries must never SIGSEGV."""
    import subprocess
    import sys

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    db_path = tmp_path / "mt_exit.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            yaw REAL, vx REAL, vy REAL, vz REAL
        );
        """
    )
    cat_tok = bytes.fromhex("aa" * 8)
    lp_tok = bytes.fromhex("bb" * 8)
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_tok, "vehicle"))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lp_tok, 1_000_000))
    for i in range(500):
        tr = i.to_bytes(8, "big")
        bx = (i + 10000).to_bytes(8, "big")
        conn.execute("INSERT INTO track VALUES (?, ?)", (tr, cat_tok))
        conn.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, 0.0, 2.0, 4.5, 1.5, 0.1, 3.0, 0.0, 0.0)",
            (bx, lp_tok, tr, float(i), 0.0),
        )
    conn.commit()
    conn.close()

    script = f"""
import threading
from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db, clear_ro_connection_caches

db = {str(db_path)!r}
tok = {lp_tok.hex()!r}
errors = []

def worker(rounds):
    try:
        for _ in range(rounds):
            res = get_parsed_tracked_objects_direct_from_db(db, [tok], None)
            assert res is not None and len(res[tok]) == 500
    except BaseException as exc:
        errors.append(repr(exc))

# 1. Sequential worker threads exiting (deterministic TLS teardown trigger)
for _ in range(3):
    t = threading.Thread(target=worker, args=(2,))
    t.start()
    t.join()

# 2. Concurrent worker threads exiting
threads = [threading.Thread(target=worker, args=(2,)) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()

clear_ro_connection_caches()
assert not errors, errors
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_sqlite_bridge_slot_cache_dynamic_class_gc_safety(tmp_path: Any) -> None:
    """Minor 1 regression: CachedSlotDescrs holds strong refs to cached classes so GC cannot reuse addresses."""
    import gc

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    db_path = tmp_path / "dyn_cls.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            yaw REAL, vx REAL, vy REAL, vz REAL
        );
        """
    )
    cat_tok = bytes.fromhex("11" * 8)
    lp_tok = bytes.fromhex("22" * 8)
    tr_tok = bytes.fromhex("33" * 8)
    bx_tok = bytes.fromhex("44" * 8)
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_tok, "vehicle"))
    conn.execute("INSERT INTO track VALUES (?, ?)", (tr_tok, cat_tok))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lp_tok, 1_234_567))
    conn.execute(
        "INSERT INTO lidar_box VALUES (?, ?, ?, 10.0, 20.0, 0.0, 2.0, 4.5, 1.5, 0.25, 3.0, 0.5, 0.0)",
        (bx_tok, lp_tok, tr_tok),
    )
    conn.commit()
    conn.close()

    from nuplan._fast.sqlite import _CATEGORY_TO_TYPE_AND_IS_AGENT, _get_hex_cache
    from nuplan.common.utils.helpers import get_unique_incremental_track_id

    for step in range(4):
        # Create ephemeral dynamic slotted classes with distinct slot layouts
        class DynSE2:
            __slots__ = ("x", "y", "heading") if step % 2 == 0 else ("heading", "y", "x")

        class DynVec2:
            __slots__ = ("_x", "_y", "_array")

        class DynTP:
            __slots__ = ("time_us",)

        class DynMeta:
            __slots__ = ("timestamp_us", "token", "track_id", "track_token", "category_name")

        store = cpp.fetch_raw_tracked_objects_store_c(str(db_path), [lp_tok.hex()])
        res = cpp.materialize_tracked_objects_from_store_c(
            store,
            lp_tok.hex(),
            None,
            None,
            _CATEGORY_TO_TYPE_AND_IS_AGENT,
            None,
            _get_hex_cache(),
            get_unique_incremental_track_id,
            Agent,
            StaticObject,
            OrientedBox,
            DynMeta,
            DynSE2,
            DynVec2,
            DynTP,
            False,
        )
        assert len(res) == 1
        assert res[0].box.center.x == 10.0 and res[0].box.center.y == 20.0 and res[0].box.center.heading == 0.25
        del DynSE2, DynVec2, DynTP, DynMeta, res, store
        gc.collect()

    clear_ro_connection_caches()


def test_corridor_path_intersects_geom_flat_vs_square_caps() -> None:
    """Blocker 2 regression: corridor_path_intersects_geom_c defaults to CAP_STYLE.flat (no +-hw end overhang)."""
    from shapely.geometry import LineString
    from shapely.geometry import box as shp_box

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    hw = 1.0
    for xy_list, prog_list in [
        ([[0.0, 0.0], [20.0, 0.0]], [0.0, 20.0]),
        ([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], [0.0, 10.0, 20.0]),
        ([[0.0, 0.0], [6.0, 0.0], [14.0, 0.0], [20.0, 0.0]], [0.0, 6.0, 14.0, 20.0]),
    ]:
        xy = np.asarray(xy_list, dtype=np.float64)
        prog = np.asarray(prog_list, dtype=np.float64)
        pre = cpp.build_precomputed_path_segments_c(xy, hw)
        ls = LineString(xy_list)
        flat_buf = ls.buffer(hw, cap_style=2)  # CAP_STYLE.flat
        sq_buf = ls.buffer(hw, cap_style=3)  # CAP_STYLE.square

        probes = [
            # Behind start in [-hw, 0)
            shp_box(-0.6, -0.4, -0.4, 0.4),
            shp_box(-0.95, -0.2, -0.05, 0.2),
            # Ahead of end in (L, L+hw]
            shp_box(20.4, -0.4, 20.6, 0.4),
            shp_box(20.05, -0.2, 20.95, 0.2),
            # Strictly inside [0, L] x [-hw, hw]
            shp_box(5.0, -0.5, 6.0, 0.5),
            shp_box(19.5, -0.5, 20.2, 0.5),
            # Far outside
            shp_box(5.0, 2.0, 6.0, 3.0),
        ]
        for g in probes:
            want_flat = bool(flat_buf.intersects(g))
            want_sq = bool(sq_buf.intersects(g))

            # Default square_caps=0 (CAP_STYLE.flat), exact_mode=1
            rc_flat_exact = cpp.corridor_path_intersects_geom_c(prog, xy, 0.0, 20.0, hw, pre, g, 1)
            assert rc_flat_exact == (1 if want_flat else 0), f"flat exact mismatch for {g.wkt}: got {rc_flat_exact}"

            # Default square_caps=0 (CAP_STYLE.flat), exact_mode=0 (algo_exact prefilter must never false-neg)
            rc_flat_algo = cpp.corridor_path_intersects_geom_c(prog, xy, 0.0, 20.0, hw, pre, g, 0)
            if want_flat:
                assert rc_flat_algo != 0
            else:
                assert rc_flat_algo == 0

            # Explicit square_caps=1 (CAP_STYLE.square), exact_mode=1
            rc_sq_exact = cpp.corridor_path_intersects_geom_c(prog, xy, 0.0, 20.0, hw, pre, g, 1, 1)
            assert rc_sq_exact == (1 if want_sq else 0), f"square exact mismatch for {g.wkt}: got {rc_sq_exact}"

    # Also test partial sub-slice [5.0, 15.0] behind/ahead of sliced endpoints
    xy4 = np.asarray([[0.0, 0.0], [6.0, 0.0], [14.0, 0.0], [20.0, 0.0]], dtype=np.float64)
    prog4 = np.asarray([0.0, 6.0, 14.0, 20.0], dtype=np.float64)
    pre4 = cpp.build_precomputed_path_segments_c(xy4, hw)
    assert cpp.corridor_path_intersects_geom_c(prog4, xy4, 5.0, 15.0, hw, pre4, shp_box(4.2, -0.4, 4.6, 0.4), 1) == 0
    assert cpp.corridor_path_intersects_geom_c(prog4, xy4, 5.0, 15.0, hw, pre4, shp_box(15.4, -0.4, 15.8, 0.4), 1) == 0
    assert cpp.corridor_path_intersects_geom_c(prog4, xy4, 5.0, 15.0, hw, pre4, shp_box(9.5, -0.4, 10.5, 0.4), 1) == 1


def _make_mini_tracked_db(db_path: Any, n_boxes: int = 80) -> bytes:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            yaw REAL, vx REAL, vy REAL, vz REAL
        );
        """
    )
    cat_tok = bytes.fromhex("cc" * 8)
    lp_tok = bytes.fromhex("dd" * 8)
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_tok, "vehicle"))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lp_tok, 2_000_000))
    for i in range(n_boxes):
        tr = (i + 1).to_bytes(8, "big")
        bx = (i + 20000).to_bytes(8, "big")
        conn.execute("INSERT INTO track VALUES (?, ?)", (tr, cat_tok))
        conn.execute(
            "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, 0.0, 2.0, 4.5, 1.5, 0.1, 3.0, 0.0, 0.0)",
            (bx, lp_tok, tr, float(i), 1.0),
        )
    conn.commit()
    conn.close()
    return lp_tok


def test_sqlite_bridge_concurrent_12_readers_and_cleaner_no_sigsegv(tmp_path: Any) -> None:
    """Blocker regression: 12 concurrent public-API reader threads + 1 cleaner thread must never SIGSEGV."""
    import subprocess
    import sys

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    db_path = tmp_path / "mt_clear.db"
    lp_tok = _make_mini_tracked_db(db_path, n_boxes=120)

    script = f"""
import sys, threading
from nuplan._fast.sqlite import clear_ro_connection_caches, get_parsed_tracked_objects_direct_from_db
from nuplan.common.utils.helpers import get_unique_incremental_track_id

sys.setswitchinterval(1e-5)
db = {str(db_path)!r}
tok = {lp_tok.hex()!r}
stop = threading.Event()
errors = []

def reader():
    try:
        for i in range(15):
            if i % 3 == 0:
                get_unique_incremental_track_id.cache_clear()
            res = get_parsed_tracked_objects_direct_from_db(db, [tok], None)
            assert res is not None and len(res[tok]) == 120
    except BaseException as exc:
        errors.append(repr(exc))

def cleaner():
    try:
        while not stop.is_set():
            clear_ro_connection_caches()
    except BaseException as exc:
        errors.append(repr(exc))

c_thread = threading.Thread(target=cleaner)
c_thread.start()
readers = [threading.Thread(target=reader) for _ in range(12)]
for t in readers:
    t.start()
for t in readers:
    t.join()
stop.set()
c_thread.join()
clear_ro_connection_caches()
assert not errors, errors
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_sqlite_bridge_reentrant_clear_inside_track_id_fn_no_sigsegv(tmp_path: Any) -> None:
    """Blocker regression: reentrant clear_sqlite_bridge_cache() inside track_id_fn must never crash."""
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    db_path = tmp_path / "reentrant_clear.db"
    lp_tok = _make_mini_tracked_db(db_path, n_boxes=40)
    tok_hex = lp_tok.hex()
    cat_map = {"vehicle": (TrackedObjectType.VEHICLE, True)}

    seen: dict[str, str] = {}

    def reentrant_tid(tt: str) -> str:
        cpp.clear_sqlite_bridge_cache()
        if tt not in seen:
            seen[tt] = str(len(seen))
        return seen[tt]

    # 1. Direct bulk fetch path
    direct = cpp.fetch_parsed_tracked_objects_direct_c(
        str(db_path),
        [tok_hex],
        None,
        None,
        None,
        cat_map,
        None,
        {},
        reentrant_tid,
        Agent,
        StaticObject,
        OrientedBox,
        SceneObjectMetadata,
        StateSE2,
        StateVector2D,
        TimePoint,
    )
    assert direct is not None and len(direct[tok_hex]) == 40

    # 2. Store materialization path
    cap = cpp.fetch_raw_tracked_objects_store_c(str(db_path), [tok_hex])
    assert cap is not None
    seen.clear()
    mats = cpp.materialize_tracked_objects_from_store_c(
        cap,
        tok_hex,
        None,
        None,
        cat_map,
        None,
        {},
        reentrant_tid,
        Agent,
        StaticObject,
        OrientedBox,
        SceneObjectMetadata,
        StateSE2,
        StateVector2D,
        TimePoint,
        True,
    )
    assert mats is not None and len(mats) == 40
    cpp.clear_sqlite_bridge_cache()


def test_sqlite_bridge_concurrent_dual_slot_classes_isolated(tmp_path: Any) -> None:
    """Blocker regression: two threads concurrently using distinct SE2 slot classes must not clobber each other."""
    import threading
    import time

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    class AltSE2:
        __slots__ = ("x", "y", "heading")

    db_path = tmp_path / "dual_cls.db"
    lp_tok = _make_mini_tracked_db(db_path, n_boxes=60)
    tok_hex = lp_tok.hex()
    cat_map = {"vehicle": (TrackedObjectType.VEHICLE, True)}
    cap = cpp.fetch_raw_tracked_objects_store_c(str(db_path), [tok_hex])
    assert cap is not None

    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def run_cls(se2_cls: type) -> None:
        try:
            barrier.wait(timeout=10)
            for _ in range(10):
                def yielding_tid(tt: str) -> str:
                    time.sleep(0.0)
                    return tt

                mats = cpp.materialize_tracked_objects_from_store_c(
                    cap,
                    tok_hex,
                    None,
                    None,
                    cat_map,
                    None,
                    {},
                    yielding_tid,
                    Agent,
                    StaticObject,
                    OrientedBox,
                    SceneObjectMetadata,
                    se2_cls,
                    StateVector2D,
                    TimePoint,
                    True,
                )
                assert mats is not None and len(mats) == 60
                assert all(type(obj._box._center) is se2_cls for obj in mats)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_cls, args=(StateSE2,))
    t2 = threading.Thread(target=run_cls, args=(AltSE2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    cpp.clear_sqlite_bridge_cache()
    assert not errors, errors


def test_sqlite_bridge_slot_cache_missing_required_slot_preserves_attribute_error(tmp_path: Any) -> None:
    """Blocker regression: missing required slot raises original AttributeError without being overwritten by c_meta."""
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
    from nuplan.common.actor_state.static_object import StaticObject
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    class BrokenSE2:
        __slots__ = ("x", "y")  # intentionally missing 'heading'

    class PlainSE2NoSlots:
        x = 0.0
        y = 0.0
        heading = 0.0

    class DictOnlyMeta:
        pass  # missing optional metadata slots; must NOT overwrite BrokenSE2's AttributeError

    db_path = tmp_path / "missing_slot.db"
    lp_tok = _make_mini_tracked_db(db_path, n_boxes=2)
    tok_hex = lp_tok.hex()
    cat_map = {"vehicle": (TrackedObjectType.VEHICLE, True)}
    cap = cpp.fetch_raw_tracked_objects_store_c(str(db_path), [tok_hex])
    assert cap is not None

    with pytest.raises(AttributeError, match="heading"):
        cpp.materialize_tracked_objects_from_store_c(
            cap,
            tok_hex,
            None,
            None,
            cat_map,
            None,
            {},
            lambda s: s,
            Agent,
            StaticObject,
            OrientedBox,
            DictOnlyMeta,
            BrokenSE2,
            StateVector2D,
            TimePoint,
            True,
        )

    with pytest.raises(TypeError, match="tp_descr_set"):
        cpp.materialize_tracked_objects_from_store_c(
            cap,
            tok_hex,
            None,
            None,
            cat_map,
            None,
            {},
            lambda s: s,
            Agent,
            StaticObject,
            OrientedBox,
            DictOnlyMeta,
            PlainSE2NoSlots,
            StateVector2D,
            TimePoint,
            True,
        )
    cpp.clear_sqlite_bridge_cache()


def test_get_fast_sim_cpp_cold_start_multithreaded_no_race() -> None:
    """Minor regression: concurrent cold-start get_fast_sim_cpp() calls must all see the initialized module."""
    import subprocess
    import sys

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    script = """
import os, threading, time
os.environ["NUPLAN_FAST"] = "1"
os.environ["NUPLAN_FAST_CPP"] = "1"
import nuplan._fast.geometry_cpp as gcpp

orig_de_boor = gcpp.scipy_interp1d_uses_de_boor
def slow_de_boor():
    time.sleep(0.05)
    return orig_de_boor()

gcpp.scipy_interp1d_uses_de_boor = slow_de_boor
barrier = threading.Barrier(16)
results = [None] * 16
geos_results = [None] * 16

def worker(i):
    barrier.wait(timeout=10)
    results[i] = gcpp.get_fast_sim_cpp()
    geos_results[i] = gcpp.get_fast_sim_cpp_geos()

threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
for t in threads:
    t.start()
for t in threads:
    t.join()

assert all(m is not None for m in results), results
assert len({id(m) for m in results}) == 1
assert len({id(m) for m in geos_results}) == 1
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"returncode={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"



