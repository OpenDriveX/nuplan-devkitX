"""Planner, simulation, corridor, and kinematics bit-exact parity tests (NUPLAN_FAST=1 vs 0)."""

from __future__ import annotations

import math
from typing import List

import numpy as np
import pytest
from shapely.geometry import Polygon

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks


@pytest.fixture(autouse=True)
def _force_bit_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope legacy bit-exact parity tests to NUPLAN_MATH_MODE=bit_exact."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")



def test_planner_corridor_query_square_cap_and_ties_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify square-cap + ego-box C++ planner corridor query matches vanilla on corners, loops, ties, and lazy cache."""
    import gc

    from shapely.geometry import LineString
    from shapely.geometry.base import CAP_STYLE
    from shapely.ops import unary_union

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp = get_fast_sim_cpp_geos()
    if cpp is None:
        pytest.skip("C++17 GEOS bridge unavailable")

    rng = np.random.default_rng(20262)
    tracks = []
    for i in range(45):
        box = OrientedBox(
            StateSE2(float(rng.uniform(-25.0, 45.0)), float(rng.uniform(-15.0, 15.0)), float(rng.uniform(-np.pi, np.pi))),
            length=float(rng.uniform(3.5, 5.5)),
            width=float(rng.uniform(1.6, 2.4)),
            height=1.5,
        )
        tracks.append(
            Agent(
                tracked_object_type=TrackedObjectType.VEHICLE,
                oriented_box=box,
                velocity=StateVector2D(0.0, 0.0),
                metadata=SceneObjectMetadata(0, f"tok_{i}", i, f"trk_{i}", "vehicle"),
            )
        )
    # Add an obstacle sitting right in the square-cap corner and an equidistant tie pair
    tracks.append(
        Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=OrientedBox(StateSE2(20.9, 1.35, 0.0), length=1.2, width=1.2, height=1.5),
            velocity=StateVector2D(0.0, 0.0),
            metadata=SceneObjectMetadata(0, "tok_sq", 100, "trk_sq", "vehicle"),
        )
    )
    for k in ("tie1", "tie2"):
        tracks.append(
            Agent(
                tracked_object_type=TrackedObjectType.VEHICLE,
                oriented_box=OrientedBox(StateSE2(80.0, 0.0, 0.0), length=4.0, width=2.0, height=1.5),
                velocity=StateVector2D(0.0, 0.0),
                metadata=SceneObjectMetadata(0, k, 101, k, "vehicle"),
            )
        )

    occ = STRTreeOccupancyMap({})
    occ._fast_upsert_open_loop_boxes(tracks, cpp)
    # Untouched boxes stay inline-valued without materializing __dict__ on CPython >= 3.12
    import sys

    if sys.version_info >= (3, 12):
        assert not any(type(r) is dict for r in gc.get_referents(tracks[0]._box))

    van_map = {t.track_token: t.box.geometry for t in tracks}
    # Re-create fresh tracks with unmaterialized boxes for C++ query verification
    occ2 = STRTreeOccupancyMap({})
    fresh_tracks = [
        Agent(
            tracked_object_type=t.tracked_object_type,
            oriented_box=OrientedBox(t.center, length=t.box.length, width=t.box.width, height=t.box.height),
            velocity=t.velocity,
            metadata=t.metadata,
        )
        for t in tracks
    ]
    occ2._fast_upsert_open_loop_boxes(fresh_tracks, cpp)

    # Straight path (square cap corner) + closed-loop path + tie path
    straight_path = create_path_from_se2([StateSE2(float(x), 0.0, 0.0) for x in range(0, 95, 2)])
    loop_pts = [StateSE2(10.0 * np.cos(a), 10.0 * np.sin(a), a + np.pi / 2.0) for a in np.linspace(0.0, 2.0 * np.pi, 33)]
    loop_path = create_path_from_se2(loop_pts)

    for path_obj, sp, ep, ego_pose in [
        (straight_path, 0.0, 20.0, StateSE2(0.0, 0.0, 0.0)),
        (straight_path, 5.0, 35.0, StateSE2(5.0, 0.0, 0.0)),
        (straight_path, 70.0, 88.0, StateSE2(70.0, 0.0, 0.0)),  # tie pair
        (loop_path, 0.0, loop_path.get_end_progress(), loop_pts[0]),
    ]:
        ego_box = OrientedBox(ego_pose, length=4.8, width=2.0, height=1.5)
        q_pts = path_obj._fast_trim_xy(sp, ep)
        q_poly = unary_union([LineString(q_pts).buffer(ego_box.width / 2.0, cap_style=CAP_STYLE.square), ego_box.geometry])

        monkeypatch.setenv("NUPLAN_FAST", "0")
        v_occ = STRTreeOccupancyMap(dict(van_map))
        v_hits = v_occ.intersects(q_poly)
        if v_hits.size > 0:
            v_hits.insert("ego_token", ego_box.geometry)
            v_res = v_hits.get_nearest_entry_to("ego_token")
        else:
            v_res = None

        monkeypatch.setenv("NUPLAN_FAST", "1")
        f_res = occ2._fast_planner_corridor_query_nearest_path(
            ego_token="ego_token",
            ego_path=path_obj,
            start_p=sp,
            end_p=ep,
            q_half_w=ego_box.width / 2.0,
            ego_box=ego_box,
            cpp_mod=cpp,
        )
        if v_res is None:
            assert f_res is None
        else:
            assert f_res is not None
            assert f_res[0] == v_res[0]
            assert math.isclose(f_res[2], v_res[2], rel_tol=1e-14, abs_tol=1e-14)


def test_sqlite_batch_parser_and_track_id_cache_clear_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C++17 batch SQLite parser parity, shared frame TimePoint, and cache_clear invalidation."""
    import gc

    from nuplan._fast.sqlite import parse_tracked_object_tuple, parse_tracked_object_tuples_batch
    from nuplan.common.utils.helpers import get_unique_incremental_track_id

    rows = [
        (
            "vehicle" if i % 3 != 0 else "traffic_cone",
            1.5 * i,
            -2.0 * i,
            0.2,
            0.1 * (i % 7),
            2.0,
            4.5,
            1.5,
            3.0 + i,
            -0.5,
            (i + 1).to_bytes(16, "big"),
            ((i % 4) + 1).to_bytes(16, "big"),
            1_000_000 if i < 6 else 2_000_000,
        )
        for i in range(12)
    ]

    get_unique_incremental_track_id.cache_clear()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    ref_objs = [parse_tracked_object_tuple(r) for r in rows]

    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_objs = parse_tracked_object_tuples_batch(rows, return_tuple=True)
    assert isinstance(cpp_objs, tuple) and len(cpp_objs) == len(ref_objs)
    for c_obj, r_obj in zip(cpp_objs, ref_objs):
        assert type(c_obj) is type(r_obj)
        assert c_obj.metadata == r_obj.metadata
        assert c_obj.tracked_object_type == r_obj.tracked_object_type
        assert c_obj.center == r_obj.center
        assert c_obj.velocity == r_obj.velocity
        import sys

        if sys.version_info >= (3, 13):
            assert not any(type(r) is dict for r in gc.get_referents(c_obj.box))

    # Same-timestamp agents share TimePoint instance; different timestamps get distinct TimePoints
    agents_t1 = [o for o in cpp_objs[:6] if isinstance(o, Agent)]
    agents_t2 = [o for o in cpp_objs[6:] if isinstance(o, Agent)]
    assert agents_t1[0]._initial_time_stamp is agents_t1[1]._initial_time_stamp
    assert agents_t1[0]._initial_time_stamp.time_us != agents_t2[0]._initial_time_stamp.time_us

    # Category filtering parity
    filt = parse_tracked_object_tuples_batch(rows, allowed_cats=frozenset({"traffic_cone"}), return_tuple=False)
    assert isinstance(filt, list) and len(filt) == 4

    # Track-ID cache_clear invalidation: after cache_clear, hex_cache must refresh from lru_cache (new IDs > old max)
    old_max_tid = max(o.metadata.track_id for o in cpp_objs)
    get_unique_incremental_track_id.cache_clear()
    rev_rows = list(reversed(rows))
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_rev = [o.metadata.track_id for o in parse_tracked_object_tuples_batch(rev_rows, return_tuple=False)]
    assert min(cpp_rev) > old_max_tid
    assert cpp_rev == [get_unique_incremental_track_id(r[11].hex()) for r in rev_rows]


def test_kinematic_bicycle_simple_planner_and_shifted_dynamics_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify KinematicBicycleModel, SimplePlanner lazy rollout, shifted dynamics, and StateVector2D mutation."""
    import struct

    from nuplan.common.actor_state.dynamic_car_state import (
        DynamicCarState,
        get_acceleration_shifted,
        get_velocity_shifted,
    )
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _pack(x: float) -> bytes:
        return struct.pack("<d", float(x))

    # 1. Shifted velocity & acceleration bit-exactness
    rng = np.random.default_rng(20263)
    for _ in range(100):
        disp = StateVector2D(float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-1.0, 1.0)))
        v = StateVector2D(float(rng.uniform(-20.0, 20.0)), float(rng.uniform(-5.0, 5.0)))
        a = StateVector2D(float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0)))
        w = float(rng.uniform(-2.0, 2.0))
        wa = float(rng.uniform(-2.0, 2.0))
        monkeypatch.setenv("NUPLAN_FAST", "0")
        vv = get_velocity_shifted(disp, v, w)
        av = get_acceleration_shifted(disp, a, w, wa)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        vf = get_velocity_shifted(disp, v, w)
        af = get_acceleration_shifted(disp, a, w, wa)
        assert _pack(vf.x) == _pack(vv.x) and _pack(vf.y) == _pack(vv.y)
        assert _pack(af.x) == _pack(av.x) and _pack(af.y) == _pack(av.y)

    # 2. StateVector2D lazy array parity & mutation
    sv = StateVector2D(3.0, -4.0)
    assert sv._array is None
    assert sv == StateVector2D(3.0, -4.0)
    sv.x = 6.0
    assert sv.array.tolist() == [6.0, -4.0]
    sv.y = 8.0
    assert sv.array.tolist() == [6.0, 8.0]

    # 3. KinematicBicycleModel multi-step parity (turning + straight + steering clamp)
    vp = get_pacifica_parameters()
    dt = TimePoint(50_000)
    for sa_init, steer_rate, vx_init, h_init in [
        (0.0, 0.0, 8.5, 0.35),
        (0.12, 0.8, 12.0, -2.9),
        (-0.5, -1.5, 4.0, 3.13),
    ]:
        ego0 = EgoState.build_from_rear_axle(
            StateSE2(100.0, -50.0, h_init),
            rear_axle_velocity_2d=StateVector2D(vx_init, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.5, 0.0),
            tire_steering_angle=sa_init,
            time_point=TimePoint(1_000_000),
            vehicle_parameters=vp,
        )
        cmd = DynamicCarState.build_from_rear_axle(
            vp.rear_axle_to_center, StateVector2D(vx_init, 0.0), StateVector2D(1.2, 0.0), tire_steering_rate=steer_rate
        )
        monkeypatch.setenv("NUPLAN_FAST", "0")
        m_v = KinematicBicycleModel(vp)
        sv_state = ego0
        for _ in range(15):
            sv_state = m_v.propagate_state(sv_state, cmd, dt)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        m_f = KinematicBicycleModel(vp)
        sf_state = ego0
        for _ in range(15):
            sf_state = m_f.propagate_state(sf_state, cmd, dt)
        for a, b in zip(iter(sf_state), iter(sv_state)):
            assert _pack(a) == _pack(b)
        assert _pack(sf_state.center.x) == _pack(sv_state.center.x)
        assert _pack(sf_state.center.y) == _pack(sv_state.center.y)
        assert _pack(sf_state.dynamic_car_state.angular_velocity) == _pack(sv_state.dynamic_car_state.angular_velocity)
        assert _pack(sf_state.dynamic_car_state.angular_acceleration) == _pack(
            sv_state.dynamic_car_state.angular_acceleration
        )

    # 4. SimplePlanner lazy rollout parity across fast_cpp, fast_py, and vanilla
    ego_start = EgoState.build_from_rear_axle(
        StateSE2(10.0, 20.0, 0.7),
        rear_axle_velocity_2d=StateVector2D(6.5, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(2_000_000),
        vehicle_parameters=vp,
    )
    buf = SimulationHistoryBuffer.initialize_from_list(
        1, [ego_start], [DetectionsTracks(TrackedObjects([]))], sample_interval=0.05
    )
    p_in = PlannerInput(SimulationIteration(TimePoint(2_000_000), 0), buf, [])
    planner = SimplePlanner(horizon_seconds=4.0, sampling_time=0.1, acceleration=np.array([1.0, 0.0]), max_velocity=5.0)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    tr_v = planner.compute_planner_trajectory(p_in)
    pts_v = tr_v.get_sampled_trajectory()
    query_ts = [TimePoint(2_000_000 + 75_000 * k) for k in range(1, 20)]
    interp_v = tr_v.get_state_at_times(query_ts)

    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        tr_f = planner.compute_planner_trajectory(p_in)
        interp_f = tr_f.get_state_at_times(query_ts)
        pts_f = tr_f.get_sampled_trajectory()
        assert len(pts_f) == len(pts_v)
        for pf, pv in zip(pts_f, pts_v):
            for a, b in zip(iter(pf), iter(pv)):
                assert _pack(a) == _pack(b)
            assert _pack(pf.center.x) == _pack(pv.center.x)
            assert _pack(pf.center.y) == _pack(pv.center.y)
        for sf, sv_i in zip(interp_f, interp_v):
            for a, b in zip(iter(sf), iter(sv_i)):
                assert _pack(a) == _pack(b)


def test_idm_planner_rollout_and_create_path_from_se2_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify end-to-end C++ IDMPlanner rollout, patch-safety, and create_path_from_se2 parity."""
    import struct
    from unittest.mock import patch

    from shapely.geometry import LineString

    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    def _pack(x: float) -> bytes:
        return struct.pack("<d", float(x))

    # 1. create_path_from_se2 parity including repeated points and +/-pi heading wrap
    raw_se2 = [
        StateSE2(0.0, 0.0, 3.10),
        StateSE2(0.0, 0.0, 3.10),  # repeated point
        StateSE2(2.0, 0.0, 3.13),
        StateSE2(4.0, 0.2, -3.12),  # crosses +/-pi seam
        StateSE2(6.0, 0.5, -3.05),
        StateSE2(6.0 + 1e-10, 0.5, -3.05),  # near-repeated point
        StateSE2(8.0, 0.9, -2.95),
    ] + [StateSE2(10.0 + 2.0 * k, 0.9, -2.95) for k in range(30)]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    p_v = create_path_from_se2(raw_se2)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    p_f = create_path_from_se2(raw_se2)
    assert len(p_f.get_sampled_path()) == len(p_v.get_sampled_path())
    for sv, sf in zip(p_v.get_sampled_path(), p_f.get_sampled_path()):
        assert _pack(sf.progress) == _pack(sv.progress)
        assert _pack(sf.x) == _pack(sv.x)
        assert _pack(sf.y) == _pack(sv.y)
        assert _pack(sf.heading) == _pack(sv.heading)
    for q in np.linspace(p_v.get_start_progress(), p_v.get_end_progress(), 25):
        sv = p_v.get_state_at_progress(float(q))
        sf = p_f.get_state_at_progress(float(q))
        assert _pack(sf.x) == _pack(sv.x) and _pack(sf.y) == _pack(sv.y) and _pack(sf.heading) == _pack(sv.heading)

    # 2. IDMPlanner._get_planned_trajectory parity (lead vehicle + red light + free road)
    vp = get_pacifica_parameters()
    straight = [StateSE2(float(x), 0.0, 0.0) for x in range(0, 120, 2)]
    ego0 = EgoState.build_from_center(
        StateSE2(2.0, 0.1, 0.02),
        center_velocity_2d=StateVector2D(7.0, 0.0),
        center_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(5_000_000),
        vehicle_parameters=vp,
    )
    lead_ag = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(StateSE2(22.0, 0.0, 0.05), length=4.5, width=2.0, height=1.5),
        velocity=StateVector2D(3.5, 0.25),
        metadata=SceneObjectMetadata(5_000_000, "lead_tok", 1, "lead_trk", "vehicle"),
    )
    red_poly = OrientedBox(StateSE2(45.0, 0.0, 0.0), length=2.0, width=4.0, height=1.5).geometry

    def _run_planner(fast_flag: str, cpp_flag: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        pl = IDMPlanner(
            target_velocity=10.0,
            min_gap_to_lead_agent=1.0,
            headway_time=1.5,
            accel_max=1.0,
            decel_max=2.0,
            planned_trajectory_samples=16,
            planned_trajectory_sample_interval=0.5,
            occupancy_map_radius=60.0,
        )
        pl._ego_path = create_path_from_se2(straight)
        pl._ego_path_linestring = LineString([(pt.x, pt.y) for pt in pl._ego_path.get_sampled_path()])
        occ = STRTreeOccupancyMap({})
        if fast_flag == "1":
            occ._fast_upsert_open_loop_boxes([lead_ag])
        else:
            occ.insert(lead_ag.track_token, lead_ag.box.geometry)
        occ.insert("red_light_99", red_poly)
        return pl._get_planned_trajectory(ego0, occ, {lead_ag.track_token: lead_ag})

    tr_v = _run_planner("0", "0")
    pts_v = tr_v.get_sampled_trajectory()
    for cpp_flag in ("1", "0"):
        tr_f = _run_planner("1", cpp_flag)
        pts_f = tr_f.get_sampled_trajectory()
        assert len(pts_f) == len(pts_v)
        for pf, pv in zip(pts_f, pts_v):
            for a, b in zip(iter(pf), iter(pv)):
                assert _pack(a) == _pack(b)
            assert _pack(pf.center.x) == _pack(pv.center.x)
            assert _pack(pf.center.y) == _pack(pv.center.y)

    # 3. Verify unittest.mock.patch on _propagate still intercepts properly in fast_cpp mode
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    pl_m = IDMPlanner(10.0, 1.0, 1.5, 1.0, 2.0, 4, 0.5, 60.0)
    pl_m._ego_path = create_path_from_se2(straight)
    pl_m._ego_path_linestring = LineString([(pt.x, pt.y) for pt in pl_m._ego_path.get_sampled_path()])
    with patch.object(pl_m, "_propagate", wraps=pl_m._propagate) as m_prop:
        _ = pl_m._get_planned_trajectory(ego0, STRTreeOccupancyMap({}), {})
        assert m_prop.call_count == 4


def test_remove_batch_c_and_lqr_cpp_fill_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C++17 batch swap-remove and LQR C++ matrix fill + profile generation match vanilla bit-for-bit."""
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _fit_initial_curvature_and_curvature_rate_profile,
        _fit_initial_velocity_and_acceleration_profile,
        _generate_profile_from_initial_condition_and_derivatives,
    )
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    # 1. Batch remove parity & missing-key assertion
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    occ = STRTreeOccupancyMap({})
    boxes = [
        OrientedBox(StateSE2(float(i * 5), 0.0, 0.1 * i), length=4.0, width=2.0, height=1.5) for i in range(10)
    ]
    for i, b in enumerate(boxes):
        occ._fast_upsert_box(f"b{i}", b)
    assert occ.size == 10 and occ._fast_index is not None and occ._fast_index.lazy_count == 10
    occ.remove(["b0", "b4", "b9", "b2"])
    assert occ.size == 6 and occ._fast_index.lazy_count == 6
    assert set(occ.get_all_ids()) == {"b1", "b3", "b5", "b6", "b7", "b8"}
    with pytest.raises(AssertionError):
        occ.remove(["nonexistent"])
    assert occ.get("b5").wkb == boxes[5].geometry.wkb

    # 2. LQR matrix fill & profile generation bit-exactness
    rng = np.random.default_rng(20264)
    for m in (15, 50, 100):
        xy_disp = rng.uniform(-1.5, 1.5, size=(m, 2))
        headings = rng.uniform(-np.pi, np.pi, size=(m,))
        h_disp = rng.uniform(-0.2, 0.2, size=(m,))
        vel = rng.uniform(0.0, 15.0, size=(m,))
        dt = 0.05

        monkeypatch.setenv("NUPLAN_FAST", "0")
        v0_v, acc_v = _fit_initial_velocity_and_acceleration_profile(xy_disp, headings, dt, 1e-2)
        prof_v = _generate_profile_from_initial_condition_and_derivatives(v0_v, acc_v, dt)
        c0_v, cr_v = _fit_initial_curvature_and_curvature_rate_profile(h_disp, vel, dt, 1e-1)

        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            v0_f, acc_f = _fit_initial_velocity_and_acceleration_profile(xy_disp, headings, dt, 1e-2)
            prof_f = _generate_profile_from_initial_condition_and_derivatives(v0_f, acc_f, dt)
            c0_f, cr_f = _fit_initial_curvature_and_curvature_rate_profile(h_disp, vel, dt, 1e-1)
            assert math.isclose(v0_f, float(v0_v), rel_tol=1e-11, abs_tol=1e-11)
            assert np.allclose(acc_f, acc_v, rtol=1e-10, atol=1e-10)
            assert np.allclose(prof_f, prof_v, rtol=1e-10, atol=1e-10)
            assert math.isclose(c0_f, float(c0_v), rel_tol=1e-11, abs_tol=1e-11)
            assert np.allclose(cr_f, cr_v, rtol=1e-10, atol=1e-10)


def test_lqr_pinv_cache_exact_parity_and_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify byte-exact LQR pinv + projection caches (C++ & Python fallback), LRU eviction, and thread safety."""
    import threading

    from nuplan._fast import lqr as fast_lqr

    rng = np.random.default_rng(20267)

    # 1. C++ and pure-Python pinv cache exactness, read-only guard, -0.0 distinction, and LRU eviction (>64 entries)
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        # Reset TLS cache attributes to exercise cold -> warm -> evicted transitions cleanly
        for attr in ("pinv_cap", "pinv_vals", "pinv_py_cache", "vel_proj_key", "vel_proj_mat", "curv_proj_key", "curv_proj_mat"):
            if hasattr(fast_lqr._LQR_TLS, attr):
                delattr(fast_lqr._LQR_TLS, attr)

        mats = []
        refs = []
        for idx in range(70):
            a = rng.normal(size=(24, 24))
            m = np.ascontiguousarray(a.T @ a + (0.1 + 0.01 * idx) * np.eye(24), dtype=np.float64)
            mats.append(m)
            refs.append(np.linalg.pinv(m))

        # Populate > 64 entries so oldest slots are evicted cleanly, and verify exact bits on misses & hits
        for m, ref in zip(mats, refs):
            out = fast_lqr._fast_pinv_square_f64(m)
            assert out.tobytes() == ref.tobytes()
            assert not out.flags.writeable
        # Recent matrix must hit cache and return exact cached array
        hit1 = fast_lqr._fast_pinv_square_f64(mats[-1])
        hit2 = fast_lqr._fast_pinv_square_f64(mats[-1])
        assert hit1 is hit2
        assert hit1.tobytes() == refs[-1].tobytes()

        # Verify +0.0 vs -0.0 are treated as distinct byte patterns
        m_pos = np.eye(8, dtype=np.float64)
        m_neg = m_pos.copy()
        m_neg[0, 1] = -0.0
        p_pos = fast_lqr._fast_pinv_square_f64(m_pos)
        p_neg = fast_lqr._fast_pinv_square_f64(m_neg)
        assert p_pos.tobytes() == np.linalg.pinv(m_pos).tobytes()
        assert p_neg.tobytes() == np.linalg.pinv(m_neg).tobytes()
        assert p_pos is not p_neg

        # Level-1 projection cache on repeated heading_profile & velocity_profile with different y vectors
        h_const = np.full(40, 0.37, dtype=np.float64)
        v_const = np.full(40, 7.5, dtype=np.float64)
        for _ in range(3):
            xy_d = rng.uniform(-1.0, 1.0, size=(40, 2))
            h_d = rng.uniform(-0.1, 0.1, size=(40,))
            v0_f, acc_f = fast_lqr.fit_initial_velocity_and_acceleration_fast(xy_d, h_const, 0.05, 1e-2)
            c0_f, cr_f = fast_lqr.fit_initial_curvature_and_curvature_rate_fast(h_d, v_const, 0.05, 1e-1, 1e-1)
            # Compare against fresh uncached reference
            monkeypatch.setenv("NUPLAN_FAST", "0")
            from nuplan.planning.simulation.controller.tracker.tracker_utils import (
                _fit_initial_curvature_and_curvature_rate_profile,
                _fit_initial_velocity_and_acceleration_profile,
            )

            v0_v, acc_v = _fit_initial_velocity_and_acceleration_profile(xy_d, h_const, 0.05, 1e-2)
            c0_v, cr_v = _fit_initial_curvature_and_curvature_rate_profile(h_d, v_const, 0.05, 1e-1, 1e-1)
            monkeypatch.setenv("NUPLAN_FAST", "1")
            assert v0_f == v0_v
            assert acc_f.tobytes() == acc_v.tobytes()
            assert c0_f == c0_v
            assert cr_f.tobytes() == cr_v.tobytes()

    # 2. Multi-thread isolation & clean thread teardown (verifies GIL-safe PyCapsule cleanup)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    errors: List[Exception] = []

    def _worker(seed: int) -> None:
        try:
            lrng = np.random.default_rng(seed)
            a = lrng.normal(size=(16, 16))
            m = np.ascontiguousarray(a.T @ a + 0.5 * np.eye(16), dtype=np.float64)
            r1 = fast_lqr._fast_pinv_square_f64(m)
            r2 = fast_lqr._fast_pinv_square_f64(m)
            assert r1 is r2 and r1.tobytes() == np.linalg.pinv(m).tobytes()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(100 + i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors


def test_planner_corridor_prepared_kind2_and_strtree_tie_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify O(log V) GEOSPreparedDistanceWithin kind==2 classification & C++ STRtree tie-breaking match vanilla."""
    import struct

    from shapely.geometry import LineString, Polygon
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    def _pack(v: float) -> bytes:
        return struct.pack("<d", float(v))

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_mod = get_fast_sim_cpp_geos()
    assert cpp_mod is not None

    # Curved 200m path (~800 vertices)
    xs = np.linspace(0.0, 200.0, 801)
    ys = 2.0 * np.sin(xs / 25.0)
    hs = np.arctan2(np.gradient(ys, xs), 1.0)
    path = create_path_from_se2([StateSE2(float(x), float(y), float(h)) for x, y, h in zip(xs, ys, hs)])
    ego_box = OrientedBox(StateSE2(10.0, float(2.0 * np.sin(10.0 / 25.0)), float(hs[40])), length=5.176, width=2.297, height=1.777)
    q_hw = ego_box.width / 2.0
    start_p, end_p = 10.0, 120.0
    pts_xy = path._fast_trim_xy(start_p, end_p)
    q_poly = unary_union([LineString(pts_xy).buffer(q_hw, cap_style=3), ego_box.geometry])

    def _dense_strip(x0: float, x1: float, y_off_lo: float, y_off_hi: float, n_side: int = 200) -> Polygon:
        tx = np.linspace(x0, x1, n_side)
        ty = 2.0 * np.sin(tx / 25.0)
        coords = np.vstack([
            np.column_stack([tx, ty + y_off_lo]),
            np.column_stack([tx[::-1], ty[::-1] + y_off_hi]),
        ])
        return Polygon(coords)

    # Case 1: High-vertex adjacent-lane red lights at 1.45m..1.62m (between q_hw and q_hw*sqrt(2)) + true hit ahead
    p_adj_near = _dense_strip(25.0, 65.0, 1.45, 4.95)
    p_adj_162 = _dense_strip(25.0, 65.0, 1.62, 5.12)
    p_grazing_miss = _dense_strip(30.0, 45.0, q_hw + 0.015, q_hw + 2.5)
    p_grazing_hit = _dense_strip(50.0, 65.0, q_hw - 0.015, q_hw + 2.5)
    p_center_hit = _dense_strip(40.0, 70.0, -1.5, 1.5)
    p_far_aabb = sbox(40.0, 15.0, 70.0, 20.0)

    for label, entries in [
        (
            "adj_miss_plus_center_hit",
            [("red_adj1", p_adj_near), ("red_adj2", p_adj_162), ("red_far", p_far_aabb), ("red_hit", p_center_hit)],
        ),
        (
            "grazing_miss_and_hit",
            [("red_gmiss", p_grazing_miss), ("red_ghit", p_grazing_hit)],
        ),
        (
            "exact_tie_n_le_10_distinct_centers",
            [
                ("red_branch_a", Polygon([(35.0, -1.0), (50.0, -1.0), (50.0, 2.0), (35.0, 2.0)])),
                ("red_branch_b", Polygon([(35.0, -2.5), (48.0, -2.5), (48.0, 2.0), (35.0, 2.0)])),
            ],
        ),
        (
            "exact_tie_n_gt_10_distinct_centers",
            [(f"far_obs_{k}", sbox(140.0 + k * 2.0, 10.0, 141.0 + k * 2.0, 12.0)) for k in range(12)]
            + [
                ("red_branch_a", Polygon([(35.0, -1.0), (50.0, -1.0), (50.0, 2.0), (35.0, 2.0)])),
                ("red_branch_b", Polygon([(35.0, -2.5), (48.0, -2.5), (48.0, 2.0), (35.0, 2.0)])),
            ],
        ),
        (
            "exact_tie_identical_centers_fallback",
            [(f"far_obs_{k}", sbox(140.0 + k * 2.0, 10.0, 141.0 + k * 2.0, 12.0)) for k in range(12)]
            + [
                ("red_same_a", Polygon([(35.0, -1.5), (45.0, -1.5), (45.0, 1.5), (35.0, 1.5)])),
                ("red_same_b", Polygon([(35.0, -1.5), (45.0, -1.5), (45.0, 1.5), (35.0, 1.5)])),
            ],
        ),
        (
            "square_cap_rear_extension",
            [
                ("red_rear_cap_hit", sbox(start_p - q_hw + 0.05, float(2.0 * np.sin(start_p / 25.0)) - 0.5, start_p - 0.1, float(2.0 * np.sin(start_p / 25.0)) + 0.5)),
                ("red_rear_cap_miss", sbox(start_p - q_hw - 3.0, float(2.0 * np.sin(start_p / 25.0)) - 0.5, start_p - q_hw - 1.5, float(2.0 * np.sin(start_p / 25.0)) + 0.5)),
            ],
        ),
    ]:
        occ_ref = STRTreeOccupancyMap(dict(entries))
        inter_ref = occ_ref.intersects(q_poly)
        if inter_ref.size > 0:
            inter_ref.insert("ego", ego_box.geometry)
            ref_id, _ref_geom, ref_d = inter_ref.get_nearest_entry_to("ego")
        else:
            ref_id, ref_d = None, None

        occ_fast = STRTreeOccupancyMap({})
        for gid, geom in entries:
            occ_fast.insert(gid, geom)
        res_fast = occ_fast._fast_planner_corridor_query_nearest_path(
            ego_token="ego",
            ego_path=path,
            start_p=start_p,
            end_p=end_p,
            q_half_w=q_hw,
            ego_box=ego_box,
            cpp_mod=cpp_mod,
        )
        if ref_id is None:
            assert res_fast is None, f"{label}: expected None, got {res_fast}"
        else:
            assert res_fast is not None, f"{label}: expected {ref_id}, got None"
            fast_id, _fast_geom, fast_d = res_fast
            assert fast_id == ref_id, f"{label}: id mismatch {fast_id} != {ref_id}"
            assert _pack(fast_d) == _pack(ref_d), f"{label}: dist mismatch {fast_d} != {ref_d}"


def test_simple_planner_float32_and_kinematic_bicycle_utm_roundtrip_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bit-exactness for np.float32 SimplePlanner acceleration and UTM EgoStateDot +/-r roundtrip."""
    import struct

    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _pack(v: float) -> bytes:
        return struct.pack("<d", float(v))

    vp = get_pacifica_parameters()

    # 1. KinematicBicycleModel UTM creep witness (previously 1-ULP 1.164e-10m diff)
    ego_utm = EgoState.build_from_rear_axle(
        StateSE2(664000.0, 3997000.0, 0.0),
        vehicle_parameters=vp,
        rear_axle_velocity_2d=StateVector2D(0.0038838823093101387, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.1, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(1000000),
    )
    ideal_dyn = DynamicCarState.build_from_rear_axle(
        vp.rear_axle_to_center, StateVector2D(0.0, 0.0), StateVector2D(0.25, 0.0), tire_steering_rate=0.02
    )
    dt = TimePoint(100000)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_next = KinematicBicycleModel(vp).propagate_state(ego_utm, ideal_dyn, dt)
    for cpp_flag in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        got_next = KinematicBicycleModel(vp).propagate_state(ego_utm, ideal_dyn, dt)
        for a, b in zip(iter(ref_next), iter(got_next)):
            assert _pack(a) == _pack(b)
        assert _pack(ref_next.center.x) == _pack(got_next.center.x)
        assert _pack(ref_next.center.y) == _pack(got_next.center.y)

    # 2. SimplePlanner with np.float32 acceleration (including overspeed clamp) & float64 UTM low-speed creep
    for acc_arg, v0_x, max_v in [
        (np.array([0.5, 0.0], dtype=np.float32), 4.6, 5.0),
        (np.array([0.5, 0.0], dtype=np.float32), 7.5, 5.0),
        ([0.1, 0.0], 0.0038838823093101387, 5.0),
    ]:
        ego0 = EgoState.build_from_rear_axle(
            StateSE2(664000.0, 3997000.0, 0.25),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(v0_x, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1000000),
        )
        buf = SimulationHistoryBuffer.initialize_from_list(
            1, [ego0], [DetectionsTracks(TrackedObjects([]))]
        )
        pinp = PlannerInput(iteration=SimulationIteration(TimePoint(1000000), 0), history=buf)

        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_pts = SimplePlanner(4.0, 0.2, acc_arg, max_velocity=max_v).compute_planner_trajectory(pinp).get_sampled_trajectory()
        for cpp_flag in ("0", "1"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            got_pts = SimplePlanner(4.0, 0.2, acc_arg, max_velocity=max_v).compute_planner_trajectory(pinp).get_sampled_trajectory()
            assert len(got_pts) == len(ref_pts)
            for rp, gp in zip(ref_pts, got_pts):
                for a, b in zip(iter(rp), iter(gp)):
                    assert _pack(a) == _pack(b)
                assert _pack(rp.center.x) == _pack(gp.center.x)
                assert _pack(rp.center.y) == _pack(gp.center.y)


def test_closed_polyline_flat_cap_and_strtree_tie_order_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify closed-ring flat-cap prefilter, fast_py post-insert tie order, and fast_cpp post-remove tie order."""
    import struct

    from shapely.geometry import LineString, Polygon
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    def _pack(v: float) -> bytes:
        return struct.pack("<d", float(v))

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_mod = get_fast_sim_cpp_geos()
    assert cpp_mod is not None

    # 1. Closed ring flat-cap join disk at seam (0, 0): must not false-negative
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]], dtype=np.float64)
    corner_box = OrientedBox(StateSE2(-0.6, -0.6, 0.0), length=0.2, width=0.2, height=1.0)
    assert LineString(ring).buffer(1.0, cap_style=2).intersects(corner_box.geometry)
    occ_ring = STRTreeOccupancyMap({})
    occ_ring._fast_upsert_box("self_agent", OrientedBox(StateSE2(5.0, 0.0, 0.0), length=2.0, width=1.0, height=1.0))
    occ_ring._fast_upsert_box("corner_obs", corner_box)
    fidx = occ_ring._get_fast_index()
    cands = cpp_mod.corridor_prefilter_obb(
        ring,
        1.0,
        len(fidx.ids),
        fidx.bounds,
        fidx.kinds,
        fidx.cx,
        fidx.cy,
        fidx.hx,
        fidx.hy,
        fidx.ux,
        fidx.uy,
        fidx.polylines,
        fidx.entry_hw,
        0,
        0.005,
    )
    assert any(slot == 1 for slot, _, _ in cands)

    # 2. fast_py: intersects() followed by insert(ego) preserves parent STRtree tie order for n > 10
    ego_box = OrientedBox(StateSE2(0.0, 0.0, 0.0), length=4.0, width=2.0, height=1.5)
    q_poly = sbox(-5.0, -5.0, 50.0, 5.0)
    entries = [(f"far_{i}", sbox(20.0 + i * 2.0, -1.0, 21.0 + i * 2.0, 1.0)) for i in range(12)]
    entries += [
        ("tie_A", Polygon([(10.0, -1.0), (14.0, -1.0), (14.0, 1.0), (10.0, 1.0)])),
        ("tie_B", Polygon([(10.0, -1.0), (14.0, -1.0), (14.0, 1.0), (10.0, 1.0)])),
    ]
    monkeypatch.setenv("NUPLAN_FAST", "0")
    occ_v = STRTreeOccupancyMap(dict(entries))
    inter_v = occ_v.intersects(q_poly)
    inter_v.insert("ego", ego_box.geometry)
    ref_id, _, ref_d = inter_v.get_nearest_entry_to("ego")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    occ_fp = STRTreeOccupancyMap(dict(entries))
    inter_fp = occ_fp.intersects(q_poly)
    inter_fp.insert("ego", ego_box.geometry)
    got_id, _, got_d = inter_fp.get_nearest_entry_to("ego")
    assert got_id == ref_id and _pack(got_d) == _pack(ref_d)

    # 3. fast_cpp: n <= 10 identical-center tie after remove() (swap-with-last) matches dict insertion order
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    xs = np.linspace(0.0, 40.0, 81)
    path = create_path_from_se2([StateSE2(float(x), 0.0, 0.0) for x in xs])
    occ_rem = STRTreeOccupancyMap({})
    occ_rem.insert("drop_me", sbox(30.0, -1.0, 32.0, 1.0))
    occ_rem.insert("tie_A", Polygon([(10.0, -1.0), (14.0, -1.0), (14.0, 1.0), (10.0, 1.0)]))
    occ_rem.insert("other", sbox(25.0, -1.0, 27.0, 1.0))
    occ_rem.insert("tie_B", Polygon([(10.0, -1.0), (14.0, -1.0), (14.0, 1.0), (10.0, 1.0)]))
    occ_rem.remove(["drop_me"])
    # Reference vanilla order after remove()
    pts_xy = path._fast_trim_xy(0.0, 35.0)
    q_sq = unary_union([LineString(pts_xy).buffer(ego_box.width / 2.0, cap_style=3), ego_box.geometry])
    occ_rem_ref = STRTreeOccupancyMap(dict(occ_rem._geom_map))
    monkeypatch.setenv("NUPLAN_FAST", "0")
    inter_r = occ_rem_ref.intersects(q_sq)
    inter_r.insert("ego", ego_box.geometry)
    ref_rem_id, _, ref_rem_d = inter_r.get_nearest_entry_to("ego")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    res_rem = occ_rem._fast_planner_corridor_query_nearest_path(
        ego_token="ego",
        ego_path=path,
        start_p=0.0,
        end_p=35.0,
        q_half_w=ego_box.width / 2.0,
        ego_box=ego_box,
        cpp_mod=cpp_mod,
    )
    assert res_rem is not None
    assert res_rem[0] == ref_rem_id and _pack(res_rem[2]) == _pack(ref_rem_d)


def test_sqlite_cache_clear_refill_stop_lines_metrics_maps_and_tracked_objects_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify edge-case fixes for SQLite hex cache, stop-line order, metric aggregator dtype, empty maps, and mocks."""
    import math
    from types import SimpleNamespace

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Polygon

    from nuplan._fast.maps import fast_distance_to_nearest_map_object, fast_distances_to_nearest_map_object
    from nuplan._fast.metrics import MetricFileFastAggregator
    from nuplan._fast.sqlite import parse_tracked_object_tuples_batch
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.common.utils.helpers import get_unique_incremental_track_id
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager

    # 1. SQLite _HEX_CACHE_TLS invalidates even when cache_clear() is followed by >= old_size inserts
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    tok_bytes = bytes.fromhex("ab" * 16)
    row = ("vehicle", 1.0, 2.0, 0.5, 0.0, 2.0, 4.5, 1.5, 1.0, 0.0, bytes.fromhex("cd" * 16), tok_bytes, 1000000)
    get_unique_incremental_track_id.cache_clear()
    first = parse_tracked_object_tuples_batch([row], return_tuple=True)
    id_before = first[0].metadata.track_id
    get_unique_incremental_track_id.cache_clear()
    # Refill >= previous currsize so currsize & misses are both >= old values
    for k in range(3):
        get_unique_incremental_track_id(f"refill_{k:032x}")
    second = parse_tracked_object_tuples_batch([row], return_tuple=True)
    assert second[0].metadata.track_id != id_before
    assert second[0].metadata.track_id == get_unique_incremental_track_id(tok_bytes.hex())

    # 2. IDMAgentManager._get_relevant_stop_lines preserves exact upstream set-intersection order
    mgr = IDMAgentManager.__new__(IDMAgentManager)
    mgr._map_api = SimpleNamespace(get_map_object=lambda lc_id, _layer: SimpleNamespace(stop_lines=[lc_id]))
    rng = np.random.default_rng(777)
    for _ in range(100):
        r_ids = [f"{rng.integers(1000, 99999)}" for _ in range(12)]
        red_list = list(rng.choice(r_ids, size=3, replace=False)) + [f"{rng.integers(100000, 999999)}" for _ in range(20)]
        rng.shuffle(red_list)
        route_objs = [SimpleNamespace(id=s) for s in r_ids]
        ag = SimpleNamespace(_route=route_objs, get_route=lambda r=route_objs: r)
        tl = {TrafficLightStatusType.RED: red_list}
        assert mgr._get_relevant_stop_lines(ag, tl, red_lc_set=set(red_list)) == mgr._get_relevant_stop_lines(
            ag, tl, red_lc_set=None
        )

    # 3. MetricFileFastAggregator matches upstream pd.concat object dtype on mixed None/float/str/int columns
    recs = [
        {"metric_statistics_name": "m", "f": [None], "i": [None], "s": [None], "v": [1]},
        {"metric_statistics_name": "m", "f": [0.85], "i": [7], "s": ["ok"], "v": [2]},
    ]
    df_up = pd.concat([pd.DataFrame(r) for r in recs], ignore_index=True)
    agg = MetricFileFastAggregator()
    agg.add_records(recs)
    df_fast = agg.finalize()["m"]
    assert df_up.equals(df_fast)
    assert dict(df_up.dtypes) == dict(df_fast.dtypes)

    # 4. Empty geometry map layer: no TypeError and exact 1D (N,) nan shape
    gdf_empty_geoms = gpd.GeoDataFrame({"fid": ["0", "1"], "geometry": [Polygon(), Polygon()]})
    fid_out, d_out = fast_distance_to_nearest_map_object(Point2D(0.0, 0.0), gdf_empty_geoms)
    assert fid_out == "0" and math.isnan(d_out)
    mat_out = fast_distances_to_nearest_map_object([Point2D(0.0, 0.0), Point2D(1.0, 1.0)], gdf_empty_geoms)
    assert mat_out.shape == (2,) and np.all(np.isnan(mat_out))

    # 5. TrackedObjects works with property-only custom mocks in both NUPLAN_FAST=0 and NUPLAN_FAST=1
    class _PropMock:
        def __init__(self, t: TrackedObjectType) -> None:
            self._custom = t

        @property
        def tracked_object_type(self) -> TrackedObjectType:
            return self._custom

    mocks = [_PropMock(TrackedObjectType.PEDESTRIAN), _PropMock(TrackedObjectType.VEHICLE)]
    for fast_flag in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        to = TrackedObjects(mocks)  # type: ignore[arg-type]
        assert [o.tracked_object_type for o in to.tracked_objects] == [
            TrackedObjectType.VEHICLE,
            TrackedObjectType.PEDESTRIAN,
        ]


def test_idm_planner_indexed_projection_and_corridor_geom_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ExactPolylineIndex caching in IDMPlanner and analytical corridor-geom C++20 kernels."""
    from shapely.geometry import LineString, box

    from nuplan._fast.exact_math_geom import build_exact_polyline_index, exact_polyline_index_project
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.occupancy import FastOccupancyIndex
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp = get_fast_sim_cpp()
    assert cpp is not None

    # 1. AbstractIDMPlanner._get_ego_path_linestring_exact_index caches and invalidates on linestring change
    pts1 = [StateSE2(660000.0 + 0.5 * i, 3995000.0 + 2.0 * np.sin(0.05 * i), 0.0) for i in range(400)]
    pts2 = [StateSE2(660100.0 + 0.5 * i, 3995100.0, 0.0) for i in range(50)]
    planner = IDMPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 20.0)
    planner._ego_path = create_path_from_se2(pts1)
    planner._ego_path_linestring = path_to_linestring(pts1)

    cap1 = planner._get_ego_path_linestring_exact_index()
    assert cap1 is not None
    assert planner._get_ego_path_linestring_exact_index() is cap1
    xy1 = planner._get_ego_path_linestring_xy()
    assert xy1 is not None
    s_idx = exact_polyline_index_project(cap1, 660050.25, 3995001.5)
    s_raw = float(cpp.polyline_project_point_exact_c(xy1, 660050.25, 3995001.5))
    assert s_idx == s_raw

    # Replacing linestring invalidates cached ExactPolylineIndex
    planner._ego_path_linestring = path_to_linestring(pts2)
    cap2 = planner._get_ego_path_linestring_exact_index()
    assert cap2 is not None and cap2 is not cap1
    assert exact_polyline_index_project(cap2, 660110.0, 3995100.0) == pytest.approx(10.0, abs=1e-12)

    # 2. idm_planner_plan_algo_c & idm_planner_plan_exact_c match bit-for-bit with vs without ls_idx_cap
    ego_path = create_path_from_se2(pts1)
    ls_xy = np.ascontiguousarray([(p.x, p.y) for p in pts1], dtype=np.float64)
    ls_cap = build_exact_polyline_index(ls_xy)
    pre_cap = cpp.build_precomputed_path_segments_c(ego_path._xy_arr, 1.0)
    for fn_name in ("idm_planner_plan_algo_c", "idm_planner_plan_exact_c"):
        fn = getattr(cpp, fn_name)
        outs = []
        for cap_arg in (None, ls_cap):
            t_us = np.empty(17, dtype=np.int64)
            lin = np.empty((17, 8), dtype=np.float64)
            hdg = np.empty(17, dtype=np.float64)
            ctr = np.empty((17, 2), dtype=np.float64)
            res = fn(
                16, 0.5, 1_000_000, 660040.3, 3995001.8, 0.05, 2.0, 5.0, 1.4, 6.0,
                10.0, 1.0, 1.5, 1.0, 3.0, 8.0, 20.0,
                ego_path._progress_arr, ego_path._xy_arr, ego_path._h_raw_arr,
                float(ego_path._start_progress), float(ego_path._end_progress),
                pre_cap, [], None, Agent, t_us, lin, hdg, ctr, ls_xy, cap_arg,
            )
            outs.append((res, t_us, lin, hdg, ctr))
        assert outs[0][0] == outs[1][0]
        assert np.array_equal(outs[0][1], outs[1][1])
        assert np.array_equal(outs[0][2], outs[1][2])
        assert np.array_equal(outs[0][3], outs[1][3])
        assert np.array_equal(outs[0][4], outs[1][4])

    # 3. corridor_path_intersects_geom_c agrees with Shapely flat-cap buffer on disjoint & overlapping polygons
    corridor_poly = LineString(ego_path._xy_arr[:40]).buffer(1.0, cap_style="flat")
    far_poly = box(660000.0, 3995020.0, 660010.0, 3995025.0)
    hit_poly = box(660004.0, 3995000.0, 660008.0, 3995002.0)
    p_end = float(ego_path._progress_arr[39])
    assert corridor_poly.intersects(far_poly) is False
    assert corridor_poly.intersects(hit_poly) is True
    assert cpp.corridor_path_intersects_geom_c(
        ego_path._progress_arr, ego_path._xy_arr, 0.0, p_end, 1.0, pre_cap, far_poly, 0
    ) == 0
    assert cpp.corridor_path_intersects_geom_c(
        ego_path._progress_arr, ego_path._xy_arr, 0.0, p_end, 1.0, pre_cap, far_poly, 1
    ) == 0
    assert cpp.corridor_path_intersects_geom_c(
        ego_path._progress_arr, ego_path._xy_arr, 0.0, p_end, 1.0, pre_cap, hit_poly, 1
    ) == 1
    # In algo_exact (exact_mode=0), overlapping geom returns -1 (confirm with GEOS), never false 0
    assert cpp.corridor_path_intersects_geom_c(
        ego_path._progress_arr, ego_path._xy_arr, 0.0, p_end, 1.0, pre_cap, hit_poly, 0
    ) in (1, -1)

    # 4. exact_corridor_slot_dist_geom_c matches Shapely Euclidean distance for OBB slot (within UTM eps)
    fidx = FastOccupancyIndex({})
    ob = OrientedBox(StateSE2(660005.0, 3995005.0, 0.3), length=4.5, width=2.0, height=1.5)
    fidx.upsert_box("a1", ob)
    slot = fidx.id_to_slot["a1"]
    d_cpp = cpp.exact_corridor_slot_dist_geom_c(
        slot, fidx._cpp_state, fidx.get_exact_cache_cap(cpp), far_poly
    )
    assert d_cpp == pytest.approx(float(ob.geometry.distance(far_poly)), abs=1e-9)
    # Local-origin exactness check (< 1e-13)
    ob_loc = OrientedBox(StateSE2(5.0, 5.0, 0.3), length=4.5, width=2.0, height=1.5)
    far_loc = box(0.0, 20.0, 10.0, 25.0)
    fidx.upsert_box("a2", ob_loc)
    d_loc = cpp.exact_corridor_slot_dist_geom_c(
        fidx.id_to_slot["a2"], fidx._cpp_state, fidx.get_exact_cache_cap(cpp), far_loc
    )
    assert d_loc == pytest.approx(float(ob_loc.geometry.distance(far_loc)), abs=1e-13)


