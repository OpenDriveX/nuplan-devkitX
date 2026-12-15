"""Fast-path parity & edge-case tests for collision/TTC, GEOS/RingXY/AlgoPolylineIndex, and IDMPlanner."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon

from nuplan._fast.config import math_mode
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.maps import fast_distance_to_nearest_map_object
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


# ---------------------------------------------------------------------------
# Major #1: NaN false positives & subnormal/overflow displacement underflow
# ---------------------------------------------------------------------------
def test_major1_collision_and_ttc_reject_nan_and_inf():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    nan = float("nan")
    inf = float("inf")
    steps = np.arange(0.2, 1.0, 0.2, dtype=np.float64)

    nan_agent = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(nan, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "t1", 1, "tk_nan"),
    )
    inf_agent = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(inf, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "t2", 2, "tk_inf"),
    )
    ok_agent = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "t3", 3, "tk_ok"),
    )

    # Track with NaN/Inf must NEVER report collision
    hits = cpp.find_new_collisions_algo_c(0.0, 0.0, 0.0, 2.0, 4.5, set(), [nan_agent, inf_agent])
    assert hits == []
    # Ego with NaN must NEVER report collision even against overlapping finite agent
    hits_ego_nan = cpp.find_new_collisions_algo_c(nan, 0.0, 0.0, 2.0, 4.5, set(), [ok_agent])
    assert hits_ego_nan == []

    # TTC with NaN track or NaN ego must return None (never 0.0 or spurious hit)
    ttc_nan_trk = cpp.compute_ttc_frame_algo_c(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.5, 2.0, 10.0, 0, 0.2, 1.0, steps, set(), [nan_agent, inf_agent], Agent
    )
    assert ttc_nan_trk is None
    ttc_nan_ego = cpp.compute_ttc_frame_algo_c(
        nan, 0.0, 0.0, nan, 0.0, 0.0, 4.5, 2.0, 10.0, 0, 0.2, 1.0, steps, set(), [ok_agent], Agent
    )
    assert ttc_nan_ego is None


def test_major1_ttc_subnormal_ahead_displacement_no_underflow():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    steps = np.arange(0.2, 1.0, 0.2, dtype=np.float64)
    # Obstacle dead ahead by 1e-200 m (rdx*rdx underflows to 0.0 in float64)
    obs = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(1e-200, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "t", 1, "tk_tiny"),
    )
    ttc = cpp.compute_ttc_frame_algo_c(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.5, 2.0, 10.0, 0, 0.2, 1.0, steps, set(), [obs], Agent
    )
    assert ttc == pytest.approx(0.2, abs=1e-15)


# ---------------------------------------------------------------------------
# Major #2: GeosLayerIndex underflow skip & stable row-index tie-breaking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_extra", [0, 300])
def test_major2_geos_layer_nearest_underflow_and_tie_breaking(n_extra):
    # Case A: query point 1e-200 m outside polygon 0's AABB, polygon 1 at 10 m
    rows = [
        {"fid": "near_tiny", "geometry": Polygon([(1e-200, -1.0), (2.0, -1.0), (2.0, 1.0), (1e-200, 1.0)])},
        {"fid": "far_10m", "geometry": Polygon([(10.0, -1.0), (12.0, -1.0), (12.0, 1.0), (10.0, 1.0)])},
    ]
    for k in range(n_extra):
        rows.append(
            {
                "fid": f"pad_{k}",
                "geometry": Polygon([(100.0 + k * 5.0, -1.0), (102.0 + k * 5.0, -1.0), (102.0 + k * 5.0, 1.0), (100.0 + k * 5.0, 1.0)]),
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry").set_index("fid", drop=False)
    fid, dist = fast_distance_to_nearest_map_object(Point2D(0.0, 0.0), gdf)
    assert fid == "near_tiny"
    assert dist == pytest.approx(1e-200, rel=1e-12)

    # Case B: boundary touch (row 0, dist==0.0, contains==False) vs interior containment (row 1, dist==0.0, contains==True)
    rows_b = [
        {"fid": "row0_boundary", "geometry": Polygon([(-2.0, -1.0), (0.0, -1.0), (0.0, 1.0), (-2.0, 1.0)])},
        {"fid": "row1_interior", "geometry": Polygon([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])},
    ]
    for k in range(n_extra):
        rows_b.append(
            {
                "fid": f"pad_{k}",
                "geometry": Polygon([(100.0 + k * 5.0, -1.0), (102.0 + k * 5.0, -1.0), (102.0 + k * 5.0, 1.0), (100.0 + k * 5.0, 1.0)]),
            }
        )
    gdf_b = gpd.GeoDataFrame(rows_b, geometry="geometry").set_index("fid", drop=False)
    fid_b, dist_b = fast_distance_to_nearest_map_object(Point2D(0.0, 0.0), gdf_b)
    assert fid_b == "row0_boundary"
    assert dist_b == 0.0

    # Case C: equidistant polygons (row 0 at x=-5..-3 and row 1 at x=3..5; both distance == 3.0 from origin)
    rows_c = [
        {"fid": "row0_left", "geometry": Polygon([(-5.0, -1.0), (-3.0, -1.0), (-3.0, 1.0), (-5.0, 1.0)])},
        {"fid": "row1_right", "geometry": Polygon([(3.0, -1.0), (5.0, -1.0), (5.0, 1.0), (3.0, 1.0)])},
    ]
    for k in range(n_extra):
        rows_c.append(
            {
                "fid": f"pad_{k}",
                "geometry": Polygon([(100.0 + k * 5.0, -1.0), (102.0 + k * 5.0, -1.0), (102.0 + k * 5.0, 1.0), (100.0 + k * 5.0, 1.0)]),
            }
        )
    gdf_c = gpd.GeoDataFrame(rows_c, geometry="geometry").set_index("fid", drop=False)
    fid_c, dist_c = fast_distance_to_nearest_map_object(Point2D(0.0, 0.0), gdf_c)
    assert fid_c == "row0_left"
    assert dist_c == pytest.approx(3.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Round 7 Verifier regressions:
#   - Major #1: IDMPlanner C++ fast path projects onto full N-point _ego_path_linestring
#     (matching upstream & NUPLAN_FAST_CPP=0 when create_path_from_se2 drops final waypoint)
#   - Major #2: IDMPlanner C++ multi-step corridor envelope p_min_est accounts for ego_v0 < 0
# ---------------------------------------------------------------------------
def _make_initialized_idm_planner(
    discrete_path: list[StateSE2],
    samples: int = 16,
    dt: float = 0.5,
    rad: float = 50.0,
):
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    planner = IDMPlanner(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=2.0,
        planned_trajectory_samples=samples,
        planned_trajectory_sample_interval=dt,
        occupancy_map_radius=rad,
    )
    planner._ego_path = create_path_from_se2(discrete_path)
    planner._ego_path_linestring = path_to_linestring(discrete_path)
    planner._map_api = object()
    planner._initialized = True
    planner._candidate_lane_edge_ids = []
    planner._candidate_lane_edge_ids_set = set()
    return planner


def test_r7_major1_idm_planner_route_end_full_linestring_projection(monkeypatch):
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput

    vp = get_pacifica_parameters()
    # 5-point route: create_path_from_se2 drops the 5th point (x=20), leaving _ego_path ending at x=15,
    # while _ego_path_linestring spans the full [0, 20]. Ego at x=19.5, vx=-1.0 exposes the difference.
    route = [StateSE2(float(x), 0.0, 0.0) for x in (0, 5, 10, 15, 20)]
    ego = EgoState.build_from_center(
        StateSE2(19.5, 0.0, 0.0),
        StateVector2D(-1.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(0),
        vp,
    )
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects([]))])
    pin = PlannerInput(SimulationIteration(TimePoint(0), 0), buf, [])

    def _run(fast: str, cpp: str, mode: str) -> list[tuple[float, float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", fast)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp)
        with math_mode(mode):
            planner = _make_initialized_idm_planner(route, samples=8, dt=0.5, rad=50.0)
            traj = planner.compute_planner_trajectory(pin)
            return [
                (
                    float(st.center.x),
                    float(st.center.y),
                    float(st.center.heading),
                    float(st.dynamic_car_state.center_velocity_2d.x),
                )
                for st in traj.get_sampled_trajectory()
            ]

    ref_f0 = _run("0", "0", "algo_exact")
    got_py = _run("1", "0", "algo_exact")
    got_cpp = _run("1", "1", "algo_exact")

    assert len(got_cpp) == len(ref_f0) == len(got_py)
    for idx, (r0, rp, rc) in enumerate(zip(ref_f0, got_py, got_cpp)):
        for comp in range(4):
            assert abs(rc[comp] - r0[comp]) == 0.0, f"step {idx} comp {comp}: cpp={rc} vs ref_f0={r0}"
            assert abs(rc[comp] - rp[comp]) == 0.0, f"step {idx} comp {comp}: cpp={rc} vs py={rp}"

    # Verify math_exact C++ vs Python also share the exact same full-linestring projection
    exact_py = _run("1", "0", "math_exact")
    exact_cpp = _run("1", "1", "math_exact")
    for idx, (ep, ec) in enumerate(zip(exact_py, exact_cpp)):
        for comp in range(4):
            assert abs(ec[comp] - ep[comp]) < 1e-12, f"math_exact step {idx} comp {comp}: cpp={ec} vs py={ep}"


def test_r7_major2_idm_planner_reverse_initial_vel_rear_obstacle(monkeypatch):
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput

    vp = get_pacifica_parameters()
    route = [StateSE2(float(x), 0.0, 0.0) for x in (0, 5, 10, 15, 20, 25, 30)]
    ego = EgoState.build_from_center(
        StateSE2(12.0, 0.0, 0.0),
        StateVector2D(-8.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(0),
        vp,
    )
    rear_obs = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(6.0, 0.0, 0.0), length=4.5, width=2.0, height=1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "rear_obs", 1, "rear_obs"),
    )
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects([rear_obs]))])
    pin = PlannerInput(SimulationIteration(TimePoint(0), 0), buf, [])

    def _run(fast: str, cpp: str) -> list[tuple[float, float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", fast)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp)
        with math_mode("algo_exact"):
            planner = _make_initialized_idm_planner(route, samples=8, dt=0.5, rad=50.0)
            traj = planner.compute_planner_trajectory(pin)
            return [
                (
                    float(st.center.x),
                    float(st.center.y),
                    float(st.center.heading),
                    float(st.dynamic_car_state.center_velocity_2d.x),
                )
                for st in traj.get_sampled_trajectory()
            ]

    ref_f0 = _run("0", "0")
    got_py = _run("1", "0")
    got_cpp = _run("1", "1")

    assert len(got_cpp) == len(ref_f0) == len(got_py)
    for idx, (r0, rp, rc) in enumerate(zip(ref_f0, got_py, got_cpp)):
        for comp in range(4):
            assert abs(rc[comp] - r0[comp]) == 0.0, f"step {idx} comp {comp}: cpp={rc} vs ref_f0={r0}"
            assert abs(rc[comp] - rp[comp]) == 0.0, f"step {idx} comp {comp}: cpp={rc} vs py={rp}"


# ---------------------------------------------------------------------------
# Round 8 Verifier regressions:
#   - Major #1: IDMPlanner C++ pre-filter envelope covers trim_path start/end segment fallbacks
#   - Minor #1: InterpolatedPath / InterpolatedTrajectory constructed under NUPLAN_FAST=0
#     lazily upgrade when queried under NUPLAN_FAST=1 (and fall back cleanly when NUPLAN_FAST=0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case_name,ego_x,ego_vx,obs_x,tv,ht,amax,samples,dt",
    [
        ("forward_to_end", 19.0, 3.0, 11.0, 10.0, 1.5, 1.0, 16, 0.5),
        ("overshot_end_reverse", 24.0, -10.0, 11.0, 10.0, 1.5, 1.0, 16, 0.5),
        ("start_boundary_fallback", 0.1, -1.0, 9.5, 0.2, 0.5, 0.5, 3, 0.5),
    ],
)
def test_r8_major1_idm_planner_trim_path_end_and_start_fallback(
    monkeypatch, case_name, ego_x, ego_vx, obs_x, tv, ht, amax, samples, dt
):
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    vp = get_pacifica_parameters()
    # 4-point route: create_path_from_se2 gives [0, 10, 20] (pn=3), _ego_path_linestring gives [0, 10, 20, 30]
    route = [StateSE2(float(x), 0.0, 0.0) for x in (0, 10, 20, 30)]
    ego = EgoState.build_from_center(
        StateSE2(ego_x, 0.0, 0.0),
        StateVector2D(ego_vx, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(0),
        vp,
    )
    obs = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(obs_x, 0.0, 0.0), length=4.5, width=2.0, height=1.5),
        StateVector2D(0.0, 0.0),
        SceneObjectMetadata(0, "obs_trim", 1, "obs_trim"),
    )
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects([obs]))])
    pin = PlannerInput(SimulationIteration(TimePoint(0), 0), buf, [])

    def _run(fast: str, cpp: str, mode: str) -> list[tuple[float, float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", fast)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp)
        with math_mode(mode):
            planner = IDMPlanner(
                target_velocity=tv,
                min_gap_to_lead_agent=1.0,
                headway_time=ht,
                accel_max=amax,
                decel_max=2.0,
                planned_trajectory_samples=samples,
                planned_trajectory_sample_interval=dt,
                occupancy_map_radius=50.0,
            )
            planner._ego_path = create_path_from_se2(route)
            planner._ego_path_linestring = path_to_linestring(route)
            planner._map_api = object()
            planner._initialized = True
            planner._candidate_lane_edge_ids = []
            planner._candidate_lane_edge_ids_set = set()
            traj = planner.compute_planner_trajectory(pin)
            return [
                (
                    float(st.center.x),
                    float(st.center.y),
                    float(st.center.heading),
                    float(st.dynamic_car_state.center_velocity_2d.x),
                )
                for st in traj.get_sampled_trajectory()
            ]

    ref_f0 = _run("0", "0", "algo_exact")
    got_py = _run("1", "0", "algo_exact")
    got_cpp = _run("1", "1", "algo_exact")

    assert len(got_cpp) == len(ref_f0) == len(got_py)
    for idx, (r0, rp, rc) in enumerate(zip(ref_f0, got_py, got_cpp)):
        for comp in range(4):
            assert abs(rc[comp] - r0[comp]) < 1e-12, f"{case_name} step {idx} comp {comp}: cpp={rc} vs ref_f0={r0}"
            assert abs(rc[comp] - rp[comp]) < 1e-12, f"{case_name} step {idx} comp {comp}: cpp={rc} vs py={rp}"

    exact_py = _run("1", "0", "math_exact")
    exact_cpp = _run("1", "1", "math_exact")
    for idx, (ep, ec) in enumerate(zip(exact_py, exact_cpp)):
        for comp in range(4):
            assert abs(ec[comp] - ep[comp]) < 1e-12, f"{case_name} math_exact step {idx} comp {comp}: cpp={ec} vs py={ep}"


def test_r8_minor1_lazy_fast_init_path_and_trajectory_utm(monkeypatch):
    from nuplan.common.actor_state.state_representation import ProgressStateSE2
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    vp = get_pacifica_parameters()
    x0, y0 = 550000.0, 4180000.0
    p_states = [
        ProgressStateSE2(progress=0.0, x=x0, y=y0, heading=0.1),
        ProgressStateSE2(progress=1.0, x=x0 + 1.0 / 3.0, y=y0 + 1.0 / 7.0, heading=0.2),
        ProgressStateSE2(progress=2.0, x=x0 + 2.0 / 3.0, y=y0 + 2.0 / 7.0, heading=0.3),
    ]
    t_states = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x0 + i * (1.0 / 3.0), y0 + i * (1.0 / 7.0), 0.1 + 0.05 * i),
            rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(i * 100_000),
            vehicle_parameters=vp,
        )
        for i in range(6)
    ]

    # 1. Construct under NUPLAN_FAST=0
    monkeypatch.setenv("NUPLAN_FAST", "0")
    path_f0 = InterpolatedPath(p_states)
    traj_f0 = InterpolatedTrajectory(t_states)
    assert path_f0._fast_enabled is False
    assert traj_f0._fast_ego_enabled is False

    # Baseline NUPLAN_FAST=0 values before upgrading
    p_ref_f0 = path_f0.get_state_at_progress(0.37)
    t_ref_f0 = traj_f0.get_state_at_time(TimePoint(137_000))

    # 2. Switch into NUPLAN_FAST=1 + math_exact and compare vs natively constructed instances
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    with math_mode("math_exact"):
        path_native = InterpolatedPath(p_states)
        traj_native = InterpolatedTrajectory(t_states)

        p_up = path_f0.get_state_at_progress(0.37)
        p_nat = path_native.get_state_at_progress(0.37)
        assert path_f0._fast_enabled is True
        assert p_up.x == p_nat.x and p_up.y == p_nat.y and p_up.heading == p_nat.heading

        ps_up = path_f0.get_state_at_progresses([0.37, 1.63])
        ps_nat = path_native.get_state_at_progresses([0.37, 1.63])
        for a, b in zip(ps_up, ps_nat):
            assert a.x == b.x and a.y == b.y and a.heading == b.heading

        t_up = traj_f0.get_state_at_time(TimePoint(137_000))
        t_nat = traj_native.get_state_at_time(TimePoint(137_000))
        assert traj_f0._fast_ego_enabled is True
        assert t_up.rear_axle.x == t_nat.rear_axle.x
        assert t_up.rear_axle.y == t_nat.rear_axle.y
        assert t_up.rear_axle.heading == t_nat.rear_axle.heading

        ts_up = traj_f0.get_state_at_times([TimePoint(137_000), TimePoint(363_000)])
        ts_nat = traj_native.get_state_at_times([TimePoint(137_000), TimePoint(363_000)])
        for a, b in zip(ts_up, ts_nat):
            assert a.rear_axle.x == b.rear_axle.x
            assert a.rear_axle.y == b.rear_axle.y
            assert a.rear_axle.heading == b.rear_axle.heading

        # Also test direct LQRTracker.track_trajectory() on a fresh FAST=0 trajectory
        monkeypatch.setenv("NUPLAN_FAST", "0")
        traj_lqr_f0 = InterpolatedTrajectory(t_states)
        assert traj_lqr_f0._fast_ego_enabled is False
        monkeypatch.setenv("NUPLAN_FAST", "1")
        tracker = LQRTracker(
            q_longitudinal=[10.0],
            r_longitudinal=[1.0],
            q_lateral=[1.0, 10.0, 0.0],
            r_lateral=[1.0],
            discretization_time=0.1,
            tracking_horizon=4,
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
            stopping_proportional_gain=0.5,
            stopping_velocity=0.2,
        )
        it0 = SimulationIteration(TimePoint(0), 0)
        cmd_up = tracker.track_trajectory(it0, it0, t_states[0], traj_lqr_f0)
        cmd_nat = tracker.track_trajectory(it0, it0, t_states[0], traj_native)
        assert traj_lqr_f0._fast_ego_enabled is True
        assert float(cmd_up.tire_steering_rate) == float(cmd_nat.tire_steering_rate)
        assert float(cmd_up.rear_axle_acceleration_2d.x) == float(cmd_nat.rear_axle_acceleration_2d.x)

    # 3. Switch back to NUPLAN_FAST=0 and verify clean fallback to SciPy path
    monkeypatch.setenv("NUPLAN_FAST", "0")
    p_back = path_f0.get_state_at_progress(0.37)
    t_back = traj_f0.get_state_at_time(TimePoint(137_000))
    assert p_back.x == p_ref_f0.x and p_back.y == p_ref_f0.y and p_back.heading == p_ref_f0.heading
    assert t_back.rear_axle.x == t_ref_f0.rear_axle.x
    assert t_back.rear_axle.y == t_ref_f0.rear_axle.y
    assert t_back.rear_axle.heading == t_ref_f0.rear_axle.heading


def test_round4_ring_block_aabb_high_vertex_polygon_parity(monkeypatch):
    """High-vertex (>500 vertices) UTM polygons with holes must match Shapely intersects/distance."""
    from shapely.geometry import LineString, Polygon

    from nuplan._fast.config import math_mode
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    x0, y0 = 664000.0, 3997000.0
    # 520-vertex curved polygon with a 48-vertex hole (triggers RingXY block-AABB hierarchy)
    n_ext = 520
    ext_pts = [
        (x0 + 30.0 + 18.0 * math.cos(2.0 * math.pi * k / n_ext), y0 + 12.0 * math.sin(2.0 * math.pi * k / n_ext))
        for k in range(n_ext)
    ]
    n_hole = 48
    hole_pts = [
        (x0 + 30.0 + 4.0 * math.cos(-2.0 * math.pi * k / n_hole), y0 + 4.0 * math.sin(-2.0 * math.pi * k / n_hole))
        for k in range(n_hole)
    ]
    dense_poly = Polygon(ext_pts, [hole_pts])

    # Corridor paths: (a) near-miss (disjoint but AABB overlapping), (b) grazing intersection, (c) hole-only, (d) crossing
    corridors = [
        LineString([(x0 + 5.0 + 0.5 * i, y0 + 13.5) for i in range(100)]).buffer(1.0, cap_style=2),
        LineString([(x0 + 5.0 + 0.5 * i, y0 + 11.8) for i in range(100)]).buffer(1.0, cap_style=2),
        LineString([(x0 + 29.0 + 0.05 * i, y0) for i in range(40)]).buffer(0.5, cap_style=2),
        LineString([(x0 + 5.0 + 0.5 * i, y0 + 0.0) for i in range(100)]).buffer(1.0, cap_style=2),
    ]
    ego_box = LineString([(x0, y0), (x0 + 4.5, y0)]).buffer(1.0, cap_style=2)

    for corr in corridors:
        monkeypatch.setenv("NUPLAN_FAST", "0")
        occ0 = STRTreeOccupancyMap({"ego": ego_box, "red_dense": dense_poly})
        hit0 = occ0.intersects(corr).contains("red_dense")
        nid0, _, d0 = occ0.get_nearest_entry_to("ego")

        for mode_name in ("algo_exact", "math_exact"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            with math_mode(mode_name):
                occ1 = STRTreeOccupancyMap({"ego": ego_box, "red_dense": dense_poly})
                hit1 = occ1.intersects(corr).contains("red_dense")
                nid1, _, d1 = occ1.get_nearest_entry_to("ego")
                assert hit1 == hit0
                assert nid1 == nid0
                assert abs(d1 - d0) < 1e-9

    # Direct ExactCorridor / geomset_intersects_slice_view + idm_planner_plan_*_c check with 520-vertex red polygon
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.agent import Agent

    cpp = get_fast_sim_cpp()
    assert cpp is not None
    prog = np.linspace(0.0, 80.0, 321, dtype=np.float64)
    for y_off, expect_brake in ((14.0, False), (0.0, True)):
        xy = np.ascontiguousarray(np.column_stack([x0 + prog, np.full_like(prog, y0 + y_off)]), dtype=np.float64)
        h_arr = np.zeros_like(prog)
        pre_cap = cpp.build_precomputed_path_segments_c(xy, 1.0)
        for fn_name in ("idm_planner_plan_algo_c", "idm_planner_plan_exact_c"):
            fn = getattr(cpp, fn_name)
            t_us = np.empty(17, dtype=np.int64)
            lin = np.empty((17, 8), dtype=np.float64)
            hdg = np.empty(17, dtype=np.float64)
            ctr = np.empty((17, 2), dtype=np.float64)
            fn(
                16, 0.5, 0, x0, y0 + y_off, 0.0, 2.0, 4.5, 1.4, 8.0,
                10.0, 1.0, 1.5, 1.0, 3.0, 8.0, 40.0,
                prog, xy, h_arr, 0.0, 80.0, pre_cap, [], [("red_light_dense", dense_poly)],
                Agent, t_us, lin, hdg, ctr, xy,
            )
            lin_free = np.empty((17, 8), dtype=np.float64)
            fn(
                16, 0.5, 0, x0, y0 + y_off, 0.0, 2.0, 4.5, 1.4, 8.0,
                10.0, 1.0, 1.5, 1.0, 3.0, 8.0, 40.0,
                prog, xy, h_arr, 0.0, 80.0, pre_cap, [], None,
                Agent, t_us, lin_free, hdg, ctr, xy,
            )
            final_v = float(lin[-1, 3])
            free_v = float(lin_free[-1, 3])
            if expect_brake:
                assert final_v < 2.0
            else:
                assert final_v == free_v


# ---------------------------------------------------------------------------
# Round 4 Verifier regression: AlgoPolylineIndex finite guard & coordinate-scaled pruning
# ---------------------------------------------------------------------------
def test_r4_algo_polyline_index_nonfinite_and_scaled_pruning():
    from shapely.geometry import LineString, Point

    from nuplan._fast.exact_math import (
        algo_polyline_index_project,
        build_algo_polyline_index,
        build_exact_polyline_index,
        exact_polyline_index_project,
    )
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    # 1. NaN / Inf vertex guards (first, middle, last vertices) must never corrupt finite segment projection
    pts_mid_nan = np.array([[0.0, 0.0], [10.0, 0.0], [math.nan, 0.0], [20.0, 0.0], [30.0, 0.0]], dtype=np.float64)
    cap_mid_nan = build_algo_polyline_index(pts_mid_nan)
    ecap_mid_nan = build_exact_polyline_index(pts_mid_nan)
    # Query closest to valid finite prefix segment 0 -> exact arc length 4.0 (matches ExactPolylineIndex)
    assert algo_polyline_index_project(cap_mid_nan, 4.0, 1.0) == pytest.approx(4.0, abs=1e-12)
    assert algo_polyline_index_project(cap_mid_nan, 4.0, 1.0) == pytest.approx(
        exact_polyline_index_project(ecap_mid_nan, 4.0, 1.0), abs=1e-12
    )

    pts_mid_inf = np.array([[0.0, 0.0], [10.0, 0.0], [math.inf, 0.0], [20.0, 0.0]], dtype=np.float64)
    cap_mid_inf = build_algo_polyline_index(pts_mid_inf)
    ecap_mid_inf = build_exact_polyline_index(pts_mid_inf)
    assert algo_polyline_index_project(cap_mid_inf, 6.5, 2.0) == pytest.approx(6.5, abs=1e-12)
    assert algo_polyline_index_project(cap_mid_inf, 6.5, 2.0) == pytest.approx(
        exact_polyline_index_project(ecap_mid_inf, 6.5, 2.0), abs=1e-12
    )

    # First vertex NaN: seed=0 must not poison subsequent finite segments
    pts_head_nan = np.array([[math.nan, 0.0], [0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    cap_head_nan = build_algo_polyline_index(pts_head_nan)
    # cum_s[1] is NaN because seg 0 has NaN length, matching ExactPolylineIndex behavior
    assert math.isnan(algo_polyline_index_project(cap_head_nan, 5.0, 1.0))

    # NaN query -> NaN; Inf query -> 0.0 (matches ExactPolylineIndex)
    pts_ok = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 5.0]], dtype=np.float64)
    cap_ok = build_algo_polyline_index(pts_ok)
    ecap_ok = build_exact_polyline_index(pts_ok)
    assert math.isnan(algo_polyline_index_project(cap_ok, math.nan, 0.0))
    assert algo_polyline_index_project(cap_ok, math.inf, 0.0) == exact_polyline_index_project(ecap_ok, math.inf, 0.0)

    # 2. Large coordinate scales (UTM 1e7, 1e8, 1e12) with warm-started near-tie segments
    for base in (1e7, 1e8, 1e12):
        # U-shape where segment 0 and segment 2 are equidistant from (base + 5, base + 5)
        u_pts = np.array(
            [[base, base], [base + 10.0, base], [base + 10.0, base + 10.0], [base, base + 10.0]],
            dtype=np.float64,
        )
        u_cap = build_algo_polyline_index(u_pts)
        u_ls = LineString(u_pts)
        # Warm-start last_hit_seg on segment 2
        s_warm = algo_polyline_index_project(u_cap, base + 5.0, base + 9.9)
        assert s_warm > 20.0
        # Query equidistant to segment 0 and segment 2: must NOT falsely prune segment 0; earlier segment wins tie
        s_tie = algo_polyline_index_project(u_cap, base + 5.0, base + 5.0)
        assert s_tie == pytest.approx(float(u_ls.project(Point(base + 5.0, base + 5.0))), rel=1e-12, abs=1e-9)
        assert s_tie == pytest.approx(5.0, abs=1e-9)
        # Query slightly closer to segment 0 by 1e-3 (within unscaled ULP danger zone at 1e12)
        s_near0 = algo_polyline_index_project(u_cap, base + 5.0, base + 5.0 - 1e-3)
        assert s_near0 == pytest.approx(5.0, abs=1e-9)

    # 3. Extreme finite scales (1e200 and 1e-200) must not overflow/underflow
    pts_huge = np.array([[0.0, 0.0], [1e200, 0.0], [1e200, 1e200]], dtype=np.float64)
    cap_huge = build_algo_polyline_index(pts_huge)
    assert algo_polyline_index_project(cap_huge, 4e199, 1e199) == pytest.approx(4e199, rel=1e-12)

    pts_tiny = np.array([[0.0, 0.0], [1e-200, 0.0], [1e-200, 1e-200]], dtype=np.float64)
    cap_tiny = build_algo_polyline_index(pts_tiny)
    assert algo_polyline_index_project(cap_tiny, 4e-201, 1e-201) == pytest.approx(4e-201, rel=1e-12)

    # 4. Subnormal-square scale window (scale ~ 1e-160, l2 ~ 1e-318 > 0 subnormal):
    # must route to scale-safe frexp/ldexp path and avoid ~2.47e-6 mantissa loss.
    import flint

    flint.ctx.dps = 140
    for scale in (1e-305, 1e-200, 1e-160, 1e-155, 1e-150, 1e-141, 1e-140, 1e-139, 1e-50, 1.0, 1e6, 1e140, 1e305):
        pts_s = np.array(
            [[0.0, 0.0], [scale * 1.3, scale * 0.7], [scale * 2.1, scale * 1.9]],
            dtype=np.float64,
        )
        cap_s = build_algo_polyline_index(pts_s)
        qx, qy = scale * 0.85, scale * 0.62
        got_s = algo_polyline_index_project(cap_s, qx, qy)
        # 140-digit exact Arb reference
        aqx, aqy = flint.arb(qx), flint.arb(qy)
        cum = flint.arb(0)
        best_d2 = None
        best_ref = flint.arb(0)
        for i in range(len(pts_s) - 1):
            ax, ay = flint.arb(float(pts_s[i, 0])), flint.arb(float(pts_s[i, 1]))
            bx, by = flint.arb(float(pts_s[i + 1, 0])), flint.arb(float(pts_s[i + 1, 1]))
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            sl = l2.sqrt()
            t = ((aqx - ax) * dx + (aqy - ay) * dy) / l2
            if t < 0:
                t = flint.arb(0)
            elif t > 1:
                t = flint.arb(1)
            rx, ry = (aqx - ax) - t * dx, (aqy - ay) - t * dy
            d2 = rx * rx + ry * ry
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_ref = cum + t * sl
            cum += sl
        ref_f = float(best_ref)
        rel_err = abs(got_s - ref_f) / max(abs(ref_f), 1e-320)
        assert rel_err < 1e-13, f"scale={scale}: got={got_s!r} ref={ref_f!r} rel_err={rel_err:.3e}"


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_idm_agent_and_manager_guard_uninitialized_full_agent_state(monkeypatch, mode):
    """Cache-hit fast paths must never return None when _full_agent_state is still None."""
    from types import SimpleNamespace

    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    pts = [StateSE2(float(k) * 5.0, 0.0, 0.0) for k in range(10)]
    fake_lane = SimpleNamespace(
        id="lane_0",
        speed_limit_mps=15.0,
        baseline_path=SimpleNamespace(discrete_path=pts),
    )
    box = OrientedBox(StateSE2(10.0, 0.0, 0.0), 4.5, 2.0, 1.5)
    meta = SceneObjectMetadata(0, "tok_0", 1, "tk_uninit")
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(5.0, 0.0), 10.0, None)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode(mode):
        ag = IDMAgent(0, init, [fake_lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        occ = STRTreeOccupancyMap({"tk_uninit": ag.polygon})
        mgr = IDMAgentManager({"tk_uninit": ag}, occ, SimpleNamespace())

        # Direct IDMAgent._get_agent_at_progress() guard when _full_agent_state is None
        ag._requires_state_update = False
        ag._full_agent_state = None
        ag._fast_state_exact = mode == "math_exact"
        rebuilt = ag._get_agent_at_progress(ag._get_bounded_progress())
        assert rebuilt is not None
        assert rebuilt.track_token == "tk_uninit"
        assert ag._full_agent_state is rebuilt

        # IDMAgentManager.get_active_agents() fast-path guard when _full_agent_state is None
        ag._requires_state_update = False
        ag._full_agent_state = None
        ag._fast_state_exact = mode == "math_exact"
        det = mgr.get_active_agents(iteration=0, num_samples=0, sampling_time=0.0)
        objs = det.tracked_objects.tracked_objects
        assert len(objs) == 1
        assert objs[0] is not None
        assert objs[0].track_token == "tk_uninit"
        assert ag._full_agent_state is objs[0]

        # Materialized cache hit reuses _full_agent_state directly
        det_cached = mgr.get_active_agents(iteration=0, num_samples=0, sampling_time=0.0)
        assert det_cached.tracked_objects.tracked_objects[0] is ag._full_agent_state


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_idm_planner_and_interpolated_path_pickle_without_pycapsule_error(monkeypatch, mode):
    """SimulationLogCallback pickles planner + InterpolatedPath; transient C++ PyCapsule caches must be stripped."""
    import pickle

    from nuplan._fast.exact_math_geom import build_exact_polyline_index
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")

    vp = get_pacifica_parameters()
    route = [StateSE2(float(x), 0.0, 0.0) for x in (0, 5, 10, 15, 20, 25, 30)]
    ego = EgoState.build_from_center(
        StateSE2(5.0, 0.0, 0.0),
        StateVector2D(5.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(0),
        vp,
    )
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects([]))])
    pin = PlannerInput(SimulationIteration(TimePoint(0), 0), buf, [])

    with math_mode(mode):
        planner = _make_initialized_idm_planner(route, samples=8, dt=0.5, rad=50.0)
        _ = planner.compute_planner_trajectory(pin)
        # Ensure C++ PyCapsule caches are populated on both planner and InterpolatedPath
        cap = planner._get_ego_path_linestring_exact_index()
        assert cap is not None
        assert planner._ego_path is not None
        planner._ego_path._fast_exact_poly_cap = build_exact_polyline_index(planner._ego_path._get_xy_arr())  # type: ignore[attr-defined]

        # Must pickle and unpickle cleanly (used by SimulationLogCallback / nuBoard)
        blob = pickle.dumps(planner, protocol=pickle.HIGHEST_PROTOCOL)
        restored = pickle.loads(blob)
        assert getattr(restored, "_fast_ego_ls_exact_idx", None) is None
        assert getattr(restored._ego_path, "_fast_exact_poly_cap", None) is None
        assert getattr(restored._ego_path, "_fast_pre_segs_cap", None) is None
        # Restored planner must remain functional and lazily rebuild caches
        traj2 = restored.compute_planner_trajectory(pin)
        assert len(traj2.get_sampled_trajectory()) > 0


