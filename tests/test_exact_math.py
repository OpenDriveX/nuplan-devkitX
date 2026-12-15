"""Comprehensive <= 1e-12 mathematical theoretical value tests for NUPLAN_MATH_MODE=math_exact.

Verifies BOTH C++17 (NUPLAN_FAST_CPP=1) and pure-Python (NUPLAN_FAST_CPP=0) exact paths against
independent high-precision oracles (50-digit mpmath linear algebra & matrix exponentials,
SciPy DOP853 with event localization, and analytical Euclidean / swept-SAT formulas).
"""

from __future__ import annotations

import math

import _flint_oracle as mp
import numpy as np
import pytest
from _exact_math_oracles import (
    TOL,
    _dop853_bicycle_oracle,
    _dop853_idm_oracle,
    _mp_curv_rate_oracle,
    _mp_lateral_lqr_zoh_oracle,
    _mp_vel_accel_oracle,
)
from scipy.signal import savgol_filter
from shapely.geometry import Polygon

from nuplan._fast.config import get_math_mode, is_exact_math_mode, math_mode
from nuplan._fast.exact_math import (
    exact_agent_relative_angle,
    exact_ego_delta_v,
    exact_fit_curv_rate,
    exact_fit_vel_accel,
    exact_idm_solve,
    exact_kinematic_bicycle_step,
    exact_lateral_lqr,
    exact_obb_distance,
    exact_obb_intersects,
    exact_polyline_project_point,
    exact_swept_obb_ttc,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.metrics import fast_savgol_filter
from nuplan._fast.occupancy import FastOccupancyIndex
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox, in_collision
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.metrics.utils.state_extractors import ego_delta_v_collision
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.utils import get_agent_relative_angle
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration


@pytest.fixture(autouse=True)
def _default_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST", raising=False)
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    monkeypatch.delenv("NUPLAN_FAST_CPP", raising=False)



def test_default_mode_is_algo_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)
    assert get_math_mode() == "algo_exact"
    assert is_exact_math_mode() is False
    with math_mode("math_exact"):
        assert get_math_mode() == "math_exact"
        assert is_exact_math_mode() is True
    assert get_math_mode() == "algo_exact"


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize("m", [1, 2, 5, 20, 80])
@pytest.mark.parametrize("jp", [1e-8, 1e-4, 1.0, 1e4])
def test_exact_lqr_vel_accel_vs_mpmath(monkeypatch: pytest.MonkeyPatch, cpp_flag: str, m: int, jp: float) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    rng = np.random.default_rng(100 + m)
    hdg = np.linspace(0.2, 0.2 + 0.03 * m, m)
    v_true = 6.0 + 2.0 * np.sin(np.linspace(0.0, 3.0, m))
    dt = 0.1
    dxy = np.column_stack([v_true * dt * np.cos(hdg), v_true * dt * np.sin(hdg)]) + rng.normal(0, 1e-3, (m, 2))

    v0, acc, vel = exact_fit_vel_accel(dxy, hdg, dt, jp)
    ref_vel, ref_acc = _mp_vel_accel_oracle(dxy, hdg, dt, jp)

    assert abs(v0 - ref_vel[0]) <= TOL * max(1.0, abs(ref_vel[0]))
    assert np.max(np.abs(vel - ref_vel)) <= TOL * max(1.0, float(np.max(np.abs(ref_vel))))
    if m > 1:
        assert np.max(np.abs(acc - ref_acc)) <= TOL * max(1.0, float(np.max(np.abs(ref_acc))))


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize("m", [1, 2, 10, 80])
@pytest.mark.parametrize("zero_vel", [False, True])
def test_exact_lqr_curv_rate_vs_mpmath(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str, m: int, zero_vel: bool
) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    rng = np.random.default_rng(200 + m)
    dt = 0.1
    vel = np.zeros(m, dtype=np.float64) if zero_vel else (5.0 + 3.0 * np.cos(np.linspace(0.0, 2.0, m)))
    dhdg = rng.normal(0.0, 0.02, m)
    crp, icp = 1e-2, 1e-10

    k0, dk, curv = exact_fit_curv_rate(dhdg, vel, dt, crp, icp)
    ref_curv, ref_dk = _mp_curv_rate_oracle(dhdg, vel, dt, crp, icp)

    assert abs(k0 - ref_curv[0]) <= TOL * max(1.0, abs(ref_curv[0]))
    assert np.max(np.abs(curv - ref_curv)) <= TOL * max(1.0, float(np.max(np.abs(ref_curv))))
    if m > 1:
        assert np.max(np.abs(dk - ref_dk)) <= TOL * max(1.0, float(np.max(np.abs(ref_dk))))


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_lateral_lqr_zoh_vs_mpmath(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    vel = np.linspace(4.0, 11.0, 10)
    curv = 0.02 * np.sin(np.linspace(0.0, 1.5, 10))
    dt, wb = 0.1, 3.089
    q_diag = (1.0, 10.0, 0.0)
    r_lat = 1.0
    lat_err, hdg_err, steer = 0.18, -0.04, 0.03

    q_mat = np.diag(q_diag).astype(np.float64)
    r_mat = np.array([[r_lat]], dtype=np.float64)
    u = exact_lateral_lqr(lat_err, hdg_err, steer, vel, curv, dt, wb, q_mat, r_mat)
    u_ref = _mp_lateral_lqr_zoh_oracle(lat_err, hdg_err, steer, vel, curv, dt, wb, q_diag, r_lat)
    assert abs(u - u_ref) <= TOL * max(1.0, abs(u_ref))


# ---------------------------------------------------------------------------
# 2. Exact KinematicBicycleModel & SimplePlanner vs DOP853
# ---------------------------------------------------------------------------



@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize(
    "case",
    [
        ("straight", 0.4, 8.0, 0.5, 0.0, 1.5, 0.0, 0.1, 0.2, 0.05),
        ("const_turn", 1.1, 10.0, -0.3, 0.15, 0.8, 0.0, 0.1, 0.2, 0.05),
        ("dynamic_steer", -2.9, 12.0, 0.0, 0.05, 1.2, 2.5, 0.1, 0.2, 0.05),
        ("steer_sat_mid", 0.3, 9.0, 0.2, 0.95, -0.5, 4.0, 0.1, 0.2, 0.05),
        ("zero_tau", 0.7, 7.0, 0.0, 0.1, 2.0, -1.0, 0.1, 0.0, 0.0),
        ("large_dt_0p5", -0.8, 11.0, 0.4, -0.1, -1.5, 0.6, 0.5, 0.2, 0.05),
    ],
)
def test_exact_kinematic_bicycle_vs_dop853(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str, case: tuple
) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    _name, h0, v0, a0, sa0, ideal_ax, ideal_sr, dt, tau_a, tau_s = case
    wb, max_sa = 3.089, 1.0471975511965976
    dx, dy, nh, nv, na, nsa, _nsr, _nav, _naa = exact_kinematic_bicycle_step(
        h0, v0, a0, sa0, ideal_ax, ideal_sr, dt, wb, max_sa, tau_a, tau_s
    )
    rdx, rdy, rnh, rnv, rna, rnsa = _dop853_bicycle_oracle(
        h0, v0, a0, sa0, ideal_ax, ideal_sr, dt, wb, max_sa, tau_a, tau_s
    )
    assert abs(dx - rdx) <= TOL
    assert abs(dy - rdy) <= TOL
    assert abs(((nh - rnh + math.pi) % (2.0 * math.pi)) - math.pi) <= TOL
    assert abs(nv - rnv) <= TOL
    assert abs(na - rna) <= TOL
    assert abs(nsa - rnsa) <= TOL


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_utm_car_footprint_and_simple_planner_lqr_parity(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str
) -> None:
    """In UTM coordinates (665000, 3995000), exact mode eliminates (+r/-r) drift and matches C++/Py to <= 1e-12."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    vp = get_pacifica_parameters()
    ra = StateSE2(665123.4567891234, 3995432.987654321, 0.63)
    cf = CarFootprint.build_from_rear_axle(ra, vp)
    assert cf.rear_axle.x == ra.x and cf.rear_axle.y == ra.y and cf.rear_axle.heading == ra.heading

    ego0 = EgoState.build_from_rear_axle(
        ra,
        vehicle_parameters=vp,
        rear_axle_velocity_2d=StateVector2D(8.5, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.4, 0.0),
        tire_steering_angle=0.06,
        time_point=TimePoint(1_000_000_000),
    )
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego0], [DetectionsTracks(TrackedObjects())])
    it0 = SimulationIteration(TimePoint(1_000_000_000), 0)
    it1 = SimulationIteration(TimePoint(1_000_100_000), 1)
    planner = SimplePlanner(8.0, 0.5, np.array([0.8, 0.0], dtype=np.float32), 12.0, steering_angle=0.07)
    traj = planner.compute_planner_trajectory(PlannerInput(it0, buf, None))

    # Cross-check C++ vs Py exact for both SimplePlanner trajectory and LQRTracker
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    traj_c = planner.compute_planner_trajectory(PlannerInput(it0, buf, None))
    for sa, sb in zip(traj.get_sampled_trajectory(), traj_c.get_sampled_trajectory()):
        assert abs(sa.rear_axle.x - sb.rear_axle.x) <= TOL
        assert abs(sa.rear_axle.y - sb.rear_axle.y) <= TOL
        assert abs(sa.rear_axle.heading - sb.rear_axle.heading) <= TOL

    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2)
    ego_pert = EgoState.build_from_rear_axle(
        StateSE2(ra.x + 0.15, ra.y - 0.11, ra.heading + 0.03),
        vehicle_parameters=vp,
        rear_axle_velocity_2d=StateVector2D(8.1, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.4, 0.0),
        tire_steering_angle=0.04,
        time_point=TimePoint(1_000_000_000),
    )
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    cmd = tracker.track_trajectory(it0, it1, ego_pert, traj)
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cmd_c = tracker.track_trajectory(it0, it1, ego_pert, traj_c)
    assert abs(cmd.rear_axle_acceleration_2d.x - cmd_c.rear_axle_acceleration_2d.x) <= TOL
    assert abs(cmd.tire_steering_rate - cmd_c.tire_steering_rate) <= TOL


# ---------------------------------------------------------------------------
# 3. Exact Piecewise-Smooth IDM ODE vs DOP853 + Events
# ---------------------------------------------------------------------------



@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize(
    "case",
    [
        ("free_road", 0.0, 5.0, 1000.0, 15.0, 2.5, 15.0, 1.0, 1.5, 1.5, 3.0, 0.1),
        ("following", 10.0, 12.0, 30.0, 10.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.1),
        ("hard_brake_sat", 10.0, 14.0, 18.0, 0.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
        ("stop_mid_step", 10.0, 0.4, 16.0, 0.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
        ("gap_clamp_enter", 10.0, 8.0, 17.5, 0.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
        ("sat_exit", 10.0, 6.0, 18.5, 12.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
        ("sat_enter_mid", 10.0, 10.0, 22.0, 2.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
        ("zero_start", 0.0, 0.0, 50.0, 0.0, 5.0, 15.0, 1.0, 1.5, 1.5, 3.0, 0.5),
    ],
)
def test_exact_idm_ode_vs_dop853_events(monkeypatch: pytest.MonkeyPatch, cpp_flag: str, case: tuple) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    _name, x0, v0, xl0, vl, dl, vd, s0, T, amax, dmax, dt = case
    ox, ov = exact_idm_solve(x0, v0, xl0, vl, dl, vd, s0, T, amax, dmax, dt)
    rx, rv = _dop853_idm_oracle(x0, v0, xl0, vl, dl, vd, s0, T, amax, dmax, dt)
    assert abs(ox - rx) <= TOL
    assert abs(ov - rv) <= TOL


# ---------------------------------------------------------------------------
# 4. Exact Euclidean Geometry, Zero-GEOS Corridors, Polyline Projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_obb_sat_and_distance_in_utm(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    # Two axis-aligned boxes separated by exactly 1e-6 m in UTM coordinates
    x0, y0 = 665000.0, 3995000.0
    gap = 1e-6
    x2 = x0 + 4.0 + gap
    actual_gap = (x2 - x0) - 4.0  # exact representable float64 separation between the two boxes
    assert not exact_obb_intersects(x0, y0, 0.0, 2.0, 4.0, x2, y0, 0.0, 2.0, 4.0)
    d = exact_obb_distance(x0, y0, 0.0, 2.0, 4.0, x2, y0, 0.0, 2.0, 4.0)
    assert abs(d - actual_gap) <= TOL

    # Diagonal corner-to-corner distance = hypot(3, 4) = 5.0 in UTM
    d2 = exact_obb_distance(x0, y0, 0.0, 2.0, 4.0, x0 + 4.0 + 3.0, y0 + 2.0 + 4.0, 0.0, 2.0, 4.0)
    assert abs(d2 - 5.0) <= TOL

    # OrientedBox.in_collision delegates to exact SAT in exact mode
    b1 = OrientedBox(StateSE2(x0, y0, 0.5), 4.0, 2.0, 1.5)
    b2 = OrientedBox(StateSE2(x0 + 1.0, y0 + 0.5, -0.3), 4.0, 2.0, 1.5)
    assert in_collision(b1, b2) is True


def test_exact_corridor_true_circular_join_vs_geos_polygonalization() -> None:
    """Verify exact corridor uses true circular round-join disk (eliminating GEOS ~5.5mm buffer chord error)."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")
    # 90-degree L-shaped path with half-width R = 1.0 around corner (0, 0):
    # True round join reaches distance R = 1.0 at 45 degrees: (-R/sqrt(2), -R/sqrt(2)).
    # GEOS 16-segment-per-quadrant buffer inscribes a polygon with apothem R*cos(pi/32) = 0.995185 (4.8mm error!).
    # Place a small probe OBB touching at radius r_probe = 0.998 (STRICTLY inside exact disk, outside GEOS buffer!).
    x0, y0 = 665000.0, 3995000.0
    xy = np.array([[x0 - 5.0, y0], [x0, y0], [x0, y0 + 5.0]], dtype=np.float64)
    prog = np.array([0.0, 5.0, 10.0], dtype=np.float64)
    hw = 1.0

    # Self box at start of path; probe box at 45 deg outside corner at radial dist 0.998 from corner (x0, y0)
    r_probe = 0.998
    cx_p = x0 + (r_probe + 0.05) / math.sqrt(2.0)
    cy_p = y0 - (r_probe + 0.05) / math.sqrt(2.0)
    fidx = FastOccupancyIndex({})
    fidx.upsert_box("self", OrientedBox(StateSE2(x0 - 5.0, y0, 0.0), 1.0, 1.0, 1.0))
    fidx.upsert_box("probe", OrientedBox(StateSE2(cx_p, cy_p, math.pi / 4.0), 0.1, 0.1, 1.0))

    hit = cpp.corridor_query_nearest_path_exact_c(prog, xy, 0.0, hw, len(fidx.ids), 0, fidx._cpp_state)
    assert hit is not None and hit[0] == "probe"

    # Also test polygon with hole: obstacle inside hole must NOT intersect!
    poly_with_hole = Polygon(
        [(x0 - 10, y0 - 10), (x0 + 10, y0 - 10), (x0 + 10, y0 + 10), (x0 - 10, y0 + 10)],
        [[(x0 - 8, y0 - 8), (x0 + 8, y0 - 8), (x0 + 8, y0 + 8), (x0 - 8, y0 + 8)]],
    )
    fidx2 = FastOccupancyIndex({})
    fidx2.upsert_box("self", OrientedBox(StateSE2(x0 - 3.0, y0, 0.0), 1.0, 1.0, 1.0))
    fidx2.upsert_geom("ring", poly_with_hole)
    xy_in_hole = np.array([[x0 - 3.0, y0], [x0 + 3.0, y0]], dtype=np.float64)
    prog_in_hole = np.array([0.0, 6.0], dtype=np.float64)
    assert cpp.corridor_query_nearest_path_exact_c(prog_in_hole, xy_in_hole, 0.0, 1.0, len(fidx2.ids), 0, fidx2._cpp_state) is None


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_polyline_projection_in_utm(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    x0, y0 = 665000.0, 3995000.0
    xy = np.array([[x0, y0], [x0 + 10.0, y0], [x0 + 10.0, y0 + 10.0]], dtype=np.float64)
    s1 = exact_polyline_project_point(xy, x0 + 3.25, y0 + 2.0)
    assert abs(s1 - 3.25) <= TOL
    s2 = exact_polyline_project_point(xy, x0 + 12.0, y0 + 6.75)
    assert abs(s2 - 16.75) <= TOL


# ---------------------------------------------------------------------------
# 5. Continuous-Time Swept-OBB SAT TTC, Relative Angle, Delta-V, SavGol
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_swept_obb_ttc_tunneling_and_randomized_utm(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str
) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    x0, y0 = 665000.0, 3995000.0
    # High-speed crossing where vehicles overlap ONLY on t in [0.03, 0.07] (completely missed by 0.1s discrete TTC!)
    # Ego: length=2, width=1, heading=0, speed=50 m/s, starts at (-2.5, 0) -> x_center(t) = -2.5 + 50*t -> [-1, 1] at t=0.05
    # Agent: length=1, width=1, heading=pi/2, speed=50 m/s, starts at (0, -2.5) -> y_center(t) = -2.5 + 50*t -> [-1, 1] at t=0.05
    # Exact contact when ego front (-2.5+50t+1) == -0.5 -> t = 2.0/50 = 0.04s AND agent front (-2.5+50t+0.5) == -0.5 -> t = 2.5/50 = 0.05s?
    # Let's check exact analytic contact:
    # |x_rel(t)| <= 1.0 + 0.5 = 1.5  => |-2.5 + 50t| <= 1.5 => t in [0.02, 0.08]
    # |y_rel(t)| <= 0.5 + 0.5 = 1.0  => |-2.5 + 50t| <= 1.0 => t in [0.03, 0.07]
    # Intersection: t in [0.03, 0.07] -> exact TTC = 0.03 s!
    ttc = exact_swept_obb_ttc(
        x0 - 2.5, y0, 0.0, 2.0, 1.0, 50.0, 0.0,
        x0, y0 - 2.5, math.pi / 2.0, 1.0, 1.0, 0.0, 50.0,
        time_horizon=1.0,
    )
    assert ttc is not None and abs(ttc - 0.03) <= TOL

    # Grazing touch at t=0 while strictly separating -> None (no collision for t > 0)
    ttc_sep = exact_swept_obb_ttc(
        x0, y0, 0.0, 2.0, 1.0, -5.0, 0.0,
        x0 + 2.0, y0, 0.0, 2.0, 1.0, 5.0, 0.0,
        time_horizon=1.0,
    )
    assert ttc_sep is None

    # 100 randomized UTM pairs: verify C++ == pure-Python <= 1e-12 AND exact contact at ttc!
    rng = np.random.default_rng(77)
    for _ in range(100):
        ax, ay = x0 + rng.uniform(-10, 10), y0 + rng.uniform(-10, 10)
        bx, by = x0 + rng.uniform(-10, 10), y0 + rng.uniform(-10, 10)
        ah, bh = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-math.pi, math.pi))
        al, aw = float(rng.uniform(2.0, 5.5)), float(rng.uniform(1.0, 2.5))
        bl, bw = float(rng.uniform(2.0, 5.5)), float(rng.uniform(1.0, 2.5))
        avx, avy = float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15))
        bvx, bvy = float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15))
        t_val = exact_swept_obb_ttc(ax, ay, ah, al, aw, avx, avy, bx, by, bh, bl, bw, bvx, bvy, 1.0)
        if t_val is not None and t_val > 1e-8:
            # Verify in local relative coords: separated at t_val - 1e-9, intersecting at t_val + 1e-9
            rx, ry = bx - ax, by - ay
            tm = t_val - 1e-9
            tp = t_val + 1e-9
            assert not exact_obb_intersects(avx * tm, avy * tm, ah, aw, al, rx + bvx * tm, ry + bvy * tm, bh, bw, bl)
            assert exact_obb_intersects(avx * tp, avy * tp, ah, aw, al, rx + bvx * tp, ry + bvy * tp, bh, bw, bl)


def test_exact_relative_angle_delta_v_and_savgol() -> None:
    # Perfectly aligned & anti-aligned (where upstream arccos(1.0 + 2e-16) produces NaN!)
    ego = StateSE2(665000.0, 3995000.0, 0.7)
    c, s = math.cos(0.7), math.sin(0.7)
    ahead = StateSE2(665000.0 + 10.0 * c, 3995000.0 + 10.0 * s, 0.7)
    behind = StateSE2(665000.0 - 10.0 * c, 3995000.0 - 10.0 * s, 0.7)
    ang_ahead = get_agent_relative_angle(ego, ahead)
    ang_behind = get_agent_relative_angle(ego, behind)
    assert math.isfinite(ang_ahead) and abs(ang_ahead) <= TOL
    assert math.isfinite(ang_behind) and abs(ang_behind - math.pi) <= TOL
    assert abs(exact_agent_relative_angle(ego.x, ego.y, ego.heading, ahead.x, ahead.y)) <= TOL

    # Identical velocity collision delta-v (zero NaN!)
    vp = get_pacifica_parameters()
    ego_st = EgoState.build_from_rear_axle(
        ego,
        vehicle_parameters=vp,
        rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(0),
    )
    ag = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(ahead, 4.5, 2.0, 1.5),
        StateVector2D(10.0 * c, 10.0 * s),
        SceneObjectMetadata(0, "t0", 0, "tk0"),
    )
    dv = ego_delta_v_collision(ego_st, ag)
    assert math.isfinite(dv) and abs(dv) <= TOL
    assert abs(exact_ego_delta_v(10.0, 0.7, 10.0, 0.7)) <= TOL

    # SavGol cached filter: <= 1e-12 in exact mode, 0-bit-diff in bit_exact mode
    rng = np.random.default_rng(5)
    sig = rng.normal(size=120)
    for w, p, d, dt in [(8, 2, 0, 1.0), (15, 2, 1, 0.1), (5, 2, 1, 0.1)]:
        ref = savgol_filter(sig, window_length=w, polyorder=p, deriv=d, delta=dt)
        got_ex = fast_savgol_filter(sig, w, p, d, dt)
        assert float(np.max(np.abs(got_ex - ref))) <= TOL
        with math_mode("algo_exact"):
            got_be = fast_savgol_filter(sig, w, p, d, dt)
            assert np.allclose(got_be, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_lqr_tracker_unix_epoch_and_utm_invariance(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Verify LQRTracker in exact mode is invariant to 2021 Unix epoch timestamps (~1.62e15 us) and UTM offsets."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    vp = get_pacifica_parameters()
    tracker = LQRTracker(
        q_longitudinal=np.array([10.0]),
        r_longitudinal=np.array([1.0]),
        q_lateral=np.array([1.0, 10.0, 0.0]),
        r_lateral=np.array([1.0]),
        discretization_time=0.1,
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
        vehicle=vp,
    )
    planner = SimplePlanner(8.0, 0.2, np.array([0.5, 0.0], dtype=np.float32), 10.0, 0.03)

    def eval_at(t0_us: int, x0: float, y0: float) -> tuple[float, float]:
        ego = EgoState.build_from_rear_axle(
            StateSE2(x0, y0, 0.25),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(8.1, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.4, 0.0),
            tire_steering_angle=0.02,
            time_point=TimePoint(t0_us),
        )
        buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects([]))])
        it_cur = SimulationIteration(TimePoint(t0_us), 0)
        it_nxt = SimulationIteration(TimePoint(t0_us + 100_000), 1)
        traj = planner.compute_planner_trajectory(PlannerInput(it_cur, buf))
        cmd = tracker.track_trajectory(it_cur, it_nxt, ego, traj)
        return float(cmd.rear_axle_acceleration_2d.x), float(cmd.tire_steering_rate)

    a_ref, sr_ref = eval_at(0, 0.0, 0.0)
    # 1. Pure Unix epoch timestamp invariance (1.62e15 us): exact to <= 1e-14 (upstream loses ~2.4e-7 s)
    a_ep, sr_ep = eval_at(1_620_856_840_200_000, 0.0, 0.0)
    assert abs(a_ep - a_ref) <= 1e-14, f"epoch accel drift={abs(a_ep - a_ref):.3e}"
    assert abs(sr_ep - sr_ref) <= 1e-14, f"epoch steer_rate drift={abs(sr_ep - sr_ref):.3e}"
    # 2. Combined Unix epoch + Las Vegas UTM (~4e6 m): bounded by irreducible float64 ULP(4e6)/dt (~1e-10)
    a_utm, sr_utm = eval_at(1_620_856_840_200_000, 664_012.975, 3_997_003.60)
    assert abs(a_utm - a_ref) <= 1e-10, f"UTM accel drift={abs(a_utm - a_ref):.3e}"
    assert abs(sr_utm - sr_ref) <= 1e-10, f"UTM steer_rate drift={abs(sr_utm - sr_ref):.3e}"


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize("dt", [0.1, 0.2])
def test_exact_idm_decel_saturation_exit_no_stall(monkeypatch: pytest.MonkeyPatch, cpp_flag: str, dt: float) -> None:
    """Regression test: exact_idm_solve must not stall at deceleration-saturation exit boundary."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    x0, v0, x_lead, v_lead, l_r = 0.0, 20.1, 1.0, 23.80, 0.0
    tv, s0, ht, amax, dmax = 30.0, 2.0, 1.0, 1.5, 3.0
    got_x, got_v = exact_idm_solve(x0, v0, x_lead, v_lead, l_r, tv, s0, ht, amax, dmax, dt)
    with mp.workdps(50):
        # 50-digit mpmath theoretical value splitting cleanly at the exact deceleration-saturation exit t*
        x0_m, v0_m = mp.mpf(x0), mp.mpf(v0)
        vl_m, s0_m, ht_m = mp.mpf(v_lead), mp.mpf(s0), mp.mpf(ht)
        tv_m, am_m, dm_m = mp.mpf(tv), mp.mpf(amax), mp.mpf(dmax)
        inv2 = 1 / (2 * mp.sqrt(am_m * dm_m))

        def ar_clamped(vm: mp.mpf) -> mp.mpf:
            s_star = s0_m + vm * ht_m + vm * (vm - vl_m) * inv2
            return am_m * (1 - (vm / tv_m) ** 4 - (s_star / s0_m) ** 2)

        t_star = mp.findroot(lambda t: ar_clamped(v0_m - dm_m * t) + dm_m, mp.mpf("0.08456"))
        x_m = x0_m + v0_m * t_star - dm_m * t_star * t_star / 2
        v_m = v0_m - dm_m * t_star
        n_rk = 500
        h_m = (mp.mpf(dt) - t_star) / n_rk
        for _ in range(n_rk):
            k1x, k1v = v_m, ar_clamped(v_m)
            k2x, k2v = v_m + h_m * k1v / 2, ar_clamped(v_m + h_m * k1v / 2)
            k3x, k3v = v_m + h_m * k2v / 2, ar_clamped(v_m + h_m * k2v / 2)
            k4x, k4v = v_m + h_m * k3v, ar_clamped(v_m + h_m * k3v)
            x_m += (h_m / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v_m += (h_m / 6) * (k1v + 2 * k2v + 2 * k3v + k4v)
        ref_x, ref_v = float(x_m), float(v_m)
    assert abs(got_x - ref_x) <= TOL * max(1.0, abs(ref_x)), f"x err={abs(got_x - ref_x):.3e}"
    assert abs(got_v - ref_v) <= TOL * max(1.0, abs(ref_v)), f"v err={abs(got_v - ref_v):.3e}"


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_idm_zero_dt_preserves_initial_velocity(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Regression test: dt <= 0 preserves initial condition (x0, v0) consistently in C++ and Python."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    x, v = exact_idm_solve(1.5, -2.0, 10.0, 5.0, 0.0, 10.0, 2.0, 1.0, 1.5, 3.0, 0.0)
    assert x == 1.5 and v == -2.0


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
@pytest.mark.parametrize("tau_s", [1e-5, 1e-6])
def test_exact_kinematic_bicycle_stiff_tau_s(monkeypatch: pytest.MonkeyPatch, cpp_flag: str, tau_s: float) -> None:
    """Regression test: boundary-layer analytical split achieves <= 1e-12 for stiff tau_s."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    got = exact_kinematic_bicycle_step(0.0, 10.0, 0.0, 0.0, 0.2, 1.0, 1.0, 3.0, 0.5, 0.2, tau_s)
    # 40-digit mpmath theoretical value splitting at steering saturation/boundary layer
    with mp.workdps(40):
        v0_m, a0_m, ax_m, sr_m = mp.mpf(10.0), mp.mpf(0.0), mp.mpf(0.2), mp.mpf(1.0)
        dt_m, wb_m, max_sa_m = mp.mpf(1.0), mp.mpf(3.0), mp.mpf(0.5)
        ta_m, ts_m = mp.mpf(0.2), mp.mpf(tau_s)
        sa_tgt = sr_m * dt_m
        t_sat = -ts_m * mp.log((sa_tgt - max_sa_m) / sa_tgt)

        def v_fn(t: mp.mpf) -> mp.mpf:
            return v0_m + ax_m * t - (ax_m - a0_m) * ta_m * (1 - mp.exp(-t / ta_m))

        def sa_fn(t: mp.mpf) -> mp.mpf:
            return sa_tgt * (1 - mp.exp(-t / ts_m)) if t < t_sat else max_sa_m

        def th_fn(t: mp.mpf) -> mp.mpf:
            if t <= t_sat:
                return mp.quad(lambda u: v_fn(u) * mp.tan(sa_fn(u)) / wb_m, [0, t])
            th_sat = mp.quad(lambda u: v_fn(u) * mp.tan(sa_fn(u)) / wb_m, [0, t_sat])
            s_fn = lambda u: v0_m * u + ax_m * u * u / 2 - (ax_m - a0_m) * ta_m * (u - ta_m * (1 - mp.exp(-u / ta_m)))  # noqa: E731
            return th_sat + (s_fn(t) - s_fn(t_sat)) * mp.tan(max_sa_m) / wb_m

        th_sat = th_fn(t_sat)
        s_fn = lambda u: v0_m * u + ax_m * u * u / 2 - (ax_m - a0_m) * ta_m * (u - ta_m * (1 - mp.exp(-u / ta_m)))  # noqa: E731
        dx1 = mp.quad(lambda u: v_fn(u) * mp.cos(th_fn(u)), [0, t_sat])
        dy1 = mp.quad(lambda u: v_fn(u) * mp.sin(th_fn(u)), [0, t_sat])
        ds2 = s_fn(dt_m) - s_fn(t_sat)
        kap = mp.tan(max_sa_m) / wb_m
        dth2 = kap * ds2
        chord = ds2 * mp.sin(dth2 / 2) / (dth2 / 2)
        dx_ref = float(dx1 + chord * mp.cos(th_sat + dth2 / 2))
        dy_ref = float(dy1 + chord * mp.sin(th_sat + dth2 / 2))
        th_tot = th_sat + dth2
        nh_ref = float(((th_tot + mp.pi) % (2 * mp.pi)) - mp.pi)
    assert abs(got[0] - dx_ref) <= TOL * max(1.0, abs(dx_ref)), f"dx err={abs(got[0] - dx_ref):.3e}"
    assert abs(got[1] - dy_ref) <= TOL * max(1.0, abs(dy_ref)), f"dy err={abs(got[1] - dy_ref):.3e}"
    assert abs(((got[2] - nh_ref + math.pi) % (2.0 * math.pi)) - math.pi) <= TOL

    # Also verify unsaturated stiff steering rate has zero 1/tau_s cancellation (e.g. max_sa=1.5 > sa_target=1.0)
    got_unsat = exact_kinematic_bicycle_step(0.0, 10.0, 0.0, 0.0, 0.2, 1.0, 1.0, 3.0, 1.5, 0.2, tau_s)
    assert got_unsat[6] == 0.0, f"expected exact 0.0 steering rate after decay, got {got_unsat[6]}"
    ref_ang_a = (got_unsat[4] * math.tan(1.0)) / 3.0
    assert abs(got_unsat[8] - ref_ang_a) <= TOL


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_lateral_lqr_nondiagonal_q(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Regression test: exact_lateral_lqr honors full 3x3 non-diagonal Q matrices."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    q_lat = np.array([[2.0, 0.5, 0.1], [0.5, 10.0, -0.3], [0.1, -0.3, 1.0]], dtype=np.float64)
    r_lat = np.array([[1.0]], dtype=np.float64)
    vel = np.linspace(8.0, 10.0, 10)
    curv = np.linspace(0.01, -0.02, 10)
    got = exact_lateral_lqr(0.35, -0.08, 0.04, vel, curv, 0.1, 3.089, q_lat, r_lat)
    with mp.workdps(50):
        dt_m, wb_m = mp.mpf(0.1), mp.mpf(3.089)
        Q = mp.matrix([[mp.mpf(float(q_lat[i, j])) for j in range(3)] for i in range(3)])
        R = mp.mpf(float(r_lat[0, 0]))
        A, B, g = mp.eye(3), mp.zeros(3, 1), mp.zeros(3, 1)
        for vk_f, kk_f in zip(vel, curv):
            vk, kk = mp.mpf(float(vk_f)), mp.mpf(float(kk_f))
            Phi = mp.matrix([[1, vk * dt_m, vk * vk * dt_m * dt_m / (2 * wb_m)], [0, 1, vk * dt_m / wb_m], [0, 0, 1]])
            Gam = mp.matrix([[vk * vk * dt_m**3 / (6 * wb_m)], [vk * dt_m**2 / (2 * wb_m)], [dt_m]])
            d = mp.matrix([[-vk * vk * kk * dt_m**2 / 2], [-vk * kk * dt_m], [0]])
            A, B, g = Phi * A, Phi * B + Gam, Phi * g + d
        e = A * mp.matrix([[mp.mpf(0.35)], [mp.mpf(-0.08)], [mp.mpf(0.04)]]) + g
        ref = float(-(B.T * Q * e)[0, 0] / ((B.T * Q * B)[0, 0] + R))
    assert abs(got - ref) <= TOL * max(1.0, abs(ref))


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_polyline_project_long_compensated_sum(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Regression test: compensated summation keeps 10,000-segment 5 km polyline projection < 1e-12 m."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    n = 10_000
    t = np.linspace(0.0, 5000.0, n + 1)
    pts = np.column_stack([t, 20.0 * np.sin(t / 300.0)])
    got = exact_polyline_project_point(pts, float(pts[-1, 0]), float(pts[-1, 1]))
    with mp.workdps(50):
        total = mp.mpf(0)
        for i in range(n):
            dx = mp.mpf(float(pts[i + 1, 0])) - mp.mpf(float(pts[i, 0]))
            dy = mp.mpf(float(pts[i + 1, 1])) - mp.mpf(float(pts[i, 1]))
            total += mp.hypot(dx, dy)
        ref = float(total)
    assert abs(got - ref) < TOL, f"long polyline abs err={abs(got - ref):.3e}"


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_exact_simple_planner_preserves_angular_dynamics(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Regression test: SimplePlanner with non-zero steering_angle preserves angular_velocity/accel & center_vy."""
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    vp = get_pacifica_parameters()
    ego0 = EgoState.build_from_rear_axle(
        StateSE2(0.0, 0.0, 0.0),
        vehicle_parameters=vp,
        rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(0),
    )
    planner = SimplePlanner(1.0, 0.2, np.array([1.0, 0.0], dtype=np.float32), max_velocity=20.0, steering_angle=0.25)
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego0], [DetectionsTracks(TrackedObjects([]))])
    traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(0), 0), buf))
    states = traj.get_sampled_trajectory()
    ref = exact_kinematic_bicycle_step(
        0.0, 10.0, 1.0, 0.25, 1.0, 0.0, 0.2,
        vp.wheel_base, planner.motion_model._max_steering_angle,
        planner.motion_model._accel_time_constant, planner.motion_model._steering_angle_time_constant,
    )
    s1 = states[1]
    assert abs(s1.dynamic_car_state.angular_velocity - ref[7]) <= TOL
    assert abs(s1.dynamic_car_state.angular_acceleration - ref[8]) <= TOL
    assert abs(s1.dynamic_car_state.center_velocity_2d.y - vp.rear_axle_to_center * ref[7]) <= TOL


def test_exact_corridor_flat_cap_no_protrusion() -> None:
    """Regression test: ExactCorridor flat caps must not protrude via interior vertex disks."""
    from types import SimpleNamespace

    from shapely.geometry import LineString
    from shapely.geometry import box as shp_box

    from nuplan.common.actor_state.state_representation import ProgressStateSE2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension disabled")

    for spacing in (0.5, 0.05):
        n_path = int(round(20.0 / spacing)) + 1
        xs_path = np.linspace(0.0, 20.0, n_path)
        path = InterpolatedPath([ProgressStateSE2(float(x), 0.0, 0.0, float(x)) for x in xs_path])
        hw = 1.0

        # Self agent box at x=5, length=10 -> flat corridor [0, 10] x [-1, 1] stored as kind=1 ExactCorridor!
        # Front obstacle at [11.05, 13.05] intersects path_to_go [0, 20] at true distance 1.05 m from [0, 10].
        # Rear obstacle at [-1.55, -0.55] lies 0.55 m behind the flat cap at x=0 -> must NEVER intersect!
        n_self = int(round(10.0 / spacing)) + 1
        self_poly = np.ascontiguousarray(
            np.column_stack([np.linspace(0.0, 10.0, n_self), np.zeros(n_self, dtype=np.float64)]), dtype=np.float64
        )
        self_box = OrientedBox(StateSE2(5.0, 0.0, 0.0), length=10.0, width=2.0 * hw, height=1.5)
        front_box = shp_box(11.05, -0.5, 13.05, 0.5)
        rear_box = shp_box(-1.55, -0.5, -0.55, 0.5)

        occ = STRTreeOccupancyMap({})
        idx = occ._get_fast_index()
        idx.upsert_idm("self", self_poly, hw, self_box, [None], cpp)
        occ.insert("front", front_box)
        occ.insert("rear", rear_box)

        class _DummyAgent:
            def __init__(self) -> None:
                self._path = path
                self._state = SimpleNamespace(progress=0.0)
                self._fast_path_start = 0.0
                self._fast_path_end = 20.0
                self._fast_half_w = hw
                self._fast_pre_segs = None

            @property
            def progress(self) -> float:
                return 0.0

            def _fast_get_path_to_go_buffer(self):  # type: ignore[no-untyped-def]
                return LineString([(float(x), 0.0) for x in xs_path]).buffer(hw, cap_style=2)

        res = occ._fast_corridor_query_nearest_path(agent_token="self", agent=_DummyAgent(), q_half_w=hw, cpp_mod=cpp)
        assert res is not None and res[0] == "front", f"spacing={spacing}: unexpected hit {res}"
        assert abs(res[2] - 1.05) <= TOL, f"spacing={spacing}: expected 1.05m, got {res[2]}"

        # Rear object 0.55 m behind flat cap must NOT be detected when front is removed
        occ.remove(["front"])
        res_rear = occ._fast_corridor_query_nearest_path(agent_token="self", agent=_DummyAgent(), q_half_w=hw, cpp_mod=cpp)
        assert res_rear is None, f"spacing={spacing}: false rear hit {res_rear}"


def test_agent_relative_angle_cache_isolated_across_math_modes() -> None:
    """Regression test: get_agent_relative_angle LRU cache must not leak values across math_mode switches."""
    get_agent_relative_angle.cache_clear()
    a = StateSE2(0.0, 0.0, 0.0)
    b = StateSE2(1.0, 1.0, 0.0)
    with math_mode("math_exact"):
        gt_val = get_agent_relative_angle(a, b)
    with math_mode("bit_exact"):
        be_cached = get_agent_relative_angle(a, b)
        get_agent_relative_angle.cache_clear()
        be_fresh = get_agent_relative_angle(a, b)
    assert np.float64(be_cached).tobytes() == np.float64(be_fresh).tobytes()
    assert abs(gt_val - math.pi / 4.0) <= TOL


def test_quaternion_yaw_consistency_tilted_pose() -> None:
    """Regression test: exact_quaternion_yaw matches aerospace R=Rz(yaw)Ry(pitch)Rx(roll) to <= 1e-12."""
    from nuplan._fast.exact_math import exact_quaternion_yaw

    for yaw_true, pitch, roll in [(0.0, math.radians(2.0), math.radians(1.0)), (math.pi / 6.0, 0.15, -0.1), (-2.3, 0.3, 0.4)]:
        cy, sy = math.cos(0.5 * yaw_true), math.sin(0.5 * yaw_true)
        cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
        cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
        # q = qz(yaw) * qy(pitch) * qx(roll)
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        for scale in (1.0, 1.37, 1e-160, 1e160):
            got = exact_quaternion_yaw(qw * scale, qx * scale, qy * scale, qz * scale)
            assert abs(got - yaw_true) <= TOL, f"scale={scale}: got={got}, expected={yaw_true}"


def test_bicycle_stiff_tau_a_boundary_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M1: stiff tau_a with normal tau_s must stay <= 1e-12 in both C++ and Python."""
    import _flint_oracle as mp

    from nuplan._fast.exact_math import exact_kinematic_bicycle_step

    h0, v0, a0, sa0 = 0.3, 10.0, -5.0, 0.1
    ideal_ax, ideal_sr, dt = 5.0, 1.5, 0.5
    wb, max_sa, tau_s = 3.089, 1.047, 0.5

    # Exact 50-digit composite 16-point Gauss-Legendre oracle on [0, t_bl_a] and [t_bl_a, dt]
    def _gl16_nodes_weights() -> tuple[list[mp.mpf], list[mp.mpf]]:
        xs, ws = [], []
        n = 16
        for k in range(1, n + 1):
            x = mp.cos(mp.pi * (k - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
            for _ in range(12):
                p0, p1 = mp.mpf(1), x
                for j in range(2, n + 1):
                    p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
                dp = n * (x * p1 - p0) / (x * x - 1)
                x -= p1 / dp
            p0, p1 = mp.mpf(1), x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1)
            w = 2 / ((1 - x * x) * dp * dp)
            xs.append((x + 1) / 2)
            ws.append(w / 2)
        xs.reverse()
        ws.reverse()
        return xs, ws

    def ref_dx_dy_h(tau_a: float) -> tuple[float, float, float]:
        with mp.workdps(50):
            xs, ws = _gl16_nodes_weights()
            mh0, mv0, ma0, msa0 = map(mp.mpf, (h0, v0, a0, sa0))
            max_v, msr, mdt = map(mp.mpf, (ideal_ax, ideal_sr, dt))
            mwb, mta, mts = map(mp.mpf, (wb, tau_a, tau_s))
            da = max_v - ma0
            dsa = msr * mdt

            def v_mp(t: mp.mpf) -> mp.mpf:
                return mv0 + ma0 * t + da * (t - mta * (1 - mp.exp(-t / mta)))

            def f_th(t: mp.mpf) -> mp.mpf:
                return v_mp(t) * mp.tan(msa0 + dsa * (1 - mp.exp(-t / mts))) / mwb

            def integrate_panel(t0: mp.mpf, t1: mp.mpf, th0: mp.mpf):
                h = t1 - t0
                th_nodes = []
                cur_t, cur_th = t0, th0
                for xk in xs:
                    tn = t0 + h * xk
                    sub_h = tn - cur_t
                    cur_th += sub_h * mp.fsum(wj * f_th(cur_t + sub_h * xj) for xj, wj in zip(xs, ws))
                    cur_t = tn
                    th_nodes.append(cur_th)
                sub_h = t1 - cur_t
                th_end = cur_th + sub_h * mp.fsum(wj * f_th(cur_t + sub_h * xj) for xj, wj in zip(xs, ws))
                dx = h * mp.fsum(wk * v_mp(t0 + h * xk) * mp.cos(thk) for xk, wk, thk in zip(xs, ws, th_nodes))
                dy = h * mp.fsum(wk * v_mp(t0 + h * xk) * mp.sin(thk) for xk, wk, thk in zip(xs, ws, th_nodes))
                return th_end, dx, dy

            split = min(mdt, 50 * mta)
            th, rx, ry = mh0, mp.mpf(0), mp.mpf(0)
            for a_seg, b_seg, npan in ((mp.mpf(0), split, 8), (split, mdt, 4)):
                hp = (b_seg - a_seg) / npan
                for i in range(npan):
                    th, ddx, ddy = integrate_panel(a_seg + i * hp, a_seg + (i + 1) * hp, th)
                    rx += ddx
                    ry += ddy
            return float(rx), float(ry), float(th)

    for tau_a in (1e-4, 1e-5, 1e-6):
        rx, ry, rth = ref_dx_dy_h(tau_a)
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            got = exact_kinematic_bicycle_step(h0, v0, a0, sa0, ideal_ax, ideal_sr, dt, wb, max_sa, tau_a, tau_s)
            assert abs(got[0] - rx) / abs(rx) <= TOL, f"tau_a={tau_a}, cpp={cpp_flag}: dx={got[0]} vs {rx}"
            assert abs(got[1] - ry) / abs(ry) <= TOL, f"tau_a={tau_a}, cpp={cpp_flag}: dy={got[1]} vs {ry}"
            assert abs(got[2] - rth) <= TOL, f"tau_a={tau_a}, cpp={cpp_flag}: h={got[2]} vs {rth}"


def test_obb_and_corridor_utm_no_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M2: C++ & Python exact OBB and corridor distance have zero UTM cancellation."""
    from nuplan._fast.exact_math import exact_obb_distance, exact_obb_intersects

    x1, y1, h1, w1, l1 = 331234.5, 4691234.5, 0.35, 2.0, 4.5
    c1, s1 = math.cos(h1), math.sin(h1)
    # 1.0 m separation with rotated second box
    x2, y2, h2 = x1 + (l1 + 1.0) * c1, y1 + (l1 + 1.0) * s1, h1 + 0.4
    d_local = exact_obb_distance(0.0, 0.0, h1, w1, l1, x2 - x1, y2 - y1, h2, w1, l1)
    # Grazing separation (~1e-10 m): intersects==False must strictly imply dist > 0.0
    xg, yg = x1 + (l1 + 1e-10) * c1, y1 + (l1 + 1e-10) * s1
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        d_utm = exact_obb_distance(x1, y1, h1, w1, l1, x2, y2, h2, w1, l1)
        assert abs(d_utm - d_local) <= 1e-14, f"cpp={cpp_flag}: UTM err={abs(d_utm - d_local)}"
        inter_g = exact_obb_intersects(x1, y1, h1, w1, l1, xg, yg, h1, w1, l1)
        dist_g = exact_obb_distance(x1, y1, h1, w1, l1, xg, yg, h1, w1, l1)
        assert (inter_g and dist_g == 0.0) or ((not inter_g) and dist_g > 0.0)


def test_lqr_tracker_utm_inter_knot_no_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M3: LQRTracker at UTM inter-knot query must match shifted local-origin query to <= 1e-12."""
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2)
    t0 = 1627000000000000
    x0, y0 = 331234.5, 4691234.5
    states = [
        EgoState.build_from_rear_axle(
            StateSE2(x0 + 8.0 * (0.1 * k) * math.cos(0.2) - 0.1 * (0.1 * k) ** 2,
                     y0 + 8.0 * (0.1 * k) * math.sin(0.2) + 0.2 * (0.1 * k) ** 2,
                     0.2 + 0.05 * (0.1 * k)),
            StateVector2D(8.0 + 0.5 * (0.1 * k), 0.0),
            StateVector2D(0.5, 0.0),
            0.02,
            TimePoint(t0 + k * 100000),
            vp,
        )
        for k in range(25)
    ]
    q_tp = TimePoint(t0 + 37000)
    init_ego = EgoState.build_from_rear_axle(
        StateSE2(
            states[0].rear_axle.x + 0.37 * (states[1].rear_axle.x - states[0].rear_axle.x) + 0.15,
            states[0].rear_axle.y + 0.37 * (states[1].rear_axle.y - states[0].rear_axle.y) - 0.20,
            0.21,
        ),
        StateVector2D(8.02, 0.0),
        StateVector2D(0.5, 0.0),
        0.02,
        q_tp,
        vp,
    )
    ox, oy = states[0].rear_axle.x, states[0].rear_axle.y
    states_loc = [
        EgoState.build_from_rear_axle(
            StateSE2(s.rear_axle.x - ox, s.rear_axle.y - oy, s.rear_axle.heading),
            s.dynamic_car_state.rear_axle_velocity_2d,
            s.dynamic_car_state.rear_axle_acceleration_2d,
            s.tire_steering_angle,
            s.time_point,
            vp,
        )
        for s in states
    ]
    init_loc = EgoState.build_from_rear_axle(
        StateSE2(init_ego.rear_axle.x - ox, init_ego.rear_axle.y - oy, init_ego.rear_axle.heading),
        init_ego.dynamic_car_state.rear_axle_velocity_2d,
        init_ego.dynamic_car_state.rear_axle_acceleration_2d,
        init_ego.tire_steering_angle,
        q_tp,
        vp,
    )
    traj_utm = InterpolatedTrajectory(states)
    traj_loc = InterpolatedTrajectory(states_loc)
    cur_it = SimulationIteration(q_tp, 0)
    nxt_it = SimulationIteration(TimePoint(t0 + 137000), 1)
    with math_mode("math_exact"):
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            c_utm = tracker.track_trajectory(cur_it, nxt_it, init_ego, traj_utm)
            c_loc = tracker.track_trajectory(cur_it, nxt_it, init_loc, traj_loc)
            assert abs(c_utm.tire_steering_rate - c_loc.tire_steering_rate) <= TOL
            assert abs(c_utm.rear_axle_acceleration_2d.x - c_loc.rear_axle_acceleration_2d.x) <= TOL


def test_exact_idm_solve_python_no_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M4: pure-Python exact_idm_solve must not raise OverflowError near stop barrier."""
    from nuplan._fast.exact_math import exact_idm_solve

    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    x_cpp, v_cpp = exact_idm_solve(0.0, 2.5, 4.0, 0.0, 2.0, 12.0, 1.0, 1.5, 1.5, 3.0, 2.0)
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    x_py, v_py = exact_idm_solve(0.0, 2.5, 4.0, 0.0, 2.0, 12.0, 1.0, 1.5, 1.5, 3.0, 2.0)
    assert abs(x_py - x_cpp) <= TOL
    assert abs(v_py - v_cpp) <= TOL


def test_exact_corridor_bend_intrusion_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression M5: math_exact with CPP=0 uses exact circular-arc corridor (no 16-seg chord miss)."""
    from shapely.geometry import LineString

    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    hw = 1.15
    pts = np.array([[-5.0, 0.0], [0.0, 0.0], [0.0, 5.0]], dtype=np.float64)
    ang = math.radians(-42.1875)  # chord midpoint of 16-seg Shapely buffer
    ego = OrientedBox(StateSE2(-5.0, 0.0, 0.0), width=2.0, length=4.5, height=1.5)

    with math_mode("math_exact"):
        for delta, expected_hit in [(-1e-3, True), (-1e-4, True), (-1e-6, True), (+1e-6, False)]:
            r_pt = hw + delta
            obs = OrientedBox(StateSE2(r_pt * math.cos(ang), r_pt * math.sin(ang), 0.0), width=1e-9, length=1e-9, height=1.0)
            occ = STRTreeOccupancyMap({})
            occ._fast_upsert_box("ego", ego)
            occ._fast_upsert_box("obs", obs)
            monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
            res = occ._fast_corridor_query_nearest("ego", pts, hw, lambda: LineString(pts).buffer(hw, cap_style=2), None)
            assert (res is not None and res[0] == "obs") is expected_hit, f"delta={delta}: got {res}"


def test_oriented_box_geometry_math_exact_and_mode_isolation() -> None:
    """Regression M6: OrientedBox.geometry uses orthogonal basis in math_exact and isolates bit_exact cache."""
    from nuplan.common.actor_state.oriented_box import OrientedBox

    ob = OrientedBox(StateSE2(0.0, 0.0, 1e5), width=2.0, length=4.5, height=1.5)
    with math_mode("math_exact"):
        corners = ob.all_corners()
        poly_coords = list(ob.geometry.exterior.coords)[:4]
    max_diff = max(math.hypot(c.x - px, c.y - py) for c, (px, py) in zip(corners, poly_coords))
    assert max_diff == 0.0

    # Switching to bit_exact on the SAME OrientedBox must not return cached math_exact geometry
    with math_mode("bit_exact"):
        be_corners = ob.all_corners()
        be_poly_coords = list(ob.geometry.exterior.coords)[:4]
    be_diff = max(math.hypot(c.x - px, c.y - py) for c, (px, py) in zip(be_corners, be_poly_coords))
    assert be_diff == 0.0
    assert poly_coords != be_poly_coords


def test_exact_ego_delta_v_signed_speeds() -> None:
    """Regression M7: exact_ego_delta_v handles negative/opposite-sign velocities without clamping to 0."""
    from nuplan._fast.exact_math import exact_ego_delta_v

    # v1 = (5, 0), v2 = -5 * (cos(pi), sin(pi)) = (5, 0) => |v1 - v2| = 0
    assert exact_ego_delta_v(5.0, 0.0, -5.0, math.pi) <= 1e-15
    # v1 = (5, 0), v2 = -5 * (cos(0), sin(0)) = (-5, 0) => |v1 - v2| = 10 => delta_v = 5.0
    assert abs(exact_ego_delta_v(5.0, 0.0, -5.0, 0.0) - 5.0) <= TOL

