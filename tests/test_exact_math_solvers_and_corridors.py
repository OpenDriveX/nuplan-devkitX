"""Early-round (rounds 3-9) math_exact regression tests."""

from __future__ import annotations

import math

import _flint_oracle as mp
import numpy as np
import pytest
from _exact_math_oracles import (
    TOL,
    _dop853_bicycle_oracle,
    _mp_lateral_lqr_zoh_oracle,
    _mp_vel_accel_oracle,
)

from nuplan._fast.config import math_mode
from nuplan._fast.metrics import fast_savgol_filter
from nuplan.common.actor_state.state_representation import StateSE2


@pytest.fixture(autouse=True)
def _default_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST", raising=False)
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    monkeypatch.delenv("NUPLAN_FAST_CPP", raising=False)



@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_round3_exact_ode_lqr_and_geom_regressions(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Permanent regression tests for Round 3 math_exact ODE, LQR, angle, quaternion, TTC, and trajectory fixes."""
    from nuplan._fast.exact_math import (
        exact_fit_vel_accel,
        exact_idm_solve,
        exact_kinematic_bicycle_step,
        exact_lateral_lqr,
        exact_principal_value,
        exact_quaternion_yaw,
        exact_swept_obb_ttc,
    )
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

    # 1. KBM GL8 P7 odd-mode aliasing root, tau_s=1e-310 subnormal, tau_s=0 limit, u=40, and h0=1e9
    r_alias = exact_kinematic_bicycle_step(0.0, 15.00975017510819, 0.0, 0.8, 0.0, 1e-12, 5.0, 3.0, 1.5, 0.2, 5.0)
    r_ref_dx, r_ref_dy, *_ = _dop853_bicycle_oracle(0.0, 15.00975017510819, 0.0, 0.8, 0.0, 1e-12, 5.0, 3.0, 1.5, 0.2, 5.0)
    assert abs(r_alias[0] - r_ref_dx) <= TOL and abs(r_alias[1] - r_ref_dy) <= TOL

    r_sub = exact_kinematic_bicycle_step(0.0, 10.0, 0.0, 0.1, 0.0, 1.0, 0.1, 3.089, 1.047, 0.2, 1e-310)
    assert all(math.isfinite(x) for x in r_sub) and r_sub[6] == 0.0

    r_zero = exact_kinematic_bicycle_step(0.3, 10.0, 0.5, 0.1, 1.0, 0.5, 0.1, 3.089, 1.047, 0.2, 0.0)
    r_tiny = exact_kinematic_bicycle_step(0.3, 10.0, 0.5, 0.1, 1.0, 0.5, 0.1, 3.089, 1.047, 0.2, 1e-12)
    assert abs(r_zero[6] - r_tiny[6]) <= TOL and abs(r_zero[8] - r_tiny[8]) <= TOL

    r_u40 = exact_kinematic_bicycle_step(0.0, 10.0, 0.0, 0.0, 1e6, 0.0, 4.0, 3.089, 1.047, 0.1, 0.05)
    with mp.workdps(60):
        v_ref_u40 = mp.mpf(10) + mp.mpf(1e6) * (mp.mpf(4) - mp.mpf("0.1") * (1 - mp.exp(-40)))
        assert abs(r_u40[3] - float(v_ref_u40)) / float(v_ref_u40) <= TOL

    r_h0 = exact_kinematic_bicycle_step(1e9, 10.0, 0.5, 0.05, 1.5, 0.2, 0.1, 3.089, 1.047, 0.2, 0.05)
    with mp.workdps(60):
        h0_red = float(mp.fmod(mp.mpf(1e9) + mp.pi, 2 * mp.pi) - mp.pi)
    r_h0_ref = exact_kinematic_bicycle_step(h0_red, 10.0, 0.5, 0.05, 1.5, 0.2, 0.1, 3.089, 1.047, 0.2, 0.05)
    assert abs(r_h0[0] - r_h0_ref[0]) <= TOL and abs(r_h0[1] - r_h0_ref[1]) <= TOL and abs(r_h0[2] - r_h0_ref[2]) <= TOL

    # 2. IDM non-monotonic saturation exit, large x0=1e6, and s0=0.0
    x_sat, v_sat = exact_idm_solve(0.0, 25.0, 60.0, 20.0, 0.0, 12.0, 1.0, 1.5, 1.5, 2.0, 12.0)
    assert abs(x_sat - 156.12522542163154) <= TOL and abs(v_sat - 1.0184985380487719) <= TOL
    x_big, v_big = exact_idm_solve(1e6, 8.0, 1e6 + 30.0, 6.0, 2.5, 12.0, 1.0, 1.5, 1.5, 3.0, 1.0)
    x_loc, v_loc = exact_idm_solve(0.0, 8.0, 30.0, 6.0, 2.5, 12.0, 1.0, 1.5, 1.5, 3.0, 1.0)
    assert abs((x_big - 1e6) - x_loc) <= 1e-9 and abs(v_big - v_loc) <= TOL
    x_s0, v_s0 = exact_idm_solve(0.0, 5.0, 2.0, 0.0, 2.0, 12.0, 0.0, 1.5, 1.5, 3.0, 0.5)
    assert abs(x_s0 - 2.125) <= TOL and abs(v_s0 - 3.5) <= TOL

    # 3. LQR small dt=1e-4 (106-bit DD sincos), circular-turn lateral LQR cancellation, singular R=0, & out-of-range time
    rng = np.random.default_rng(2026)
    hdg_s = rng.uniform(-math.pi, math.pi, size=(15,))
    dxy_s = np.column_stack([20.0 * 1e-4 * np.cos(hdg_s) + rng.normal(0.0, 1e-6, size=(15,)), 20.0 * 1e-4 * np.sin(hdg_s) + rng.normal(0.0, 1e-6, size=(15,))])
    _, acc_s, _ = exact_fit_vel_accel(dxy_s, hdg_s, 1e-4, 1e-16)
    ref_v_s, ref_a_s = _mp_vel_accel_oracle(dxy_s, hdg_s, 1e-4, 1e-16)
    assert float(np.max(np.abs(acc_s - ref_a_s))) <= TOL

    u_turn = exact_lateral_lqr(
        0.0, 0.0, 0.05 * 3.089, np.full(10, 10.0), np.full(10, 0.05), 0.05, 3.089, np.diag([1.0, 10.0, 0.0]), np.array([[1.0]])
    )
    ref_u_turn = _mp_lateral_lqr_zoh_oracle(
        0.0, 0.0, 0.05 * 3.089, np.full(10, 10.0), np.full(10, 0.05), 0.05, 3.089, (1.0, 10.0, 0.0), 1.0
    )
    assert abs(u_turn - ref_u_turn) <= 1e-15

    with pytest.raises(ZeroDivisionError):
        exact_lateral_lqr(0.1, 0.0, 0.0, np.full(5, 10.0), np.zeros(5), 0.1, 3.089, np.zeros((3, 3)), np.array([[0.0]]))

    vp = get_pacifica_parameters()
    tr = InterpolatedTrajectory([
        EgoState.build_from_rear_axle(StateSE2(0.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_000_000), vp),
        EgoState.build_from_rear_axle(StateSE2(10.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(2_000_000), vp),
    ])
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2)
    with math_mode("math_exact"):
        with pytest.raises(AssertionError):
            tracker.track_trajectory(
                SimulationIteration(TimePoint(500_000), 0),
                SimulationIteration(TimePoint(600_000), 1),
                tr.get_state_at_time(TimePoint(1_000_000)),
                tr,
            )

    # 4. Exact principal_value (1e9, 1e300), quaternion_yaw (1e-310, near-gimbal), TTC (h=0), & batch 1-us trajectory
    with mp.workdps(400):
        for ang in (1e9, -1e9, 1e300, -1e300):
            ref_pv = float(mp.fmod(mp.mpf(ang) + mp.pi, 2 * mp.pi) - mp.pi)
            if ref_pv < -math.pi:
                ref_pv += 2 * math.pi
            assert abs(exact_principal_value(ang) - ref_pv) <= TOL
    assert exact_quaternion_yaw(1e-310, 0.0, 0.0, 0.0) == 0.0
    eps_g = 1e-8
    assert abs(exact_quaternion_yaw(math.cos(0.4) * (1.0 - eps_g), 0.0, 0.0, math.sin(0.4) * (1.0 - eps_g)) - 0.8) <= TOL
    assert exact_swept_obb_ttc(0, 0, 0, 4, 2, 10, 0, 0.5, 0, 0, 4, 2, 0, 0, 0.0) == 0.0

    tr_us = InterpolatedTrajectory([
        EgoState.build_from_rear_axle(StateSE2(0.0, 0.0, 0.0), StateVector2D(10.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp),
        EgoState.build_from_rear_axle(StateSE2(1.0, 0.0, 0.0), StateVector2D(10.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(100_003), vp),
    ])
    tps = [TimePoint(t) for t in range(1, 100_003, 197)]
    with math_mode("math_exact"):
        got_ts = [s.time_point.time_us for s in tr_us.get_state_at_times(tps)]
        assert got_ts == [tp.time_us for tp in tps]


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_round3_exact_corridor_and_savgol_regressions(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Permanent regression tests for Round 3 exact corridor, cache hash, oblique point-in-ring, and UTM SavGol."""
    from shapely.geometry import Polygon

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.metrics import fast_savgol_filter
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import ProgressStateSE2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
    cpp = get_fast_sim_cpp()

    with math_mode("math_exact"):
        # 1. Wrong-winner tie-break bug (far L-poly with closer AABB must not beat closer car)
        ego_b = OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5)
        near_b = OrientedBox(StateSE2(9.0, 0.0, 0.0), 4.0, 2.0, 1.5)
        l_poly = Polygon([(12, -1), (14, -1), (14, 10), (6, 10), (6, 8), (12, 8)])
        p_str = InterpolatedPath([
            ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
            ProgressStateSE2(progress=20.0, x=20.0, y=0.0, heading=0.0),
        ])
        occ_w = STRTreeOccupancyMap({})
        occ_w._fast_upsert_box("ego", ego_b)
        occ_w._fast_upsert_box("z_near_car", near_b)
        occ_w.insert("a_far_redlight", l_poly)
        r_plan = occ_w._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 1.5, ego_b, cpp)
        assert r_plan is not None and r_plan[0] == "z_near_car" and abs(r_plan[2] - 5.0) <= TOL

        # 2. Unmaterialized kind=1 slot in planner corridor query
        occ_k1 = STRTreeOccupancyMap({})
        pts_k1 = np.array([[5.0, 0.0], [10.0, 0.0]], dtype=np.float64)
        occ_k1._fast_upsert_idm("agent_k1", pts_k1, 1.0, OrientedBox(StateSE2(10.0, 0.0, 0.0), 4.0, 2.0, 1.5), [None], cpp)
        r_before = occ_k1._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 1.5, ego_b, cpp)
        occ_k1._fast_index.materialize_all()  # type: ignore[union-attr]
        r_after = occ_k1._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 1.5, ego_b, cpp)
        assert r_before is not None and r_after is not None
        assert r_before[0] == r_after[0] == "agent_k1" and abs(r_before[2] - r_after[2]) <= TOL

        # 3. ExactCorridorCache 128-bit polyline hash detects identical-AABB interior bend change
        occ_h = STRTreeOccupancyMap({})
        occ_h._fast_upsert_box("ego", ego_b)
        box_far = OrientedBox(StateSE2(10.0, 10.0, 0.0), 2.0, 2.0, 1.5)
        p1 = np.array([[10.0, 10.0], [15.0, 0.0], [20.0, 10.0]], dtype=np.float64)
        p2 = np.array([[10.0, 10.0], [15.0, 10.0], [20.0, 10.0]], dtype=np.float64)
        occ_h._fast_upsert_idm("bend", p1, 0.5, box_far, [None], cpp)
        r_h1 = occ_h._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 1.0, ego_b, cpp)
        assert r_h1 is not None and r_h1[0] == "bend"
        occ_h._fast_upsert_idm("bend", p2, 0.5, box_far, [None], cpp)
        # Force same AABB as p1 to verify content hash (not AABB stamp) invalidates cache
        occ_h._fast_index.bounds[occ_h._fast_index.id_to_slot["bend"]] = [9.0, -1.0, 21.0, 12.0]  # type: ignore[union-attr]
        r_h2 = occ_h._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 1.0, ego_b, cpp)
        assert r_h2 is None

        # 4. Oblique polygon point-in-ring exactness (point 1e-10 outside oblique hypotenuse must not report dist=0)
        tri = Polygon([(0.0, 0.0), (10.0, 3.0), (0.0, 3.0)])
        occ_tri = STRTreeOccupancyMap({"tri": tri})
        p_probe = OrientedBox(StateSE2(5.0, 1.5 - 1e-10, 0.0), 1e-13, 1e-13, 1.0)
        r_tri = occ_tri._fast_planner_corridor_query_nearest_path("ego", p_str, 0.0, 20.0, 5.0, p_probe, cpp)
        assert r_tri is not None and r_tri[2] > 0.0

        # 5. True 180-deg hairpin semicircle cap & 90-deg outer arc boundary
        ox, oy = 664123.456, 3997654.321
        hp_path = InterpolatedPath([
            ProgressStateSE2(progress=0.0, x=ox, y=oy, heading=0.0),
            ProgressStateSE2(progress=10.0, x=ox + 10.0, y=oy, heading=0.0),
            ProgressStateSE2(progress=19.0, x=ox + 1.0, y=oy, heading=math.pi),
        ])
        ego_utm = OrientedBox(StateSE2(ox + 1.0, oy, 0.0), 4.0, 2.0, 1.5)
        occ_hp = STRTreeOccupancyMap({})
        occ_hp._fast_upsert_box("ego", ego_utm)
        occ_hp._fast_upsert_box("cap_in", OrientedBox(StateSE2(ox + 12.0 - 1e-7, oy, 0.0), 1.0, 1.0, 1.5))
        r_in = occ_hp._fast_planner_corridor_query_nearest_path("ego", hp_path, 0.0, 19.0, 1.5, ego_utm, cpp)
        assert r_in is not None and r_in[0] == "cap_in"
        occ_hp.remove(["cap_in"])
        occ_hp._fast_upsert_box("cap_out", OrientedBox(StateSE2(ox + 12.0 + 1e-7, oy, 0.0), 1.0, 1.0, 1.5))
        r_out = occ_hp._fast_planner_corridor_query_nearest_path("ego", hp_path, 0.0, 19.0, 1.5, ego_utm, cpp)
        assert r_out is None

        # 6. SavGol UTM cancellation: fast_savgol_filter matches 60-digit exact rational SavGol on y_sg to <= 1e-12
        t_sg = np.arange(50, dtype=np.float64) * 0.05
        y_sg = 4_000_000.0 + 10.0 * t_sg + t_sg ** 2
        d2_got = fast_savgol_filter(y_sg, window_length=15, polyorder=3, deriv=2, delta=0.05)
        with mp.workdps(60):
            xs_mp = [mp.mpf(k) for k in range(-7, 8)]
            mat_a = mp.matrix([[x ** p for p in range(4)] for x in xs_mp])
            pinv = (mat_a.T * mat_a) ** -1 * mat_a.T
            c_mp = [pinv[2, j] * 2 / (mp.mpf("0.05") ** 2) for j in range(15)]
            for i in range(7, 43):
                ref_i = sum(c_mp[j] * mp.mpf(float(y_sg[i - 7 + j])) for j in range(15))
                assert abs(float(d2_got[i]) - float(ref_i)) <= TOL


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_round4_math_exact_regressions(monkeypatch: pytest.MonkeyPatch, cpp_flag: str) -> None:
    """Permanent regression tests for Round 4 math_exact SavGol high-order, path_trim C++/Py parity, and profile fit."""
    from nuplan._fast.config import math_mode
    from nuplan._fast.trajectory import fast_path_trim_up_to_xy, fast_path_trim_xy
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _generate_profile_from_initial_condition_and_derivatives,
    )

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

    with math_mode("math_exact"):
        # 1. fast_savgol_filter: high-order wide window (win=51, poly=7, deriv=0..3) at offset=0 & UTM 4.5e6 + linear ramp,
        #    plus poly=0 constant fit and 2D axis=0/1 arrays (all <= 1e-12 relative error vs 60-digit mpmath)
        n = 120
        dt = 0.1
        t = np.arange(n, dtype=np.float64) * dt
        for w, p, d in ((51, 7, 0), (51, 7, 1), (51, 7, 2), (51, 7, 3), (15, 0, 0)):
            half = w // 2
            with mp.workdps(64):
                mat_a = mp.matrix([[mp.mpf(k - half) ** j for j in range(p + 1)] for k in range(w)])
                pinv = (mat_a.T * mat_a) ** -1 * mat_a.T
                dt_mp = mp.mpf(dt)
                c_int = [pinv[d, k] * mp.factorial(d) / (dt_mp ** d) for k in range(w)]
                c_left = []
                for pos in range(half):
                    z = mp.mpf(pos - half)
                    rv = [
                        (mp.factorial(j) / mp.factorial(j - d)) * (z ** (j - d)) if j >= d else mp.mpf(0)
                        for j in range(p + 1)
                    ]
                    c_left.append([mp.fsum(rv[j] * pinv[j, k] for j in range(p + 1)) / (dt_mp ** d) for k in range(w)])
                c_right = []
                for pos in range(w - half, w):
                    z = mp.mpf(pos - half)
                    rv = [
                        (mp.factorial(j) / mp.factorial(j - d)) * (z ** (j - d)) if j >= d else mp.mpf(0)
                        for j in range(p + 1)
                    ]
                    c_right.append([mp.fsum(rv[j] * pinv[j, k] for j in range(p + 1)) / (dt_mp ** d) for k in range(w)])

                for offset, ramp in ((0.0, 0.0), (4_500_000.0, 100.0)):
                    x = offset + ramp * t + np.sin(t) + 0.3 * np.cos(2.3 * t)
                    y = fast_savgol_filter(x, window_length=w, polyorder=p, deriv=d, delta=dt)
                    # Check 2D axis=0 consistency on first config
                    if (w, p, d) == (51, 7, 1) and offset > 0:
                        x2d = np.column_stack([x, x * 0.5 + 10.0])
                        y2d = fast_savgol_filter(x2d, window_length=w, polyorder=p, deriv=d, delta=dt, axis=0)
                        assert np.array_equal(y2d[:, 0], y)
                    # Verify sampled interior + left/right edge points vs 64-digit mpmath
                    for idx in (half, half + 5, n // 2, n - half - 1):
                        ref = mp.fsum(c_int[k] * mp.mpf(float(x[idx - half + k])) for k in range(w))
                        rel = float(abs(mp.mpf(float(y[idx])) - ref) / max(abs(ref), mp.mpf("1e-12")))
                        assert rel <= TOL, f"interior w={w} p={p} d={d} off={offset} rel={rel}"
                    for pos in (0, half // 2, half - 1):
                        ref_l = mp.fsum(c_left[pos][k] * mp.mpf(float(x[k])) for k in range(w))
                        rel_l = float(abs(mp.mpf(float(y[pos])) - ref_l) / max(abs(ref_l), mp.mpf("1e-12")))
                        assert rel_l <= TOL, f"left w={w} p={p} d={d} off={offset} pos={pos} rel={rel_l}"
                        ref_r = mp.fsum(c_right[pos][k] * mp.mpf(float(x[n - w + k])) for k in range(w))
                        rel_r = float(abs(mp.mpf(float(y[n - half + pos])) - ref_r) / max(abs(ref_r), mp.mpf("1e-12")))
                        assert rel_r <= TOL, f"right w={w} p={p} d={d} off={offset} pos={pos} rel={rel_r}"

        # 2. fast_path_trim_xy & fast_path_trim_up_to_xy UTM accuracy (<= 0.5 ULP) and CPP=1 == CPP=0 parity
        prog = np.linspace(0.0, 50.0, 51, dtype=np.float64)
        xs = 664000.0 + prog * 0.8
        ys = 3997000.0 + prog * 0.5
        xy = np.column_stack([xs, ys])
        prog_l, x_l, y_l = prog.tolist(), xs.tolist(), ys.tolist()
        s0, s1 = 3.9125835285901585, 23.765357806492776
        trimmed = fast_path_trim_xy(prog_l, x_l, y_l, xy, s0, s1, progress_arr=prog)
        trimmed_py = fast_path_trim_xy(prog_l, x_l, y_l, xy, s0, s1, progress_arr=None)
        assert np.array_equal(trimmed, trimmed_py)
        tail = fast_path_trim_up_to_xy(prog_l, x_l, y_l, xy, s0, progress_arr=prog)
        tail_py = fast_path_trim_up_to_xy(prog_l, x_l, y_l, xy, s0, progress_arr=None)
        assert np.array_equal(tail, tail_py)
        with mp.workdps(60):
            ex_y0 = mp.mpf("3997000.0") + mp.mpf(s0) * mp.mpf("0.5")
            assert float(abs(mp.mpf(float(trimmed[0, 1])) - ex_y0)) <= 2.33e-10
            assert float(abs(mp.mpf(float(trimmed[0, 1])) - ex_y0) / ex_y0) <= 1e-15

        # 3. _generate_profile_from_initial_condition_and_derivatives float32 input in math_exact -> float64 <= 1e-12
        d_f32 = np.array([0.1, 0.2, -0.3, 0.4, 0.5], dtype=np.float32)
        prof_ex = _generate_profile_from_initial_condition_and_derivatives(1.5, d_f32, 0.1)
        assert prof_ex.dtype == np.float64
        with mp.workdps(60):
            acc = mp.mpf(0)
            for i, dv in enumerate(d_f32):
                acc += mp.mpf(float(dv)) * mp.mpf(0.1)
                ref_v = mp.mpf("1.5") + acc
                assert float(abs(mp.mpf(float(prof_ex[i + 1])) - ref_v) / abs(ref_v)) <= TOL


def test_round5_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 5 findings.

    Covers:
    1. principal_value_exact_dd / exact_principal_value / _angle_diff_exact / exact_lateral_lqr
       with large |lo| > pi and huge angle offsets (CPP=1 and CPP=0).
    2. fast_savgol_filter 106-bit DD accuracy on EVEN windows (w=6, w=50) and extreme-slope
       UTM odd window boundaries (CPP=1 and CPP=0).
    3. IDMAgent._fast_get_projected_footprint_spec(cpp_mod) exact parity with Python in math_exact.
    4. exact_kinematic_bicycle_step long 50s spiral (~921 rad heading) <= 1e-12 (CPP=1 and CPP=0).
    """
    from types import SimpleNamespace

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import (
        _angle_diff_exact,
        exact_kinematic_bicycle_step,
        exact_lateral_lqr,
        exact_principal_value,
    )
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.metrics import fast_savgol_filter
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy

    def _ref_savgol(arr: np.ndarray, w: int, p: int, d: int, dt: float) -> np.ndarray:
        with mp.workdps(100):
            n = len(arr)
            mdt = mp.mpf(dt)
            xs = [mp.mpf(float(v)) for v in arr]
            halflen = w // 2
            half_pos = mp.mpf(w - 1) / 2
            t_grid = [mp.mpf(k) - half_pos for k in range(w)]
            V = mp.matrix([[t_grid[k] ** j for j in range(p + 1)] for k in range(w)])
            G_inv_Vt = ((V.T * V) ** -1) * V.T

            def eval_w(z: mp.mpf) -> list[mp.mpf]:
                scale = mdt ** (-d)
                row = [mp.mpf(0)] * (p + 1)
                for j in range(d, p + 1):
                    row[j] = (mp.factorial(j) / mp.factorial(j - d)) * (z ** (j - d)) * scale
                return [sum(row[j] * G_inv_Vt[j, k] for j in range(d, p + 1)) for k in range(w)]

            wc = eval_w(mp.mpf(0))
            out = np.empty(n, dtype=np.float64)
            win_shift = 1 if (w % 2 == 0) else 0
            for i in range(halflen, n - halflen):
                st = i - halflen + win_shift
                out[i] = float(sum(wc[k] * xs[st + k] for k in range(w)))
            for i in range(halflen):
                wl = eval_w(t_grid[i])
                out[i] = float(sum(wl[k] * xs[k] for k in range(w)))
                wr = eval_w(t_grid[w - halflen + i])
                out[n - halflen + i] = float(sum(wr[k] * xs[n - w + k] for k in range(w)))
            return out

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        # Precompute high-precision references once (400 dps for 1e308 Payne-Hanek test)
        with mp.workdps(400):
            two_pi = 2 * mp.pi
            # 1a. exact_principal_value(-1.134e130, min_=100.0)
            a_huge = -1.134e130
            mn_100 = 100.0
            r_pv = mp.fmod(mp.mpf(a_huge) - mp.mpf(mn_100), two_pi)
            if r_pv < 0:
                r_pv += two_pi
            ref_pv_huge = float(r_pv + mp.mpf(mn_100))

            # 1b. _angle_diff_exact(1e20, 100.0) and overflow-safe (1e308, -1e308)
            r_ad1 = mp.fmod(mp.mpf(1e20) - mp.mpf(100.0) + mp.pi, two_pi)
            if r_ad1 < 0:
                r_ad1 += two_pi
            ref_ad1 = float(r_ad1 - mp.pi)

            r_ad2 = mp.fmod(mp.mpf(1e308) - mp.mpf(-1e308) + mp.pi, two_pi)
            if r_ad2 < 0:
                r_ad2 += two_pi
            ref_ad2 = float(r_ad2 - mp.pi)

            # 1c. exact_lateral_lqr with huge hdg_err=1e20 and large g1 (~-40 rad)
            v_prof = np.full(20, 25.0)
            k_prof = np.full(20, 0.08)
            Q_lat = np.diag([1.0, 10.0, 0.5])
            R_lat = np.array([[1.0]])
            a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = mp.mpf(0)
            mdt = mp.mpf("0.1")
            mwb = mp.mpf("3.089")
            for _ in range(20):
                vdt = mp.mpf("25.0") * mdt
                vdt_l = vdt / mwb
                p02 = mp.mpf("0.5") * vdt * vdt_l
                a02 += vdt * a12 + p02
                a01 += vdt
                a12 += vdt_l
                b0 += vdt * b1 + p02 * b2 + vdt * vdt_l * mdt / 6
                b1 += vdt_l * b2 + mp.mpf("0.5") * vdt_l * mdt
                b2 += mdt
                g0 += vdt * g1 - mp.mpf("0.5") * vdt * vdt * mp.mpf("0.08")
                g1 -= vdt * mp.mpf("0.08")
            e0_m = mp.mpf("0.5") + a01 * mp.mpf(1e20) + a02 * mp.mpf("0.2") + g0
            e1_raw = mp.mpf(1e20) + a12 * mp.mpf("0.2") + g1
            e1_m = mp.fmod(e1_raw + mp.pi, two_pi)
            if e1_m < 0:
                e1_m += two_pi
            e1_m -= mp.pi
            e2_m = mp.mpf("0.2")
            num_m = b0 * (mp.mpf(1) * e0_m) + b1 * (mp.mpf(10) * e1_m) + b2 * (mp.mpf("0.5") * e2_m)
            den_m = b0 * (mp.mpf(1) * b0) + b1 * (mp.mpf(10) * b1) + b2 * (mp.mpf("0.5") * b2) + mp.mpf(1)
            ref_lqr_huge = float(-num_m / den_m)

        # Precompute SavGol references
        sg_specs = [
            ("odd_w15_p3_d2_utm", 60, 15, 3, 2, 0.05, 4e6, 1e5),
            ("even_w6_p3_d1", 40, 6, 3, 1, 0.1, 0.0, 10.0),
            ("even_w50_p7_d1_wide", 120, 50, 7, 1, 0.1, 5e5, 1e3),
            ("even_w50_p7_d3_wide", 120, 50, 7, 3, 0.1, 5e5, 1e3),
        ]
        sg_cases = []
        for desc, n_len, w, p, d, dt_s, offset, ramp in sg_specs:
            t = np.arange(n_len, dtype=np.float64) * dt_s
            sig = offset + ramp * t + 2.5 * np.sin(0.7 * t) + 0.3 * t**3 - 0.01 * t**4
            sg_cases.append((desc, sig, w, p, d, dt_s, _ref_savgol(sig, w, p, d, dt_s)))

        # Precompute 50s spiral KBM reference (constant v=30, a=0, sa ramps from 0 to 1.0 rad with tau_s=0.5)
        spiral_args = (0.0, 30.0, 0.0, 0.0, 0.0, 0.02, 50.0, 2.5, 1.0472, 0.2, 0.5)
        with mp.workdps(80):
            # Reference via exact piecewise GL16 over 200 subintervals
            v_c = mp.mpf(30)
            wb_c = mp.mpf("2.5")
            sr_c = mp.mpf("0.02")
            ts_c = mp.mpf("0.5")
            sa_t = mp.mpf(50) * sr_c  # 1.0 < 1.0472 (no saturation)
            # dth = int_0^50 (v/wb) * tan(sa_t * (1 - exp(-t/ts_c))) dt
            # Use mpmath quad on smooth subintervals [0, 2, 10, 30, 50]
            def delta_fn(tt: mp.mpf) -> mp.mpf:
                return sa_t * (1 - mp.exp(-tt / ts_c))

            def dth_int(t_a: mp.mpf, t_b: mp.mpf) -> mp.mpf:
                return mp.quad(lambda u: (v_c / wb_c) * mp.tan(delta_fn(u)), [t_a, t_b])

            dth_tot = dth_int(mp.mpf(0), mp.mpf(2)) + dth_int(mp.mpf(2), mp.mpf(10)) + dth_int(mp.mpf(10), mp.mpf(30)) + dth_int(mp.mpf(30), mp.mpf(50))
            two_pi_80 = 2 * mp.pi
            nh_ref = mp.fmod(dth_tot + mp.pi, two_pi_80)
            if nh_ref < 0:
                nh_ref += two_pi_80
            nh_ref = float(nh_ref - mp.pi)

        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            got_pv = exact_principal_value(a_huge, min_=mn_100)
            assert abs(got_pv - ref_pv_huge) / max(1.0, abs(ref_pv_huge)) <= TOL
            got_ad1 = _angle_diff_exact(1e20, 100.0)
            assert -math.pi <= got_ad1 < math.pi
            assert abs(got_ad1 - ref_ad1) <= TOL
            got_ad2 = _angle_diff_exact(1e308, -1e308)
            assert -math.pi <= got_ad2 < math.pi
            assert abs(got_ad2 - ref_ad2) <= TOL
            got_lqr = exact_lateral_lqr(0.5, 1e20, 0.2, v_prof, k_prof, 0.1, 3.089, Q_lat, R_lat)
            assert abs(got_lqr - ref_lqr_huge) / max(1.0, abs(ref_lqr_huge)) <= TOL

            for desc, sig, w, p, d, dt_s, ref_sg in sg_cases:
                got_sg = fast_savgol_filter(sig, window_length=w, polyorder=p, deriv=d, delta=dt_s)
                mx = float(np.max(np.abs(got_sg - ref_sg) / np.maximum(1.0, np.abs(ref_sg))))
                assert mx <= TOL, f"{desc} cpp={cpp_flag}: max_mixed={mx:.3e}"

            got_kbm = exact_kinematic_bicycle_step(*spiral_args)
            h_err = abs(got_kbm[2] - nh_ref)
            h_err = min(h_err, abs(h_err - 2.0 * math.pi))
            assert h_err <= TOL, f"spiral cpp={cpp_flag}: h_err={h_err:.3e}"

        # 3. IDMAgent._fast_get_projected_footprint_spec CPP=1 vs CPP=0 parity in math_exact
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        cpp_mod = get_fast_sim_cpp()
        if cpp_mod is not None:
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
            ag_cpp = IDMAgent(0, init_state, [dummy_lane], IDMPolicy(15.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            ag_py = IDMAgent(0, init_state, [dummy_lane], IDMPolicy(15.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            spec_cpp = ag_cpp._fast_get_projected_footprint_spec(cpp_mod)
            spec_py = ag_py._fast_get_projected_footprint_spec(None)
            assert np.array_equal(spec_cpp[0], spec_py[0])
            assert spec_cpp[1] == spec_py[1]


def test_round6_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 6 findings.

    Covers:
    1. Endpoint-exact 106-bit DD linear interpolation for InterpolatedPath and InterpolatedTrajectory
       when |x0| >> |x1| (x0=1e7, x1=0.3) at exact endpoint alpha=1.0 and near-endpoint p=9.999999999
       (both C++ and Python paths <= 1e-12).
    2. LQRTracker.track_trajectory with huge reference heading (h_base=1e6 rad) across CPP=1, CPP=0,
       and non-diagonal 3x3 q_lateral (all agree <= 1e-12).
    3. NaN-safe exact_obb_intersects (False), exact_obb_distance (NaN), and exact_swept_obb_ttc (None)
       for both stationary and moving NaN boxes across CPP=1 and CPP=0.
    """
    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_obb_distance, exact_obb_intersects, exact_swept_obb_ttc
    from nuplan._fast.trajectory import fast_path_trim_xy
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        # 1. Endpoint & near-endpoint linear interpolation with |x0| >> |x1| (1e7 -> 0.3)
        path_pts = [
            ProgressStateSE2(progress=0.0, x=1e7, y=-1e7, heading=0.0),
            ProgressStateSE2(progress=10.0, x=0.3, y=-0.3, heading=0.5),
        ]
        with mp.workdps(80):
            p_near = 9.999999999
            mp_w0 = mp.mpf(10.0) - mp.mpf(p_near)
            mp_w1 = mp.mpf(p_near)
            ref_near_x = float((mp_w0 * mp.mpf(1e7) + mp_w1 * mp.mpf(0.3)) / mp.mpf(10.0))
            ref_near_y = float((mp_w0 * mp.mpf(-1e7) + mp_w1 * mp.mpf(-0.3)) / mp.mpf(10.0))

        vp = get_pacifica_parameters()
        traj_states = [
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(1e7, -1e7, 0.0),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(0),
            ),
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(0.3, -0.3, 0.5),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(1_000_000),
            ),
        ]
        with mp.workdps(80):
            ref_tnear_x = float((mp.mpf(1) * mp.mpf(1e7) + mp.mpf(999_999) * mp.mpf(0.3)) / mp.mpf(1_000_000))

        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            ipath = InterpolatedPath(path_pts)
            st_end = ipath.get_state_at_progress(10.0)
            assert abs(st_end.x - 0.3) <= TOL and abs(st_end.y - (-0.3)) <= TOL
            st_near = ipath.get_state_at_progress(p_near)
            assert abs(st_near.x - ref_near_x) / max(1.0, abs(ref_near_x)) <= TOL
            assert abs(st_near.y - ref_near_y) / max(1.0, abs(ref_near_y)) <= TOL
            px_end, py_end, _ = ipath._fast_interp_pose(10.0)
            assert abs(px_end - 0.3) <= TOL and abs(py_end - (-0.3)) <= TOL
            px_near, py_near, _ = ipath._fast_interp_pose(p_near)
            assert abs(px_near - ref_near_x) / max(1.0, abs(ref_near_x)) <= TOL
            trimmed = fast_path_trim_xy(
                ipath._progress_list, ipath._x_list, ipath._y_list, ipath._xy_arr, p_near, 10.0, ipath._progress_arr
            )
            assert abs(float(trimmed[0, 0]) - ref_near_x) / max(1.0, abs(ref_near_x)) <= TOL
            assert abs(float(trimmed[-1, 0]) - 0.3) <= TOL

            itraj = InterpolatedTrajectory(traj_states)
            te = itraj.get_state_at_time(TimePoint(1_000_000))
            assert abs(te.rear_axle.x - 0.3) <= TOL and abs(te.rear_axle.y - (-0.3)) <= TOL
            tn = itraj.get_state_at_time(TimePoint(999_999))
            assert abs(tn.rear_axle.x - ref_tnear_x) / max(1.0, abs(ref_tnear_x)) <= TOL
            batch = itraj.get_state_at_times([TimePoint(999_999), TimePoint(1_000_000)])
            assert abs(batch[0].rear_axle.x - ref_tnear_x) / max(1.0, abs(ref_tnear_x)) <= TOL
            assert abs(batch[1].rear_axle.x - 0.3) <= TOL

        # 2. LQRTracker with huge unwrapped reference heading (h_base = 1e6 rad) across CPP=1, CPP=0, non-diag Q
        h_base = 1e6
        lqr_states = [
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(10.0 * 0.1 * k * math.cos(h_base), 10.0 * 0.1 * k * math.sin(h_base), h_base),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(k * 100_000),
            )
            for k in range(25)
        ]
        lqr_traj = InterpolatedTrajectory(lqr_states)
        ego_init = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(-0.25 * math.sin(h_base), 0.25 * math.cos(h_base), h_base + 0.03),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
        )
        cur_it = SimulationIteration(TimePoint(0), 0)
        next_it = SimulationIteration(TimePoint(100_000), 1)
        q_diag = np.diag([1.0, 10.0, 0.0])
        q_nondiag = np.array([[1.0, 0.05, 0.0], [0.05, 10.0, 0.0], [0.0, 0.0, 0.0]])

        for q_mat in (q_diag, q_nondiag):
            outs = {}
            for cpp_flag in ("1", "0"):
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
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
                tracker._q_lateral = q_mat.copy()
                cmd = tracker.track_trajectory(cur_it, next_it, ego_init, lqr_traj)
                outs[cpp_flag] = (float(cmd.rear_axle_acceleration_2d.x), float(cmd.tire_steering_rate))
            assert abs(outs["1"][0] - outs["0"][0]) <= TOL
            assert abs(outs["1"][1] - outs["0"][1]) <= TOL

        # Also compare huge h_base=1e6 against exact reduced heading in [-pi, pi)
        with mp.workdps(80):
            h_red_mp = mp.fmod(mp.mpf(h_base) + mp.pi, 2 * mp.pi)
            if h_red_mp < 0:
                h_red_mp += 2 * mp.pi
            h_red = float(h_red_mp - mp.pi)
        lqr_states_red = [
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(10.0 * 0.1 * k * math.cos(h_red), 10.0 * 0.1 * k * math.sin(h_red), h_red),
                vehicle_parameters=vp,
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(k * 100_000),
            )
            for k in range(25)
        ]
        dh_exact = (h_base + 0.03) - h_base
        ego_init_red = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(-0.25 * math.sin(h_red), 0.25 * math.cos(h_red), h_red + dh_exact),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
        )
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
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
            cmd_huge = tracker.track_trajectory(cur_it, next_it, ego_init, lqr_traj)
            cmd_red = tracker.track_trajectory(cur_it, next_it, ego_init_red, InterpolatedTrajectory(lqr_states_red))
            assert abs(float(cmd_huge.tire_steering_rate) - float(cmd_red.tire_steering_rate)) <= TOL

        # 3. NaN-safe exact_obb_intersects, exact_obb_distance, exact_swept_obb_ttc (stationary & moving)
        nan = float("nan")
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            assert exact_obb_intersects(nan, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0) is False
            assert exact_obb_intersects(0.0, 0.0, nan, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0) is False
            assert math.isnan(exact_obb_distance(nan, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0))
            assert math.isnan(exact_obb_distance(0.0, 0.0, nan, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0))
            assert exact_swept_obb_ttc(nan, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 10.0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 5.0) is None
            assert exact_swept_obb_ttc(nan, 0.0, 0.0, 4.0, 2.0, 5.0, 0.0, 10.0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 5.0) is None
            assert exact_swept_obb_ttc(0.0, 0.0, 0.0, 4.0, 2.0, 5.0, 0.0, 10.0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, nan) is None


def test_round7_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 7 findings.

    Covers:
    1. exact_geom.cpp geomset_dist_geomset when self_kind==2 meets unmaterialized lazy kind==2 box (|h| > 1e6).
    2. CorridorSliceView (build_from_precomputed & build_tail_flat) closed-loop is_closed handling
       (no false square caps + exact closing round join).
    3. exact_ego_delta_v cancellation-free angle difference up to 1e100 and (1e308, -1e308) vs 400-digit mpmath.
    4. Large-heading cancellation-free relative heading in IDMAgentManager, IDMPlanner,
       get_velocity_curvature_profiles_with_derivatives_from_poses, and compute_steering_angle_feedback.
    """
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_ego_delta_v
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        compute_steering_angle_feedback,
        get_velocity_curvature_profiles_with_derivatives_from_poses,
    )
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    monkeypatch.setenv("NUPLAN_FAST", "1")
    vp = get_pacifica_parameters()

    def _reduce_mp(h: float) -> float:
        with mp.workdps(100):
            r = mp.fmod(mp.mpf(h) + mp.pi, 2 * mp.pi)
            if r < 0:
                r += 2 * mp.pi
            return float(r - mp.pi)

    with math_mode("math_exact"):
        # 1 & 4a. IDMAgentManager with large headings (|h| = 1000001, 1e8, 1e12 -> self_kind==2 vs lazy kind==2)
        def _make_lane(lid: str, pts: list[StateSE2]) -> SimpleNamespace:
            return SimpleNamespace(
                id=lid,
                baseline_path=SimpleNamespace(discrete_path=pts),
                speed_limit_mps=10.0,
                outgoing_edges=[],
                incoming_edges=[],
                stop_lines=[],
            )

        ego_far = EgoState.build_from_rear_axle(
            StateSE2(-100.0, 0.0, 0.0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(0.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1_000_000),
        )
        for h_lead in (1_000_001.0, 1e8, 1e12):
            h_red = _reduce_mp(h_lead)

            def _step_pair(h_val: float, cpp_flag: str) -> tuple[float, float]:
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                a1 = IDMAgent(
                    0,
                    IDMInitialState(
                        SceneObjectMetadata(0, "f1", 1, "a1"),
                        TrackedObjectType.VEHICLE,
                        OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
                        StateVector2D(8.0, 0.0),
                        0.0,
                        None,
                    ),
                    [_make_lane("l1", [StateSE2(float(i), 0.0, 0.0) for i in range(60)])],
                    IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
                    5.0,
                )
                a2 = IDMAgent(
                    0,
                    IDMInitialState(
                        SceneObjectMetadata(0, "f2", 2, "a2"),
                        TrackedObjectType.VEHICLE,
                        OrientedBox(StateSE2(15.0, 0.0, h_val), 4.5, 2.0, 1.5),
                        StateVector2D(3.0, 0.0),
                        0.0,
                        None,
                    ),
                    [_make_lane("l2", [StateSE2(15.0 + float(i) * math.cos(h_val), float(i) * math.sin(h_val), h_val) for i in range(30)])],
                    IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
                    5.0,
                )
                occ = STRTreeOccupancyMap({"a1": a1.projected_footprint, "a2": a2.projected_footprint})
                mgr = IDMAgentManager({"a1": a1, "a2": a2}, occ, map_api=None)
                mgr.propagate_agents(ego_far, 0.2, 0, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], radius=100.0)
                return float(a1.progress), float(a1.velocity)

            ref_p, ref_v = _step_pair(h_red, "0")
            for cpp_flag in ("1", "0"):
                got_p, got_v = _step_pair(h_lead, cpp_flag)
                assert abs(got_p - ref_p) <= TOL
                assert abs(got_v - ref_v) <= TOL

        # 2. Closed 40m square loop CorridorSliceView (build_from_precomputed & build_tail_flat)
        pstates = []
        prog = 0.0
        for i in range(10):
            pstates.append(ProgressStateSE2(progress=prog, x=float(i), y=0.0, heading=0.0))
            prog += 1.0
        for i in range(10):
            pstates.append(ProgressStateSE2(progress=prog, x=10.0, y=float(i), heading=math.pi / 2.0))
            prog += 1.0
        for i in range(10):
            pstates.append(ProgressStateSE2(progress=prog, x=10.0 - float(i), y=10.0, heading=math.pi))
            prog += 1.0
        for i in range(10):
            pstates.append(ProgressStateSE2(progress=prog, x=0.0, y=10.0 - float(i), heading=-math.pi / 2.0))
            prog += 1.0
        pstates.append(ProgressStateSE2(progress=prog, x=0.0, y=0.0, heading=0.0))
        path_loop = InterpolatedPath(pstates)
        ego_box = OrientedBox(StateSE2(5.0, 0.0, 0.0), 4.0, 2.0, 1.5)

        occ_out = STRTreeOccupancyMap({})
        occ_out._get_fast_index()
        occ_out._fast_index.upsert_box("ego", ego_box)
        occ_out._fast_index.upsert_box("ped_out", OrientedBox(StateSE2(-1.14, -1.14, 0.0), 0.1, 0.1, 1.7))
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        cpp = get_fast_sim_cpp()
        assert occ_out._fast_index.planner_corridor_query_nearest_path(
            "ego", path_loop, 0.0, 40.0, 1.15, ego_box, cpp, STRTreeOccupancyMap
        ) is None

        occ_in = STRTreeOccupancyMap({})
        occ_in._get_fast_index()
        occ_in._fast_index.upsert_box("ego", ego_box)
        occ_in._fast_index.upsert_box("ped_in", OrientedBox(StateSE2(-0.8, -0.8, 0.0), 0.1, 0.1, 1.7))
        r_slice = occ_in._fast_index.planner_corridor_query_nearest_path(
            "ego", path_loop, 0.0, 40.0, 1.15, ego_box, cpp, STRTreeOccupancyMap
        )
        fake_ag = SimpleNamespace(
            _state=SimpleNamespace(progress=0.0),
            _path=path_loop,
            _fast_half_l=0.0,
            _fast_path_start=0.0,
            _fast_path_end=40.0,
            _fast_get_path_to_go_buffer=lambda: LineString(path_loop._xy_arr).buffer(1.15, cap_style=2),
        )
        r_tail = occ_in._fast_index.corridor_query_nearest_path("ego", fake_ag, 1.15, cpp, STRTreeOccupancyMap, exact_mode=True)
        monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
        r_py = occ_in._fast_index.planner_corridor_query_nearest(
            "ego", path_loop._xy_arr, 1.15, ego_box, lambda: LineString(path_loop._xy_arr).buffer(1.15, cap_style=3), None, STRTreeOccupancyMap
        )
        assert r_slice is not None and r_tail is not None and r_py is not None
        assert r_slice[0] == "ped_in" and r_tail[0] == "ped_in" and r_py[0] == "ped_in"
        assert abs(r_slice[2] - r_py[2]) <= TOL and abs(r_tail[2] - r_py[2]) <= TOL

        # 3. exact_ego_delta_v with huge headings up to 1e100 and (1e308, -1e308) vs 400-digit mpmath
        for eh, oh in ((1e6, 0.3), (1e12, 1e12 + 0.5), (1e100, 0.1), (1e308, -1e308)):
            got_dv = exact_ego_delta_v(10.0, eh, 4.0, oh, 2000.0, 1500.0)
            with mp.workdps(400):
                two_pi = 2 * mp.pi
                e_r = mp.fmod(mp.mpf(eh), two_pi)
                o_r = mp.fmod(mp.mpf(oh), two_pi)
                d = mp.fmod(e_r - o_r + mp.pi, two_pi)
                if d < 0:
                    d += two_pi
                d -= mp.pi
                es, os_v = mp.mpf(10.0), mp.mpf(4.0)
                v_comp = mp.sqrt(es * es + os_v * os_v - 2 * es * os_v * mp.cos(d))
                ref_dv = float((mp.mpf(1500.0) / mp.mpf(3500.0)) * v_comp)
            assert abs(got_dv - ref_dv) / max(1.0, abs(ref_dv)) <= TOL

        # 4b. IDMPlanner large lead heading & tracker_utils large pose heading cancellation
        path_se2 = [StateSE2(float(i), 0.0, 0.0) for i in range(60)]
        ego_p = EgoState.build_from_rear_axle(
            StateSE2(0.0, 0.0, 0.0),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
        )
        for h_lead in (5e5, 1e8, 1e12):
            h_red = _reduce_mp(h_lead)

            def _run_idm_planner(h_val: float, cpp_flag: str) -> float:
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                planner = IDMPlanner(
                    target_velocity=10.0,
                    min_gap_to_lead_agent=1.0,
                    headway_time=1.5,
                    accel_max=1.5,
                    decel_max=3.0,
                    planned_trajectory_samples=10,
                    planned_trajectory_sample_interval=0.2,
                    occupancy_map_radius=50.0,
                )
                planner._ego_path = create_path_from_se2(path_se2)
                planner._ego_path_linestring = path_to_linestring(path_se2)
                lead_box = OrientedBox(StateSE2(12.0, 0.0, h_val), 4.5, 2.0, 1.5)
                occ_p = STRTreeOccupancyMap({"lead": lead_box.geometry})
                lead_obj = SimpleNamespace(box=lead_box, center=lead_box.center, velocity=StateVector2D(3.0, 0.0))
                traj = planner._get_planned_trajectory(ego_p, occ_p, {"lead": lead_obj})
                return float(traj.get_sampled_trajectory()[-1].dynamic_car_state.rear_axle_velocity_2d.x)

            ref_pv = _run_idm_planner(h_red, "0")
            for cpp_flag in ("1", "0"):
                assert abs(_run_idm_planner(h_lead, cpp_flag) - ref_pv) <= TOL

        # 4c. tracker_utils large heading cancellation
        h_big = np.array([1e6 + 0.01 * i for i in range(6)], dtype=np.float64)
        h_small = np.array([_reduce_mp(float(h)) for h in h_big], dtype=np.float64)
        poses_big = np.column_stack([np.arange(6, dtype=np.float64), np.zeros(6), h_big])
        poses_small = np.column_stack([np.arange(6, dtype=np.float64), np.zeros(6), h_small])
        v_b, a_b, k_b, dk_b = get_velocity_curvature_profiles_with_derivatives_from_poses(0.1, poses_big, 1.0, 1.0)
        v_s, a_s, k_s, dk_s = get_velocity_curvature_profiles_with_derivatives_from_poses(0.1, poses_small, 1.0, 1.0)
        assert float(np.max(np.abs(v_b - v_s))) <= TOL
        assert float(np.max(np.abs(a_b - a_s))) <= TOL
        assert float(np.max(np.abs(k_b - k_s))) <= TOL
        assert float(np.max(np.abs(dk_b - dk_s))) <= TOL
        fb_big = compute_steering_angle_feedback(np.array([0.0, 0.0, h_big[0]]), np.array([0.0, 0.0, h_big[1]]), 2.0, 0.5)
        fb_small = compute_steering_angle_feedback(np.array([0.0, 0.0, h_small[0]]), np.array([0.0, 0.0, h_small[1]]), 2.0, 0.5)
        assert abs(fb_big - fb_small) <= TOL


def test_round8_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 8 findings.

    Covers:
    1. exact_idm_solve large-dt switching across gap==s0 & -dmax (RK5 event localization + tight rtol).
    2. exact_kinematic_bicycle_step huge tau_s steering saturation (cancellation-free log1p t_sat).
    3. Multi-revolution InterpolatedPath & InterpolatedTrajectory wrap-free shortest-arc heading
       interpolation (5,000 revolutions <= 1e-12 vs exact local shortest-arc mpmath).
    """
    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_idm_solve, exact_kinematic_bicycle_step
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    monkeypatch.setenv("NUPLAN_FAST", "1")
    vp = get_pacifica_parameters()

    with math_mode("math_exact"):
        # 1. exact_idm_solve large-dt crossing gap==s0 & -dmax (exact 40-digit reference values)
        idm_refs = [
            (
                (0.0, 23.253152173255184, 47.97319756497627, 23.754851351408256, 0.0, 15.661213242668182, 0.9609253110579581, 1.7963331061790029, 0.592635379492926, 4.982371372956257, 5.534332531698115),
                92.71240695633655,
                6.702913559299464,
            ),
            (
                (0.0, 8.436054802156134, 27.81258059219505, 12.95217376454833, 0.0, 10.886342575594774, 2.994979569959273, 0.61578416194574, 0.8782875068268553, 2.4697618223496343, 4.975756574338114),
                44.81503788669036,
                7.545960122596044,
            ),
            (
                (0.0, 12.0, 30.0, 22.0, 0.0, 15.0, 0.5, 1.2, 1.5, 5.0, 5.0),
                42.66239203046042,
                0.3636577604863616,
            ),
        ]
        for args, ref_x, ref_v in idm_refs:
            for cpp_flag in ("1", "0"):
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                gx, gv = exact_idm_solve(*args)
                assert abs(gx - ref_x) <= TOL
                assert abs(gv - ref_v) <= TOL

        # 2. exact_kinematic_bicycle_step huge tau_s=1e10 steering saturation vs 45-digit mpmath
        b_args = (0.3, 25.0, 0.0, 0.0, 0.0, 2.1e10, 1.0, 3.089, 1.0471975511965976, 0.2, 1e10)
        with mp.workdps(45):
            h0m, v0m, dtm, wbm, maxsam, tausm = [mp.mpf(z) for z in (0.3, 25.0, 1.0, 3.089, 1.0471975511965976, 1e10)]
            d_sa_m = mp.mpf(2.1e10) * dtm
            t_sat_m = -tausm * mp.log1p(-maxsam / d_sa_m)
            # Constant speed v=25: theta(t) = h0 + (v/wb) * int_0^t tan(sa(u)) du
            def sa_m(u: mp.mpf) -> mp.mpf:
                return maxsam if u >= t_sat_m else d_sa_m * (-mp.expm1(-u / tausm))
            th_sat = h0m + (v0m / wbm) * mp.quad(lambda u: mp.tan(sa_m(u)), [0, t_sat_m])
            th_end = th_sat + (v0m / wbm) * mp.tan(maxsam) * (dtm - t_sat_m)
            ref_h = float((th_end + mp.pi) % (2 * mp.pi) - mp.pi)
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            res = exact_kinematic_bicycle_step(*b_args)
            dh = abs(res[2] - ref_h)
            assert min(dh, abs(dh - 2.0 * math.pi)) <= TOL

        # 3. Multi-revolution InterpolatedPath (25,000 pts = ~5,000 rev) & InterpolatedTrajectory (5,000 pts)
        with mp.workdps(60):
            step = mp.mpf("1.25")
            pstates = [
                ProgressStateSE2(
                    progress=float(k),
                    x=float(k),
                    y=0.0,
                    heading=float((mp.mpf(k) * step + mp.pi) % (2 * mp.pi) - mp.pi),
                )
                for k in range(25000)
            ]
            path = InterpolatedPath(pstates)
            for q in (500.3, 5000.7, 15000.25, 24998.6):
                st = path.get_state_at_progress(q)
                k_lo = int(math.floor(q))
                h_lo = mp.mpf(pstates[k_lo].heading)
                h_hi = mp.mpf(pstates[k_lo + 1].heading)
                dh_m = (h_hi - h_lo + mp.pi) % (2 * mp.pi) - mp.pi
                h_ref = (h_lo + mp.mpf(q - k_lo) * dh_m + mp.pi) % (2 * mp.pi) - mp.pi
                err_h = float(abs((mp.mpf(st.heading) - h_ref + mp.pi) % (2 * mp.pi) - mp.pi))
                assert err_h <= TOL

            estates = [
                EgoState.build_from_rear_axle(
                    StateSE2(float(k), 0.0, pstates[k].heading),
                    vehicle_parameters=vp,
                    rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                    rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                    tire_steering_angle=0.0,
                    time_point=TimePoint(k * 100_000),
                )
                for k in range(5000)
            ]
            traj = InterpolatedTrajectory(estates)
            for qk in (500.3, 2500.7):
                t_us = int(round(qk * 100_000))
                st = traj.get_state_at_time(TimePoint(t_us))
                k_lo = t_us // 100_000
                alpha = mp.mpf(t_us - k_lo * 100_000) / mp.mpf(100_000)
                h_lo = mp.mpf(estates[k_lo].rear_axle.heading)
                h_hi = mp.mpf(estates[k_lo + 1].rear_axle.heading)
                dh_m = (h_hi - h_lo + mp.pi) % (2 * mp.pi) - mp.pi
                h_ref = (h_lo + alpha * dh_m + mp.pi) % (2 * mp.pi) - mp.pi
                err_h = float(abs((mp.mpf(st.rear_axle.heading) - h_ref + mp.pi) % (2 * mp.pi) - mp.pi))
                assert err_h <= TOL


def test_round9_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 9 findings.

    Covers:
    1. exact_idm_solve strictly-interior point within eps of -dmax curving upward (never misclassified
       as DecelSat or same-sign bisected).
    2. exact_idm_solve narrow interior saturation dip not coinciding with theta=0.5 midpoint.
    3. exact_swept_obb_ttc 106-bit DoubleDouble SAT projection under near-parallel motion
       (v_lat down to 1e-13 m/s <= 1e-12 vs 100-digit mpmath).
    4. extract_tracks_info_excluding_collided_tracks using exact_agent_relative_angle in math_exact
       mode (no arccos(>1.0) -> NaN dropping dead-ahead agents).
    """
    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_idm_solve, exact_swept_obb_ttc
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        extract_tracks_info_excluding_collided_tracks,
    )
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

    monkeypatch.setenv("NUPLAN_FAST", "1")
    vp = get_pacifica_parameters()

    with math_mode("math_exact"):
        # 1. R9-M1: strictly interior a_raw = -dmax + 9.992e-14 curving upward (dt=0.1, 0.5)
        m1_args_05 = (0.0, 5.361150478298705, 12.211185903581145, 30.0, 0.0, 15.0, 2.0, 1.5, 1.5, 3.0, 0.5)
        ref_m1_x, ref_m1_v = 2.3152346548504195, 3.9367502357744479
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            gx, gv = exact_idm_solve(*m1_args_05)
            assert abs(gx - ref_m1_x) <= TOL
            assert abs(gv - ref_m1_v) <= TOL

        # 2. R9-M2: narrow interior dip below -dmax on [0.083*h, 0.358*h] (missed by midpoint-only check)
        m2_args = (
            0.0,
            5.362243148534477,
            12.213138622656631,
            30.0,
            0.0,
            15.0,
            2.0,
            1.5,
            1.5,
            3.0,
            0.0016554598312944926,
        )
        ref_m2_x, ref_m2_v = 0.0088728673175511689, 5.3572767703212216
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            gx, gv = exact_idm_solve(*m2_args)
            assert abs(gx - ref_m2_x) <= TOL
            assert abs(gv - ref_m2_v) <= TOL

        # 3. R9-M3: near-parallel swept-OBB TTC with v_lat down to 1e-13 m/s vs 100-digit mpmath
        ah = 0.7590122149999999
        bh = ah
        al = bl = 5.0
        aw = bw = 2.0
        ca, sa = math.cos(ah), math.sin(ah)
        for v_lat in (1e-4, 1e-6, 1e-9, 1e-13):
            # Ego at (0, 0) moving along heading at 15 m/s; target ahead 30m + lateral offset 2.0 + 2*v_lat
            ax, ay = 0.0, 0.0
            avx, avy = 15.0 * ca, 15.0 * sa
            bx = 30.0 * ca - (2.0 + 2.0 * v_lat) * sa
            by = 30.0 * sa + (2.0 + 2.0 * v_lat) * ca
            bvx = 1.4 * ca + v_lat * sa
            bvy = 1.4 * sa - v_lat * ca
            with mp.workdps(100):
                p0x_m = mp.mpf(bx) - mp.mpf(ax)
                p0y_m = mp.mpf(by) - mp.mpf(ay)
                vrx_m = mp.mpf(bvx) - mp.mpf(avx)
                vry_m = mp.mpf(bvy) - mp.mpf(avy)
                uax_m, uay_m = mp.cos(mp.mpf(ah)), mp.sin(mp.mpf(ah))
                ubx_m, uby_m = mp.cos(mp.mpf(bh)), mp.sin(mp.mpf(bh))
                c_m = abs(uax_m * ubx_m + uay_m * uby_m)
                s_m = abs(uay_m * ubx_m - uax_m * uby_m)
                hla_m, hwa_m = mp.mpf(al) / 2, mp.mpf(aw) / 2
                hlb_m, hwb_m = mp.mpf(bl) / 2, mp.mpf(bw) / 2
                t_en, t_ex = mp.mpf(0), mp.inf
                for nx_m, ny_m, r_m in (
                    (uax_m, uay_m, hla_m + hlb_m * c_m + hwb_m * s_m),
                    (-uay_m, uax_m, hwa_m + hlb_m * s_m + hwb_m * c_m),
                    (ubx_m, uby_m, hlb_m + hla_m * c_m + hwa_m * s_m),
                    (-uby_m, ubx_m, hwb_m + hla_m * s_m + hwa_m * c_m),
                ):
                    a0_m = nx_m * p0x_m + ny_m * p0y_m
                    b0_m = nx_m * vrx_m + ny_m * vry_m
                    lo_m, hi_m = (-r_m - a0_m) / b0_m, (r_m - a0_m) / b0_m
                    if lo_m > hi_m:
                        lo_m, hi_m = hi_m, lo_m
                    if lo_m > t_en:
                        t_en = lo_m
                    if hi_m < t_ex:
                        t_ex = hi_m
                ref_ttc = float(t_en)
            for cpp_flag in ("1", "0"):
                monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
                got_ttc = exact_swept_obb_ttc(ax, ay, ah, al, aw, avx, avy, bx, by, bh, bl, bw, bvx, bvy, 5.0)
                assert got_ttc is not None
                assert abs(got_ttc - ref_ttc) <= TOL

        # 4. R9-M4: extract_tracks_info_excluding_collided_tracks never drops dead-ahead agent via arccos(>1.0)
        class _StubMap:
            def is_in_layer(self, pt: object, layer: object) -> bool:
                return False

        theta = 0.000123456789
        ego_ahead = EgoState.build_from_rear_axle(
            StateSE2(0.0, 0.0, theta),
            vehicle_parameters=vp,
            rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1_000_000),
        )
        lead_dead_ahead = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(20.0 * math.cos(theta), 20.0 * math.sin(theta), theta), 4.5, 2.0, 1.5),
            StateVector2D(5.0, 0.0),
            SceneObjectMetadata(1_000_000, "ahead_0", 1, "ahead_0"),
        )
        poses_out, _, boxes_out = extract_tracks_info_excluding_collided_tracks(
            [ego_ahead],
            np.array([1_000_000], dtype=np.int64),
            [DetectionsTracks(TrackedObjects([lead_dead_ahead]))],
            [],
            [1_000_000],
            _StubMap(),  # type: ignore[arg-type]
        )
        assert len(poses_out[0]) == 1 and len(boxes_out[0]) == 1

