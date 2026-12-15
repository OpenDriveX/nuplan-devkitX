"""Exact-math (106-bit DD & 140-dps Arb) conditioning tests for LQR, SavGol, Bicycle ODE, and +-pi reduction."""

from __future__ import annotations

import math

import flint
import numpy as np
import pytest

from nuplan._fast.config import math_mode
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


# ---------------------------------------------------------------------------
# Major #3: math_exact float64 guard blind spots -> DD fallback
# ---------------------------------------------------------------------------
def test_major3_vel_accel_near_orthogonal_large_dxy_cancellation():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 60
    m = 8
    dt = 0.1
    jp = 1e-4
    # Large dxy (~1e8) nearly orthogonal to heading so di = dx*cos(h) + dy*sin(h) ~ 1e-4
    h0 = 0.7
    hdg = np.full(m, h0, dtype=np.float64)
    scale = 1e8
    dx = -scale * math.sin(h0) + 1e-4 * math.cos(h0)
    dy = scale * math.cos(h0) + 1e-4 * math.sin(h0)
    dxy = np.tile(np.array([dx, dy], dtype=np.float64), (m, 1))
    from nuplan._fast.exact_math import exact_fit_vel_accel

    _v0, _acc, vel = exact_fit_vel_accel(dxy, hdg, dt, jp)

    # 60-digit Arb exact reference for constant d_i
    ah = flint.arb(h0)
    ad = flint.arb(dx) * ah.cos() + flint.arb(dy) * ah.sin()
    ref_v = float(ad / flint.arb(dt))
    rel_err = abs(float(vel[0]) - ref_v) / max(abs(ref_v), 1e-30)
    assert rel_err < 1e-12, f"rel_err={rel_err}"


def test_major3_lateral_lqr_numer_and_scurve_cancellation():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 60
    dt = 0.1
    wb = 3.0
    horizon = 20

    # Case 1: oscillating large-curvature S-curve causing g0/g1 internal cancellation
    vels = np.full(horizon, 12.0, dtype=np.float64)
    curvs = np.array([15.0 if k % 2 == 0 else -15.0 for k in range(horizon)], dtype=np.float64)
    got_s = cpp.lqr_lateral_exact_c(0.0, 0.0, 0.0, vels, curvs, dt, wb, 1.0, 1.0, 1.0, 1.0)

    # 60-digit Arb ZOH exact reference
    def arb_lqr(lat_e, hdg_e, sa, v_arr, k_arr, q0, q1, q2, r):
        adt = flint.arb(dt)
        awb = flint.arb(wb)
        a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = flint.arb(0)
        for v, kap in zip(v_arr, k_arr):
            vdt = flint.arb(float(v)) * adt
            vdt_l = vdt / awb
            p02 = flint.arb(0.5) * vdt * vdt_l
            a02 = a02 + vdt * a12 + p02
            a01 = a01 + vdt
            a12 = a12 + vdt_l
            b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt / flint.arb(6)
            b1 = b1 + vdt_l * b2 + vdt_l * adt * flint.arb(0.5)
            b2 = b2 + adt
            g0 = g0 + vdt * g1 - flint.arb(0.5) * vdt * vdt * flint.arb(float(kap))
            g1 = g1 - vdt * flint.arb(float(kap))
        e0 = flint.arb(lat_e) + a01 * flint.arb(hdg_e) + a02 * flint.arb(sa) + g0
        e1 = flint.arb(hdg_e) + a12 * flint.arb(sa) + g1
        e2 = flint.arb(sa)
        denom = b0 * b0 * flint.arb(q0) + b1 * b1 * flint.arb(q1) + b2 * b2 * flint.arb(q2) + flint.arb(r)
        numer = b0 * flint.arb(q0) * e0 + b1 * flint.arb(q1) * e1 + b2 * flint.arb(q2) * e2
        return float(-(numer / denom))

    ref_s = arb_lqr(0.0, 0.0, 0.0, vels, curvs, 1.0, 1.0, 1.0, 1.0)
    assert abs(got_s - ref_s) / max(abs(ref_s), 1e-30) < 1e-12

    # Case 2: near-complete cancellation in numer = b0*q0*e0 + b1*q1*e1 + b2*q2*e2
    vels2 = np.full(10, 10.0, dtype=np.float64)
    curvs2 = np.zeros(10, dtype=np.float64)
    adt = flint.arb(dt)
    a01 = flint.arb(10) * flint.arb(10.0) * adt
    lat_e = -1.0 * (float(a01) * 0.5) - 0.123456789
    got_n = cpp.lqr_lateral_exact_c(lat_e, 0.5, -0.05, vels2, curvs2, dt, wb, 10.0, 10.0, 1.0, 1.0)
    ref_n = arb_lqr(lat_e, 0.5, -0.05, vels2, curvs2, 10.0, 10.0, 1.0, 1.0)
    assert abs(got_n - ref_n) / max(abs(ref_n), 1e-30) < 1e-12


def test_major3_bicycle_large_dth_falls_back_to_dd():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 60
    # Verifier 1 exact repro: v0=5000, wb=0.05, sa=1.4, dt=4.9
    h0, v0, a0, sa0 = 0.25, 5000.0, 0.0, 1.4
    wb, dt = 0.05, 4.9
    _dx, _dy, nh, _nv, _na, _nsa, _nsr, _nav, _naa = cpp.kinematic_bicycle_step_exact_c(
        h0, v0, a0, sa0, 0.0, 0.0, dt, wb, 1.5, 0.0, 0.0
    )
    ds = flint.arb(v0) * flint.arb(dt)
    kap = flint.arb(sa0).tan() / flint.arb(wb)
    dth = kap * ds
    two_pi = flint.arb(2) * flint.arb.pi()
    h_raw = flint.arb(h0) + dth
    # Wrap to [-pi, pi)
    k = (h_raw + flint.arb.pi()) / two_pi
    h_ref = float(h_raw - flint.arb(int(math.floor(float(k)))) * two_pi)
    dh = abs(nh - h_ref)
    dh = min(dh, abs(dh - 2.0 * math.pi))
    assert dh < 1e-12, f"h_err={dh}"


# ---------------------------------------------------------------------------
# Minor #2: LQRTracker exceptions on NaN trajectory & span_us < step_us
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_minor2_lqr_tracker_exceptions(mode):
    vp = get_pacifica_parameters()

    def mk(x, t_us):
        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x, 0.0, 0.0),
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(t_us),
            vehicle_parameters=vp,
        )

    tracker = LQRTracker([1.0], [1.0], [1.0, 1.0, 1.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2)
    with math_mode(mode):
        # NaN trajectory pose -> numpy.linalg.LinAlgError
        bad_traj = InterpolatedTrajectory([mk(float("nan") if k == 0 else k * 0.5, k * 100_000) for k in range(20)])
        with pytest.raises(np.linalg.LinAlgError):
            tracker.track_trajectory(
                SimulationIteration(TimePoint(0), 0),
                SimulationIteration(TimePoint(100_000), 1),
                mk(float("nan"), 0),
                bad_traj,
            )

        # span_us < step_us -> AssertionError
        short_traj = InterpolatedTrajectory([mk(0.0, 0), mk(0.1, 50_000)])
        with pytest.raises(AssertionError):
            tracker.track_trajectory(
                SimulationIteration(TimePoint(0), 0),
                SimulationIteration(TimePoint(50_000), 1),
                mk(0.0, 0),
                short_traj,
            )


# ---------------------------------------------------------------------------
# Round 2 Major #1: exact_lqr.cpp finite-difference & sign-reversal DD guards
# ---------------------------------------------------------------------------
def _arb_solve_symmetric_spd(mat_rows: list[list[flint.arb]], rhs: list[flint.arb]) -> list[flint.arb]:
    """Exact 60-digit Arb Cholesky/LDLT solver for small SPD matrices."""
    n = len(rhs)
    a = [[x for x in row] for row in mat_rows]
    b = [x for x in rhs]
    for i in range(n):
        piv = a[i][i]
        for j in range(i + 1, n):
            fac = a[j][i] / piv
            if fac != 0:
                for k in range(i + 1, n):
                    a[j][k] = a[j][k] - fac * a[i][k]
                b[j] = b[j] - fac * b[i]
    x = [flint.arb(0)] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s = s - a[i][k] * x[k]
        x[i] = s / a[i][i]
    return x


@pytest.mark.parametrize("v_base", [30.0, 1e8])
def test_r2_major1_vel_accel_finite_diff_cancellation(v_base):
    flint.ctx.dps = 60
    from nuplan._fast.exact_math import exact_fit_vel_accel

    m = 10
    dt = 0.1
    jp = 1e-4
    hdg = np.zeros(m, dtype=np.float64)
    v_true = np.array([v_base + 1e-4 * math.sin(0.7 * i) for i in range(m)], dtype=np.float64)
    dxy = np.zeros((m, 2), dtype=np.float64)
    dxy[:, 0] = v_true * dt
    _v0, acc, vel = exact_fit_vel_accel(dxy, hdg, dt, jp)

    # 60-digit Arb reference for pentadiagonal (dt^2 I + (jp/dt^2) D2^T D2) v = dt * d
    adt = flint.arb(dt)
    dt2 = adt * adt
    w = flint.arb(jp) / dt2
    mat = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        mat[i][i] = dt2
    for k in range(m - 2):
        coeffs = [(k, flint.arb(1)), (k + 1, flint.arb(-2)), (k + 2, flint.arb(1))]
        for r, cr in coeffs:
            for c, cc in coeffs:
                mat[r][c] = mat[r][c] + w * cr * cc
    rhs = [adt * flint.arb(float(dxy[i, 0])) for i in range(m)]
    ref_v = _arb_solve_symmetric_spd(mat, rhs)
    ref_a = [(ref_v[i + 1] - ref_v[i]) / adt for i in range(m - 1)]

    for i in range(m):
        rv = float(ref_v[i])
        assert abs(float(vel[i]) - rv) / max(abs(rv), 1e-30) < 1e-12
    for i in range(m - 1):
        ra = float(ref_a[i])
        assert abs(float(acc[i]) - ra) / max(abs(ra), 1e-30) < 1e-12


def test_r2_major1_vel_accel_near_threshold_orthogonal_dxy():
    flint.ctx.dps = 60
    from nuplan._fast.exact_math import exact_fit_vel_accel

    m = 8
    dt = 0.1
    jp = 1e-4
    h0 = math.pi / 4.0
    hdg = np.full(m, h0, dtype=np.float64)
    ortho = 1e8
    para = 1.5e4
    dx = -ortho * math.sin(h0) + para * math.cos(h0)
    dy = ortho * math.cos(h0) + para * math.sin(h0)
    dxy = np.tile(np.array([dx, dy], dtype=np.float64), (m, 1))
    _v0, acc, _vel = exact_fit_vel_accel(dxy, hdg, dt, jp)
    # Constant d_i -> exact acceleration is identically 0.0
    assert float(np.max(np.abs(acc))) < 1e-12


@pytest.mark.parametrize("k_base", [1e4, 1e6])
def test_r2_major1_curv_rate_finite_diff_cancellation(k_base):
    flint.ctx.dps = 60
    from nuplan._fast.exact_math import exact_fit_curv_rate

    m = 10
    dt = 0.1
    crp = 1e-4
    icp = 0.0
    vel = np.full(m, 10.0, dtype=np.float64)
    k_true = np.array([k_base + 1e-4 * math.sin(0.5 * i) for i in range(m)], dtype=np.float64)
    dhdg = k_true * vel * dt
    _k0, crate, curv = exact_fit_curv_rate(dhdg, vel, dt, crp, icp)

    adt = flint.arb(dt)
    w = flint.arb(crp) / (adt * adt)
    mat = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    rhs = []
    for i in range(m):
        vdt = flint.arb(float(vel[i])) * adt
        mat[i][i] = vdt * vdt
        rhs.append(vdt * flint.arb(float(dhdg[i])))
    for k in range(m - 1):
        mat[k][k] = mat[k][k] + w
        mat[k + 1][k + 1] = mat[k + 1][k + 1] + w
        mat[k][k + 1] = mat[k][k + 1] - w
        mat[k + 1][k] = mat[k + 1][k] - w
    ref_k = _arb_solve_symmetric_spd(mat, rhs)
    ref_cr = [(ref_k[i + 1] - ref_k[i]) / adt for i in range(m - 1)]

    for i in range(m):
        rk = float(ref_k[i])
        assert abs(float(curv[i]) - rk) / max(abs(rk), 1e-30) < 1e-12
    for i in range(m - 1):
        rc = float(ref_cr[i])
        assert abs(float(crate[i]) - rc) / max(abs(rc), 1e-30) < 1e-12


def test_r2_major1_lateral_lqr_alternating_sign_velocity_cancellation():
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 60
    dt = 0.1
    wb = 3.0
    vels = np.array([1.0, 1e8, -2e8, 1e8], dtype=np.float64)
    curvs = np.zeros(4, dtype=np.float64)
    got = cpp.lqr_lateral_exact_c(0.5, 0.1, 0.05, vels, curvs, dt, wb, 1.0, 1.0, 1.0, 1.0)

    adt = flint.arb(dt)
    awb = flint.arb(wb)
    a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = flint.arb(0)
    for v, kap in zip(vels, curvs):
        vdt = flint.arb(float(v)) * adt
        vdt_l = vdt / awb
        p02 = flint.arb(0.5) * vdt * vdt_l
        a02 = a02 + vdt * a12 + p02
        a01 = a01 + vdt
        a12 = a12 + vdt_l
        b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt / flint.arb(6)
        b1 = b1 + vdt_l * b2 + vdt_l * adt * flint.arb(0.5)
        b2 = b2 + adt
        g0 = g0 + vdt * g1 - flint.arb(0.5) * vdt * vdt * flint.arb(float(kap))
        g1 = g1 - vdt * flint.arb(float(kap))
    e0 = flint.arb(0.5) + a01 * flint.arb(0.1) + a02 * flint.arb(0.05) + g0
    e1 = flint.arb(0.1) + a12 * flint.arb(0.05) + g1
    e2 = flint.arb(0.05)
    denom = b0 * b0 + b1 * b1 + b2 * b2 + flint.arb(1.0)
    numer = b0 * e0 + b1 * e1 + b2 * e2
    ref = float(-(numer / denom))
    assert abs(got - ref) / max(abs(ref), 1e-30) < 1e-12


# ---------------------------------------------------------------------------
# Round 3 Major #1-#3 & Minor #1: certified DD residual & interval guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "m,jp,tail",
    [
        (20, 0.019, 1e-4),
        (20, 0.019, 1.0),
        (40, 0.001, 1e-4),
        (20, 1e-4, 1e-4),
    ],
)
def test_r3_major1_vel_accel_forward_cancel_small_tail_140dps(m, jp, tail):
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_fit_vel_accel

    dt = 0.1
    v_true = np.array([1e6 * ((-1) ** i) for i in range(m - 1)] + [tail], dtype=np.float64)
    dt2 = dt * dt
    w = jp / dt2
    d2 = np.zeros((m - 2, m), dtype=np.float64)
    for k in range(m - 2):
        d2[k, k : k + 3] = [1.0, -2.0, 1.0]
    a_mat = dt2 * np.eye(m) + w * (d2.T @ d2)
    d_rhs = (a_mat @ v_true) / dt
    dxy = np.column_stack([d_rhs, np.zeros(m, dtype=np.float64)])
    hdg = np.zeros(m, dtype=np.float64)

    _v0, acc, vel = exact_fit_vel_accel(dxy, hdg, dt, jp)

    # 140-digit Arb exact reference for the exact float64 inputs dxy
    adt = flint.arb(dt)
    adt2 = adt * adt
    aw = flint.arb(jp) / adt2
    mat = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    for i in range(m):
        mat[i][i] = adt2
    for k in range(m - 2):
        coeffs = [(k, flint.arb(1)), (k + 1, flint.arb(-2)), (k + 2, flint.arb(1))]
        for r, cr in coeffs:
            for c, cc in coeffs:
                mat[r][c] = mat[r][c] + aw * cr * cc
    rhs = [adt * flint.arb(float(dxy[i, 0])) for i in range(m)]
    ref_v = _arb_solve_symmetric_spd(mat, rhs)
    ref_a = [(ref_v[i + 1] - ref_v[i]) / adt for i in range(m - 1)]

    for i in range(m):
        rv = float(ref_v[i])
        assert abs(float(vel[i]) - rv) / max(abs(rv), 1e-30) < 1e-12
    for i in range(m - 1):
        ra = float(ref_a[i])
        assert abs(float(acc[i]) - ra) / max(abs(ra), 1e-30) < 1e-12


@pytest.mark.parametrize("tail", [1e-4, 1.0])
def test_r3_major2_curv_rate_forward_cancel_small_tail_140dps(tail):
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_fit_curv_rate

    m = 40
    dt = 0.1
    crp = 20.0  # w = 2000
    vel = np.full(m, 10.0, dtype=np.float64)
    k_true = np.array([1e6 * ((-1) ** i) for i in range(m - 1)] + [tail], dtype=np.float64)
    w = crp / (dt * dt)
    d1 = np.zeros((m - 1, m), dtype=np.float64)
    for k in range(m - 1):
        d1[k, k : k + 2] = [-1.0, 1.0]
    a_mat = np.diag((vel * dt) ** 2) + w * (d1.T @ d1)
    dhdg = (a_mat @ k_true) / (vel * dt)

    _k0, crate, curv = exact_fit_curv_rate(dhdg, vel, dt, crp, 0.0)

    adt = flint.arb(dt)
    aw = flint.arb(crp) / (adt * adt)
    mat = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    rhs = []
    for i in range(m):
        vdt = flint.arb(float(vel[i])) * adt
        mat[i][i] = vdt * vdt
        rhs.append(vdt * flint.arb(float(dhdg[i])))
    for k in range(m - 1):
        mat[k][k] = mat[k][k] + aw
        mat[k + 1][k + 1] = mat[k + 1][k + 1] + aw
        mat[k][k + 1] = mat[k][k + 1] - aw
        mat[k + 1][k] = mat[k + 1][k] - aw
    ref_k = _arb_solve_symmetric_spd(mat, rhs)
    ref_cr = [(ref_k[i + 1] - ref_k[i]) / adt for i in range(m - 1)]

    for i in range(m):
        rk = float(ref_k[i])
        assert abs(float(curv[i]) - rk) / max(abs(rk), 1e-30) < 1e-12
    for i in range(m - 1):
        rc = float(ref_cr[i])
        assert abs(float(crate[i]) - rc) / max(abs(rc), 1e-30) < 1e-12


def test_r3_major2_curv_rate_tridiag_uniform_oscillation_140dps():
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_fit_curv_rate

    m = 200
    dt = 0.1
    crp = 90.0  # w = 9000
    vel = np.full(m, 10.0, dtype=np.float64)
    k_true = np.array([1e4 * ((-1) ** i) for i in range(m)], dtype=np.float64)
    w = crp / (dt * dt)
    d1 = np.zeros((m - 1, m), dtype=np.float64)
    for k in range(m - 1):
        d1[k, k : k + 2] = [-1.0, 1.0]
    a_mat = np.diag((vel * dt) ** 2) + w * (d1.T @ d1)
    dhdg = (a_mat @ k_true) / (vel * dt)

    _k0, _crate, curv = exact_fit_curv_rate(dhdg, vel, dt, crp, 0.0)

    # 140-digit Arb tridiagonal Thomas solver (O(m))
    adt = flint.arb(dt)
    aw = flint.arb(crp) / (adt * adt)
    diag = [flint.arb(float(vel[i])) * adt for i in range(m)]
    a_d = [v * v + (aw if i in (0, m - 1) else aw + aw) for i, v in enumerate(diag)]
    rhs = [diag[i] * flint.arb(float(dhdg[i])) for i in range(m)]
    l1 = [flint.arb(0)] * m
    p = [flint.arb(0)] * m
    y = [flint.arb(0)] * m
    for i in range(m):
        pi = a_d[i] - (l1[i - 1] * (-aw) if i >= 1 else flint.arb(0))
        p[i] = pi
        if i + 1 < m:
            l1[i] = (-aw) / pi
        y[i] = rhs[i] - (l1[i - 1] * y[i - 1] if i >= 1 else flint.arb(0))
    ref_k = [flint.arb(0)] * m
    ref_k[m - 1] = y[m - 1] / p[m - 1]
    for i in range(m - 2, -1, -1):
        ref_k[i] = y[i] / p[i] - l1[i] * ref_k[i + 1]

    max_abs = max(abs(float(curv[i]) - float(ref_k[i])) for i in range(m))
    max_rel = max(abs(float(curv[i]) - float(ref_k[i])) / max(abs(float(ref_k[i])), 1e-30) for i in range(m))
    assert max_abs < 1e-12
    assert max_rel < 1e-12


@pytest.mark.parametrize("horizon,v_scale", [(50, 1e-5), (30, 0.02)])
def test_r3_major3_lateral_lqr_multiplicative_3stage_cancellation_140dps(horizon, v_scale):
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 140
    dt = 0.1
    wb = 3.0

    # Construct 3-stage multiplicative cancellation: sign-alternating velocities + cancelling e0/e1 + cancelling numer
    vels = np.array([v_scale * (1.0 + 2e-3 if k % 2 == 0 else -1.0) for k in range(horizon)], dtype=np.float64)
    curvs = np.array([50.0 if k % 2 == 0 else -50.0 for k in range(horizon)], dtype=np.float64)

    def _arb_ref(lat_e, hdg_e, sa, q0, q1, q2, r):
        adt = flint.arb(dt)
        awb = flint.arb(wb)
        a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = flint.arb(0)
        for v, kap in zip(vels, curvs):
            vdt = flint.arb(float(v)) * adt
            vdt_l = vdt / awb
            p02 = flint.arb(0.5) * vdt * vdt_l
            a02 = a02 + vdt * a12 + p02
            a01 = a01 + vdt
            a12 = a12 + vdt_l
            b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt / flint.arb(6)
            b1 = b1 + vdt_l * b2 + vdt_l * adt * flint.arb(0.5)
            b2 = b2 + adt
            g0 = g0 + vdt * g1 - flint.arb(0.5) * vdt * vdt * flint.arb(float(kap))
            g1 = g1 - vdt * flint.arb(float(kap))
        e0 = flint.arb(lat_e) + a01 * flint.arb(hdg_e) + a02 * flint.arb(sa) + g0
        e1 = flint.arb(hdg_e) + a12 * flint.arb(sa) + g1
        e2 = flint.arb(sa)
        denom = b0 * b0 * flint.arb(q0) + b1 * b1 * flint.arb(q1) + b2 * b2 * flint.arb(q2) + flint.arb(r)
        numer = b0 * flint.arb(q0) * e0 + b1 * flint.arb(q1) * e1 + b2 * flint.arb(q2) * e2
        return float(-(numer / denom)), float(a01), float(a02), float(a12), float(b0), float(b1), float(b2), float(g0), float(g1)

    _, a01_f, a02_f, a12_f, b0_f, b1_f, b2_f, g0_f, g1_f = _arb_ref(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1e-6)
    sa = 0.05
    # Choose hdg_err and lat_err so stage-2 e0/e1 cancel to ~2e-3 AND stage-3 numer cancels to ~2e-3
    hdg_e = -(a12_f * sa + g1_f) + 2e-3 * max(abs(a12_f * sa) + abs(g1_f), 1e-4)
    e1_approx = hdg_e + a12_f * sa + g1_f
    q0, q1, q2, r = 1e6, 1e3, 1.0, 1e-8
    target_e0 = (-(b1_f * q1 * e1_approx + b2_f * q2 * sa) / (b0_f * q0)) if abs(b0_f) > 1e-30 else 0.0
    lat_e = target_e0 * (1.0 + 2e-3) - (a01_f * hdg_e + a02_f * sa + g0_f)

    got = cpp.lqr_lateral_exact_c(lat_e, hdg_e, sa, vels, curvs, dt, wb, q0, q1, q2, r)
    ref, *_ = _arb_ref(lat_e, hdg_e, sa, q0, q1, q2, r)
    abs_err = abs(got - ref)
    rel_err = abs_err / max(abs(ref), 1e-30)
    assert abs_err < 1e-12
    assert rel_err < 1e-12


def test_r3_minor1_savgol_subnormal_underflow_protection():
    flint.ctx.dps = 140
    from nuplan._fast.metrics import fast_savgol_filter

    # Tiny inputs below 1e-290 that would underflow without dd_dot_f64_dd scaling
    n = 15
    x = np.array([1e-305 * (k * k + 1.0) for k in range(n)], dtype=np.float64)
    with math_mode("math_exact"):
        got = fast_savgol_filter(x, window_length=5, polyorder=2, deriv=2, delta=1.0)
    # Second derivative of 1e-305 * (k^2 + 1) is identically 2e-305 everywhere
    ref = 2e-305
    for val in got:
        rel_err = abs(float(val) - ref) / ref
        assert rel_err < 1e-12, f"subnormal savgol rel_err={rel_err}"


# ---------------------------------------------------------------------------
# Round 4 Blocker, Majors #2/#3, and Minors #1/#2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "lat_e,hdg_e,sa,v_val,dt,q_diag,r_val",
    [
        (0.0, 1e-6, 0.0, 10.0, 0.1, (1.0, 1.0, 1.0), 1.0),
        (0.0, 1e-8, 0.0, 10.0, 0.1, (1.0, 1.0, 1.0), 1.0),
        (0.0, 1e-10, 0.0, 10.0, 0.1, (1.0, 1.0, 1.0), 1.0),
        (0.0, 1e-15, 0.0, 1e-5, 0.1, (1.0, 1.0, 1.0), 1.0),
        (0.0, 1e-16, 0.0, 1e-10, 0.1, (1.0, 1.0, 1.0), 1.0),
        (0.0, 0.0, 1e-18, 1.0, 1e-18, (1.0, 1.0, 1.0), 0.0),
    ],
)
def test_r4_blocker_lateral_lqr_small_angles_140dps(lat_e, hdg_e, sa, v_val, dt, q_diag, r_val):
    cpp = get_fast_sim_cpp()
    assert cpp is not None
    flint.ctx.dps = 140
    horizon = 10
    wb = 3.0
    vels = np.full(horizon, v_val, dtype=np.float64)
    curvs = np.zeros(horizon, dtype=np.float64)
    q0, q1, q2 = q_diag

    got_diag = cpp.lqr_lateral_exact_c(lat_e, hdg_e, sa, vels, curvs, dt, wb, q0, q1, q2, r_val)

    # Compare against 140-digit Arb AND 3x3 Q matrix overload (pure DD path)
    adt = flint.arb(dt)
    awb = flint.arb(wb)
    a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = flint.arb(0)
    for v, kap in zip(vels, curvs):
        vdt = flint.arb(float(v)) * adt
        vdt_l = vdt / awb
        p02 = flint.arb(0.5) * vdt * vdt_l
        a02 = a02 + vdt * a12 + p02
        a01 = a01 + vdt
        a12 = a12 + vdt_l
        b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt / flint.arb(6)
        b1 = b1 + vdt_l * b2 + vdt_l * adt * flint.arb(0.5)
        b2 = b2 + adt
        g0 = g0 + vdt * g1 - flint.arb(0.5) * vdt * vdt * flint.arb(float(kap))
        g1 = g1 - vdt * flint.arb(float(kap))
    e0 = flint.arb(lat_e) + a01 * flint.arb(hdg_e) + a02 * flint.arb(sa) + g0
    e1 = flint.arb(hdg_e) + a12 * flint.arb(sa) + g1
    e2 = flint.arb(sa)
    denom = b0 * b0 * flint.arb(q0) + b1 * b1 * flint.arb(q1) + b2 * b2 * flint.arb(q2) + flint.arb(r_val)
    numer = b0 * flint.arb(q0) * e0 + b1 * flint.arb(q1) * e1 + b2 * flint.arb(q2) * e2
    ref = float(-(numer / denom))

    rel_err = abs(got_diag - ref) / max(abs(ref), 1e-300)
    assert rel_err < 1e-12, f"got={got_diag}, ref={ref}, rel_err={rel_err}"

    # Verify agreement with general 3x3 Q overload (with tiny non-zero off-diag = 0.0 via direct mat check)
    from nuplan._fast.exact_math import exact_lateral_lqr

    got_q = exact_lateral_lqr(lat_e, hdg_e, sa, vels, curvs, dt, wb, np.diag(q_diag), np.array([[r_val]]))
    assert abs(got_q - ref) / max(abs(ref), 1e-300) < 1e-12


@pytest.mark.parametrize("v_tiny,amp", [(1e-85, 1e8), (1e-100, 1e12), (1e-120, 1e20)])
def test_r4_major2_curv_rate_tiny_velocity_scaled_norm_140dps(v_tiny, amp):
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_fit_curv_rate

    m = 12
    dt = 0.1
    crp = 0.0
    icp = 0.0
    vel = np.full(m, v_tiny, dtype=np.float64)
    k_true = np.array([amp * (1.0 + 0.1 * ((-1) ** i)) for i in range(m)], dtype=np.float64)
    dhdg = k_true * vel * dt

    _k0, crate, curv = exact_fit_curv_rate(dhdg, vel, dt, crp, icp)

    adt = flint.arb(dt)
    ref_k = []
    for i in range(m):
        vdt = flint.arb(float(vel[i])) * adt
        ref_k.append(flint.arb(float(dhdg[i])) / vdt)
    ref_cr = [(ref_k[i + 1] - ref_k[i]) / adt for i in range(m - 1)]

    for i in range(m):
        rk = float(ref_k[i])
        assert abs(float(curv[i]) - rk) / max(abs(rk), 1e-300) < 1e-12
    for i in range(m - 1):
        rc = float(ref_cr[i])
        assert abs(float(crate[i]) - rc) / max(abs(rc), 1e-300) < 1e-12


def test_r4_major3_nonzero_heading_cruise_and_icp_const_turn_140dps():
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_fit_curv_rate, exact_fit_vel_accel

    m = 40
    dt = 0.1
    h0 = 0.37
    hdg = np.full(m, h0, dtype=np.float64)
    dxy = np.tile(np.array([10.0 * dt * math.cos(h0), 10.0 * dt * math.sin(h0)], dtype=np.float64), (m, 1))
    _v0, acc, vel = exact_fit_vel_accel(dxy, hdg, dt, 1e-4)
    ah = flint.arb(h0)
    ad = flint.arb(float(dxy[0, 0])) * ah.cos() + flint.arb(float(dxy[0, 1])) * ah.sin()
    v_ref = float(ad / flint.arb(dt))
    assert max(abs(float(v) - v_ref) for v in vel) < 1e-14
    assert max(abs(float(a)) for a in acc) < 1e-14

    # nuPlan default icp=1e-10 constant-radius turn k=0.02
    v_arr = np.full(m, 10.0, dtype=np.float64)
    dhdg = np.full(m, 0.02 * 10.0 * dt, dtype=np.float64)
    _k0, crate, curv = exact_fit_curv_rate(dhdg, v_arr, dt, 1e-4, 1e-10)
    adt = flint.arb(dt)
    aw = flint.arb(1e-4) / (adt * adt)
    mat = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    rhs = []
    for i in range(m):
        vdt = flint.arb(10.0) * adt
        mat[i][i] = vdt * vdt + (flint.arb(1e-10) if i == 0 else flint.arb(0))
        rhs.append(vdt * flint.arb(float(dhdg[i])))
    for k in range(m - 1):
        mat[k][k] += aw
        mat[k + 1][k + 1] += aw
        mat[k][k + 1] -= aw
        mat[k + 1][k] -= aw
    ref_k = _arb_solve_symmetric_spd(mat, rhs)
    ref_cr = [(ref_k[i + 1] - ref_k[i]) / adt for i in range(m - 1)]
    for i in range(m):
        assert abs(float(curv[i]) - float(ref_k[i])) / max(abs(float(ref_k[i])), 1e-30) < 1e-12
    for i in range(m - 1):
        rc = float(ref_cr[i])
        if abs(rc) > 1e-14:
            assert abs(float(crate[i]) - rc) / abs(rc) < 1e-12
        else:
            assert abs(float(crate[i]) - rc) < 1e-14


@pytest.mark.parametrize("w", [1001, 2001])
def test_r4_minor1_savgol_large_window_140dps(w):
    from nuplan._fast.metrics import fast_savgol_filter

    n = w + 10
    t = np.arange(n, dtype=np.float64)
    # Quadratic 3*t^2 + 1e6*t + 1e9 has large linear/const offset testing cancellation across w=1001..2001
    x = 3.0 * t * t + 1e6 * t + 1e9
    with math_mode("math_exact"):
        got = fast_savgol_filter(x, window_length=w, polyorder=2, deriv=2, delta=1.0)
    ref = 6.0
    max_rel = max(abs(float(v) - ref) / ref for v in got)
    assert max_rel < 1e-12, f"w={w}: max_rel={max_rel}"


@pytest.mark.parametrize("use_cpp", ["1", "0"])
def test_r4_minor2_savgol_mixed_extreme_scale_2d_rows(monkeypatch, use_cpp):
    from nuplan._fast.metrics import fast_savgol_filter

    monkeypatch.setenv("NUPLAN_FAST_CPP", use_cpp)
    k = np.arange(15, dtype=np.float64)
    row_huge = 1e296 * (k * k + 1.0)
    row_tiny = 1e-305 * (k * k + 1.0)
    x_2d = np.vstack([row_huge, row_tiny])
    with math_mode("math_exact"):
        got = fast_savgol_filter(x_2d, window_length=5, polyorder=2, deriv=2, delta=1.0, axis=-1)
    assert np.all(np.isfinite(got[0]))
    assert np.all(np.isfinite(got[1]))
    assert max(abs(float(v) - 2e296) / 2e296 for v in got[0]) < 1e-12
    assert max(abs(float(v) - 2e-305) / 2e-305 for v in got[1]) < 1e-12


# ---------------------------------------------------------------------------
# Round 5 Verifier regressions:
#   - Major: LQRTracker.track_trajectory() in math_exact (no principal_value_t)
#   - Minor: (vdt * vdt) * kap associativity underflow in lateral LQR ZOH
# ---------------------------------------------------------------------------
def _arb_principal_value(x: flint.arb) -> flint.arb:
    two_pi = flint.arb(2) * flint.arb.pi()
    k = math.floor(float(x / two_pi) + 0.5)
    r = x - flint.arb(k) * two_pi
    pi = flint.arb.pi()
    while r >= pi:
        r -= two_pi
    while r < -pi:
        r += two_pi
    return r


def _arb_lqr_track_step_reference(
    xs: list[float],
    ys: list[float],
    hs: list[float],
    ego_x: float,
    ego_y: float,
    ego_h: float,
    ego_v: float,
    ego_sa: float,
    dt: float,
    horizon: int,
    wb: float,
    q_lon: float,
    r_lon: float,
    q_lat: tuple[float, float, float],
    r_lat: float,
    jp: float,
    crp: float,
    icp: float,
) -> tuple[float, float]:
    """Independent 140-digit flint.arb reference for LQRTracker.track_trajectory() at knot-aligned times."""
    flint.ctx.dps = 140
    n = len(xs)
    m = n - 1
    adt = flint.arb(dt)
    awb = flint.arb(wb)

    # Initial tracking error at t=0
    ref_h0 = _arb_principal_value(flint.arb(hs[0]))
    x_err = flint.arb(ego_x) - flint.arb(xs[0])
    y_err = flint.arb(ego_y) - flint.arb(ys[0])
    lat_err = y_err * ref_h0.cos() - x_err * ref_h0.sin()
    hdg_err = _arb_principal_value(_arb_principal_value(flint.arb(ego_h)) - ref_h0)

    px = [flint.arb(xs[i]) - flint.arb(xs[0]) for i in range(n)]
    py = [flint.arb(ys[i]) - flint.arb(ys[0]) for i in range(n)]
    ph = [_arb_principal_value(flint.arb(hs[i])) for i in range(n)]
    dxy_x = [px[i + 1] - px[i] for i in range(m)]
    dxy_y = [py[i + 1] - py[i] for i in range(m)]
    dhdg = [_arb_principal_value(ph[i + 1] - ph[i]) for i in range(m)]

    # Pentadiagonal velocity fit
    mat_v = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    rhs_v = []
    dt2 = adt * adt
    for i in range(m):
        mat_v[i][i] = dt2
        di = dxy_x[i] * ph[i].cos() + dxy_y[i] * ph[i].sin()
        rhs_v.append(adt * di)
    wj = flint.arb(jp) / dt2
    for k in range(m - 2):
        # (v[k] - 2*v[k+1] + v[k+2])^2
        coeffs = [(k, 1), (k + 1, -2), (k + 2, 1)]
        for r_idx, cr in coeffs:
            for c_idx, cc in coeffs:
                mat_v[r_idx][c_idx] += wj * flint.arb(cr * cc)
    vel_fit = _arb_solve_symmetric_spd(mat_v, rhs_v)

    # Tridiagonal curvature fit
    mat_k = [[flint.arb(0) for _ in range(m)] for _ in range(m)]
    rhs_k = []
    for i in range(m):
        vdt = vel_fit[i] * adt
        mat_k[i][i] = vdt * vdt + (flint.arb(icp) if i == 0 else flint.arb(0))
        rhs_k.append(vdt * dhdg[i])
    wc = flint.arb(crp) / dt2
    for k in range(m - 1):
        mat_k[k][k] += wc
        mat_k[k + 1][k + 1] += wc
        mat_k[k][k + 1] -= wc
        mat_k[k + 1][k] -= wc
    curv_fit = _arb_solve_symmetric_spd(mat_k, rhs_k)

    ref_vel = vel_fit[min(horizon, m - 1)]
    b_lon = flint.arb(horizon) * adt
    accel_cmd = -(b_lon * flint.arb(q_lon) * (flint.arb(ego_v) - ref_vel)) / (
        b_lon * b_lon * flint.arb(q_lon) + flint.arb(r_lon)
    )

    # Lateral ZOH LQR
    a01 = a02 = a12 = flint.arb(0)
    b0 = b1 = b2 = flint.arb(0)
    g0 = g1 = flint.arb(0)
    half = flint.arb(0.5)
    sixth = flint.arb(1) / flint.arb(6)
    for k in range(horizon):
        vk = flint.arb(ego_v) + flint.arb(k) * accel_cmd * adt
        kap = curv_fit[min(k, m - 1)]
        vdt = vk * adt
        vdt_l = vdt / awb
        p02 = half * vdt * vdt_l
        a02 = a02 + vdt * a12 + p02
        a01 = a01 + vdt
        a12 = a12 + vdt_l
        b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt * sixth
        b1 = b1 + vdt_l * b2 + vdt_l * adt * half
        b2 = b2 + adt
        dg1 = -(vdt * kap)
        g0 = g0 + vdt * g1 + half * vdt * dg1
        g1 = g1 + dg1

    sa = flint.arb(ego_sa)
    e0 = lat_err + a01 * hdg_err + a02 * sa + g0
    e1 = _arb_principal_value(hdg_err + a12 * sa + g1)
    e2 = _arb_principal_value(sa)
    q0, q1, q2 = (flint.arb(v) for v in q_lat)
    denom = b0 * b0 * q0 + b1 * b1 * q1 + b2 * b2 * q2 + flint.arb(r_lat)
    numer = b0 * q0 * e0 + b1 * q1 * e1 + b2 * q2 * e2
    steer_rate_cmd = -(numer / denom)
    return float(accel_cmd), float(steer_rate_cmd)


def _build_lqr_tracker_and_arc(
    xs: list[float],
    ys: list[float],
    hs: list[float],
    dt: float = 0.1,
    v0: float = 10.0,
) -> tuple[LQRTracker, SimulationIteration, EgoState, InterpolatedTrajectory]:
    vp = get_pacifica_parameters()
    tracker = LQRTracker(
        q_longitudinal=[10.0],
        r_longitudinal=[1.0],
        q_lateral=[1.0, 10.0, 0.0],
        r_lateral=[1.0],
        discretization_time=dt,
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
    )
    step_us = round(dt * 1e6)
    states = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(xs[i], ys[i], hs[i]),
            rear_axle_velocity_2d=StateVector2D(v0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(i * step_us),
            vehicle_parameters=vp,
        )
        for i in range(len(xs))
    ]
    traj = InterpolatedTrajectory(states)
    cur_iter = SimulationIteration(TimePoint(0), 0)
    return tracker, cur_iter, states[0], traj


@pytest.mark.parametrize("curv", [1e-6, 1e-8, 1e-10, 1e-15, 1e-17])
def test_r5_major_lqr_tracker_micro_curvature_exact_140dps(monkeypatch, curv):
    monkeypatch.setenv("NUPLAN_FAST", "1")
    dt = 0.1
    v0 = 10.0
    n = 21
    xs = [v0 * i * dt for i in range(n)]
    ys = [0.5 * curv * (v0 * i * dt) ** 2 for i in range(n)]
    hs = [curv * v0 * i * dt for i in range(n)]
    vp = get_pacifica_parameters()
    ref_acc, ref_sr = _arb_lqr_track_step_reference(
        xs, ys, hs, xs[0], ys[0], hs[0], v0, 0.0, dt, 10, vp.wheel_base,
        10.0, 1.0, (1.0, 10.0, 0.0), 1.0, 1e-4, 1e-2, 1e-10,
    )

    with math_mode("math_exact"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        tracker_cpp, it_cpp, ego_cpp, traj_cpp = _build_lqr_tracker_and_arc(xs, ys, hs, dt=dt, v0=v0)
        cmd_cpp = tracker_cpp.track_trajectory(it_cpp, it_cpp, ego_cpp, traj_cpp)

        monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
        tracker_py, it_py, ego_py, traj_py = _build_lqr_tracker_and_arc(xs, ys, hs, dt=dt, v0=v0)
        cmd_py = tracker_py.track_trajectory(it_py, it_py, ego_py, traj_py)

    sr_cpp = float(cmd_cpp.tire_steering_rate)
    sr_py = float(cmd_py.tire_steering_rate)
    rel_arb = abs(sr_cpp - ref_sr) / max(abs(ref_sr), 1e-300)
    rel_py = abs(sr_cpp - sr_py) / max(abs(ref_sr), 1e-300)
    assert rel_arb < 1e-12, f"curv={curv}: sr_cpp={sr_cpp}, ref_sr={ref_sr}, rel_arb={rel_arb}"
    assert rel_py < 1e-12, f"curv={curv}: sr_cpp={sr_cpp}, sr_py={sr_py}, rel_py={rel_py}"
    acc_cpp = float(cmd_cpp.rear_axle_acceleration_2d.x)
    acc_py = float(cmd_py.rear_axle_acceleration_2d.x)
    assert abs(acc_cpp - ref_acc) < 1e-12, f"curv={curv}: acc_cpp={acc_cpp}, ref_acc={ref_acc}"
    assert abs(acc_cpp - acc_py) < 1e-12, f"curv={curv}: acc_cpp={acc_cpp}, acc_py={acc_py}"


@pytest.mark.parametrize(
    "case_name,h_builder",
    [
        ("unreduced_h0_500", lambda n, dt, v0: [500.0 + 1e-6 * v0 * i * dt for i in range(n)]),
        ("dd_end_knot_2000pi", lambda n, dt, v0: [0.0] * (n - 1) + [2000.0 * math.pi]),
        ("shifted_2000pi_micro", lambda n, dt, v0: [2000.0 * math.pi + 1e-8 * v0 * i * dt for i in range(n)]),
    ],
)
def test_r5_major_lqr_tracker_multirev_and_dd_end_knot_140dps(monkeypatch, case_name, h_builder):
    monkeypatch.setenv("NUPLAN_FAST", "1")
    dt = 0.1
    v0 = 10.0
    n = 21
    hs = h_builder(n, dt, v0)
    # Build consistent rear-axle positions along the initial heading
    xs = [v0 * i * dt * math.cos(hs[0]) for i in range(n)]
    ys = [v0 * i * dt * math.sin(hs[0]) for i in range(n)]
    vp = get_pacifica_parameters()
    ref_acc, ref_sr = _arb_lqr_track_step_reference(
        xs, ys, hs, xs[0], ys[0], hs[0], v0, 0.0, dt, 10, vp.wheel_base,
        10.0, 1.0, (1.0, 10.0, 0.0), 1.0, 1e-4, 1e-2, 1e-10,
    )

    with math_mode("math_exact"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        tracker_cpp, it_cpp, ego_cpp, traj_cpp = _build_lqr_tracker_and_arc(xs, ys, hs, dt=dt, v0=v0)
        cmd_cpp = tracker_cpp.track_trajectory(it_cpp, it_cpp, ego_cpp, traj_cpp)

        monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
        tracker_py, it_py, ego_py, traj_py = _build_lqr_tracker_and_arc(xs, ys, hs, dt=dt, v0=v0)
        cmd_py = tracker_py.track_trajectory(it_py, it_py, ego_py, traj_py)

    sr_cpp = float(cmd_cpp.tire_steering_rate)
    sr_py = float(cmd_py.tire_steering_rate)
    acc_cpp = float(cmd_cpp.rear_axle_acceleration_2d.x)
    acc_py = float(cmd_py.rear_axle_acceleration_2d.x)
    scale_sr = max(abs(ref_sr), 1e-300)
    assert abs(sr_cpp - ref_sr) / scale_sr < 1e-12, f"{case_name}: sr_cpp={sr_cpp}, ref_sr={ref_sr}"
    assert abs(sr_cpp - sr_py) / scale_sr < 1e-12, f"{case_name}: sr_cpp={sr_cpp}, sr_py={sr_py}"
    assert abs(acc_cpp - ref_acc) < 1e-12, f"{case_name}: acc_cpp={acc_cpp}, ref_acc={ref_acc}"
    assert abs(acc_cpp - acc_py) < 1e-12, f"{case_name}: acc_cpp={acc_cpp}, acc_py={acc_py}"


@pytest.mark.parametrize(
    "vels,curvs",
    [
        ([1e-165, -1e-165, 1.0, 1.0], [1e180, 1e180, 0.0, 0.0]),
        ([1e-165, -1e-165, 1.0, 1.0], [1e180, -1e180, 0.0, 0.0]),
        ([1e-165, 1e-165, 1.0, 1.0], [1e180, 1e180, 0.0, 0.0]),
    ],
)
def test_r5_minor_lateral_lqr_vdt_kap_associativity_no_underflow_140dps(monkeypatch, vels, curvs):
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import exact_lateral_lqr

    cpp = get_fast_sim_cpp()
    assert cpp is not None
    dt = 0.1
    wb = 3.0
    lat_e, hdg_e, sa = 0.0, 0.0, 0.0
    q_diag = (1.0, 10.0, 0.0)
    r_val = 1.0
    v_arr = np.array(vels, dtype=np.float64)
    c_arr = np.array(curvs, dtype=np.float64)

    # Independent 140-digit flint.arb ZOH reference
    adt = flint.arb(dt)
    awb = flint.arb(wb)
    a01 = a02 = a12 = b0 = b1 = b2 = g0 = g1 = flint.arb(0)
    half = flint.arb(0.5)
    sixth = flint.arb(1) / flint.arb(6)
    for vk, kap in zip(vels, curvs):
        vdt = flint.arb(vk) * adt
        vdt_l = vdt / awb
        p02 = half * vdt * vdt_l
        a02 = a02 + vdt * a12 + p02
        a01 = a01 + vdt
        a12 = a12 + vdt_l
        b0 = b0 + vdt * b1 + p02 * b2 + vdt * vdt_l * adt * sixth
        b1 = b1 + vdt_l * b2 + vdt_l * adt * half
        b2 = b2 + adt
        dg1 = -(vdt * flint.arb(kap))
        g0 = g0 + vdt * g1 + half * vdt * dg1
        g1 = g1 + dg1
    e0 = flint.arb(lat_e) + a01 * flint.arb(hdg_e) + a02 * flint.arb(sa) + g0
    e1 = _arb_principal_value(flint.arb(hdg_e) + a12 * flint.arb(sa) + g1)
    e2 = _arb_principal_value(flint.arb(sa))
    q0, q1, q2 = (flint.arb(q) for q in q_diag)
    denom = b0 * b0 * q0 + b1 * b1 * q1 + b2 * b2 * q2 + flint.arb(r_val)
    numer = b0 * q0 * e0 + b1 * q1 * e1 + b2 * q2 * e2
    ref = float(-(numer / denom))

    got_cpp_diag = float(cpp.lqr_lateral_exact_c(lat_e, hdg_e, sa, v_arr, c_arr, dt, wb, *q_diag, r_val))
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    got_cpp_q = float(exact_lateral_lqr(lat_e, hdg_e, sa, v_arr, c_arr, dt, wb, np.diag(q_diag), np.array([[r_val]])))
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    got_py_q = float(exact_lateral_lqr(lat_e, hdg_e, sa, v_arr, c_arr, dt, wb, np.diag(q_diag), np.array([[r_val]])))

    tol = max(abs(ref) * 1e-12, 1e-300)
    assert abs(got_cpp_diag - ref) <= tol, f"got_cpp_diag={got_cpp_diag}, ref={ref}"
    assert abs(got_cpp_q - ref) <= tol, f"got_cpp_q={got_cpp_q}, ref={ref}"
    assert abs(got_py_q - ref) <= tol, f"got_py_q={got_py_q}, ref={ref}"


@pytest.mark.parametrize("h0,curv", [(0.0, 1e-17), (0.0, 1e-10), (500.0, 1e-6), (2000.0 * math.pi, 1e-8)])
def test_r5_major_lqr_tracker_interior_alpha_cpp_vs_py_parity(monkeypatch, h0, curv):
    """Exercise interior interpolation (alpha=0.5) by using 0.1s trajectory knots with 0.05s tracker dt."""
    knot_dt = 0.1
    tracker_dt = 0.05
    v0 = 10.0
    n = 21
    xs = [v0 * i * knot_dt * math.cos(h0) for i in range(n)]
    ys = [v0 * i * knot_dt * math.sin(h0) for i in range(n)]
    hs = [h0 + curv * v0 * i * knot_dt for i in range(n)]
    vp = get_pacifica_parameters()

    def _run(use_cpp: str) -> tuple[float, float]:
        monkeypatch.setenv("NUPLAN_FAST_CPP", use_cpp)
        tracker = LQRTracker(
            q_longitudinal=[10.0],
            r_longitudinal=[1.0],
            q_lateral=[1.0, 10.0, 0.0],
            r_lateral=[1.0],
            discretization_time=tracker_dt,
            tracking_horizon=10,
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
            stopping_proportional_gain=0.5,
            stopping_velocity=0.2,
        )
        states = [
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(xs[i], ys[i], hs[i]),
                rear_axle_velocity_2d=StateVector2D(v0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(i * 100_000),
                vehicle_parameters=vp,
            )
            for i in range(n)
        ]
        traj = InterpolatedTrajectory(states)
        cur_iter = SimulationIteration(TimePoint(0), 0)
        cmd = tracker.track_trajectory(cur_iter, cur_iter, states[0], traj)
        return float(cmd.rear_axle_acceleration_2d.x), float(cmd.tire_steering_rate)

    with math_mode("math_exact"):
        acc_cpp, sr_cpp = _run("1")
        acc_py, sr_py = _run("0")
    assert abs(sr_cpp - sr_py) <= max(abs(sr_py) * 1e-12, 1e-300), f"sr_cpp={sr_cpp}, sr_py={sr_py}"
    assert abs(acc_cpp - acc_py) <= max(abs(acc_py) * 1e-12, 1e-12), f"acc_cpp={acc_cpp}, acc_py={acc_py}"


# ---------------------------------------------------------------------------
# Round 6 Verifier regressions:
#   - Major: 106-bit kPiDD boundary reduction in principal_value_exact_* and
#     half-turn (±math.pi) heading interpolation across InterpolatedPath,
#     InterpolatedTrajectory, and LQRTracker.track_trajectory()
# ---------------------------------------------------------------------------
_HALF_TURN_PAIRS = [
    (-math.pi / 2.0, math.pi / 2.0),
    (0.0, math.pi),
    (-1.5, math.pi - 1.5),
    (-1.0, math.pi - 1.0),
    (-2.0, math.pi - 2.0),
]


def test_r6_major_principal_value_exact_pi_boundary_140dps(monkeypatch):
    monkeypatch.setenv("NUPLAN_FAST", "1")
    flint.ctx.dps = 140
    from nuplan._fast.exact_math import (
        _angle_diff_exact,
        _angle_diff_exact_dd,
        _principal_value_exact_dd,
        _principal_value_exact_f64_dd,
        exact_principal_value,
    )
    from nuplan.common.geometry.compute import principal_value

    neg_pi_down = math.nextafter(-math.pi, -math.inf)
    pos_pi_up = math.nextafter(math.pi, math.inf)
    test_angles = [math.pi, -math.pi, neg_pi_down, pos_pi_up, 3.0 * math.pi, -3.0 * math.pi]

    for use_cpp in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", use_cpp)
        with math_mode("math_exact"):
            # Exact preservation of ±math.pi (both strictly inside (-pi_true, +pi_true))
            assert principal_value(math.pi) == math.pi
            assert principal_value(-math.pi) == -math.pi
            assert exact_principal_value(math.pi) == math.pi
            assert exact_principal_value(-math.pi) == -math.pi
            assert _principal_value_exact_f64_dd(math.pi) == (math.pi, 0.0)
            assert _principal_value_exact_f64_dd(-math.pi) == (-math.pi, 0.0)
            assert _principal_value_exact_dd(math.pi, 0.0) == (math.pi, 0.0)

            # nextafter(-math.pi, -inf) must wrap cleanly to +math.pi without double-wrap
            got_neg_down = principal_value(neg_pi_down)
            ref_neg_down = float(_arb_principal_value(flint.arb(neg_pi_down)))
            assert got_neg_down == math.pi
            assert abs(got_neg_down - ref_neg_down) < 3e-16

            got_pos_up = principal_value(pos_pi_up)
            ref_pos_up = float(_arb_principal_value(flint.arb(pos_pi_up)))
            assert got_pos_up == -math.pi
            assert abs(got_pos_up - ref_pos_up) < 3e-16

            for ang in test_angles:
                ref = float(_arb_principal_value(flint.arb(ang)))
                got = float(principal_value(ang))
                assert abs(got - ref) < 3e-16, f"use_cpp={use_cpp}, ang={ang!r}: got={got!r}, ref={ref!r}"

    # All 5 half-turn pairs have h1 - h0 == math.pi < pi_true -> positive shortest arc +math.pi
    for h0, h1 in _HALF_TURN_PAIRS:
        d_f64 = _angle_diff_exact(h1, h0)
        d_dd = _angle_diff_exact_dd(h1, h0)
        assert d_f64 == math.pi, f"({h0}, {h1}): d_f64={d_f64!r}"
        assert d_dd[0] == math.pi and abs(d_dd[1]) < 1e-30, f"({h0}, {h1}): d_dd={d_dd!r}"


@pytest.mark.parametrize("h0,h1", _HALF_TURN_PAIRS)
def test_r6_major_half_turn_interpolated_path_and_trajectory_140dps(monkeypatch, h0, h1):
    flint.ctx.dps = 140
    from nuplan.common.actor_state.state_representation import ProgressStateSE2
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    vp = get_pacifica_parameters()
    ref_mid = float(_arb_principal_value(flint.arb(h0) + flint.arb(0.5) * (flint.arb(h1) - flint.arb(h0))))

    path_mids = {}
    traj_mids = {}
    for use_cpp in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", use_cpp)
        with math_mode("math_exact"):
            p = InterpolatedPath(
                [
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=h0),
                    ProgressStateSE2(progress=1.0, x=1.0, y=0.0, heading=h1),
                ]
            )
            path_mids[use_cpp] = float(p.get_state_at_progress(0.5).heading)

            st0 = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(0.0, 0.0, h0),
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(0),
                vehicle_parameters=vp,
            )
            st1 = EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(1.0, 0.0, h1),
                rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(100_000),
                vehicle_parameters=vp,
            )
            traj = InterpolatedTrajectory([st0, st1])
            traj_mids[use_cpp] = float(traj.get_state_at_time(TimePoint(50_000)).rear_axle.heading)

    for use_cpp in ("1", "0"):
        assert abs(path_mids[use_cpp] - ref_mid) < 1e-15, f"path ({h0},{h1}) cpp={use_cpp}: {path_mids[use_cpp]} vs {ref_mid}"
        assert abs(traj_mids[use_cpp] - ref_mid) < 1e-15, f"traj ({h0},{h1}) cpp={use_cpp}: {traj_mids[use_cpp]} vs {ref_mid}"
    assert abs(path_mids["1"] - path_mids["0"]) < 1e-15
    assert abs(traj_mids["1"] - traj_mids["0"]) < 1e-15


@pytest.mark.parametrize("h0,h1", _HALF_TURN_PAIRS)
def test_r6_major_half_turn_lqr_tracker_cpp_vs_py_and_140dps(monkeypatch, h0, h1):
    """Exercise LQRTracker.track_trajectory() interior resampling across exact +math.pi half-turn segments."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    flint.ctx.dps = 140
    vp = get_pacifica_parameters()
    knot_dt = 0.1
    tracker_dt = 0.05
    v0 = 10.0
    # 7 knots (0.6s -> 13 resampled poses at 0.05s); segment 0->1 is a half-turn h0 -> h1
    n_knots = 7
    hs = [h0] + [h1] * (n_knots - 1)
    xs = [v0 * i * knot_dt for i in range(n_knots)]
    ys = [0.0 for _ in range(n_knots)]

    # Exact 140-digit arb reference on the 13 resampled poses (0.05s grid)
    n_samp = 2 * (n_knots - 1) + 1
    ref_xs = [v0 * j * tracker_dt for j in range(n_samp)]
    ref_ys = [0.0 for _ in range(n_samp)]
    mid_h = float(_arb_principal_value(flint.arb(h0) + flint.arb(0.5) * (flint.arb(h1) - flint.arb(h0))))
    ref_hs = [h0, mid_h] + [h1] * (n_samp - 2)
    ref_acc, ref_sr = _arb_lqr_track_step_reference(
        ref_xs, ref_ys, ref_hs, ref_xs[0], ref_ys[0], h0, v0, 0.0, tracker_dt, 8, vp.wheel_base,
        10.0, 1.0, (1.0, 10.0, 0.0), 1.0, 1e-4, 1e-2, 1e-10,
    )

    def _run(use_cpp: str) -> tuple[float, float]:
        monkeypatch.setenv("NUPLAN_FAST_CPP", use_cpp)
        tracker = LQRTracker(
            q_longitudinal=[10.0],
            r_longitudinal=[1.0],
            q_lateral=[1.0, 10.0, 0.0],
            r_lateral=[1.0],
            discretization_time=tracker_dt,
            tracking_horizon=8,
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
            stopping_proportional_gain=0.5,
            stopping_velocity=0.2,
        )
        states = [
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(xs[i], ys[i], hs[i]),
                rear_axle_velocity_2d=StateVector2D(v0, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(i * 100_000),
                vehicle_parameters=vp,
            )
            for i in range(n_knots)
        ]
        traj = InterpolatedTrajectory(states)
        cur_iter = SimulationIteration(TimePoint(0), 0)
        cmd = tracker.track_trajectory(cur_iter, cur_iter, states[0], traj)
        return float(cmd.rear_axle_acceleration_2d.x), float(cmd.tire_steering_rate)

    with math_mode("math_exact"):
        acc_cpp, sr_cpp = _run("1")
        acc_py, sr_py = _run("0")

    assert abs(sr_cpp - sr_py) < 1e-14, f"({h0},{h1}): sr_cpp={sr_cpp}, sr_py={sr_py}"
    assert abs(acc_cpp - acc_py) < 1e-14, f"({h0},{h1}): acc_cpp={acc_cpp}, acc_py={acc_py}"
    assert abs(sr_cpp - ref_sr) <= max(abs(ref_sr) * 1e-12, 1e-12), f"({h0},{h1}): sr_cpp={sr_cpp}, ref_sr={ref_sr}"
    assert abs(acc_cpp - ref_acc) <= max(abs(ref_acc) * 1e-12, 1e-12), f"({h0},{h1}): acc_cpp={acc_cpp}, ref_acc={ref_acc}"
