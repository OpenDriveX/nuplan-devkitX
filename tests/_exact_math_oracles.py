"""Shared high-precision reference oracles (50-digit flint.arb & SciPy DOP853) for math_exact tests."""

from __future__ import annotations

import math

import _flint_oracle as mp
import numpy as np
from scipy.integrate import solve_ivp

TOL = 1e-12


def _mp_vel_accel_oracle(dxy: np.ndarray, hdg: np.ndarray, dt: float, jp: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve the exact continuous LQR velocity+acceleration least squares problem in 50-digit mpmath."""
    mp.mp.dps = 50
    m = len(hdg)
    dt_m = mp.mpf(dt)
    jp_m = mp.mpf(jp)
    if m == 1:
        proj = mp.mpf(dxy[0, 0]) * mp.cos(mp.mpf(hdg[0])) + mp.mpf(dxy[0, 1]) * mp.sin(mp.mpf(hdg[0]))
        v0 = proj / dt_m
        return np.array([float(v0)]), np.empty((0,), dtype=np.float64)

    # Normal equations in v = (v_0, ..., v_{M-1}):
    #   min  sum_k (dt * v_k - d_k)^2  +  (jp / dt^2) * sum_{k=0}^{M-3} (v_{k+2} - 2 v_{k+1} + v_k)^2
    H = mp.zeros(m, m)
    g = mp.zeros(m, 1)
    dt2 = dt_m * dt_m
    for k in range(m):
        dk = mp.mpf(dxy[k, 0]) * mp.cos(mp.mpf(hdg[k])) + mp.mpf(dxy[k, 1]) * mp.sin(mp.mpf(hdg[k]))
        H[k, k] += dt2
        g[k, 0] += dt_m * dk
    if m >= 3:
        w = jp_m / dt2
        for k in range(m - 2):
            c = [(k, mp.mpf(1)), (k + 1, mp.mpf(-2)), (k + 2, mp.mpf(1))]
            for i, ci in c:
                for j, cj in c:
                    H[i, j] += w * ci * cj
    v = mp.lu_solve(H, g)
    vel = np.array([float(v[i, 0]) for i in range(m)], dtype=np.float64)
    acc = np.array([float((v[i + 1, 0] - v[i, 0]) / dt_m) for i in range(m - 1)], dtype=np.float64)
    return vel, acc


def _mp_curv_rate_oracle(
    dhdg: np.ndarray, vel: np.ndarray, dt: float, crp: float, icp: float
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the exact LQR curvature+curvature-rate least squares problem in 50-digit mpmath."""
    mp.mp.dps = 50
    m = len(dhdg)
    dt_m = mp.mpf(dt)
    crp_m = mp.mpf(crp)
    icp_m = mp.mpf(icp)
    H = mp.zeros(m, m)
    g = mp.zeros(m, 1)
    for k in range(m):
        ak = mp.mpf(vel[k]) * dt_m
        H[k, k] += ak * ak
        g[k, 0] += ak * mp.mpf(dhdg[k])
    H[0, 0] += icp_m
    if m >= 2:
        w = crp_m / (dt_m * dt_m)
        for k in range(m - 1):
            H[k, k] += w
            H[k, k + 1] -= w
            H[k + 1, k] -= w
            H[k + 1, k + 1] += w
    kap = mp.lu_solve(H, g)
    curv = np.array([float(kap[i, 0]) for i in range(m)], dtype=np.float64)
    dk = np.array([float((kap[i + 1, 0] - kap[i, 0]) / dt_m) for i in range(m - 1)], dtype=np.float64)
    return curv, dk


def _mp_lateral_lqr_zoh_oracle(
    lat_err: float,
    hdg_err: float,
    steer: float,
    vel: np.ndarray,
    curv: np.ndarray,
    dt: float,
    wb: float,
    q_diag: tuple[float, float, float],
    r_lat: float,
) -> float:
    """Exact 50-digit mpmath continuous-time ZOH constant-input 1-step horizon LTV lateral LQR."""
    mp.mp.dps = 50
    H = len(vel)
    dt_m = mp.mpf(dt)
    wb_m = mp.mpf(wb)
    Q = mp.diag([mp.mpf(q_diag[0]), mp.mpf(q_diag[1]), mp.mpf(q_diag[2])])
    R = mp.mpf(r_lat)

    # Compose exact continuous-time ZOH over k = 0..H-1:
    #   x_{k+1} = Phi_k x_k + Gam_k u + d_k
    # => x_H = A x_0 + B u + g
    A = mp.eye(3)
    B = mp.zeros(3, 1)
    g = mp.zeros(3, 1)
    for k in range(H):
        vk = mp.mpf(vel[k])
        kk = mp.mpf(curv[k])
        Phi = mp.matrix(
            [
                [1, vk * dt_m, vk * vk * dt_m * dt_m / (2 * wb_m)],
                [0, 1, vk * dt_m / wb_m],
                [0, 0, 1],
            ]
        )
        Gam = mp.matrix([[vk * vk * dt_m**3 / (6 * wb_m)], [vk * dt_m**2 / (2 * wb_m)], [dt_m]])
        d = mp.matrix([[-vk * vk * kk * dt_m**2 / 2], [-vk * kk * dt_m], [0]])
        A = Phi * A
        B = Phi * B + Gam
        g = Phi * g + d

    x0 = mp.matrix([[mp.mpf(lat_err)], [mp.mpf(hdg_err)], [mp.mpf(steer)]])
    e = A * x0 + g
    # Wrap heading & steering states to [-pi, pi]
    twopi = 2 * mp.pi
    for idx in (1, 2):
        e[idx, 0] = mp.fmod(e[idx, 0] + mp.pi, twopi)
        if e[idx, 0] < 0:
            e[idx, 0] += twopi
        e[idx, 0] -= mp.pi
    denom = (B.T * Q * B)[0, 0] + R
    num = -(B.T * Q * e)[0, 0]
    return float(num / denom)



def _dop853_bicycle_oracle(
    h0: float,
    v0: float,
    a0: float,
    sa0: float,
    ideal_ax: float,
    ideal_sr: float,
    dt: float,
    wb: float,
    max_sa: float,
    tau_a: float,
    tau_s: float,
) -> tuple[float, float, float, float, float, float]:
    """High-precision DOP853 oracle (with exact steering saturation split) for KinematicBicycleModel."""
    sa_target = sa0 + ideal_sr * dt
    sa0_c = max(-max_sa, min(max_sa, sa0))
    d_sa = sa_target - sa0_c

    def a_of_t(t: float) -> float:
        return ideal_ax if tau_a <= 0.0 else a0 + (ideal_ax - a0) * (1.0 - math.exp(-t / tau_a))

    def v_of_t(t: float) -> float:
        if tau_a <= 0.0:
            return v0 + ideal_ax * t
        return v0 + ideal_ax * t - (ideal_ax - a0) * tau_a * (1.0 - math.exp(-t / tau_a))

    def sa_of_t(t: float) -> float:
        if tau_s <= 0.0:
            return max(-max_sa, min(max_sa, sa_target))
        if d_sa == 0.0 or (sa0_c >= max_sa and sa_target >= max_sa) or (sa0_c <= -max_sa and sa_target <= -max_sa):
            return sa0_c
        raw = sa0_c + d_sa * (1.0 - math.exp(-t / tau_s))
        return max(-max_sa, min(max_sa, raw))

    # Split at exact saturation hit time if steering hits +/-max_sa
    t_splits = [0.0, dt]
    if tau_s > 0.0 and d_sa != 0.0:
        end_raw = sa0_c + d_sa * (1.0 - math.exp(-dt / tau_s))
        for lim in (max_sa, -max_sa):
            if (sa0_c < lim < end_raw) or (end_raw < lim < sa0_c):
                t_sat = -tau_s * math.log((sa_target - lim) / d_sa)
                if 0.0 < t_sat < dt:
                    t_splits = [0.0, t_sat, dt]

    y = np.array([0.0, 0.0, h0], dtype=np.float64)
    for t_a, t_b in zip(t_splits[:-1], t_splits[1:]):
        def rhs(t: float, st: np.ndarray) -> list[float]:
            vt = v_of_t(t)
            sat = sa_of_t(t)
            return [vt * math.cos(st[2]), vt * math.sin(st[2]), vt * math.tan(sat) / wb]

        sol = solve_ivp(rhs, (t_a, t_b), y, method="DOP853", rtol=1e-13, atol=1e-15, max_step=0.005)
        y = sol.y[:, -1]

    nh = (y[2] + math.pi) % (2.0 * math.pi) - math.pi
    return float(y[0]), float(y[1]), float(nh), float(v_of_t(dt)), float(a_of_t(dt)), float(sa_of_t(dt))


def _dop853_idm_oracle(
    x0: float,
    v0: float,
    xl0: float,
    vl: float,
    d_l: float,
    v_des: float,
    s0: float,
    T: float,
    amax: float,
    dmax: float,
    dt: float,
) -> tuple[float, float]:
    t = 0.0
    x, v = float(x0), max(0.0, float(v0))

    def a_raw(x_: float, v_: float) -> float:
        gap = max(xl0 - x_ - d_l, s0)
        s_star = s0 + v_ * T + (v_ * (v_ - vl)) / (2.0 * math.sqrt(amax * dmax))
        return amax * (1.0 - (v_ / v_des) ** 4 - (s_star / gap) ** 2)

    for _ in range(40):
        if t >= dt - 1e-15:
            break
        if v <= 1e-15 and a_raw(x, v) <= 0.0:
            v = 0.0
            break

        def rhs(_t: float, y: np.ndarray) -> list[float]:
            vv = max(float(y[1]), 0.0)
            ac = max(-dmax, min(amax, a_raw(float(y[0]), vv)))
            if vv == 0.0 and ac < 0.0:
                ac = 0.0
            return [vv, ac]

        def ev_v0(_t: float, y: np.ndarray) -> float:
            return float(y[1])

        ev_v0.terminal = True  # type: ignore[attr-defined]
        ev_v0.direction = -1  # type: ignore[attr-defined]

        def ev_dmax(_t: float, y: np.ndarray) -> float:
            return a_raw(float(y[0]), max(float(y[1]), 0.0)) + dmax

        ev_dmax.terminal = True  # type: ignore[attr-defined]
        ev_dmax.direction = 0  # type: ignore[attr-defined]

        def ev_amax(_t: float, y: np.ndarray) -> float:
            return a_raw(float(y[0]), max(float(y[1]), 0.0)) - amax

        ev_amax.terminal = True  # type: ignore[attr-defined]
        ev_amax.direction = 0  # type: ignore[attr-defined]

        def ev_gap(_t: float, y: np.ndarray) -> float:
            return (xl0 - float(y[0]) - d_l) - s0

        ev_gap.terminal = True  # type: ignore[attr-defined]
        ev_gap.direction = 0  # type: ignore[attr-defined]

        sol = solve_ivp(
            rhs, (t, dt), [x, v], method="DOP853", rtol=1e-13, atol=1e-15,
            events=[ev_v0, ev_dmax, ev_amax, ev_gap], max_step=0.01,
        )
        t_next = float(sol.t[-1])
        x, v = float(sol.y[0, -1]), max(float(sol.y[1, -1]), 0.0)
        if t_next <= t + 1e-14:
            t_eps = min(dt, t + 1e-12)
            ar = max(-dmax, min(amax, a_raw(x, v)))
            if v == 0.0 and ar < 0.0:
                ar = 0.0
            h = t_eps - t
            x += v * h + 0.5 * ar * h * h
            v = max(0.0, v + ar * h)
            t = t_eps
        else:
            t = t_next
    return x, v
