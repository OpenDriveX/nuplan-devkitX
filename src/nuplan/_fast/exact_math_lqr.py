"""Exact 106-bit DoubleDouble longitudinal/lateral LQR and trajectory fitting solvers."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.exact_math_dd import (
    _alloc_1d_f64,
    _dd_add,
    _dd_div,
    _dd_ldexp,
    _dd_mul,
    _dd_sincos,
    _dd_sqrt,
    _dd_sub,
    _dd_two_prod,
    _principal_value_exact_dd,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp


def _dd_givens(
    a: Tuple[float, float], b: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    if b[0] == 0.0 and b[1] == 0.0:
        return (1.0, 0.0), (0.0, 0.0), a
    if a[0] == 0.0 and a[1] == 0.0:
        neg = b[0] < 0.0 or (b[0] == 0.0 and b[1] < 0.0)
        return (0.0, 0.0), (-1.0 if neg else 1.0, 0.0), ((-b[0], -b[1]) if neg else b)
    sc = max(abs(a[0]), abs(b[0]))
    exp = 0
    if sc > 1e140 or (0.0 < sc < 1e-140):
        _, exp = math.frexp(sc)
    a_s = _dd_ldexp(a, -exp) if exp else a
    b_s = _dd_ldexp(b, -exp) if exp else b
    a2 = _dd_mul(a_s[0], a_s[1], a_s[0], a_s[1])
    b2 = _dd_mul(b_s[0], b_s[1], b_s[0], b_s[1])
    rs = _dd_sqrt(_dd_add(a2[0], a2[1], b2[0], b2[1]))
    c = _dd_div(a_s[0], a_s[1], rs[0], rs[1])
    s = _dd_div(b_s[0], b_s[1], rs[0], rs[1])
    r = _dd_ldexp(rs, exp) if exp else rs
    return c, s, r


def _solve_vel_accel_qr_dd(
    d_dd: List[Tuple[float, float]],
    m: int,
    dt: float,
    jerk_penalty: float,
) -> List[Tuple[float, float]]:
    """106-bit DD orthogonal Givens QR for stacked banded velocity least-squares (never squares kappa(A))."""
    z = (0.0, 0.0)
    ddt = (dt, 0.0)
    sq_jp = _dd_sqrt((jerk_penalty, 0.0))
    alpha = _dd_div(sq_jp[0], sq_jp[1], dt, 0.0)
    neg2a = (-2.0 * alpha[0], -2.0 * alpha[1])
    r0 = [z] * m
    r1 = [z] * m
    r2 = [z] * m
    rhs = [z] * m
    for k in range(m - 2):
        r0[k] = alpha
        r1[k] = neg2a
        r2[k] = alpha
    for i in range(m):
        w0 = ddt
        w1 = z
        w2 = z
        wy = d_dd[i]
        for j in range(i, m):
            if w0[0] == 0.0 and w0[1] == 0.0:
                w0, w1, w2 = w1, w2, z
                continue
            c, s, rn = _dd_givens(r0[j], w0)
            r0[j] = rn
            nw1 = z
            nw2 = z
            if j + 1 < m:
                t1 = _dd_mul(c[0], c[1], r1[j][0], r1[j][1])
                t2 = _dd_mul(s[0], s[1], w1[0], w1[1])
                nr1 = _dd_add(t1[0], t1[1], t2[0], t2[1])
                t3 = _dd_mul(c[0], c[1], w1[0], w1[1])
                t4 = _dd_mul(s[0], s[1], r1[j][0], r1[j][1])
                nw1 = _dd_sub(t3[0], t3[1], t4[0], t4[1])
                r1[j] = nr1
            if j + 2 < m:
                t1 = _dd_mul(c[0], c[1], r2[j][0], r2[j][1])
                t2 = _dd_mul(s[0], s[1], w2[0], w2[1])
                nr2 = _dd_add(t1[0], t1[1], t2[0], t2[1])
                t3 = _dd_mul(c[0], c[1], w2[0], w2[1])
                t4 = _dd_mul(s[0], s[1], r2[j][0], r2[j][1])
                nw2 = _dd_sub(t3[0], t3[1], t4[0], t4[1])
                r2[j] = nr2
            t1 = _dd_mul(c[0], c[1], rhs[j][0], rhs[j][1])
            t2 = _dd_mul(s[0], s[1], wy[0], wy[1])
            ny = _dd_add(t1[0], t1[1], t2[0], t2[1])
            t3 = _dd_mul(c[0], c[1], wy[0], wy[1])
            t4 = _dd_mul(s[0], s[1], rhs[j][0], rhs[j][1])
            wy = _dd_sub(t3[0], t3[1], t4[0], t4[1])
            rhs[j] = ny
            w0, w1, w2 = nw1, nw2, z
    v_sol = [z] * m
    for i in range(m - 1, -1, -1):
        acc = rhs[i]
        if i + 1 < m:
            t = _dd_mul(r1[i][0], r1[i][1], v_sol[i + 1][0], v_sol[i + 1][1])
            acc = _dd_sub(acc[0], acc[1], t[0], t[1])
        if i + 2 < m:
            t = _dd_mul(r2[i][0], r2[i][1], v_sol[i + 2][0], v_sol[i + 2][1])
            acc = _dd_sub(acc[0], acc[1], t[0], t[1])
        v_sol[i] = _dd_div(acc[0], acc[1], r0[i][0], r0[i][1])
    return v_sol


def _solve_curv_rate_qr_dd(
    dhdg: npt.NDArray[np.float64],
    vel: npt.NDArray[np.float64],
    m: int,
    dt: float,
    crp: float,
    icp: float,
) -> Optional[List[Tuple[float, float]]]:
    """106-bit DD orthogonal Givens QR for stacked tridiagonal curvature least-squares."""
    z = (0.0, 0.0)
    sq_crp = _dd_sqrt((crp, 0.0))
    alpha1 = _dd_div(sq_crp[0], sq_crp[1], dt, 0.0)
    neg_a1 = (-alpha1[0], -alpha1[1])
    r0 = [z] * m
    r1 = [z] * m
    rhs = [z] * m
    for k in range(m - 1):
        r0[k] = alpha1
        r1[k] = neg_a1

    def stream_entry(col: int, val: Tuple[float, float], yval: Tuple[float, float]) -> None:
        w0 = val
        w1 = z
        wy = yval
        for j in range(col, m):
            if w0[0] == 0.0 and w0[1] == 0.0:
                w0, w1 = w1, z
                continue
            c, s, rn = _dd_givens(r0[j], w0)
            r0[j] = rn
            nw1 = z
            if j + 1 < m:
                t1 = _dd_mul(c[0], c[1], r1[j][0], r1[j][1])
                t2 = _dd_mul(s[0], s[1], w1[0], w1[1])
                nr1 = _dd_add(t1[0], t1[1], t2[0], t2[1])
                t3 = _dd_mul(c[0], c[1], w1[0], w1[1])
                t4 = _dd_mul(s[0], s[1], r1[j][0], r1[j][1])
                nw1 = _dd_sub(t3[0], t3[1], t4[0], t4[1])
                r1[j] = nr1
            t1 = _dd_mul(c[0], c[1], rhs[j][0], rhs[j][1])
            t2 = _dd_mul(s[0], s[1], wy[0], wy[1])
            ny = _dd_add(t1[0], t1[1], t2[0], t2[1])
            t3 = _dd_mul(c[0], c[1], wy[0], wy[1])
            t4 = _dd_mul(s[0], s[1], rhs[j][0], rhs[j][1])
            wy = _dd_sub(t3[0], t3[1], t4[0], t4[1])
            rhs[j] = ny
            w0, w1 = nw1, z

    if icp > 0.0:
        stream_entry(0, _dd_sqrt((icp, 0.0)), z)
    for i in range(m):
        stream_entry(i, _dd_two_prod(float(vel[i]), dt), (float(dhdg[i]), 0.0))

    k_sol = [z] * m
    for i in range(m - 1, -1, -1):
        if r0[i][0] == 0.0 and r0[i][1] == 0.0:
            return None
        acc = rhs[i]
        if i + 1 < m:
            t = _dd_mul(r1[i][0], r1[i][1], k_sol[i + 1][0], k_sol[i + 1][1])
            acc = _dd_sub(acc[0], acc[1], t[0], t[1])
        k_sol[i] = _dd_div(acc[0], acc[1], r0[i][0], r0[i][1])
    return k_sol


def _solve_pentadiag_spd_dd(
    d0: List[Tuple[float, float]],
    d1: List[Tuple[float, float]],
    d2: List[Tuple[float, float]],
    rhs: List[Tuple[float, float]],
) -> Tuple[List[Tuple[float, float]], float, float]:
    """106-bit DoubleDouble O(M) pentadiagonal SPD LDL^T solver matching exact_lqr.cpp."""
    m = len(d0)
    z = (0.0, 0.0)
    D = [z] * m
    L1 = [z] * m
    L2 = [z] * m
    min_p = math.inf
    max_p = 0.0
    for i in range(m):
        val = d0[i]
        if i >= 1:
            t1 = _dd_mul(L1[i - 1][0], L1[i - 1][1], L1[i - 1][0], L1[i - 1][1])
            t2 = _dd_mul(D[i - 1][0], D[i - 1][1], t1[0], t1[1])
            val = _dd_sub(val[0], val[1], t2[0], t2[1])
        if i >= 2:
            t1 = _dd_mul(L2[i - 2][0], L2[i - 2][1], L2[i - 2][0], L2[i - 2][1])
            t2 = _dd_mul(D[i - 2][0], D[i - 2][1], t1[0], t1[1])
            val = _dd_sub(val[0], val[1], t2[0], t2[1])
        D[i] = val
        if val[0] < min_p:
            min_p = val[0]
        if val[0] > max_p:
            max_p = val[0]
        if i + 1 < m:
            num = d1[i]
            if i >= 1:
                t1 = _dd_mul(L1[i - 1][0], L1[i - 1][1], L2[i - 1][0], L2[i - 1][1])
                t2 = _dd_mul(D[i - 1][0], D[i - 1][1], t1[0], t1[1])
                num = _dd_sub(num[0], num[1], t2[0], t2[1])
            L1[i] = _dd_div(num[0], num[1], D[i][0], D[i][1])
        if i + 2 < m:
            L2[i] = _dd_div(d2[i][0], d2[i][1], D[i][0], D[i][1])

    y = [z] * m
    for i in range(m):
        val = rhs[i]
        if i >= 1:
            t = _dd_mul(L1[i - 1][0], L1[i - 1][1], y[i - 1][0], y[i - 1][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        if i >= 2:
            t = _dd_mul(L2[i - 2][0], L2[i - 2][1], y[i - 2][0], y[i - 2][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        y[i] = val

    x = [z] * m
    for i in range(m - 1, -1, -1):
        val = _dd_div(y[i][0], y[i][1], D[i][0], D[i][1])
        if i + 1 < m:
            t = _dd_mul(L1[i][0], L1[i][1], x[i + 1][0], x[i + 1][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        if i + 2 < m:
            t = _dd_mul(L2[i][0], L2[i][1], x[i + 2][0], x[i + 2][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        x[i] = val
    return x, min_p, max_p


def _solve_tridiag_spd_dd(
    d0: List[Tuple[float, float]],
    d1: List[Tuple[float, float]],
    rhs: List[Tuple[float, float]],
) -> Tuple[Optional[List[Tuple[float, float]]], float, float, bool]:
    """106-bit DoubleDouble O(M) tridiagonal SPD LDL^T solver matching exact_lqr.cpp."""
    m = len(d0)
    z = (0.0, 0.0)
    D = [z] * m
    L1 = [z] * m
    min_p = math.inf
    max_p = 0.0
    for i in range(m):
        val = d0[i]
        if i >= 1:
            t1 = _dd_mul(L1[i - 1][0], L1[i - 1][1], L1[i - 1][0], L1[i - 1][1])
            t2 = _dd_mul(D[i - 1][0], D[i - 1][1], t1[0], t1[1])
            val = _dd_sub(val[0], val[1], t2[0], t2[1])
        D[i] = val
        if val[0] == 0.0 and val[1] == 0.0:
            return None, min_p, max_p, True
        if val[0] < min_p:
            min_p = val[0]
        if val[0] > max_p:
            max_p = val[0]
        if i + 1 < m:
            L1[i] = _dd_div(d1[i][0], d1[i][1], D[i][0], D[i][1])
    y = [z] * m
    for i in range(m):
        val = rhs[i]
        if i >= 1:
            t = _dd_mul(L1[i - 1][0], L1[i - 1][1], y[i - 1][0], y[i - 1][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        y[i] = val
    x = [z] * m
    for i in range(m - 1, -1, -1):
        val = _dd_div(y[i][0], y[i][1], D[i][0], D[i][1])
        if i + 1 < m:
            t = _dd_mul(L1[i][0], L1[i][1], x[i + 1][0], x[i + 1][1])
            val = _dd_sub(val[0], val[1], t[0], t[1])
        x[i] = val
    return x, min_p, max_p, False


def exact_fit_vel_accel(
    xy_displacements: npt.NDArray[np.float64],
    heading_profile: npt.NDArray[np.float64],
    discretization_time: float,
    jerk_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Solve exact regularized velocity/acceleration least squares to <= 1e-14 rel error.

    Returns ``(v0, accel_profile, velocity_profile)``.
    """
    dxy = np.ascontiguousarray(xy_displacements, dtype=np.float64)
    hdg = np.ascontiguousarray(heading_profile, dtype=np.float64)
    dt = float(discretization_time)
    jp = float(jerk_penalty)

    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "fit_vel_accel_exact_c", None)
        if fn is not None:
            return fn(dxy, hdg, dt, jp, _alloc_1d_f64)

    # Pure-Python 106-bit DoubleDouble exact fallback (avoids 1/dt error amplification in acc = diff(v)/dt).
    m = len(hdg)
    if m == 0:
        return 0.0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    d_dd: List[Tuple[float, float]] = []
    for k in range(m):
        sk, ck = _dd_sincos(float(hdg[k]))
        px = _dd_mul(float(dxy[k, 0]), 0.0, ck[0], ck[1])
        py = _dd_mul(float(dxy[k, 1]), 0.0, sk[0], sk[1])
        d_dd.append(_dd_add(px[0], px[1], py[0], py[1]))
    if m == 1:
        v0_dd = _dd_div(d_dd[0][0], d_dd[0][1], dt, 0.0)
        v0 = v0_dd[0] + v0_dd[1]
        return float(v0), np.empty(0, dtype=np.float64), np.array([v0], dtype=np.float64)
    if m == 2:
        v0_dd = _dd_div(d_dd[0][0], d_dd[0][1], dt, 0.0)
        v1_dd = _dd_div(d_dd[1][0], d_dd[1][1], dt, 0.0)
        dv_dd = _dd_sub(v1_dd[0], v1_dd[1], v0_dd[0], v0_dd[1])
        a0_dd = _dd_div(dv_dd[0], dv_dd[1], dt, 0.0)
        v = np.array([v0_dd[0] + v0_dd[1], v1_dd[0] + v1_dd[1]], dtype=np.float64)
        return float(v[0]), np.array([a0_dd[0] + a0_dd[1]], dtype=np.float64), v

    dt2_dd = _dd_two_prod(dt, dt)
    w_dd = _dd_div(jp, 0.0, dt2_dd[0], dt2_dd[1])
    if jp > 0.0 and w_dd[0] > 1e10 * dt2_dd[0]:
        v_dd = _solve_vel_accel_qr_dd(d_dd, m, dt, jp)
    else:
        mw2 = (-2.0 * w_dd[0], -2.0 * w_dd[1])
        d0_dd = [dt2_dd] * m
        d1_dd = [(0.0, 0.0)] * m
        d2_dd = [(0.0, 0.0)] * m
        for k in range(m - 2):
            d0_dd[k] = _dd_add(d0_dd[k][0], d0_dd[k][1], w_dd[0], w_dd[1])
            d0_dd[k + 1] = _dd_add(d0_dd[k + 1][0], d0_dd[k + 1][1], 4.0 * w_dd[0], 4.0 * w_dd[1])
            d0_dd[k + 2] = _dd_add(d0_dd[k + 2][0], d0_dd[k + 2][1], w_dd[0], w_dd[1])
            d1_dd[k] = _dd_add(d1_dd[k][0], d1_dd[k][1], mw2[0], mw2[1])
            d1_dd[k + 1] = _dd_add(d1_dd[k + 1][0], d1_dd[k + 1][1], mw2[0], mw2[1])
            d2_dd[k] = w_dd
        rhs_dd = [_dd_mul(dt, 0.0, dk[0], dk[1]) for dk in d_dd]
        v_dd, min_p, max_p = _solve_pentadiag_spd_dd(d0_dd, d1_dd, d2_dd, rhs_dd)
        if jp > 0.0 and (not (min_p > 0.0) or max_p > 1e10 * min_p):
            v_dd = _solve_vel_accel_qr_dd(d_dd, m, dt, jp)
    v = np.array([vh + vl for vh, vl in v_dd], dtype=np.float64)
    acc = np.empty(m - 1, dtype=np.float64)
    for i in range(m - 1):
        dv = _dd_sub(v_dd[i + 1][0], v_dd[i + 1][1], v_dd[i][0], v_dd[i][1])
        ai = _dd_div(dv[0], dv[1], dt, 0.0)
        acc[i] = ai[0] + ai[1]
    return float(v[0]), acc, v


def exact_fit_curv_rate(
    heading_displacements: npt.NDArray[np.float64],
    velocity_profile: npt.NDArray[np.float64],
    discretization_time: float,
    curvature_rate_penalty: float,
    initial_curvature_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Solve exact regularized curvature/curvature-rate least squares to <= 1e-14 rel error.

    Returns ``(k0, curv_rate_profile, curv_profile)``.
    """
    dhdg = np.ascontiguousarray(heading_displacements, dtype=np.float64)
    vel = np.ascontiguousarray(velocity_profile, dtype=np.float64)
    dt = float(discretization_time)
    crp = float(curvature_rate_penalty)
    icp = float(initial_curvature_penalty)

    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "fit_curv_rate_exact_c", None)
        if fn is not None:
            return fn(dhdg, vel, dt, crp, icp, _alloc_1d_f64)

    m = len(dhdg)
    if m == 0:
        return 0.0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if m == 1:
        vdt = _dd_two_prod(float(vel[0]), dt)
        vdt2 = _dd_mul(vdt[0], vdt[1], vdt[0], vdt[1])
        denom = _dd_add(vdt2[0], vdt2[1], icp, 0.0)
        if denom[0] == 0.0 and denom[1] == 0.0:
            raise ZeroDivisionError("float division by zero")
        num = _dd_mul(vdt[0], vdt[1], float(dhdg[0]), 0.0)
        k0_dd = _dd_div(num[0], num[1], denom[0], denom[1])
        k0 = k0_dd[0] + k0_dd[1]
        return float(k0), np.empty(0, dtype=np.float64), np.array([k0], dtype=np.float64)

    # Exact O(M) symmetric tridiagonal SPD system in kappa with 106-bit DD accuracy (+ Givens QR fallback)
    dt2_dd = _dd_two_prod(dt, dt)
    w_dd = _dd_div(crp, 0.0, dt2_dd[0], dt2_dd[1])
    mw_dd = (-w_dd[0], -w_dd[1])
    d0_dd: List[Tuple[float, float]] = []
    rhs_dd: List[Tuple[float, float]] = []
    for k in range(m):
        ak = _dd_two_prod(float(vel[k]), dt)
        a2 = _dd_mul(ak[0], ak[1], ak[0], ak[1])
        diag = a2
        if k == 0:
            diag = _dd_add(diag[0], diag[1], icp, 0.0)
        if k > 0:
            diag = _dd_add(diag[0], diag[1], w_dd[0], w_dd[1])
        if k < m - 1:
            diag = _dd_add(diag[0], diag[1], w_dd[0], w_dd[1])
        d0_dd.append(diag)
        rhs_dd.append(_dd_mul(ak[0], ak[1], float(dhdg[k]), 0.0))
    d1_dd = [mw_dd] * (m - 1) + [(0.0, 0.0)]
    kap_dd, min_p, max_p, singular = _solve_tridiag_spd_dd(d0_dd, d1_dd, rhs_dd)
    if singular or not (min_p > 0.0) or (crp >= 0.0 and icp >= 0.0 and max_p > 1e10 * min_p):
        if crp >= 0.0 and icp >= 0.0:
            kap_dd = _solve_curv_rate_qr_dd(dhdg, vel, m, dt, crp, icp)
            if kap_dd is None:
                raise ZeroDivisionError("float division by zero")
        elif singular or kap_dd is None:
            raise ZeroDivisionError("float division by zero")
    kap = np.array([kh + kl for kh, kl in kap_dd], dtype=np.float64)
    dk = np.empty(m - 1, dtype=np.float64)
    for i in range(m - 1):
        dk_dd = _dd_sub(kap_dd[i + 1][0], kap_dd[i + 1][1], kap_dd[i][0], kap_dd[i][1])
        di = _dd_div(dk_dd[0], dk_dd[1], dt, 0.0)
        dk[i] = di[0] + di[1]
    return float(kap[0]), dk, kap


def exact_lateral_lqr(
    lat_err: float,
    hdg_err: float,
    steer_angle: float,
    velocity_profile: npt.NDArray[np.float64],
    curvature_profile: npt.NDArray[np.float64],
    dt: float,
    wheel_base: float,
    q_lat: npt.NDArray[np.float64],
    r_lat: npt.NDArray[np.float64],
) -> float:
    """Exact continuous-time ZOH lateral LQR steering-rate command (general 3x3 Q)."""
    q_arr = np.ascontiguousarray(q_lat, dtype=np.float64)
    q00 = float(q_arr[0, 0])
    q01 = float(q_arr[0, 1])
    q02 = float(q_arr[0, 2])
    q10 = float(q_arr[1, 0])
    q11 = float(q_arr[1, 1])
    q12 = float(q_arr[1, 2])
    q20 = float(q_arr[2, 0])
    q21 = float(q_arr[2, 1])
    q22 = float(q_arr[2, 2])
    is_diag = (q01 == 0.0 and q02 == 0.0 and q10 == 0.0 and q12 == 0.0 and q20 == 0.0 and q21 == 0.0)
    rl = float(r_lat[0, 0])
    vel = np.ascontiguousarray(velocity_profile, dtype=np.float64)
    curv = np.ascontiguousarray(curvature_profile, dtype=np.float64)

    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "lqr_lateral_exact_c", None)
        if fn is not None:
            if is_diag:
                return float(
                    fn(float(lat_err), float(hdg_err), float(steer_angle), vel, curv, float(dt), float(wheel_base), q00, q11, q22, rl)
                )
            return float(
                fn(float(lat_err), float(hdg_err), float(steer_angle), vel, curv, float(dt), float(wheel_base), q_arr, rl)
            )

    # Exact 106-bit DoubleDouble ZOH lateral propagation (eliminates steady-turn a02*steer_angle + g0 cancellation).
    z = (0.0, 0.0)
    a01 = a02 = a12 = z
    b0 = b1 = b2 = z
    g0 = g1 = z
    ddt = (float(dt), 0.0)
    inv_wb = _dd_div(1.0, 0.0, float(wheel_base), 0.0)
    half_dt = (0.5 * ddt[0], 0.0)
    sixth_dt = _dd_div(ddt[0], 0.0, 6.0, 0.0)
    for v, kap in zip(vel.tolist(), curv.tolist()):
        vdt = _dd_two_prod(v, ddt[0])
        vdt_l = _dd_mul(vdt[0], vdt[1], inv_wb[0], inv_wb[1])
        vdt_vdt_l = _dd_mul(vdt[0], vdt[1], vdt_l[0], vdt_l[1])
        p02 = (0.5 * vdt_vdt_l[0], 0.5 * vdt_vdt_l[1])

        t_a = _dd_mul(vdt[0], vdt[1], a12[0], a12[1])
        a02 = _dd_add(a02[0], a02[1], t_a[0], t_a[1])
        a02 = _dd_add(a02[0], a02[1], p02[0], p02[1])
        a01 = _dd_add(a01[0], a01[1], vdt[0], vdt[1])
        a12 = _dd_add(a12[0], a12[1], vdt_l[0], vdt_l[1])

        tb1 = _dd_mul(vdt[0], vdt[1], b1[0], b1[1])
        tb2 = _dd_mul(p02[0], p02[1], b2[0], b2[1])
        tb3 = _dd_mul(vdt_vdt_l[0], vdt_vdt_l[1], sixth_dt[0], sixth_dt[1])
        b0 = _dd_add(b0[0], b0[1], tb1[0], tb1[1])
        b0 = _dd_add(b0[0], b0[1], tb2[0], tb2[1])
        b0 = _dd_add(b0[0], b0[1], tb3[0], tb3[1])

        t11 = _dd_mul(vdt_l[0], vdt_l[1], b2[0], b2[1])
        t12 = _dd_mul(vdt_l[0], vdt_l[1], half_dt[0], half_dt[1])
        b1 = _dd_add(b1[0], b1[1], t11[0], t11[1])
        b1 = _dd_add(b1[0], b1[1], t12[0], t12[1])
        b2 = _dd_add(b2[0], b2[1], ddt[0], 0.0)

        tg1 = _dd_mul(vdt[0], vdt[1], g1[0], g1[1])
        tgk = _dd_mul(vdt[0], vdt[1], kap, 0.0)
        tg2 = _dd_mul(0.5 * vdt[0], 0.5 * vdt[1], tgk[0], tgk[1])
        g0 = _dd_add(g0[0], g0[1], tg1[0], tg1[1])
        g0 = _dd_sub(g0[0], g0[1], tg2[0], tg2[1])
        g1 = _dd_sub(g1[0], g1[1], tgk[0], tgk[1])

    d_lat = float(lat_err)
    d_hdg = float(hdg_err)
    d_sa = float(steer_angle)
    t_e0_h = _dd_mul(a01[0], a01[1], d_hdg, 0.0)
    t_e0_s = _dd_mul(a02[0], a02[1], d_sa, 0.0)
    t_e0_sg = _dd_add(t_e0_s[0], t_e0_s[1], g0[0], g0[1])
    e0 = _dd_add(d_lat, 0.0, t_e0_h[0], t_e0_h[1])
    e0 = _dd_add(e0[0], e0[1], t_e0_sg[0], t_e0_sg[1])

    t_e1_s = _dd_mul(a12[0], a12[1], d_sa, 0.0)
    t_e1_sg = _dd_add(t_e1_s[0], t_e1_s[1], g1[0], g1[1])
    t_e1 = _dd_add(d_hdg, 0.0, t_e1_sg[0], t_e1_sg[1])
    e1 = _principal_value_exact_dd(t_e1[0], t_e1[1])
    e2 = _principal_value_exact_dd(d_sa, 0.0)

    def _dd_lin3(c0: float, x0: Tuple[float, float], c1: float, x1: Tuple[float, float], c2: float, x2: Tuple[float, float]) -> Tuple[float, float]:
        p0 = _dd_mul(c0, 0.0, x0[0], x0[1])
        p1 = _dd_mul(c1, 0.0, x1[0], x1[1])
        p2 = _dd_mul(c2, 0.0, x2[0], x2[1])
        s = _dd_add(p0[0], p0[1], p1[0], p1[1])
        return _dd_add(s[0], s[1], p2[0], p2[1])

    if is_diag:
        qe0 = _dd_mul(q00, 0.0, e0[0], e0[1])
        qe1 = _dd_mul(q11, 0.0, e1[0], e1[1])
        qe2 = _dd_mul(q22, 0.0, e2[0], e2[1])
        qb0 = _dd_mul(q00, 0.0, b0[0], b0[1])
        qb1 = _dd_mul(q11, 0.0, b1[0], b1[1])
        qb2 = _dd_mul(q22, 0.0, b2[0], b2[1])
    else:
        qe0 = _dd_lin3(q00, e0, q01, e1, q02, e2)
        qe1 = _dd_lin3(q10, e0, q11, e1, q12, e2)
        qe2 = _dd_lin3(q20, e0, q21, e1, q22, e2)
        qb0 = _dd_lin3(q00, b0, q01, b1, q02, b2)
        qb1 = _dd_lin3(q10, b0, q11, b1, q12, b2)
        qb2 = _dd_lin3(q20, b0, q21, b1, q22, b2)

    n0 = _dd_mul(b0[0], b0[1], qe0[0], qe0[1])
    n1 = _dd_mul(b1[0], b1[1], qe1[0], qe1[1])
    n2 = _dd_mul(b2[0], b2[1], qe2[0], qe2[1])
    numer = _dd_add(n0[0], n0[1], n1[0], n1[1])
    numer = _dd_add(numer[0], numer[1], n2[0], n2[1])

    d0 = _dd_mul(b0[0], b0[1], qb0[0], qb0[1])
    d1 = _dd_mul(b1[0], b1[1], qb1[0], qb1[1])
    d2 = _dd_mul(b2[0], b2[1], qb2[0], qb2[1])
    denom = _dd_add(d0[0], d0[1], d1[0], d1[1])
    denom = _dd_add(denom[0], denom[1], d2[0], d2[1])
    denom = _dd_add(denom[0], denom[1], rl, 0.0)
    if denom[0] == 0.0 and denom[1] == 0.0:
        raise ZeroDivisionError("float division by zero")
    q_res = _dd_div(-numer[0], -numer[1], denom[0], denom[1])
    return float(q_res[0] + q_res[1])
