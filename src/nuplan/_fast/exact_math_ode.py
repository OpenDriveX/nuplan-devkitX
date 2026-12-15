"""Exact continuous-time ODE solvers for KinematicBicycle and IDM dynamics."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from nuplan._fast.exact_math_dd import (
    _dd_add,
    _dd_div,
    _dd_gt,
    _dd_ldexp,
    _dd_lt,
    _dd_mul,
    _dd_sincos_dd,
    _dd_sub,
    _dd_two_prod,
    _dd_two_sum,
    _principal_value_exact,
    _principal_value_exact_dd,
    _principal_value_exact_f64_dd,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp

# 8-point Gauss-Legendre spectral collocation tables on [0, 1] (degree-15 quadrature)
_GL8_X = np.array(
    [
        1.98550717512318842e-02,
        1.01666761293186636e-01,
        2.37233795041835505e-01,
        4.08282678752175110e-01,
        5.91717321247824946e-01,
        7.62766204958164495e-01,
        8.98333238706813364e-01,
        9.80144928248768088e-01,
    ],
    dtype=np.float64,
)
_GL8_W = np.array(
    [
        5.06142681451881293e-02,
        1.11190517226687241e-01,
        1.56853322938943635e-01,
        1.81341891689180995e-01,
        1.81341891689180995e-01,
        1.56853322938943635e-01,
        1.11190517226687241e-01,
        5.06142681451881293e-02,
    ],
    dtype=np.float64,
)
_GL8_P6 = np.array(
    [
        2.09892191067032302e-01,
        -5.59107383143364611e-01,
        6.16604863502535849e-01,
        -2.67389671426203568e-01,
        -2.67389671426203568e-01,
        6.16604863502535849e-01,
        -5.59107383143364611e-01,
        2.09892191067032302e-01,
    ],
    dtype=np.float64,
)
_GL8_P7 = np.array(
    [
        -1.17692456447713562e-01,
        3.77896937084592099e-01,
        -6.31774553119004767e-01,
        7.84906557921813186e-01,
        -7.84906557921813186e-01,
        6.31774553119004767e-01,
        -3.77896937084592099e-01,
        1.17692456447713562e-01,
    ],
    dtype=np.float64,
)
_GL8_S = np.array(
    [
        [2.53071340725940647e-02, -9.10594330597007569e-03, 6.28083114703047434e-03, -4.48301561305475185e-03, 3.07849136832677971e-03, -1.91767525463695234e-03, 9.72757664059263507e-04, -2.77508327116919205e-04],
        [5.47593217675543184e-02, 5.55952586133436205e-02, -1.36397962357816694e-02, 8.14970885836055134e-03, -5.21535208914715356e-03, 3.13975298546366900e-03, -1.56493491094894239e-03, 4.42802304342237833e-04],
        [4.85875359989128841e-02, 1.20859524997173173e-01, 7.84266614694718173e-02, -1.59751033618784309e-02, 8.37173272022616322e-03, -4.64346586210448008e-03, 2.22571477528489981e-03, -6.18805695250515412e-04],
        [5.18655209705812317e-02, 1.06193490148348405e-01, 1.70671134274553632e-01, 9.06709458445904976e-02, -1.60210413210250119e-02, 7.24120656122227008e-03, -3.19781431036077028e-03, 8.59236584264852737e-04],
        [4.97550315609232782e-02, 1.14388331537047999e-01, 1.49612116377721371e-01, 1.97362933010205993e-01, 9.06709458445904976e-02, -1.38178113356099783e-02, 4.99702707833882872e-03, -1.25125282539310500e-03],
        [5.12330738404386463e-02, 1.08964802451402332e-01, 1.61496788801048119e-01, 1.72970158968954818e-01, 1.97316995051059429e-01, 7.84266614694718173e-02, -9.66900777048593230e-03, 2.02673214627524870e-03],
        [5.01714658408458913e-02, 1.12755452137636172e-01, 1.53713569953479984e-01, 1.86557243778328136e-01, 1.73192182830820440e-01, 1.70493119174725316e-01, 5.55952586133436205e-02, -4.14505362236619081e-03],
        [5.08917764723050489e-02, 1.10217759562627970e-01, 1.58770998193580593e-01, 1.78263400320854221e-01, 1.85824907302235748e-01, 1.50572491791913177e-01, 1.20296460532657315e-01, 2.53071340725940647e-02],
    ],
    dtype=np.float64,
)


def _phi1(u: float) -> float:
    if abs(u) < 0.1:
        acc = 1.0 / 39916800.0
        acc = -1.0 / 3628800.0 + u * acc
        acc = 1.0 / 362880.0 + u * acc
        acc = -1.0 / 40320.0 + u * acc
        acc = 1.0 / 5040.0 + u * acc
        acc = -1.0 / 720.0 + u * acc
        acc = 1.0 / 120.0 + u * acc
        acc = -1.0 / 24.0 + u * acc
        acc = 1.0 / 6.0 + u * acc
        acc = -0.5 + u * acc
        return 1.0 + u * acc
    return -math.expm1(-u) / u


def _phi2(u: float) -> float:
    if abs(u) < 0.25:
        acc = 1.0 / 87178291200.0
        acc = -1.0 / 6227020800.0 + u * acc
        acc = 1.0 / 479001600.0 + u * acc
        acc = -1.0 / 39916800.0 + u * acc
        acc = 1.0 / 3628800.0 + u * acc
        acc = -1.0 / 362880.0 + u * acc
        acc = 1.0 / 40320.0 + u * acc
        acc = -1.0 / 5040.0 + u * acc
        acc = 1.0 / 720.0 + u * acc
        acc = -1.0 / 120.0 + u * acc
        acc = 1.0 / 24.0 + u * acc
        acc = -1.0 / 6.0 + u * acc
        return 0.5 + u * acc
    return (1.0 - _phi1(u)) / u


def _phi3(u: float) -> float:
    if abs(u) < 0.5:
        acc = -1.0 / 6402373705728000.0
        acc = 1.0 / 355687428096000.0 + u * acc
        acc = -1.0 / 20922789888000.0 + u * acc
        acc = 1.0 / 1307674368000.0 + u * acc
        acc = -1.0 / 87178291200.0 + u * acc
        acc = 1.0 / 6227020800.0 + u * acc
        acc = -1.0 / 479001600.0 + u * acc
        acc = 1.0 / 39916800.0 + u * acc
        acc = -1.0 / 3628800.0 + u * acc
        acc = 1.0 / 362880.0 + u * acc
        acc = -1.0 / 40320.0 + u * acc
        acc = 1.0 / 5040.0 + u * acc
        acc = -1.0 / 720.0 + u * acc
        acc = 1.0 / 120.0 + u * acc
        acc = -1.0 / 24.0 + u * acc
        return (1.0 / 6.0) + u * acc
    return (0.5 - _phi2(u)) / u


def _sinc(x: float) -> float:
    if abs(x) < 1e-4:
        x2 = x * x
        return 1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 - x2 / 5040.0))
    return math.sin(x) / x


_DD_LN2 = (0.6931471805599453, 2.3190468138462996e-17)
_INV_LN2 = 1.44269504088896340736


def _dd_exp_neg(u: Tuple[float, float]) -> Tuple[float, float]:
    """106-bit DoubleDouble exp(-u) for u >= 0 via range reduction u = k*ln(2) + r."""
    if u[0] >= 750.0:
        return (0.0, 0.0)
    if u[0] == 0.0 and u[1] == 0.0:
        return (1.0, 0.0)
    kf = round(u[0] * _INV_LN2)
    k = int(kf)
    kln = _dd_mul(float(k), 0.0, _DD_LN2[0], _DD_LN2[1])
    r = _dd_sub(u[0], u[1], kln[0], kln[1])
    neg_r = (-r[0], -r[1])
    s = (1.0, 0.0)
    term = (1.0, 0.0)
    for n in range(1, 25):
        p = _dd_mul(term[0], term[1], neg_r[0], neg_r[1])
        term = _dd_div(p[0], p[1], float(n), 0.0)
        s = _dd_add(s[0], s[1], term[0], term[1])
    return _dd_ldexp(s, -k)


def _dd_phi3(u: Tuple[float, float]) -> Tuple[float, float]:
    """106-bit DoubleDouble phi3(u) = sum_{k>=0} (-u)^k / (k+3)! for |u| <= 0.5."""
    neg_u = (-u[0], -u[1])
    term = _dd_div(1.0, 0.0, 6.0, 0.0)
    s = term
    for k in range(1, 23):
        p = _dd_mul(term[0], term[1], neg_u[0], neg_u[1])
        term = _dd_div(p[0], p[1], float(k + 3), 0.0)
        s = _dd_add(s[0], s[1], term[0], term[1])
    return s


def exact_kinematic_bicycle_step(
    h0: float,
    v0: float,
    a0: float,
    sa0: float,
    ideal_ax: float,
    ideal_sr: float,
    dt: float,
    wheel_base: float,
    max_sa: float,
    tau_a: float,
    tau_s: float,
) -> Tuple[float, float, float, float, float, float, float, float, float]:
    """Exact KinematicBicycle propagation step returning ``(dx, dy, next_h, next_v, next_a, next_sa, next_sr, next_ang_v, next_ang_a)``."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "kinematic_bicycle_step_exact_c", None)
        if fn is not None:
            return fn(
                float(h0), float(v0), float(a0), float(sa0),
                float(ideal_ax), float(ideal_sr), float(dt),
                float(wheel_base), float(max_sa), float(tau_a), float(tau_s),
            )

    h0_raw = float(h0)
    h0 = _principal_value_exact(h0_raw)
    v0 = float(v0)
    a0 = float(a0)
    sa0 = float(sa0)
    ideal_ax = float(ideal_ax)
    ideal_sr = float(ideal_sr)
    dt = float(dt)
    wb = float(wheel_base)
    max_sa = float(max_sa)
    tau_a = float(tau_a)
    tau_s = float(tau_s)
    inv_wb = 1.0 / wb
    da = ideal_ax - a0

    def eval_a(t: float) -> float:
        if tau_a <= 0.0 or da == 0.0:
            return ideal_ax
        u = t / tau_a
        if u >= 750.0:
            return ideal_ax
        if u >= 2.0:
            return ideal_ax - da * math.exp(-u)
        if u < 1e-4:
            return a0 + da * (u * _phi1(u))
        return a0 + da * (-math.expm1(-u))

    def eval_v(t: float) -> float:
        if tau_a <= 0.0 or da == 0.0:
            return v0 + ideal_ax * t
        u = t / tau_a
        if u >= 750.0:
            return v0 + ideal_ax * t - da * tau_a
        if u >= 2.0:
            dtau = da * tau_a
            return v0 + ideal_ax * t - dtau + dtau * math.exp(-u)
        if u < 0.25:
            return v0 + a0 * t + da * t * (u * _phi2(u))
        return v0 + a0 * t + da * t * (1.0 - _phi1(u))

    def eval_s_dd(t: float) -> Tuple[float, float]:
        dt2 = _dd_two_prod(t, t)
        if tau_a <= 0.0 or da == 0.0:
            p1 = _dd_two_prod(v0, t)
            p2 = _dd_mul(0.5 * ideal_ax, 0.0, dt2[0], dt2[1])
            return _dd_add(p1[0], p1[1], p2[0], p2[1])
        da_dd = _dd_two_sum(ideal_ax, -a0)
        u = _dd_div(t, 0.0, tau_a, 0.0)
        p1 = _dd_two_prod(v0, t)
        if u[0] >= 750.0:
            p2 = _dd_mul(0.5 * ideal_ax, 0.0, dt2[0], dt2[1])
            s12 = _dd_add(p1[0], p1[1], p2[0], p2[1])
            dtau = _dd_mul(da_dd[0], da_dd[1], tau_a, 0.0)
            tmt = _dd_two_sum(t, -tau_a)
            p3 = _dd_mul(dtau[0], dtau[1], tmt[0], tmt[1])
            return _dd_sub(s12[0], s12[1], p3[0], p3[1])
        if u[0] < 0.5:
            p2 = _dd_mul(0.5 * a0, 0.0, dt2[0], dt2[1])
            s12 = _dd_add(p1[0], p1[1], p2[0], p2[1])
            up3 = _dd_mul(u[0], u[1], *(_dd_phi3(u)))
            dad2 = _dd_mul(da_dd[0], da_dd[1], dt2[0], dt2[1])
            p3 = _dd_mul(dad2[0], dad2[1], up3[0], up3[1])
            return _dd_add(s12[0], s12[1], p3[0], p3[1])
        p2 = _dd_mul(0.5 * ideal_ax, 0.0, dt2[0], dt2[1])
        s12 = _dd_add(p1[0], p1[1], p2[0], p2[1])
        dtau = _dd_mul(da_dd[0], da_dd[1], tau_a, 0.0)
        tmt = _dd_two_sum(t, -tau_a)
        p3 = _dd_mul(dtau[0], dtau[1], tmt[0], tmt[1])
        s123 = _dd_sub(s12[0], s12[1], p3[0], p3[1])
        dtau2 = _dd_mul(dtau[0], dtau[1], tau_a, 0.0)
        em = _dd_exp_neg(u)
        p4 = _dd_mul(dtau2[0], dtau2[1], em[0], em[1])
        return _dd_sub(s123[0], s123[1], p4[0], p4[1])

    def eval_ds_dd(t0: float, t1: float) -> Tuple[float, float]:
        if tau_a <= 0.0 or da == 0.0:
            dt_dd = _dd_two_sum(t1, -t0)
            tsum_dd = _dd_two_sum(t1, t0)
            p_v = _dd_mul(v0, 0.0, dt_dd[0], dt_dd[1])
            dt_ts = _dd_mul(dt_dd[0], dt_dd[1], tsum_dd[0], tsum_dd[1])
            p_a = _dd_mul(0.5 * ideal_ax, 0.0, dt_ts[0], dt_ts[1])
            return _dd_add(p_v[0], p_v[1], p_a[0], p_a[1])
        s1 = eval_s_dd(t1)
        s0 = eval_s_dd(t0)
        return _dd_sub(s1[0], s1[1], s0[0], s0[1])

    h0_dd = _principal_value_exact_f64_dd(h0_raw)

    def const_steer(
        steer_c_dd: Tuple[float, float], t0: float, t1: float, dth: Tuple[float, float], dx: float, dy: float
    ) -> Tuple[Tuple[float, float], float, float]:
        ds_dd = eval_ds_dd(t0, t1)
        if steer_c_dd[0] == 0.0 and steer_c_dd[1] == 0.0:
            th_dd = _dd_add(h0_dd[0], h0_dd[1], dth[0], dth[1])
            s_th, c_th = _dd_sincos_dd(th_dd[0], th_dd[1])
            return dth, dx + _dd_mul(ds_dd[0], ds_dd[1], c_th[0], c_th[1])[0], dy + _dd_mul(ds_dd[0], ds_dd[1], s_th[0], s_th[1])[0]
        s_st, c_st = _dd_sincos_dd(steer_c_dd[0], steer_c_dd[1])
        tan_dd = _dd_div(s_st[0], s_st[1], c_st[0], c_st[1])
        kap_dd = _dd_div(tan_dd[0], tan_dd[1], wheel_base, 0.0)
        dth_s = _dd_mul(kap_dd[0], kap_dd[1], ds_dd[0], ds_dd[1])
        half_dth_dd = (0.5 * dth_s[0], 0.5 * dth_s[1])
        if abs(half_dth_dd[0]) < 1e-4:
            chord_dd = _dd_mul(ds_dd[0], ds_dd[1], _sinc(half_dth_dd[0]), 0.0)
        else:
            s_hd, _ = _dd_sincos_dd(half_dth_dd[0], half_dth_dd[1])
            chord_dd = _dd_div(2.0 * s_hd[0], 2.0 * s_hd[1], kap_dd[0], kap_dd[1])
        base = _dd_add(h0_dd[0], h0_dd[1], dth[0], dth[1])
        mid_dd = _dd_add(base[0], base[1], half_dth_dd[0], half_dth_dd[1])
        s_mh, c_mh = _dd_sincos_dd(mid_dd[0], mid_dd[1])
        return (
            _dd_add(dth[0], dth[1], dth_s[0], dth_s[1]),
            dx + _dd_mul(chord_dd[0], chord_dd[1], c_mh[0], c_mh[1])[0],
            dy + _dd_mul(chord_dd[0], chord_dd[1], s_mh[0], s_mh[1])[0],
        )

    def gl8_rec(
        sa_s_dd: Tuple[float, float],
        d_sa_dd: Tuple[float, float],
        sa_tgt_dd: Tuple[float, float],
        tau_eff: float,
        t0: float,
        t1: float,
        depth: int,
        dth: Tuple[float, float],
        dx: float,
        dy: float,
    ) -> Tuple[Tuple[float, float], float, float]:
        h = t1 - t0
        if h <= 0.0:
            return dth, dx, dy
        mid = 0.5 * (t0 + t1)
        if tau_eff > 0.0 and h > 2.2 * tau_eff and depth < 24 and mid > t0 and mid < t1:
            dth, dx, dy = gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, t0, mid, depth + 1, dth, dx, dy)
            return gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, mid, t1, depth + 1, dth, dx, dy)
        ts_j = t0 + h * _GL8_X
        vs = np.array([eval_v(float(t)) for t in ts_j], dtype=np.float64)
        f_th = np.empty(8, dtype=np.float64)
        for j in range(8):
            tj = float(ts_j[j])
            if tau_s > 0.0:
                u = tj / tau_s
                if u >= 2.0:
                    em = 0.0 if u >= 750.0 else math.exp(-u)
                    p_em = _dd_mul(d_sa_dd[0], d_sa_dd[1], em, 0.0)
                    del_j = _dd_sub(sa_tgt_dd[0], sa_tgt_dd[1], p_em[0], p_em[1])[0]
                else:
                    p_u = _dd_mul(d_sa_dd[0], d_sa_dd[1], u * _phi1(u), 0.0)
                    del_j = _dd_add(sa_s_dd[0], sa_s_dd[1], p_u[0], p_u[1])[0]
            else:
                del_j = sa_tgt_dd[0]
            f_th[j] = vs[j] * math.tan(del_j) * inv_wb
        abs_fth = np.abs(f_th)
        phi_span = float(np.dot(_GL8_W, abs_fth))
        max_node_phi = float(np.max(abs_fth))
        if (h * phi_span > 1.2 or h * max_node_phi > 1.5) and depth < 24 and mid > t0 and mid < t1:
            dth, dx, dy = gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, t0, mid, depth + 1, dth, dx, dy)
            return gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, mid, t1, depth + 1, dth, dx, dy)
        base_sum = _dd_add(h0_dd[0], h0_dd[1], dth[0], dth[1])
        base_h = _principal_value_exact_dd(base_sum[0], base_sum[1])
        s_th_vec = _GL8_S @ f_th
        th_nodes = np.empty(8, dtype=np.float64)
        step_dth_dd = (0.0, 0.0)
        for i in range(8):
            inc_h, inc_l = _dd_two_prod(h, float(s_th_vec[i]))
            ni = _dd_add(base_h[0], base_h[1], inc_h, inc_l)
            th_nodes[i] = _principal_value_exact_dd(ni[0], ni[1])[0]
            wh, wl = _dd_two_prod(float(_GL8_W[i]), float(f_th[i]))
            step_dth_dd = _dd_add(step_dth_dd[0], step_dth_dd[1], wh, wl)
        fx = vs * np.cos(th_nodes)
        fy = vs * np.sin(th_nodes)
        step_dx = float(np.dot(_GL8_W, fx))
        step_dy = float(np.dot(_GL8_W, fy))
        modal = h * max(
            abs(float(np.dot(_GL8_P6, f_th))),
            abs(float(np.dot(_GL8_P7, f_th))),
            abs(float(np.dot(_GL8_P6, fx))),
            abs(float(np.dot(_GL8_P7, fx))),
            abs(float(np.dot(_GL8_P6, fy))),
            abs(float(np.dot(_GL8_P7, fy))),
        )
        dth_inc = _dd_mul(h, 0.0, step_dth_dd[0], step_dth_dd[1])
        scale = max(1.0, abs(dth_inc[0]), abs(step_dx * h), abs(step_dy * h))
        if modal > 2e-7 * scale and depth < 24 and mid > t0 and mid < t1:
            dth, dx, dy = gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, t0, mid, depth + 1, dth, dx, dy)
            return gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_eff, mid, t1, depth + 1, dth, dx, dy)
        return _dd_add(dth[0], dth[1], dth_inc[0], dth_inc[1]), dx + h * step_dx, dy + h * step_dy

    def gl8_tau_a(
        sa_s_dd: Tuple[float, float],
        d_sa_dd: Tuple[float, float],
        sa_tgt_dd: Tuple[float, float],
        t0: float,
        t1: float,
        dth: Tuple[float, float],
        dx: float,
        dy: float,
    ) -> Tuple[Tuple[float, float], float, float]:
        if tau_a > 0.0 and da != 0.0:
            t_bl_a = tau_a * (40.0 + max(0.0, math.log(max(1.0, abs(da)))))
            if t0 < t_bl_a:
                t_a_end = min(t1, t_bl_a)
                tau_min = min(tau_s, tau_a) if tau_s > 0.0 else tau_a
                dth, dx, dy = gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_min, t0, t_a_end, 0, dth, dx, dy)
                if t_a_end < t1:
                    dth, dx, dy = gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_s, t_a_end, t1, 0, dth, dx, dy)
                return dth, dx, dy
        return gl8_rec(sa_s_dd, d_sa_dd, sa_tgt_dd, tau_s, t0, t1, 0, dth, dx, dy)

    def gl8_with_bl(
        sa_s_dd: Tuple[float, float],
        d_sa_dd: Tuple[float, float],
        sa_tgt_dd: Tuple[float, float],
        t0: float,
        t1: float,
        dth: Tuple[float, float],
        dx: float,
        dy: float,
    ) -> Tuple[Tuple[float, float], float, float]:
        if tau_s > 0.0:
            t_bl = tau_s * (40.0 + max(0.0, math.log(max(1.0, abs(d_sa_dd[0])))))
            if t0 >= t_bl:
                return const_steer(sa_tgt_dd, t0, t1, dth, dx, dy)
            if t1 > t_bl:
                dth, dx, dy = gl8_tau_a(sa_s_dd, d_sa_dd, sa_tgt_dd, t0, t_bl, dth, dx, dy)
                return const_steer(sa_tgt_dd, t_bl, t1, dth, dx, dy)
        return gl8_tau_a(sa_s_dd, d_sa_dd, sa_tgt_dd, t0, t1, dth, dx, dy)

    if dt <= 0.0:
        sa_c = max(-max_sa, min(max_sa, sa0))
        return (0.0, 0.0, h0, v0, a0, sa_c, 0.0, v0 * math.tan(sa_c) * inv_wb, a0 * math.tan(sa_c) * inv_wb)

    sr_dt_dd = _dd_two_prod(ideal_sr, dt)
    sa_target_dd = _dd_add(sa0, 0.0, sr_dt_dd[0], sr_dt_dd[1])
    sa_clamped0 = max(-max_sa, min(max_sa, sa0))
    dth_dd: Tuple[float, float] = (0.0, 0.0)
    dx = dy = 0.0
    if tau_s <= 0.0:
        if _dd_gt(sa_target_dd, (max_sa, 0.0)):
            end_sa_dd = (max_sa, 0.0)
        elif _dd_lt(sa_target_dd, (-max_sa, 0.0)):
            end_sa_dd = (-max_sa, 0.0)
        else:
            end_sa_dd = sa_target_dd
        end_sa = end_sa_dd[0]
        end_sr = 0.0
        dth_dd, dx, dy = const_steer(end_sa_dd, 0.0, dt, dth_dd, dx, dy)
    elif (
        (sr_dt_dd[0] == 0.0 and sr_dt_dd[1] == 0.0)
        or (sa_clamped0 >= max_sa and not _dd_lt(sa_target_dd, (max_sa, 0.0)))
        or (sa_clamped0 <= -max_sa and not _dd_gt(sa_target_dd, (-max_sa, 0.0)))
    ):
        end_sa = sa_clamped0
        end_sr = 0.0
        dth_dd, dx, dy = const_steer((end_sa, 0.0), 0.0, dt, dth_dd, dx, dy)
    else:
        sa_start_dd = (sa_clamped0, 0.0)
        diff0 = _dd_two_sum(sa0, -sa_clamped0)
        d_sa_eff_dd = _dd_add(diff0[0], diff0[1], sr_dt_dd[0], sr_dt_dd[1])
        d_sa_eff = d_sa_eff_dd[0]
        u_end = dt / tau_s
        if u_end >= 750.0:
            sa_u_end_dd = sa_target_dd
        elif u_end >= 2.0:
            p_em = _dd_mul(d_sa_eff_dd[0], d_sa_eff_dd[1], math.exp(-u_end), 0.0)
            sa_u_end_dd = _dd_sub(sa_target_dd[0], sa_target_dd[1], p_em[0], p_em[1])
        else:
            p_u = _dd_mul(d_sa_eff_dd[0], d_sa_eff_dd[1], u_end * _phi1(u_end), 0.0)
            sa_u_end_dd = _dd_add(sa_start_dd[0], sa_start_dd[1], p_u[0], p_u[1])
        if _dd_gt(sa_u_end_dd, (max_sa, 0.0)) or _dd_lt(sa_u_end_dd, (-max_sa, 0.0)):
            sat_val = max_sa if _dd_gt(sa_u_end_dd, (max_sa, 0.0)) else -max_sa
            sat_diff = _dd_two_sum(sat_val, -sa_clamped0)
            frac = _dd_div(sat_diff[0], sat_diff[1], d_sa_eff_dd[0], d_sa_eff_dd[1])[0]
            if frac <= 0.0:
                t_sat = 0.0
            elif frac <= 0.5:
                t_sat = max(0.0, min(dt, -tau_s * math.log1p(-frac)))
            else:
                num_r = _dd_sub(sa_target_dd[0], sa_target_dd[1], sat_val, 0.0)
                ratio = _dd_div(num_r[0], num_r[1], d_sa_eff_dd[0], d_sa_eff_dd[1])[0]
                t_sat = dt if ratio <= 0.0 else max(0.0, min(dt, -tau_s * math.log(ratio)))
            if t_sat > 0.0:
                dth_dd, dx, dy = gl8_with_bl(sa_start_dd, d_sa_eff_dd, sa_target_dd, 0.0, t_sat, dth_dd, dx, dy)
            if t_sat < dt:
                dth_dd, dx, dy = const_steer((sat_val, 0.0), t_sat, dt, dth_dd, dx, dy)
            end_sa = sat_val
            end_sr = 0.0
        else:
            dth_dd, dx, dy = gl8_with_bl(sa_start_dd, d_sa_eff_dd, sa_target_dd, 0.0, dt, dth_dd, dx, dy)
            exp_m = 0.0 if u_end >= 750.0 else math.exp(-u_end)
            if u_end > 1.0:
                p_em = _dd_mul(d_sa_eff_dd[0], d_sa_eff_dd[1], exp_m, 0.0)
                end_sa = _dd_sub(sa_target_dd[0], sa_target_dd[1], p_em[0], p_em[1])[0]
            else:
                end_sa = sa_u_end_dd[0]
            if u_end >= 1500.0 or d_sa_eff == 0.0:
                end_sr = 0.0
            elif tau_s >= 1e-150 and exp_m > 0.0:
                end_sr = (d_sa_eff / tau_s) * exp_m
            else:
                log_mag = math.log(abs(d_sa_eff)) - math.log(tau_s) - u_end
                end_sr = 0.0 if log_mag < -750.0 else math.copysign(math.exp(log_mag), d_sa_eff)

    next_v = eval_v(dt)
    next_a = eval_a(dt)
    tan_sa = math.tan(end_sa)
    cos_sa = math.cos(end_sa)
    next_ang_v = next_v * tan_sa * inv_wb
    next_ang_a = (next_a * tan_sa + next_v * end_sr / (cos_sa * cos_sa)) * inv_wb
    h_tot = _dd_add(h0_dd[0], h0_dd[1], dth_dd[0], dth_dd[1])
    next_h = _principal_value_exact_dd(h_tot[0], h_tot[1])[0]
    next_h = 0.0 if next_h == 0.0 else next_h
    return (dx, dy, next_h, next_v, next_a, end_sa, end_sr, next_ang_v, next_ang_a)


# ---------------------------------------------------------------------------
# 3. Exact IDM Piecewise-Smooth ODE (C++ or SciPy DOP853+events fallback)
# ---------------------------------------------------------------------------


def exact_idm_solve(
    x0: float,
    v0: float,
    x_lead: float,
    v_lead: float,
    l_r_lead: float,
    tv: float,
    s0: float,
    ht: float,
    amax: float,
    dmax: float,
    dt: float,
) -> Tuple[float, float]:
    """Exact piecewise-smooth continuous-time IDM ODE integration (<= 1e-13 error)."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "idm_solve_exact_c", None)
        if fn is not None:
            return fn(
                float(x0), float(v0), float(x_lead), float(v_lead), float(l_r_lead),
                float(tv), float(s0), float(ht), float(amax), float(dmax), float(dt),
            )

    dt = float(dt)
    if dt <= 0.0:
        return float(x0), float(v0)

    x0_f = float(x0)
    x_lead_eff = (float(x_lead) - x0_f) - float(l_r_lead)
    v_lead = float(v_lead)
    tv_f = float(tv)
    if tv_f == 0.0:
        raise ZeroDivisionError("float division by zero")
    inv_tv = 1.0 / tv_f
    s0 = float(s0)
    ht = float(ht)
    amax = float(amax)
    dmax = float(dmax)
    if amax * dmax <= 0.0:
        raise ValueError("math domain error")
    inv_2sqrt = 1.0 / (2.0 * math.sqrt(amax * dmax))

    def a_raw_mode(xv: float, vv: float, gap_clamped: bool) -> float:
        vr = vv * inv_tv
        vr2 = vr * vr
        one_minus_vr4 = ((tv_f - vv) * inv_tv) * (1.0 + vr) * (1.0 + vr2)
        s_star = s0 + vv * ht + vv * (vv - v_lead) * inv_2sqrt
        s_alpha = s0 if gap_clamped else (x_lead_eff - xv)
        if s_alpha <= 0.0:
            return (amax * one_minus_vr4) if s_star == 0.0 else -math.inf
        sr = s_star / s_alpha
        return amax * (one_minus_vr4 - sr * sr)

    def a_and_jac_mode(xv: float, vv: float, gap_clamped: bool) -> Tuple[float, float, float]:
        vr = vv * inv_tv
        vr2 = vr * vr
        one_minus_vr4 = ((tv_f - vv) * inv_tv) * (1.0 + vr) * (1.0 + vr2)
        s_star = s0 + vv * ht + vv * (vv - v_lead) * inv_2sqrt
        ds_dv = ht + (2.0 * vv - v_lead) * inv_2sqrt
        s_alpha = s0 if gap_clamped else (x_lead_eff - xv)
        if s_alpha <= 0.0:
            oa = (amax * one_minus_vr4) if s_star == 0.0 else -math.inf
            return oa, 0.0, -amax * (4.0 * vr2 * vr * inv_tv)
        inv_sa = 1.0 / s_alpha
        sr = s_star * inv_sa
        oa = amax * (one_minus_vr4 - sr * sr)
        jvv = -amax * (4.0 * vr2 * vr * inv_tv + 2.0 * (sr * inv_sa) * ds_dv)
        jvx = 0.0 if gap_clamped else (-amax * 2.0 * sr * sr * inv_sa)
        return oa, jvx, jvv

    def solve3x3_pivot(mat: List[List[float]]) -> Optional[Tuple[float, float, float]]:
        for col in range(3):
            piv = col
            best = abs(mat[col][col])
            for row in range(col + 1, 3):
                av = abs(mat[row][col])
                if av > best:
                    best = av
                    piv = row
            if best == 0.0 or not math.isfinite(best):
                return None
            if piv != col:
                mat[col], mat[piv] = mat[piv], mat[col]
            inv = 1.0 / mat[col][col]
            mc = mat[col]
            for row in range(col + 1, 3):
                mr = mat[row]
                f = mr[col] * inv
                for k in range(col + 1, 4):
                    mr[k] -= f * mc[k]
        out = [0.0, 0.0, 0.0]
        for i in (2, 1, 0):
            s = mat[i][3]
            for j in range(i + 1, 3):
                s -= mat[i][j] * out[j]
            val = s / mat[i][i]
            if not math.isfinite(val):
                return None
            out[i] = val
        return out[0], out[1], out[2]

    _s6 = math.sqrt(6.0)
    _RC = ((4.0 - _s6) / 10.0, (4.0 + _s6) / 10.0, 1.0)
    _RA = (
        ((88.0 - 7.0 * _s6) / 360.0, (296.0 - 169.0 * _s6) / 1800.0, (-2.0 + 3.0 * _s6) / 225.0),
        ((296.0 + 169.0 * _s6) / 1800.0, (88.0 + 7.0 * _s6) / 360.0, (-2.0 - 3.0 * _s6) / 225.0),
        ((16.0 - _s6) / 36.0, (16.0 + _s6) / 36.0, 1.0 / 9.0),
    )
    _RG0 = 0.27488882959567734
    _REV = (-2.7623054547485992, 0.3799355982527289, -0.0916296098652258)

    def advance_radau5_interior(
        gap_clamped: bool, t_cur: float, x_in: float, v_in: float, h_in: float
    ) -> Tuple[float, float, float, float]:
        h_min = 1e-15 * scale_dt
        sat_tol = 1e-13 * max(1.0, amax, dmax)
        r_rtol = 1e-14
        r_atol = 1e-15
        t_acc = (t_cur, 0.0)
        x_acc = (x_in, 0.0)
        v_acc = (v_in, 0.0)
        h_c = min(max(h_in, h_min), dt - (t_acc[0] + t_acc[1]))
        h_out = h_in
        for _ in range(200000):
            t_rem = _dd_sub(dt, 0.0, t_acc[0], t_acc[1])[0]
            if t_rem <= 0.0:
                break
            if h_c > t_rem:
                h_c = t_rem
            if h_c <= 0.0:
                break
            zv0 = zv1 = zv2 = 0.0
            zx0 = zx1 = zx2 = 0.0
            ai0 = ai1 = ai2 = 0.0
            ok = True
            conv = False
            x_cur = x_acc[0] + x_acc[1]
            v_c = v_acc[0] + v_acc[1]
            h2 = h_c * h_c
            for _it in range(25):
                zx0 = h_c * (_RC[0] * v_c + _RA[0][0] * zv0 + _RA[0][1] * zv1 + _RA[0][2] * zv2)
                zx1 = h_c * (_RC[1] * v_c + _RA[1][0] * zv0 + _RA[1][1] * zv1 + _RA[1][2] * zv2)
                zx2 = h_c * (_RC[2] * v_c + _RA[2][0] * zv0 + _RA[2][1] * zv1 + _RA[2][2] * zv2)
                if not gap_clamped and (
                    (x_lead_eff - (x_cur + zx0)) <= 0.5 * s0
                    or (x_lead_eff - (x_cur + zx1)) <= 0.5 * s0
                    or (x_lead_eff - (x_cur + zx2)) <= 0.5 * s0
                ):
                    ok = False
                    break
                ai0, jvx0, jvv0 = a_and_jac_mode(x_cur + zx0, v_c + zv0, gap_clamped)
                ai1, jvx1, jvv1 = a_and_jac_mode(x_cur + zx1, v_c + zv1, gap_clamped)
                ai2, jvx2, jvv2 = a_and_jac_mode(x_cur + zx2, v_c + zv2, gap_clamped)
                if not (math.isfinite(ai0) and math.isfinite(ai1) and math.isfinite(ai2)):
                    ok = False
                    break
                jvx_t = (jvx0, jvx1, jvx2)
                jvv_t = (jvv0, jvv1, jvv2)
                zv_t = (zv0, zv1, zv2)
                mat: List[List[float]] = []
                for i in range(3):
                    rai = _RA[i]
                    fi = zv_t[i] - h_c * (rai[0] * ai0 + rai[1] * ai1 + rai[2] * ai2)
                    row = [0.0, 0.0, 0.0, -fi]
                    for k in range(3):
                        sx_ik = (
                            rai[0] * jvx_t[0] * _RA[0][k]
                            + rai[1] * jvx_t[1] * _RA[1][k]
                            + rai[2] * jvx_t[2] * _RA[2][k]
                        )
                        row[k] = (1.0 if i == k else 0.0) - h_c * rai[k] * jvv_t[k] - h2 * sx_ik
                    mat.append(row)
                dv = solve3x3_pivot(mat)
                if dv is None:
                    ok = False
                    break
                alpha = 1.0
                step_ok = False
                while alpha > 1e-4:
                    zvt0 = zv0 + alpha * dv[0]
                    zvt1 = zv1 + alpha * dv[1]
                    zvt2 = zv2 + alpha * dv[2]
                    zxt0 = h_c * (_RC[0] * v_c + _RA[0][0] * zvt0 + _RA[0][1] * zvt1 + _RA[0][2] * zvt2)
                    zxt1 = h_c * (_RC[1] * v_c + _RA[1][0] * zvt0 + _RA[1][1] * zvt1 + _RA[1][2] * zvt2)
                    zxt2 = h_c * (_RC[2] * v_c + _RA[2][0] * zvt0 + _RA[2][1] * zvt1 + _RA[2][2] * zvt2)
                    if (
                        math.isfinite(zxt0) and math.isfinite(zxt1) and math.isfinite(zxt2)
                        and math.isfinite(zvt0) and math.isfinite(zvt1) and math.isfinite(zvt2)
                        and (
                            gap_clamped
                            or (
                                (x_lead_eff - (x_cur + zxt0)) > 0.5 * s0
                                and (x_lead_eff - (x_cur + zxt1)) > 0.5 * s0
                                and (x_lead_eff - (x_cur + zxt2)) > 0.5 * s0
                            )
                        )
                    ):
                        zv0, zv1, zv2 = zvt0, zvt1, zvt2
                        zx0, zx1, zx2 = zxt0, zxt1, zxt2
                        step_ok = True
                        break
                    alpha *= 0.5
                if not step_ok:
                    ok = False
                    break
                max_dv = max(abs(alpha * dv[0]), abs(alpha * dv[1]), abs(alpha * dv[2]))
                max_zv = max(abs(zv0), abs(zv1), abs(zv2))
                newton_tol = 1e-14 if _it >= 12 else 2e-15
                if max_dv <= newton_tol * (1.0 + max_zv):
                    ai0 = a_raw_mode(x_cur + zx0, v_c + zv0, gap_clamped)
                    ai1 = a_raw_mode(x_cur + zx1, v_c + zv1, gap_clamped)
                    ai2 = a_raw_mode(x_cur + zx2, v_c + zv2, gap_clamped)
                    conv = True
                    break
            if not ok or not conv:
                if h_c <= h_min:
                    break
                h_c *= 0.25
                continue
            crossed = False
            for vj, zxj, aij in ((v_c + zv0, zx0, ai0), (v_c + zv1, zx1, ai1), (v_c + zv2, zx2, ai2)):
                gapj = 1e30 if gap_clamped else ((x_lead_eff - (x_cur + zxj)) - s0)
                if vj < -1e-14 or aij < -dmax - sat_tol or aij > amax + sat_tol or gapj < -1e-14:
                    crossed = True
                    break
            if crossed and h_c > 1e-12 * scale_dt:
                h_c *= 0.5
                continue
            a0_r, jvx0_r, jvv0_r = a_and_jac_mode(x_cur, v_c, gap_clamped)
            ex_r = _RG0 * h_c * v_c + _REV[0] * zx0 + _REV[1] * zx1 + _REV[2] * zx2
            ev_r = _RG0 * h_c * a0_r + _REV[0] * zv0 + _REV[1] * zv1 + _REV[2] * zv2
            gh = _RG0 * h_c
            m11 = 1.0 - gh * jvv0_r
            det = m11 - gh * gh * jvx0_r
            if det != 0.0 and math.isfinite(det):
                ex = (m11 * ex_r + gh * ev_r) / det
                ev = (gh * jvx0_r * ex_r + ev_r) / det
            else:
                ex, ev = ex_r, ev_r
            nx = x_cur + zx2
            nv = v_c + zv2
            sx = r_atol + r_rtol * max(abs(x_cur), abs(nx))
            sv = r_atol + r_rtol * max(abs(v_c), abs(nv))
            err = math.hypot(ex / sx, ev / sv) * 0.7071067811865475244
            if (not math.isfinite(err) or err > 1.0) and h_c > h_min:
                h_c *= max(0.1, min(0.5, 0.9 * (err ** -0.25))) if math.isfinite(err) else 0.25
                continue
            t_acc = _dd_add(t_acc[0], t_acc[1], h_c, 0.0)
            x_acc = _dd_add(x_acc[0], x_acc[1], zx2, 0.0)
            v_acc = _dd_add(v_acc[0], v_acc[1], zv2, 0.0)
            if v_acc[0] + v_acc[1] < 0.0:
                v_acc = (0.0, 0.0)
            fac = min(5.0, max(0.2, 0.9 * (err ** -0.25))) if err > 1e-16 else 5.0
            h_c *= fac
            h_out = h_c
            if crossed:
                break
        return t_acc[0] + t_acc[1], x_acc[0] + x_acc[1], max(0.0, v_acc[0] + v_acc[1]), h_out

    def da_raw_dt(xv: float, vv: float, a_val: float, gap_clamped: bool) -> float:
        vr = vv * inv_tv
        d_vr4_dv = 4.0 * vr * vr * vr * inv_tv
        s_star = s0 + vv * ht + vv * (vv - v_lead) * inv_2sqrt
        ds_star_dv = ht + (2.0 * vv - v_lead) * inv_2sqrt
        s_alpha = s0 if gap_clamped else (x_lead_eff - xv)
        if s_alpha <= 0.0:
            return 0.0
        inv_sa = 1.0 / s_alpha
        sr = s_star * inv_sa
        dsr_dt = (ds_star_dv * a_val) * inv_sa + (0.0 if gap_clamped else (s_star * vv * inv_sa * inv_sa))
        return amax * (-d_vr4_dv * a_val - 2.0 * sr * dsr_dt)

    def bisect_root(fn, a: float, fa: float, b: float, return_upper: bool = False) -> float:
        tol = 4.440892098500626e-16  # 2 * DBL_EPSILON
        for _ in range(64):
            mid = a + 0.5 * (b - a)
            if mid == a or mid == b or (b - a) <= tol * (b if b > 1.0 else 1.0):
                return b if return_upper else mid
            fm = fn(mid)
            if fm == 0.0:
                return b if return_upper else mid
            if (fa > 0.0) == (fm > 0.0):
                a = mid
                fa = fm
            else:
                b = mid
        return b if return_upper else (a + 0.5 * (b - a))

    # DOPRI5 Butcher tableau constants
    A21 = 1.0 / 5.0
    A31, A32 = 3.0 / 40.0, 9.0 / 40.0
    A41, A42, A43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    A51, A52, A53, A54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    A61, A62, A63, A64, A65 = (
        9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
    )
    B1, B3, B4, B5, B6 = 35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
    E1, E3, E4, E5, E6, E7 = (
        71.0 / 57600.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0
    )

    t = 0.0
    x = 0.0
    v = max(0.0, float(v0))
    rtol = 2e-15
    atol = 1e-15
    h_hint = dt
    scale_dt = dt if dt > 1.0 else 1.0
    eps_sat = 1e-12 * max(1.0, dmax, amax)
    force_interior = False

    for _ in range(100000):
        if t >= dt:
            break
        gap_diff = (x_lead_eff - x) - s0
        gap_clamped = (gap_diff < 0.0) or (gap_diff == 0.0 and v >= 0.0)
        ar0 = a_raw_mode(x, v, gap_clamped)
        if v <= 0.0 and ar0 <= 0.0:
            v = 0.0
            break
        if ar0 < -dmax - eps_sat:
            regime = 1
        elif ar0 > amax + eps_sat:
            regime = 2
        elif ar0 <= -dmax:
            regime = 1 if da_raw_dt(x, v, -dmax, gap_clamped) <= 0.0 else 3
        elif ar0 >= amax:
            regime = 2 if da_raw_dt(x, v, amax, gap_clamped) >= 0.0 else 3
        else:
            regime = 3

        if force_interior:
            force_interior = False
            if regime == 1 or regime == 2:
                regime = 3

        if regime == 1 or regime == 2:
            is_decel = regime == 1
            a_const = -dmax if is_decel else amax
            exited_sat = False
            h = dt - t
            if a_const < 0.0 and v > 0.0:
                t_stop = -v / a_const
                if t_stop < h:
                    h = t_stop
            if not gap_clamped:
                gm = (x_lead_eff - x) - s0
                if gm <= 0.0:
                    h = 0.0
                else:
                    dx_end = v * h + 0.5 * a_const * h * h
                    if dx_end >= gm:
                        if abs(a_const) < 1e-15:
                            t_gap = gm / v
                        else:
                            disc = max(0.0, v * v + 2.0 * a_const * gm)
                            t_gap = (2.0 * gm) / (v + math.sqrt(disc))
                        if t_gap < h:
                            h = t_gap
            if h > 0.0:
                def sat_fn(tau: float) -> float:
                    xt = x + v * tau + 0.5 * a_const * tau * tau
                    vt = max(0.0, v + a_const * tau)
                    ar_t = a_raw_mode(xt, vt, gap_clamped)
                    return (ar_t + dmax) if is_decel else (ar_t - amax)

                def sat_deriv(tau: float) -> float:
                    xt = x + v * tau + 0.5 * a_const * tau * tau
                    vt = max(0.0, v + a_const * tau)
                    return da_raw_dt(xt, vt, a_const, gap_clamped)

                cands: List[float] = [h * (0.125 * s_idx) for s_idx in range(1, 8)]
                if abs(a_const) > 1e-15:
                    b_v = ht - inv_2sqrt * v_lead
                    v_vert = -b_v / (2.0 * inv_2sqrt)
                    tc = (v_vert - v) / a_const
                    if math.isfinite(tc) and 0.0 < tc < h:
                        cands.append(tc)
                    disc_v = b_v * b_v - 4.0 * inv_2sqrt * s0
                    if disc_v >= 0.0:
                        sd = math.sqrt(disc_v)
                        for vr in ((-b_v - sd) / (2.0 * inv_2sqrt), (-b_v + sd) / (2.0 * inv_2sqrt)):
                            tc = (vr - v) / a_const
                            if math.isfinite(tc) and 0.0 < tc < h:
                                cands.append(tc)
                if not gap_clamped:
                    c0 = s0 + v * ht + inv_2sqrt * v * (v - v_lead)
                    c1 = a_const * (ht + inv_2sqrt * (2.0 * v - v_lead))
                    c2 = inv_2sqrt * a_const * a_const
                    d0 = x_lead_eff - x
                    d1 = -v
                    d2 = -0.5 * a_const
                    qa = c2 * d1 - c1 * d2
                    qb = c2 * d0 - c0 * d2
                    qc = c1 * d0 - c0 * d1
                    if abs(qa) > 1e-18:
                        disc = qb * qb - qa * qc
                        if disc >= 0.0:
                            sd = math.sqrt(disc)
                            q_val = -(qb + sd) if qb >= 0.0 else -(qb - sd)
                            roots_q = (q_val / qa, qc / q_val) if abs(q_val) > 0.0 else (-qb / qa,)
                            for tc in roots_q:
                                if math.isfinite(tc) and 0.0 < tc < h:
                                    cands.append(tc)
                    elif abs(qb) > 1e-18:
                        tc = -qc / (2.0 * qb)
                        if math.isfinite(tc) and 0.0 < tc < h:
                            cands.append(tc)
                cands.append(h)
                cands.sort()

                prev_t = 0.0
                prev_f = sat_fn(0.0)
                if (prev_f > 0.0) if is_decel else (prev_f < 0.0):
                    exited_sat = True
                    h = 0.0
                else:
                    prev_d = sat_deriv(0.0)
                    for cur_t in cands:
                        if cur_t <= prev_t:
                            continue
                        cur_f = sat_fn(cur_t)
                        if (cur_f > 0.0) if is_decel else (cur_f < 0.0):
                            exited_sat = True
                            at_zero = (prev_f >= 0.0) if is_decel else (prev_f <= 0.0)
                            h = 0.0 if (at_zero and prev_t == 0.0) else bisect_root(sat_fn, prev_t, prev_f, cur_t, True)
                            break
                        cur_d = sat_deriv(cur_t)
                        if (prev_d > 0.0 and cur_d < 0.0) if is_decel else (prev_d < 0.0 and cur_d > 0.0):
                            t_peak = bisect_root(sat_deriv, prev_t, prev_d, cur_t, False)
                            f_peak = sat_fn(t_peak)
                            if (f_peak > 0.0) if is_decel else (f_peak < 0.0):
                                exited_sat = True
                                at_zero = (prev_f >= 0.0) if is_decel else (prev_f <= 0.0)
                                h = 0.0 if (at_zero and prev_t == 0.0) else bisect_root(sat_fn, prev_t, prev_f, t_peak, True)
                                break
                        prev_t = cur_t
                        prev_f = cur_f
                        prev_d = cur_d
            if h > 0.0:
                x = x + v * h + 0.5 * a_const * h * h
                v = v + a_const * h
                if -1e-14 < v < 0.0:
                    v = 0.0
                t += h
            if exited_sat and t < dt:
                dar = da_raw_dt(x, v, a_const, gap_clamped)
                if h == 0.0 or (v > 0.0 and ((dar > 0.0) if is_decel else (dar < 0.0))):
                    force_interior = True
            elif h <= 1e-15 * dt:
                min_v_dt = 8.881784197001252e-16 * max(1.0, abs(v)) / max(1.0, abs(a_const))
                eps_t = min(dt - t, max(1e-14 * scale_dt, min_v_dt))
                x += v * eps_t + 0.5 * a_const * eps_t * eps_t
                v = max(0.0, v + a_const * eps_t)
                t += eps_t
            continue

        # Smooth interior regime: adaptive DOPRI5 + Hermite event localization + Radau IIA stiffness handoff
        h = min(h_hint, dt - t)
        k1x = v
        k1v = ar0
        stiff_hits = 0
        handoff_stiff = False
        for inner in range(512):
            if t >= dt:
                break
            if t + h > dt:
                h = dt - t
            if h <= 0.0:
                break
            x2 = x + h * (A21 * k1x)
            v2 = v + h * (A21 * k1v)
            k2x = v2
            k2v = a_raw_mode(x2, v2, gap_clamped)

            x3 = x + h * (A31 * k1x + A32 * k2x)
            v3 = v + h * (A31 * k1v + A32 * k2v)
            k3x = v3
            k3v = a_raw_mode(x3, v3, gap_clamped)

            x4 = x + h * (A41 * k1x + A42 * k2x + A43 * k3x)
            v4 = v + h * (A41 * k1v + A42 * k2v + A43 * k3v)
            k4x = v4
            k4v = a_raw_mode(x4, v4, gap_clamped)

            x5 = x + h * (A51 * k1x + A52 * k2x + A53 * k3x + A54 * k4x)
            v5 = v + h * (A51 * k1v + A52 * k2v + A53 * k3v + A54 * k4v)
            k5x = v5
            k5v = a_raw_mode(x5, v5, gap_clamped)

            x6 = x + h * (A61 * k1x + A62 * k2x + A63 * k3x + A64 * k4x + A65 * k5x)
            v6 = v + h * (A61 * k1v + A62 * k2v + A63 * k3v + A64 * k4v + A65 * k5v)
            k6x = v6
            k6v = a_raw_mode(x6, v6, gap_clamped)

            nx = x + h * (B1 * k1x + B3 * k3x + B4 * k4x + B5 * k5x + B6 * k6x)
            nv = v + h * (B1 * k1v + B3 * k3v + B4 * k4v + B5 * k5v + B6 * k6v)

            if ((not gap_clamped) and ((x_lead_eff - nx) <= 0.5 * s0)) or not (math.isfinite(nx) and math.isfinite(nv)):
                h *= 0.25
                continue

            k7x = nv
            k7v = a_raw_mode(nx, nv, gap_clamped)

            ex = h * (E1 * k1x + E3 * k3x + E4 * k4x + E5 * k5x + E6 * k6x + E7 * k7x)
            ev = h * (E1 * k1v + E3 * k3v + E4 * k4v + E5 * k5v + E6 * k6v + E7 * k7v)
            sx = atol + rtol * max(abs(x), abs(nx))
            sv = atol + rtol * max(abs(v), abs(nv))
            err = math.hypot(ex / sx, ev / sv) * 0.7071067811865475

            if (not math.isfinite(err) or err > 1.0) and h > 1e-15 * scale_dt:
                _, _, cur_jvv = a_and_jac_mode(x, v, gap_clamped)
                if h * abs(cur_jvv) > 1.5 and h < 0.05 * (dt - t):
                    stiff_hits += 1
                    if stiff_hits >= 4:
                        handoff_stiff = True
                        break
                h *= max(0.1, min(0.5, 0.9 * (err ** -0.2))) if math.isfinite(err) else 0.25
                continue

            end_gap = 1e30 if gap_clamped else ((x_lead_eff - nx) - s0)
            end_ok = (nv >= -1e-14) and (k7v >= -dmax - 1e-14) and (k7v <= amax + 1e-14) and (end_gap >= -1e-14)

            def eval_hermite(th: float) -> Tuple[float, float]:
                t2 = th * th
                t3 = t2 * th
                h00 = 2.0 * t3 - 3.0 * t2 + 1.0
                h10 = t3 - 2.0 * t2 + th
                h01 = -2.0 * t3 + 3.0 * t2
                h11 = t3 - t2
                return (
                    h00 * x + h10 * (h * k1x) + h01 * nx + h11 * (h * k7x),
                    h00 * v + h10 * (h * k1v) + h01 * nv + h11 * (h * k7v),
                )

            def ev_min_margin(th: float) -> Tuple[float, int]:
                tx, tvs = eval_hermite(th)
                ar_t = a_raw_mode(tx, tvs, gap_clamped)
                g0 = tvs
                g1 = ar_t + dmax
                g2 = amax - ar_t
                g3 = 1e30 if gap_clamped else ((x_lead_eff - tx) - s0)
                mv, wh = g0, 0
                if g1 < mv:
                    mv, wh = g1, 1
                if g2 < mv:
                    mv, wh = g2, 2
                if g3 < mv:
                    mv, wh = g3, 3
                return mv, wh

            def da_at_theta(th: float) -> float:
                tx, tvs = eval_hermite(th)
                ar_t = a_raw_mode(tx, tvs, gap_clamped)
                return da_raw_dt(tx, tvs, ar_t, gap_clamped)

            cross_lo = 0.0
            cross_hi = -1.0
            cross_which = -1
            if end_ok:
                mv, wh = ev_min_margin(0.5)
                if mv < -1e-14:
                    cross_lo, cross_hi, cross_which = 0.0, 0.5, wh
                else:
                    da0 = da_raw_dt(x, v, k1v, gap_clamped)
                    dam = da_at_theta(0.5)
                    if (da0 < 0.0 and dam > 0.0) or (da0 > 0.0 and dam < 0.0):
                        th_ext = bisect_root(da_at_theta, 0.0, da0, 0.5, False)
                        mve, whe = ev_min_margin(th_ext)
                        if mve < -1e-14:
                            cross_lo, cross_hi, cross_which = 0.0, th_ext, whe
                    if cross_hi < 0.0:
                        da1 = da_raw_dt(nx, nv, k7v, gap_clamped)
                        if (dam < 0.0 and da1 > 0.0) or (dam > 0.0 and da1 < 0.0):
                            th_ext = bisect_root(da_at_theta, 0.5, dam, 1.0, False)
                            mve, whe = ev_min_margin(th_ext)
                            if mve < -1e-14:
                                cross_lo, cross_hi, cross_which = 0.5, th_ext, whe
                    if cross_hi < 0.0 and k1v < 0.0 and k7v > 0.0:
                        def ar_at_theta(th: float) -> float:
                            tx, tvs = eval_hermite(th)
                            return a_raw_mode(tx, tvs, gap_clamped)

                        th_vmin = bisect_root(ar_at_theta, 0.0, k1v, 1.0, False)
                        mvv, whv = ev_min_margin(th_vmin)
                        if mvv < -1e-14:
                            cross_lo, cross_hi, cross_which = 0.0, th_vmin, whv
            else:
                prev_th = 0.0
                prev_da = da_raw_dt(x, v, k1v, gap_clamped)
                for q in (1, 2, 3, 4):
                    th_q = 0.25 * q
                    cur_da = da_raw_dt(nx, nv, k7v, gap_clamped) if q == 4 else da_at_theta(th_q)
                    if (prev_da < 0.0 and cur_da > 0.0) or (prev_da > 0.0 and cur_da < 0.0):
                        th_ext = bisect_root(da_at_theta, prev_th, prev_da, th_q, False)
                        mve, whe = ev_min_margin(th_ext)
                        if mve < -1e-14:
                            cross_lo, cross_hi, cross_which = prev_th, th_ext, whe
                            break
                    mv, wh = ev_min_margin(th_q)
                    if mv < -1e-14:
                        cross_lo, cross_hi, cross_which = prev_th, th_q, wh
                        break
                    prev_th = th_q
                    prev_da = cur_da

            if cross_hi > 0.0:
                def dopri5_eval_sub(hh: float) -> Tuple[bool, float, float, float, float]:
                    rx2 = x + hh * (A21 * k1x)
                    rv2 = v + hh * (A21 * k1v)
                    rk2x, rk2v = rv2, a_raw_mode(rx2, rv2, gap_clamped)
                    rx3 = x + hh * (A31 * k1x + A32 * rk2x)
                    rv3 = v + hh * (A31 * k1v + A32 * rk2v)
                    rk3x, rk3v = rv3, a_raw_mode(rx3, rv3, gap_clamped)
                    rx4 = x + hh * (A41 * k1x + A42 * rk2x + A43 * rk3x)
                    rv4 = v + hh * (A41 * k1v + A42 * rk2v + A43 * rk3v)
                    rk4x, rk4v = rv4, a_raw_mode(rx4, rv4, gap_clamped)
                    rx5 = x + hh * (A51 * k1x + A52 * rk2x + A53 * rk3x + A54 * rk4x)
                    rv5 = v + hh * (A51 * k1v + A52 * rk2v + A53 * rk3v + A54 * rk4v)
                    rk5x, rk5v = rv5, a_raw_mode(rx5, rv5, gap_clamped)
                    rx6 = x + hh * (A61 * k1x + A62 * rk2x + A63 * rk3x + A64 * rk4x + A65 * rk5x)
                    rv6 = v + hh * (A61 * k1v + A62 * rk2v + A63 * rk3v + A64 * rk4v + A65 * rk5v)
                    rk6x, rk6v = rv6, a_raw_mode(rx6, rv6, gap_clamped)
                    rx = x + hh * (B1 * k1x + B3 * rk3x + B4 * rk4x + B5 * rk5x + B6 * rk6x)
                    rv = v + hh * (B1 * k1v + B3 * rk3v + B4 * rk4v + B5 * rk5v + B6 * rk6v)
                    if ((not gap_clamped) and ((x_lead_eff - rx) <= 0.5 * s0)) or not (math.isfinite(rx) and math.isfinite(rv)):
                        return False, rx, rv, math.nan, math.inf
                    rk7x = rv
                    rk7v = a_raw_mode(rx, rv, gap_clamped)
                    rex = hh * (E1 * k1x + E3 * rk3x + E4 * rk4x + E5 * rk5x + E6 * rk6x + E7 * rk7x)
                    rev = hh * (E1 * k1v + E3 * rk3v + E4 * rk4v + E5 * rk5v + E6 * rk6v + E7 * rk7v)
                    rsx = atol + rtol * max(abs(x), abs(rx))
                    rsv = atol + rtol * max(abs(v), abs(rv))
                    rerr = math.hypot(rex / rsx, rev / rsv) * 0.7071067811865475
                    return (math.isfinite(rk7v) and math.isfinite(rerr)), rx, rv, rk7v, rerr

                def min_margin_rk5(hh: float) -> float:
                    if hh <= 0.0:
                        g3_0 = 1e30 if gap_clamped else ((x_lead_eff - x) - s0)
                        return min(v, k1v + dmax, amax - k1v, g3_0)
                    ok_s, rx, rv, rk7v, _ = dopri5_eval_sub(hh)
                    if not ok_s:
                        return -1e30
                    g3_s = 1e30 if gap_clamped else ((x_lead_eff - rx) - s0)
                    mv_s = min(rv, rk7v + dmax, amax - rk7v, g3_s)
                    return mv_s if math.isfinite(mv_s) else -1e30

                def single_ev(th: float) -> float:
                    tx, tvs = eval_hermite(th)
                    if cross_which == 0:
                        return tvs
                    if cross_which == 3:
                        return (x_lead_eff - tx) - s0
                    ar_t = a_raw_mode(tx, tvs, gap_clamped)
                    return (ar_t + dmax) if cross_which == 1 else (amax - ar_t)

                flo_h = single_ev(cross_lo)
                th_star = cross_lo if flo_h <= 0.0 else bisect_root(single_ev, cross_lo, flo_h, cross_hi)

                hi_sub = h * cross_hi
                f_hi = min_margin_rk5(hi_sub)
                if f_hi > 0.0:
                    hi_sub = h
                    f_hi = min_margin_rk5(hi_sub)
                if f_hi > 0.0:
                    h *= 0.5
                    continue

                lo_sub = h * cross_lo
                f_lo = min_margin_rk5(lo_sub)
                if f_lo <= 0.0 and lo_sub > 0.0:
                    lo_sub = 0.0
                    f_lo = min_margin_rk5(0.0)
                if f_lo <= 0.0:
                    probe = min(0.25 * hi_sub, 1e-7 * h)
                    fp = min_margin_rk5(probe) if probe > 0.0 else -1.0
                    if fp > 0.0:
                        lo_sub = probe
                        f_lo = fp
                    elif h > 1e-12 * scale_dt:
                        h *= 0.25
                        continue

                if f_lo > 0.0:
                    h_guess = h * th_star
                    if lo_sub < h_guess < hi_sub:
                        fg = min_margin_rk5(h_guess)
                        if fg > 0.0:
                            lo_sub, f_lo = h_guess, fg
                        else:
                            hi_sub, f_hi = h_guess, fg
                    w_lo, w_hi = f_lo, f_hi
                    side = 0
                    sub_tol = 8.881784197001252e-16
                    for _ in range(64):
                        span = hi_sub - lo_sub
                        if span <= sub_tol * max(1.0, hi_sub):
                            break
                        cand = 0.5 * (lo_sub + hi_sub)
                        denom = w_lo - w_hi
                        if denom > 0.0 and math.isfinite(w_lo) and math.isfinite(w_hi) and abs(w_hi) < 1e20:
                            sec = lo_sub + span * (w_lo / denom)
                            if lo_sub + 0.05 * span < sec < hi_sub - 0.05 * span:
                                cand = sec
                        if not (lo_sub < cand < hi_sub):
                            cand = 0.5 * (lo_sub + hi_sub)
                            if cand == lo_sub or cand == hi_sub:
                                break
                        fc = min_margin_rk5(cand)
                        if fc > 0.0:
                            lo_sub, f_lo, w_lo = cand, fc, fc
                            if side == 1:
                                w_hi *= 0.5
                            side = 1
                        else:
                            hi_sub, f_hi, w_hi = cand, fc, fc
                            if side == -1:
                                w_lo *= 0.5
                            side = -1

                h_hit = hi_sub
                if h_hit < 1e-6 * h and h > 1e-12 * scale_dt:
                    h = max(0.5 * h_hit, 1e-13 * scale_dt)
                    continue
                if h_hit < 0.999999 * h and h > 1e-13 * scale_dt:
                    ok_hit, rx, rv, _, rerr = dopri5_eval_sub(h_hit)
                    if (not ok_hit or rerr > 1.0) and h_hit > 1e-13 * scale_dt:
                        h = 0.5 * h_hit
                        continue
                    x = rx
                    v = max(0.0, rv)
                    t += h_hit
                    h_hint = max(h_hit, 0.25 * (dt - t))
                    break

            t += h
            x = nx
            v = max(0.0, nv)
            if t >= dt:
                break
            k1x = k7x
            k1v = k7v
            fac = min(5.0, max(0.2, 0.9 * (err ** -0.2))) if err > 1e-16 else 5.0
            h *= fac
            h_hint = h
            if cross_hi > 0.0:
                break
            if inner >= 32 and h < 0.05 * (dt - t):
                _, _, cur_jvv = a_and_jac_mode(x, v, gap_clamped)
                if h * abs(cur_jvv) > 2.0:
                    stiff_hits += 1
                    if stiff_hits >= 4:
                        handoff_stiff = True
                        break
                else:
                    stiff_hits = 0

        if t < dt and (handoff_stiff or h < 0.01 * (dt - t)):
            t, x, v, h_hint = advance_radau5_interior(gap_clamped, t, x, v, h_hint)

    return float(x0_f + x), max(0.0, float(v))
