"""Exact 106-bit DoubleDouble geometry, OBB SAT/distance, swept TTC, UTM projection, and quaternion yaw."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.exact_math_dd import (
    _angle_diff_exact,
    _dd_abs,
    _dd_add,
    _dd_div,
    _dd_gt,
    _dd_hypot,
    _dd_ldexp,
    _dd_le,
    _dd_lt,
    _dd_mul,
    _dd_sincos,
    _dd_sincos_dd,
    _dd_sqrt,
    _dd_sub,
    _dd_two_prod,
    _dd_two_sum,
    _safe_ldexp,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp


def exact_within_radius(ex: float, ey: float, ox: float, oy: float, rad: float) -> bool:
    """Exact 106-bit DD distance predicate ``hypot(ex - ox, ey - oy) < rad`` (scale-invariant, zero 1-ULP drift)."""
    if not (rad > 0.0):
        return False
    if math.isinf(rad):
        return math.isfinite(ex) and math.isfinite(ey) and math.isfinite(ox) and math.isfinite(oy)
    dx0 = ex - ox
    dy0 = ey - oy
    if not (math.isfinite(dx0) and math.isfinite(dy0)):
        return False
    scale_ref = max(rad, abs(ex), abs(ey), 1.0)
    tol = 1e-12 * scale_ref
    if abs(dx0) > rad + tol or abs(dy0) > rad + tol:
        return False
    d_approx = math.hypot(dx0, dy0)
    if d_approx < rad - tol:
        return True
    if d_approx > rad + tol:
        return False
    m = max(abs(dx0), abs(dy0), rad)
    exp = 0
    if m > 1e140 or (0.0 < m < 1e-140):
        _, exp = math.frexp(m)
    ex_s = math.ldexp(ex, -exp) if exp else ex
    ey_s = math.ldexp(ey, -exp) if exp else ey
    ox_s = math.ldexp(ox, -exp) if exp else ox
    oy_s = math.ldexp(oy, -exp) if exp else oy
    r_s = math.ldexp(rad, -exp) if exp else rad
    dx_dd = _dd_two_sum(ex_s, -ox_s)
    dy_dd = _dd_two_sum(ey_s, -oy_s)
    dx2 = _dd_mul(dx_dd[0], dx_dd[1], dx_dd[0], dx_dd[1])
    dy2 = _dd_mul(dy_dd[0], dy_dd[1], dy_dd[0], dy_dd[1])
    d2 = _dd_add(dx2[0], dx2[1], dy2[0], dy2[1])
    r2 = _dd_two_prod(r_s, r_s)
    return _dd_lt(d2, r2)


def exact_lateral_error_dd(
    x_err_dd: Tuple[float, float],
    y_err_dd: Tuple[float, float],
    ref_h_dd: Tuple[float, float],
) -> float:
    """Cancellation-free 106-bit DD lateral error ``-x_err * sin(h) + y_err * cos(h)``."""
    sh, ch = _dd_sincos_dd(ref_h_dd[0], ref_h_dd[1])
    p1 = _dd_mul(y_err_dd[0], y_err_dd[1], ch[0], ch[1])
    p2 = _dd_mul(x_err_dd[0], x_err_dd[1], sh[0], sh[1])
    return _dd_sub(p1[0], p1[1], p2[0], p2[1])[0]


def exact_agent_relative_angle(ex: float, ey: float, eh: float, ax: float, ay: float) -> float:
    """Scale-invariant 106-bit DD relative angle in ``[0, pi]`` via ``atan2(|cross|, dot)``."""
    ex_f = float(ex)
    ey_f = float(ey)
    ax_f = float(ax)
    ay_f = float(ay)
    eh_f = float(eh)
    if ax_f == ex_f and ay_f == ey_f:
        return math.nan
    if (
        math.isfinite(ex_f)
        and math.isfinite(ey_f)
        and math.isfinite(ax_f)
        and math.isfinite(ay_f)
        and (not math.isfinite(ax_f - ex_f) or not math.isfinite(ay_f - ey_f))
    ):
        ex_f = math.ldexp(ex_f, -2)
        ey_f = math.ldexp(ey_f, -2)
        ax_f = math.ldexp(ax_f, -2)
        ay_f = math.ldexp(ay_f, -2)
    dx_dd = _dd_two_sum(ax_f, -ex_f)
    dy_dd = _dd_two_sum(ay_f, -ey_f)
    m = max(abs(dx_dd[0]), abs(dy_dd[0]))
    if math.isfinite(m) and (m > 1e150 or (0.0 < m < 1e-150)):
        _, exp = math.frexp(m)
        dx_dd = _dd_ldexp(dx_dd, -exp)
        dy_dd = _dd_ldexp(dy_dd, -exp)
    sh, ch = _dd_sincos(eh_f)
    d1 = _dd_mul(ch[0], ch[1], dx_dd[0], dx_dd[1])
    d2 = _dd_mul(sh[0], sh[1], dy_dd[0], dy_dd[1])
    dot_dd = _dd_add(d1[0], d1[1], d2[0], d2[1])
    c1 = _dd_mul(ch[0], ch[1], dy_dd[0], dy_dd[1])
    c2 = _dd_mul(sh[0], sh[1], dx_dd[0], dx_dd[1])
    cross_dd = _dd_abs(_dd_sub(c1[0], c1[1], c2[0], c2[1]))
    return math.atan2(cross_dd[0], dot_dd[0])


def exact_ego_delta_v(
    ego_speed: float,
    ego_heading: float,
    obj_speed: float,
    obj_heading: float,
    ego_mass: float = 2000.0,
    agent_mass: float = 2000.0,
) -> float:
    """Scale-invariant 106-bit DD collision delta-V (exact to ~1e-16 even near head-on/opposite cancellation)."""
    am = float(agent_mass)
    em = float(ego_mass)
    mm = max(abs(am), abs(em))
    if math.isfinite(mm) and (mm > 1e150 or (0.0 < mm < 1e-150)):
        _, mexp = math.frexp(mm)
        am_s = math.ldexp(am, -mexp)
        em_s = math.ldexp(em, -mexp)
    else:
        am_s, em_s = am, em
    mass_ratio = am_s / (am_s + em_s)
    ve = float(ego_speed)
    vo = float(obj_speed)
    he = float(ego_heading)
    ho = float(obj_heading)
    m = max(abs(ve), abs(vo))
    if m == 0.0 and math.isfinite(he) and math.isfinite(ho):
        return 0.0
    if not (math.isfinite(ve) and math.isfinite(vo) and math.isfinite(he) and math.isfinite(ho)):
        prod = ve * vo
        half_d = 0.5 * _angle_diff_exact(he, ho)
        if prod >= 0.0:
            v_comp = math.hypot(ve - vo, 2.0 * math.sqrt(prod) * math.sin(half_d))
        else:
            v_comp = math.hypot(ve + vo, 2.0 * math.sqrt(-prod) * math.cos(half_d))
        return mass_ratio * v_comp
    exp = 0
    if m > 1e150 or m < 1e-150:
        _, exp = math.frexp(m)
        ve = math.ldexp(ve, -exp)
        vo = math.ldexp(vo, -exp)
    se, ce = _dd_sincos(he)
    so, co = _dd_sincos(ho)
    evx = _dd_mul(ve, 0.0, ce[0], ce[1])
    evy = _dd_mul(ve, 0.0, se[0], se[1])
    ovx = _dd_mul(vo, 0.0, co[0], co[1])
    ovy = _dd_mul(vo, 0.0, so[0], so[1])
    dvx = _dd_sub(evx[0], evx[1], ovx[0], ovx[1])
    dvy = _dd_sub(evy[0], evy[1], ovy[0], ovy[1])
    v_comp_dd = _dd_hypot(dvx, dvy)
    mr_dd = _dd_div(am_s, 0.0, *(_dd_two_sum(am_s, em_s)))
    res_dd = _dd_mul(mr_dd[0], mr_dd[1], v_comp_dd[0], v_comp_dd[1])
    return _safe_ldexp(res_dd[0], exp) if exp != 0 else res_dd[0]


def _obb_sat_intersects_dd_core(
    tx: Tuple[float, float],
    ty: Tuple[float, float],
    u1x: Tuple[float, float],
    u1y: Tuple[float, float],
    hx1: Tuple[float, float],
    hy1: Tuple[float, float],
    u2x: Tuple[float, float],
    u2y: Tuple[float, float],
    hx2: Tuple[float, float],
    hy2: Tuple[float, float],
) -> bool:
    m1 = _dd_mul(u1x[0], u1x[1], u2x[0], u2x[1])
    m2 = _dd_mul(u1y[0], u1y[1], u2y[0], u2y[1])
    r00 = _dd_abs(_dd_add(m1[0], m1[1], m2[0], m2[1]))
    m3 = _dd_mul(u1y[0], u1y[1], u2x[0], u2x[1])
    m4 = _dd_mul(u1x[0], u1x[1], u2y[0], u2y[1])
    r01 = _dd_abs(_dd_sub(m3[0], m3[1], m4[0], m4[1]))

    def _rhs(h0: Tuple[float, float], h1: Tuple[float, float], k1: Tuple[float, float], h2: Tuple[float, float], k2: Tuple[float, float]) -> Tuple[float, float]:
        p1 = _dd_mul(h1[0], h1[1], k1[0], k1[1])
        p2 = _dd_mul(h2[0], h2[1], k2[0], k2[1])
        s12 = _dd_add(p1[0], p1[1], p2[0], p2[1])
        return _dd_add(h0[0], h0[1], s12[0], s12[1])

    def _dot(ax: Tuple[float, float], ay: Tuple[float, float], bx: Tuple[float, float], by: Tuple[float, float]) -> Tuple[float, float]:
        p1 = _dd_mul(ax[0], ax[1], bx[0], bx[1])
        p2 = _dd_mul(ay[0], ay[1], by[0], by[1])
        return _dd_add(p1[0], p1[1], p2[0], p2[1])

    if not _dd_le(_dd_abs(_dot(tx, ty, u1x, u1y)), _rhs(hx1, hx2, r00, hy2, r01)):
        return False
    if not _dd_le(_dd_abs(_dot(tx, ty, (-u1y[0], -u1y[1]), u1x)), _rhs(hy1, hx2, r01, hy2, r00)):
        return False
    if not _dd_le(_dd_abs(_dot(tx, ty, u2x, u2y)), _rhs(hx2, hx1, r00, hy1, r01)):
        return False
    if not _dd_le(_dd_abs(_dot(tx, ty, (-u2y[0], -u2y[1]), u2x)), _rhs(hy2, hx1, r01, hy1, r00)):
        return False
    return True


def _obb_dist_rel_point_dd(
    dx: Tuple[float, float],
    dy: Tuple[float, float],
    ux: Tuple[float, float],
    uy: Tuple[float, float],
    hx: Tuple[float, float],
    hy: Tuple[float, float],
) -> Tuple[float, float]:
    p1 = _dd_mul(dx[0], dx[1], ux[0], ux[1])
    p2 = _dd_mul(dy[0], dy[1], uy[0], uy[1])
    lx = _dd_add(p1[0], p1[1], p2[0], p2[1])
    q1 = _dd_mul(dy[0], dy[1], ux[0], ux[1])
    q2 = _dd_mul(dx[0], dx[1], uy[0], uy[1])
    ly = _dd_sub(q1[0], q1[1], q2[0], q2[1])
    alx = _dd_abs(lx)
    rx = _dd_sub(alx[0], alx[1], hx[0], hx[1])
    if rx[0] < 0.0 or (rx[0] == 0.0 and rx[1] < 0.0):
        rx = (0.0, 0.0)
    aly = _dd_abs(ly)
    ry = _dd_sub(aly[0], aly[1], hy[0], hy[1])
    if ry[0] < 0.0 or (ry[0] == 0.0 and ry[1] < 0.0):
        ry = (0.0, 0.0)
    return _dd_hypot(rx, ry)


def _safe_mul_nonneg(a: float, b: float) -> float:
    return 0.0 if (a == 0.0 or b == 0.0) else (a * b)


def _obb_intersects_f64_fallback(
    x1: float, y1: float, h1: float, w1: float, l1: float,
    x2: float, y2: float, h2: float, w2: float, l2: float,
) -> bool:
    tx = x2 - x1
    ty = y2 - y1
    ax, ay = math.cos(h1), math.sin(h1)
    bx, by = math.cos(h2), math.sin(h2)
    hxa, hya = 0.5 * l1, 0.5 * w1
    hxb, hyb = 0.5 * l2, 0.5 * w2
    r00 = abs(ax * bx + ay * by)
    r01 = abs(-ax * by + ay * bx)
    lhs0 = abs((0.0 if (tx == 0.0 or ax == 0.0) else tx * ax) + (0.0 if (ty == 0.0 or ay == 0.0) else ty * ay))
    if not (lhs0 <= hxa + _safe_mul_nonneg(hxb, r00) + _safe_mul_nonneg(hyb, r01)):
        return False
    lhs1 = abs((0.0 if (tx == 0.0 or ay == 0.0) else -tx * ay) + (0.0 if (ty == 0.0 or ax == 0.0) else ty * ax))
    if not (lhs1 <= hya + _safe_mul_nonneg(hxb, r01) + _safe_mul_nonneg(hyb, r00)):
        return False
    lhs2 = abs((0.0 if (tx == 0.0 or bx == 0.0) else tx * bx) + (0.0 if (ty == 0.0 or by == 0.0) else ty * by))
    if not (lhs2 <= hxb + _safe_mul_nonneg(hxa, r00) + _safe_mul_nonneg(hya, r01)):
        return False
    lhs3 = abs((0.0 if (tx == 0.0 or by == 0.0) else -tx * by) + (0.0 if (ty == 0.0 or bx == 0.0) else ty * bx))
    if not (lhs3 <= hyb + _safe_mul_nonneg(hxa, r01) + _safe_mul_nonneg(hya, r00)):
        return False
    return True


def exact_obb_intersects(
    x1: float, y1: float, h1: float, w1: float, l1: float,
    x2: float, y2: float, h2: float, w2: float, l2: float,
) -> bool:
    """Exact 106-bit DoubleDouble local-origin 4-axis SAT OBB intersection test."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "obb_exact_intersects_c", None)
        if fn is not None:
            return bool(fn(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2))
    if math.isnan(x1 + y1 + h1 + w1 + l1 + x2 + y2 + h2 + w2 + l2) or not math.isfinite(h1) or not math.isfinite(h2):
        return False
    if (
        not math.isfinite(x1)
        or not math.isfinite(y1)
        or not math.isfinite(w1)
        or not math.isfinite(l1)
        or not math.isfinite(x2)
        or not math.isfinite(y2)
        or not math.isfinite(w2)
        or not math.isfinite(l2)
        or not math.isfinite(x2 - x1)
        or not math.isfinite(y2 - y1)
    ):
        return _obb_intersects_f64_fallback(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2)
    u1y, u1x = _dd_sincos(h1)
    u2y, u2x = _dd_sincos(h2)
    tx = _dd_two_sum(x2, -x1)
    ty = _dd_two_sum(y2, -y1)
    hx1, hy1 = (0.5 * l1, 0.0), (0.5 * w1, 0.0)
    hx2, hy2 = (0.5 * l2, 0.0), (0.5 * w2, 0.0)
    return _obb_sat_intersects_dd_core(tx, ty, u1x, u1y, hx1, hy1, u2x, u2y, hx2, hy2)


def exact_obb_distance(
    x1: float, y1: float, h1: float, w1: float, l1: float,
    x2: float, y2: float, h2: float, w2: float, l2: float,
) -> float:
    """Exact 106-bit DoubleDouble local-origin Euclidean OBB-to-OBB distance."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "obb_exact_distance_c", None)
        if fn is not None:
            return float(fn(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2))
    if (
        math.isnan(x1 + y1 + h1 + w1 + l1 + x2 + y2 + h2 + w2 + l2)
        or math.isnan(x2 - x1)
        or math.isnan(y2 - y1)
        or not math.isfinite(h1)
        or not math.isfinite(h2)
    ):
        return math.nan
    if (
        not math.isfinite(x1)
        or not math.isfinite(y1)
        or not math.isfinite(w1)
        or not math.isfinite(l1)
        or not math.isfinite(x2)
        or not math.isfinite(y2)
        or not math.isfinite(w2)
        or not math.isfinite(l2)
        or not math.isfinite(x1 - x2)
        or not math.isfinite(y1 - y2)
    ):
        if _obb_intersects_f64_fallback(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2):
            return 0.0
        dab_x = x1 - x2
        dab_y = y1 - y2
        if not (math.isfinite(dab_x) and math.isfinite(dab_y)):
            return math.inf
        u1x, u1y = math.cos(h1), math.sin(h1)
        u2x, u2y = math.cos(h2), math.sin(h2)
        hx1, hy1 = 0.5 * l1, 0.5 * w1
        hx2, hy2 = 0.5 * l2, 0.5 * w2

        def _rel_pt_inf(ux: float, uy: float, hx: float, hy: float, dx: float, dy: float) -> float:
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return math.inf
            lx = (0.0 if (dx == 0.0 or ux == 0.0) else dx * ux) + (0.0 if (dy == 0.0 or uy == 0.0) else dy * uy)
            ly = (0.0 if (dx == 0.0 or uy == 0.0) else -dx * uy) + (0.0 if (dy == 0.0 or ux == 0.0) else dy * ux)
            cx = 0.0 if math.isinf(hx) else max(0.0, abs(lx) - hx)
            cy = 0.0 if math.isinf(hy) else max(0.0, abs(ly) - hy)
            return math.hypot(cx, cy)

        best_f = math.inf
        if math.isfinite(hx1) and math.isfinite(hy1):
            lxa, lya = hx1 * u1x, hx1 * u1y
            wxa, wya = -hy1 * u1y, hy1 * u1x
            for ox, oy in ((lxa + wxa, lya + wya), (-lxa + wxa, -lya + wya), (-lxa - wxa, -lya - wya), (lxa - wxa, lya - wya)):
                d1 = _rel_pt_inf(u2x, u2y, hx2, hy2, dab_x + ox, dab_y + oy)
                if d1 < best_f:
                    best_f = d1
        if math.isfinite(hx2) and math.isfinite(hy2):
            lxb, lyb = hx2 * u2x, hx2 * u2y
            wxb, wyb = -hy2 * u2y, hy2 * u2x
            for ox, oy in ((lxb + wxb, lyb + wyb), (-lxb + wxb, -lyb + wyb), (-lxb - wxb, -lyb - wyb), (lxb - wxb, lyb - wyb)):
                d2 = _rel_pt_inf(u1x, u1y, hx1, hy1, -dab_x + ox, -dab_y + oy)
                if d2 < best_f:
                    best_f = d2
        return best_f
    u1y, u1x = _dd_sincos(h1)
    u2y, u2x = _dd_sincos(h2)
    dab_x = _dd_two_sum(x1, -x2)
    dab_y = _dd_two_sum(y1, -y2)
    hx1, hy1 = (0.5 * l1, 0.0), (0.5 * w1, 0.0)
    hx2, hy2 = (0.5 * l2, 0.0), (0.5 * w2, 0.0)
    if _obb_sat_intersects_dd_core(
        (-dab_x[0], -dab_x[1]), (-dab_y[0], -dab_y[1]), u1x, u1y, hx1, hy1, u2x, u2y, hx2, hy2
    ):
        return 0.0
    lxa = _dd_mul(hx1[0], hx1[1], u1x[0], u1x[1])
    lya = _dd_mul(hx1[0], hx1[1], u1y[0], u1y[1])
    wxa = _dd_mul(hy1[0], hy1[1], -u1y[0], -u1y[1])
    wya = _dd_mul(hy1[0], hy1[1], u1x[0], u1x[1])
    lxb = _dd_mul(hx2[0], hx2[1], u2x[0], u2x[1])
    lyb = _dd_mul(hx2[0], hx2[1], u2y[0], u2y[1])
    wxb = _dd_mul(hy2[0], hy2[1], -u2y[0], -u2y[1])
    wyb = _dd_mul(hy2[0], hy2[1], u2x[0], u2x[1])

    off_a = (
        (_dd_add(lxa[0], lxa[1], wxa[0], wxa[1]), _dd_add(lya[0], lya[1], wya[0], wya[1])),
        (_dd_add(-lxa[0], -lxa[1], wxa[0], wxa[1]), _dd_add(-lya[0], -lya[1], wya[0], wya[1])),
        (_dd_sub(-lxa[0], -lxa[1], wxa[0], wxa[1]), _dd_sub(-lya[0], -lya[1], wya[0], wya[1])),
        (_dd_sub(lxa[0], lxa[1], wxa[0], wxa[1]), _dd_sub(lya[0], lya[1], wya[0], wya[1])),
    )
    off_b = (
        (_dd_add(lxb[0], lxb[1], wxb[0], wxb[1]), _dd_add(lyb[0], lyb[1], wyb[0], wyb[1])),
        (_dd_add(-lxb[0], -lxb[1], wxb[0], wxb[1]), _dd_add(-lyb[0], -lyb[1], wyb[0], wyb[1])),
        (_dd_sub(-lxb[0], -lxb[1], wxb[0], wxb[1]), _dd_sub(-lyb[0], -lyb[1], wyb[0], wyb[1])),
        (_dd_sub(lxb[0], lxb[1], wxb[0], wxb[1]), _dd_sub(lyb[0], lyb[1], wyb[0], wyb[1])),
    )
    best = (math.inf, 0.0)
    for ox, oy in off_a:
        rx = _dd_add(dab_x[0], dab_x[1], ox[0], ox[1])
        ry = _dd_add(dab_y[0], dab_y[1], oy[0], oy[1])
        d = _obb_dist_rel_point_dd(rx, ry, u2x, u2y, hx2, hy2)
        if _dd_lt(d, best):
            best = d
    ndab_x = (-dab_x[0], -dab_x[1])
    ndab_y = (-dab_y[0], -dab_y[1])
    for ox, oy in off_b:
        rx = _dd_add(ndab_x[0], ndab_x[1], ox[0], ox[1])
        ry = _dd_add(ndab_y[0], ndab_y[1], oy[0], oy[1])
        d = _obb_dist_rel_point_dd(rx, ry, u1x, u1y, hx1, hy1)
        if _dd_lt(d, best):
            best = d
    return best[0]


def _swept_obb_ttc_dd_core(
    ax: float, ay: float, uax: Tuple[float, float], uay: Tuple[float, float],
    al: float, aw: float, avx: Tuple[float, float], avy: Tuple[float, float],
    bx: float, by: float, ubx: Tuple[float, float], uby: Tuple[float, float],
    bl: float, bw: float, bvx: Tuple[float, float], bvy: Tuple[float, float],
    th: float,
) -> Optional[float]:
    p0x = _dd_two_sum(bx, -ax)
    p0y = _dd_two_sum(by, -ay)
    vrx = _dd_sub(bvx[0], bvx[1], avx[0], avx[1])
    vry = _dd_sub(bvy[0], bvy[1], avy[0], avy[1])
    if math.isnan(p0x[0] + p0y[0] + vrx[0] + vry[0] + uax[0] + uay[0] + ubx[0] + uby[0]):
        return None
    hla, hwa = (0.5 * al, 0.0), (0.5 * aw, 0.0)
    hlb, hwb = (0.5 * bl, 0.0), (0.5 * bw, 0.0)

    def _dd_safe_div(num: Tuple[float, float], den: Tuple[float, float]) -> Tuple[float, float]:
        q1 = num[0] / den[0]
        if not math.isfinite(q1):
            return (q1, 0.0)
        return _dd_div(num[0], num[1], den[0], den[1])

    m1 = _dd_mul(uax[0], uax[1], ubx[0], ubx[1])
    m2 = _dd_mul(uay[0], uay[1], uby[0], uby[1])
    c = _dd_abs(_dd_add(m1[0], m1[1], m2[0], m2[1]))
    m3 = _dd_mul(uay[0], uay[1], ubx[0], ubx[1])
    m4 = _dd_mul(uax[0], uax[1], uby[0], uby[1])
    s = _dd_abs(_dd_sub(m3[0], m3[1], m4[0], m4[1]))

    def _dd_r(h0: Tuple[float, float], h1: Tuple[float, float], k1: Tuple[float, float], h2: Tuple[float, float], k2: Tuple[float, float]) -> Tuple[float, float]:
        p1 = _dd_mul(h1[0], h1[1], k1[0], k1[1])
        p2 = _dd_mul(h2[0], h2[1], k2[0], k2[1])
        s12 = _dd_add(p1[0], p1[1], p2[0], p2[1])
        return _dd_add(h0[0], h0[1], s12[0], s12[1])

    t_enter = (0.0, 0.0)
    t_exit = (math.inf, 0.0)
    for nx, ny, R in (
        (uax, uay, _dd_r(hla, hlb, c, hwb, s)),
        ((-uay[0], -uay[1]), uax, _dd_r(hwa, hlb, s, hwb, c)),
        (ubx, uby, _dd_r(hlb, hla, c, hwa, s)),
        ((-uby[0], -uby[1]), ubx, _dd_r(hwb, hla, s, hwa, c)),
    ):
        a0_1 = _dd_mul(nx[0], nx[1], p0x[0], p0x[1])
        a0_2 = _dd_mul(ny[0], ny[1], p0y[0], p0y[1])
        a0 = _dd_add(a0_1[0], a0_1[1], a0_2[0], a0_2[1])
        b0_1 = _dd_mul(nx[0], nx[1], vrx[0], vrx[1])
        b0_2 = _dd_mul(ny[0], ny[1], vry[0], vry[1])
        b0 = _dd_add(b0_1[0], b0_1[1], b0_2[0], b0_2[1])
        if math.isnan(a0[0]) or math.isnan(b0[0]) or math.isnan(R[0]):
            return None
        if b0[0] == 0.0 and b0[1] == 0.0:
            if not _dd_le(_dd_abs(a0), R):
                return None
        else:
            num_lo = _dd_sub(-R[0], -R[1], a0[0], a0[1])
            num_hi = _dd_sub(R[0], R[1], a0[0], a0[1])
            lo = _dd_safe_div(num_lo, b0)
            hi = _dd_safe_div(num_hi, b0)
            if math.isnan(lo[0]) or math.isnan(hi[0]):
                return None
            if _dd_gt(lo, hi):
                lo, hi = hi, lo
            if _dd_gt(lo, t_enter):
                t_enter = lo
            if _dd_lt(hi, t_exit):
                t_exit = hi
            if not _dd_le(t_enter, t_exit):
                return None
    if t_enter == (0.0, 0.0) and t_exit == (0.0, 0.0):
        return None
    if _dd_gt(t_enter, (th, 0.0)):
        return None
    return t_enter[0]


def exact_swept_obb_ttc(
    ax: float, ay: float, ah: float, al: float, aw: float, avx: float, avy: float,
    bx: float, by: float, bh: float, bl: float, bw: float, bvx: float, bvy: float,
    time_horizon: float,
) -> Optional[float]:
    """Exact continuous-time analytical swept-OBB SAT TTC on ``[0, time_horizon]``."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "swept_obb_ttc_exact_c", None)
        if fn is not None:
            return fn(ax, ay, ah, al, aw, avx, avy, bx, by, bh, bl, bw, bvx, bvy, time_horizon)
    th = float(time_horizon)
    if not (th >= 0.0) or math.isnan(ax + ay + ah + al + aw + avx + avy + bx + by + bh + bl + bw + bvx + bvy):
        return None
    uay, uax = _dd_sincos(ah)
    uby, ubx = _dd_sincos(bh)
    return _swept_obb_ttc_dd_core(
        ax, ay, uax, uay, al, aw, (avx, 0.0), (avy, 0.0),
        bx, by, ubx, uby, bl, bw, (bvx, 0.0), (bvy, 0.0), th,
    )


def exact_swept_obb_ttc_polar(
    ax: float, ay: float, ah: float, al: float, aw: float, a_spd: float,
    bx: float, by: float, bh: float, bl: float, bw: float, b_spd: float,
    time_horizon: float,
) -> Optional[float]:
    """Cancellation-free 106-bit DD polar-velocity swept-OBB SAT TTC on ``[0, time_horizon]``."""
    th = float(time_horizon)
    if not (th >= 0.0) or math.isnan(ax + ay + ah + al + aw + a_spd + bx + by + bh + bl + bw + b_spd):
        return None
    uay, uax = _dd_sincos(ah)
    uby, ubx = _dd_sincos(bh)
    avx = _dd_mul(uax[0], uax[1], a_spd, 0.0)
    avy = _dd_mul(uay[0], uay[1], a_spd, 0.0)
    bvx = _dd_mul(ubx[0], ubx[1], b_spd, 0.0)
    bvy = _dd_mul(uby[0], uby[1], b_spd, 0.0)
    return _swept_obb_ttc_dd_core(
        ax, ay, uax, uay, al, aw, avx, avy,
        bx, by, ubx, uby, bl, bw, bvx, bvy, th,
    )


def _polyline_project_point_dd(arr: npt.NDArray[np.float64], px: float, py: float) -> float:
    """106-bit DoubleDouble + power-of-2 scale-invariant polyline arc-length projection."""
    if math.isnan(px) or math.isnan(py):
        return math.nan
    n = int(arr.shape[0])
    cum_s = (0.0, 0.0)
    best_d = (math.inf, 0.0)
    best_s = (0.0, 0.0)
    for i in range(n - 1):
        ax = float(arr[i, 0])
        ay = float(arr[i, 1])
        bx = float(arr[i + 1, 0])
        by = float(arr[i + 1, 1])
        qx, qy = px, py
        if not (
            math.isfinite(ax)
            and math.isfinite(ay)
            and math.isfinite(bx)
            and math.isfinite(by)
            and math.isfinite(qx)
            and math.isfinite(qy)
        ):
            cum_s = _dd_add(cum_s[0], cum_s[1], math.hypot(bx - ax, by - ay), 0.0)
            continue
        extra_exp = 0
        if not (
            math.isfinite(bx - ax)
            and math.isfinite(by - ay)
            and math.isfinite(qx - ax)
            and math.isfinite(qy - ay)
            and math.isfinite(qx - bx)
            and math.isfinite(qy - by)
        ):
            ax = math.ldexp(ax, -2)
            ay = math.ldexp(ay, -2)
            bx = math.ldexp(bx, -2)
            by = math.ldexp(by, -2)
            qx = math.ldexp(qx, -2)
            qy = math.ldexp(qy, -2)
            extra_exp = 2
        abx = _dd_two_sum(bx, -ax)
        aby = _dd_two_sum(by, -ay)
        apx = _dd_two_sum(qx, -ax)
        apy = _dd_two_sum(qy, -ay)
        seg_max = max(abs(abx[0]), abs(aby[0]))
        ap_max = max(abs(apx[0]), abs(apy[0]))
        len_dd = (0.0, 0.0)
        off_dd = (0.0, 0.0)
        if seg_max == 0.0:
            d_dd = _dd_ldexp(_dd_hypot(apx, apy), extra_exp)
        else:
            _, e_ab = math.frexp(seg_max)
            sabx = _dd_ldexp(abx, -e_ab)
            saby = _dd_ldexp(aby, -e_ab)
            sabx2 = _dd_mul(sabx[0], sabx[1], sabx[0], sabx[1])
            saby2 = _dd_mul(saby[0], saby[1], saby[0], saby[1])
            den_dd = _dd_add(sabx2[0], sabx2[1], saby2[0], saby2[1])
            slen_dd = _dd_sqrt(den_dd)
            len_dd = _dd_ldexp(slen_dd, e_ab + extra_exp)
            if ap_max == 0.0:
                d_dd = (0.0, 0.0)
            else:
                _, e_ap = math.frexp(ap_max)
                sapx = _dd_ldexp(apx, -e_ap)
                sapy = _dd_ldexp(apy, -e_ap)
                p1 = _dd_mul(sapx[0], sapx[1], sabx[0], sabx[1])
                p2 = _dd_mul(sapy[0], sapy[1], saby[0], saby[1])
                dot_dd = _dd_add(p1[0], p1[1], p2[0], p2[1])
                if dot_dd[0] < 0.0 or (dot_dd[0] == 0.0 and dot_dd[1] <= 0.0):
                    d_dd = _dd_ldexp(_dd_hypot(sapx, sapy), e_ap + extra_exp)
                else:
                    q_dd = _dd_div(dot_dd[0], dot_dd[1], den_dd[0], den_dd[1])
                    _, q_exp = math.frexp(q_dd[0])
                    e_diff = e_ap - e_ab
                    t_exp = q_exp + e_diff
                    clamp_one = False
                    if t_exp > 2:
                        clamp_one = True
                    elif t_exp >= 0:
                        t_dd = _dd_ldexp(q_dd, e_diff)
                        if not _dd_lt(t_dd, (1.0, 0.0)):
                            clamp_one = True
                    if clamp_one:
                        bpx = _dd_two_sum(qx, -bx)
                        bpy = _dd_two_sum(qy, -by)
                        d_dd = _dd_ldexp(_dd_hypot(bpx, bpy), extra_exp)
                        off_dd = len_dd
                    else:
                        qabx = _dd_mul(q_dd[0], q_dd[1], sabx[0], sabx[1])
                        qaby = _dd_mul(q_dd[0], q_dd[1], saby[0], saby[1])
                        dx_s = _dd_sub(sapx[0], sapx[1], qabx[0], qabx[1])
                        dy_s = _dd_sub(sapy[0], sapy[1], qaby[0], qaby[1])
                        d_dd = _dd_ldexp(_dd_hypot(dx_s, dy_s), e_ap + extra_exp)
                        off_s = _dd_div(dot_dd[0], dot_dd[1], slen_dd[0], slen_dd[1])
                        off_dd = _dd_ldexp(off_s, e_ap + extra_exp)
        if _dd_lt(d_dd, best_d):
            best_d = d_dd
            best_s = _dd_add(cum_s[0], cum_s[1], off_dd[0], off_dd[1])
        cum_s = _dd_add(cum_s[0], cum_s[1], len_dd[0], len_dd[1])
    return best_s[0]


def exact_polyline_project_point(pts_xy: npt.NDArray[np.float64], px: float, py: float) -> float:
    """Exact local-origin arc-length projection of ``(px, py)`` onto polyline ``pts_xy``."""
    if (
        isinstance(pts_xy, np.ndarray)
        and pts_xy.dtype == np.float64
        and pts_xy.flags.c_contiguous
        and pts_xy.ndim == 2
        and pts_xy.shape[1] == 2
    ):
        arr = pts_xy
    else:
        arr = np.ascontiguousarray(pts_xy, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] < 2:
            raise ValueError("pts_xy must have at least 2 columns")
        if arr.ndim == 2 and arr.shape[1] > 2:
            arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    px_f = float(px)
    py_f = float(py)
    if math.isnan(px_f) or math.isnan(py_f):
        return math.nan
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "polyline_project_point_exact_c", None)
        if fn is not None:
            return float(fn(arr, px_f, py_f))
    if len(arr) < 2:
        return 0.0
    return _polyline_project_point_dd(arr, px_f, py_f)


def build_exact_polyline_index(pts_xy: npt.NDArray[np.float64]) -> Any:
    """Build a reusable C++20 106-bit DD ExactPolylineIndex capsule (or None if C++ unavailable)."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "build_exact_polyline_index_c", None)
    if fn is None:
        return None
    arr = np.ascontiguousarray(pts_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("pts_xy must be 2D with at least 2 columns")
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    return fn(arr)


def exact_polyline_index_project(cap: Any, px: float, py: float) -> Optional[float]:
    """Project point onto a precomputed ExactPolylineIndex capsule in 106-bit DD."""
    if cap is None:
        return None
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "exact_polyline_index_project_c", None)
    if fn is None:
        return None
    return float(fn(cap, float(px), float(py)))


def build_algo_polyline_index(pts_xy: npt.NDArray[np.float64]) -> Any:
    """Build a reusable C++20 float64 AlgoPolylineIndex capsule (or None if C++ unavailable).

    Exposed as a public ``_fast`` geometric primitive shared with downstream benchmarks
    (for example ``interPlanX`` ``Simulation.goal_reached()`` under ``algo_exact``).
    """
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "build_algo_polyline_index_c", None)
    if fn is None:
        return None
    arr = np.ascontiguousarray(pts_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("pts_xy must be 2D with at least 2 columns")
    if arr.shape[1] > 2:
        arr = np.ascontiguousarray(arr[:, :2], dtype=np.float64)
    return fn(arr)


def algo_polyline_index_project(cap: Any, px: float, py: float) -> Optional[float]:
    """Project point onto a precomputed float64 AlgoPolylineIndex capsule."""
    if cap is None:
        return None
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "algo_polyline_index_project_c", None)
    if fn is None:
        return None
    return float(fn(cap, float(px), float(py)))


def algo_polyline_index_interpolate_xy(cap: Any, arc_length: float) -> Optional[Tuple[float, float]]:
    """Interpolate ``(x, y)`` at ``arc_length`` on a precomputed float64 AlgoPolylineIndex capsule."""
    if cap is None:
        return None
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "algo_polyline_index_interpolate_xy_c", None)
    if fn is None:
        return None
    gx, gy = fn(cap, float(arc_length))
    return float(gx), float(gy)


def algo_polyline_index_nearest_pose(
    cap: Any, px: float, py: float, dh: float = 0.5
) -> Optional[Tuple[float, float, float]]:
    """Compute nearest ``(x, y, heading)`` on a precomputed float64 AlgoPolylineIndex capsule."""
    if cap is None:
        return None
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fn = getattr(cpp, "algo_polyline_index_nearest_pose_c", None)
    if fn is None:
        return None
    gx, gy, hdg = fn(cap, float(px), float(py), float(dh))
    return float(gx), float(gy), float(hdg)


def exact_quaternion_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    """Exact yaw angle [rad] under nuPlan's aerospace Z-Y'-X'' convention R = Rz(yaw) Ry(pitch) Rx(roll).

    Scale-invariant (including subnormals via exact ldexp scaling) and cancellation-free
    near gimbal lock via 106-bit DoubleDouble numerator/denominator evaluation.
    """
    m = max(abs(qw), abs(qx), abs(qy), abs(qz))
    if m == 0.0:
        return 0.0
    if not math.isfinite(m):
        return math.atan2(2.0 * (qw * qz + qx * qy), (qw * qw + qx * qx) - (qy * qy + qz * qz))
    if m > 1e150 or m < 1e-150:
        _, exp = math.frexp(m)
        qw = math.ldexp(qw, -exp)
        qx = math.ldexp(qx, -exp)
        qy = math.ldexp(qy, -exp)
        qz = math.ldexp(qz, -exp)
    p1h, p1l = _dd_two_prod(qw, qz)
    p2h, p2l = _dd_two_prod(qx, qy)
    nh, nl = _dd_add(p1h, p1l, p2h, p2l)
    num = 2.0 * (nh + nl)
    a1h, a1l = _dd_two_prod(qw, qw)
    a2h, a2l = _dd_two_prod(qx, qx)
    b1h, b1l = _dd_two_prod(qy, qy)
    b2h, b2l = _dd_two_prod(qz, qz)
    ah, al = _dd_add(a1h, a1l, a2h, a2l)
    bh, bl = _dd_add(b1h, b1l, b2h, b2l)
    dh, dl = _dd_sub(ah, al, bh, bl)
    return math.atan2(num, dh + dl)
