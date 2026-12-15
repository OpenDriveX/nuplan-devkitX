"""Pure-Python local-origin exact Euclidean corridor & geometry queries for ``math_exact`` mode (``CPP=0``).

Mathematical mirror of ``csrc/exact_corridor.cpp`` / ``csrc/exact_corridor_internal.hpp``: represents polyline corridors as the
exact union of segment OBBs plus exact outer circular join sectors (zero 16-segment polygon
approximation), anchored at a local origin ``(ox, oy)`` so UTM coordinates never suffer
catastrophic cancellation.
"""

from __future__ import annotations

import bisect
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nuplan._fast.exact_math import (
    _dd_abs,
    _dd_add,
    _dd_div,
    _dd_gt,
    _dd_hypot,
    _dd_le,
    _dd_lt,
    _dd_mul,
    _dd_sqrt,
    _dd_sub,
    _dd_two_sum,
    _obb_dist_rel_point_dd,
    _obb_sat_intersects_dd_core,
    _safe_mul_nonneg,
)

# Tuple layouts (plain tuples for minimal CPython attribute overhead):
# OBB2D    = (cx, cy, hx, hy, ux, uy, minx, miny, maxx, maxy)
# Sector2D = (cx, cy, r, ax, ay, bx, by, minx, miny, maxx, maxy)
OBB2D = Tuple[float, float, float, float, float, float, float, float, float, float]
Sector2D = Tuple[float, float, float, float, float, float, float, float, float, float, float]

_INF = math.inf
_EPS = sys.float_info.epsilon
_AABB_PAD = 1e-8


def _utm_aabb_pad(v0: float, v1: float) -> float:
    m = max(abs(v0), abs(v1))
    p = 16.0 * _EPS * m
    return p if p > _AABB_PAD else _AABB_PAD


def _make_obb(cx: float, cy: float, hx: float, hy: float, ux: float, uy: float) -> OBB2D:
    ex = abs(ux) * hx + abs(uy) * hy
    ey = abs(uy) * hx + abs(ux) * hy
    return (cx, cy, hx, hy, ux, uy, cx - ex, cy - ey, cx + ex, cy + ey)


def _shift_obb(o: OBB2D, sx: float, sy: float) -> OBB2D:
    cx = o[0] + sx
    cy = o[1] + sy
    hx, hy, ux, uy = o[2], o[3], o[4], o[5]
    ex = abs(ux) * hx + abs(uy) * hy
    ey = abs(uy) * hx + abs(ux) * hy
    px = 4.0 * _EPS * max(1.0, abs(cx), ex)
    py = 4.0 * _EPS * max(1.0, abs(cy), ey)
    return (cx, cy, hx, hy, ux, uy, cx - ex - px, cy - ey - py, cx + ex + px, cy + ey + py)


def _shift_sector(s: Sector2D, sx: float, sy: float) -> Sector2D:
    cx = s[0] + sx
    cy = s[1] + sy
    r = s[2]
    px = 4.0 * _EPS * max(1.0, abs(cx), r)
    py = 4.0 * _EPS * max(1.0, abs(cy), r)
    return (
        cx,
        cy,
        r,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7] + sx - px,
        s[8] + sy - py,
        s[9] + sx + px,
        s[10] + sy + py,
    )


def _aabb_dist(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> float:
    dx = (bx0 - ax1) if ax1 < bx0 else ((ax0 - bx1) if bx1 < ax0 else 0.0)
    dy = (by0 - ay1) if ay1 < by0 else ((ay0 - by1) if by1 < ay0 else 0.0)
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def _pt_seg_dist2(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    ab_len2 = abx * abx + aby * aby
    if ab_len2 <= 0.0:
        return apx * apx + apy * apy
    t = (apx * abx + apy * aby) / ab_len2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = apx - t * abx
    dy = apy - t * aby
    return dx * dx + dy * dy


def _seg_seg_dist2(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> float:
    abx = bx - ax
    aby = by - ay
    cdx = dx - cx
    cdy = dy - cy
    o1 = abx * (cy - ay) - aby * (cx - ax)
    o2 = abx * (dy - ay) - aby * (dx - ax)
    if (o1 > 0.0 and o2 < 0.0) or (o1 < 0.0 and o2 > 0.0):
        o3 = cdx * (ay - cy) - cdy * (ax - cx)
        o4 = cdx * (by - cy) - cdy * (bx - cx)
        if (o3 > 0.0 and o4 < 0.0) or (o3 < 0.0 and o4 > 0.0):
            return 0.0
    d2 = _pt_seg_dist2(ax, ay, cx, cy, dx, dy)
    d2b = _pt_seg_dist2(bx, by, cx, cy, dx, dy)
    if d2b < d2:
        d2 = d2b
    d2c = _pt_seg_dist2(cx, cy, ax, ay, bx, by)
    if d2c < d2:
        d2 = d2c
    d2d = _pt_seg_dist2(dx, dy, ax, ay, bx, by)
    if d2d < d2:
        d2 = d2d
    return d2


def _obb_intersects_obb(a: OBB2D, b: OBB2D) -> bool:
    tx = b[0] - a[0]
    ty = b[1] - a[1]
    ax, ay = a[4], a[5]
    bx, by = b[4], b[5]
    r00 = abs(ax * bx + ay * by)
    r01 = abs(-ax * by + ay * bx)
    lhs0 = abs((0.0 if (tx == 0.0 or ax == 0.0) else tx * ax) + (0.0 if (ty == 0.0 or ay == 0.0) else ty * ay))
    rhs0 = a[2] + _safe_mul_nonneg(b[2], r00) + _safe_mul_nonneg(b[3], r01)
    lhs1 = abs((0.0 if (tx == 0.0 or ay == 0.0) else -tx * ay) + (0.0 if (ty == 0.0 or ax == 0.0) else ty * ax))
    rhs1 = a[3] + _safe_mul_nonneg(b[2], r01) + _safe_mul_nonneg(b[3], r00)
    lhs2 = abs((0.0 if (tx == 0.0 or bx == 0.0) else tx * bx) + (0.0 if (ty == 0.0 or by == 0.0) else ty * by))
    rhs2 = b[2] + _safe_mul_nonneg(a[2], r00) + _safe_mul_nonneg(a[3], r01)
    lhs3 = abs((0.0 if (tx == 0.0 or by == 0.0) else -tx * by) + (0.0 if (ty == 0.0 or bx == 0.0) else ty * bx))
    rhs3 = b[3] + _safe_mul_nonneg(a[2], r01) + _safe_mul_nonneg(a[3], r00)
    all_fin = (
        math.isfinite(tx)
        and math.isfinite(ty)
        and math.isfinite(a[2])
        and math.isfinite(a[3])
        and math.isfinite(b[2])
        and math.isfinite(b[3])
        and math.isfinite(ax)
        and math.isfinite(ay)
        and math.isfinite(bx)
        and math.isfinite(by)
    )
    tol = (1e-9 * max(1.0, abs(tx), abs(ty), a[2], a[3], b[2], b[3])) if all_fin else 0.0
    if not (lhs0 <= rhs0 + tol and lhs1 <= rhs1 + tol and lhs2 <= rhs2 + tol and lhs3 <= rhs3 + tol):
        return False
    if all_fin and (lhs0 >= rhs0 - tol or lhs1 >= rhs1 - tol or lhs2 >= rhs2 - tol or lhs3 >= rhs3 - tol):
        return _obb_sat_intersects_dd_core(
            _dd_two_sum(b[0], -a[0]),
            _dd_two_sum(b[1], -a[1]),
            (ax, 0.0),
            (ay, 0.0),
            (a[2], 0.0),
            (a[3], 0.0),
            (bx, 0.0),
            (by, 0.0),
            (b[2], 0.0),
            (b[3], 0.0),
        )
    return (lhs0 <= rhs0) and (lhs1 <= rhs1) and (lhs2 <= rhs2) and (lhs3 <= rhs3)


def _obb_dist_rel_point(b: OBB2D, dx: float, dy: float) -> float:
    ux, uy = b[4], b[5]
    lx = dx * ux + dy * uy
    ly = -dx * uy + dy * ux
    cx = abs(lx) - b[2]
    cy = abs(ly) - b[3]
    if cx < 0.0:
        cx = 0.0
    if cy < 0.0:
        cy = 0.0
    return math.hypot(cx, cy)


def _obb_dist_point(b: OBB2D, px: float, py: float) -> float:
    return _obb_dist_rel_point(b, px - b[0], py - b[1])


def _obb_dist_obb(a: OBB2D, b: OBB2D) -> float:
    if math.isnan(
        a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + (a[0] - b[0]) + (a[1] - b[1])
    ):
        return math.nan
    if _obb_intersects_obb(a, b):
        return 0.0
    dab_x = a[0] - b[0]
    dab_y = a[1] - b[1]
    all_fin = (
        math.isfinite(dab_x)
        and math.isfinite(dab_y)
        and math.isfinite(a[2])
        and math.isfinite(a[3])
        and math.isfinite(b[2])
        and math.isfinite(b[3])
    )
    if not all_fin:
        def _rel_pt_inf(box: OBB2D, dx: float, dy: float) -> float:
            if not (math.isfinite(dx) and math.isfinite(dy)):
                return _INF
            ux, uy = box[4], box[5]
            lx = (0.0 if (dx == 0.0 or ux == 0.0) else dx * ux) + (0.0 if (dy == 0.0 or uy == 0.0) else dy * uy)
            ly = (0.0 if (dx == 0.0 or uy == 0.0) else -dx * uy) + (0.0 if (dy == 0.0 or ux == 0.0) else dy * ux)
            cx = 0.0 if math.isinf(box[2]) else max(0.0, abs(lx) - box[2])
            cy = 0.0 if math.isinf(box[3]) else max(0.0, abs(ly) - box[3])
            return math.hypot(cx, cy)

        best_i = _INF
        if math.isfinite(a[2]) and math.isfinite(a[3]) and math.isfinite(dab_x) and math.isfinite(dab_y):
            lxa, lya = a[2] * a[4], a[2] * a[5]
            wxa, wya = a[3] * (-a[5]), a[3] * a[4]
            for ox, oy in ((lxa + wxa, lya + wya), (-lxa + wxa, -lya + wya), (-lxa - wxa, -lya - wya), (lxa - wxa, lya - wya)):
                d1 = _rel_pt_inf(b, dab_x + ox, dab_y + oy)
                if d1 < best_i:
                    best_i = d1
        if math.isfinite(b[2]) and math.isfinite(b[3]) and math.isfinite(dab_x) and math.isfinite(dab_y):
            lxb, lyb = b[2] * b[4], b[2] * b[5]
            wxb, wyb = b[3] * (-b[5]), b[3] * b[4]
            for ox, oy in ((lxb + wxb, lyb + wyb), (-lxb + wxb, -lyb + wyb), (-lxb - wxb, -lyb - wyb), (lxb - wxb, lyb - wyb)):
                d2 = _rel_pt_inf(a, -dab_x + ox, -dab_y + oy)
                if d2 < best_i:
                    best_i = d2
        return best_i
    if max(abs(dab_x), abs(dab_y), a[2], a[3], b[2], b[3]) > 50.0:
        dab_xd = _dd_two_sum(a[0], -b[0])
        dab_yd = _dd_two_sum(a[1], -b[1])
        uax, uay, hxa, hya = (a[4], 0.0), (a[5], 0.0), (a[2], 0.0), (a[3], 0.0)
        ubx, uby, hxb, hyb = (b[4], 0.0), (b[5], 0.0), (b[2], 0.0), (b[3], 0.0)
        lxa = _dd_mul(a[2], 0.0, a[4], 0.0)
        lya = _dd_mul(a[2], 0.0, a[5], 0.0)
        wxa = _dd_mul(a[3], 0.0, -a[5], 0.0)
        wya = _dd_mul(a[3], 0.0, a[4], 0.0)
        lxb = _dd_mul(b[2], 0.0, b[4], 0.0)
        lyb = _dd_mul(b[2], 0.0, b[5], 0.0)
        wxb = _dd_mul(b[3], 0.0, -b[5], 0.0)
        wyb = _dd_mul(b[3], 0.0, b[4], 0.0)
        best_dd = (_INF, 0.0)
        for ox, oy in (
            (_dd_add(lxa[0], lxa[1], wxa[0], wxa[1]), _dd_add(lya[0], lya[1], wya[0], wya[1])),
            (_dd_add(-lxa[0], -lxa[1], wxa[0], wxa[1]), _dd_add(-lya[0], -lya[1], wya[0], wya[1])),
            (_dd_sub(-lxa[0], -lxa[1], wxa[0], wxa[1]), _dd_sub(-lya[0], -lya[1], wya[0], wya[1])),
            (_dd_sub(lxa[0], lxa[1], wxa[0], wxa[1]), _dd_sub(lya[0], lya[1], wya[0], wya[1])),
        ):
            d1 = _obb_dist_rel_point_dd(
                _dd_add(dab_xd[0], dab_xd[1], ox[0], ox[1]),
                _dd_add(dab_yd[0], dab_yd[1], oy[0], oy[1]),
                ubx, uby, hxb, hyb,
            )
            if _dd_lt(d1, best_dd):
                best_dd = d1
        ndab_x = (-dab_xd[0], -dab_xd[1])
        ndab_y = (-dab_yd[0], -dab_yd[1])
        for ox, oy in (
            (_dd_add(lxb[0], lxb[1], wxb[0], wxb[1]), _dd_add(lyb[0], lyb[1], wyb[0], wyb[1])),
            (_dd_add(-lxb[0], -lxb[1], wxb[0], wxb[1]), _dd_add(-lyb[0], -lyb[1], wyb[0], wyb[1])),
            (_dd_sub(-lxb[0], -lxb[1], wxb[0], wxb[1]), _dd_sub(-lyb[0], -lyb[1], wyb[0], wyb[1])),
            (_dd_sub(lxb[0], lxb[1], wxb[0], wxb[1]), _dd_sub(lyb[0], lyb[1], wyb[0], wyb[1])),
        ):
            d2 = _obb_dist_rel_point_dd(
                _dd_add(ndab_x[0], ndab_x[1], ox[0], ox[1]),
                _dd_add(ndab_y[0], ndab_y[1], oy[0], oy[1]),
                uax, uay, hxa, hya,
            )
            if _dd_lt(d2, best_dd):
                best_dd = d2
        return best_dd[0]
    lxa, lya = a[2] * a[4], a[2] * a[5]
    wxa, wya = a[3] * (-a[5]), a[3] * a[4]
    lxb, lyb = b[2] * b[4], b[2] * b[5]
    wxb, wyb = b[3] * (-b[5]), b[3] * b[4]
    best = _INF
    for ox, oy in (
        (lxa + wxa, lya + wya),
        (-lxa + wxa, -lya + wya),
        (-lxa - wxa, -lya - wya),
        (lxa - wxa, lya - wya),
    ):
        d = _obb_dist_rel_point(b, dab_x + ox, dab_y + oy)
        if d < best:
            best = d
    for ox, oy in (
        (lxb + wxb, lyb + wyb),
        (-lxb + wxb, -lyb + wyb),
        (-lxb - wxb, -lyb - wyb),
        (lxb - wxb, lyb - wyb),
    ):
        d = _obb_dist_rel_point(a, -dab_x + ox, -dab_y + oy)
        if d < best:
            best = d
    return best


def _obb_dist_segment(b: OBB2D, ax: float, ay: float, bx: float, by: float) -> float:
    bcx, bcy, hx, hy, ux, uy = b[0], b[1], b[2], b[3], b[4], b[5]
    dax, day = ax - bcx, ay - bcy
    dbx, dby = bx - bcx, by - bcy
    x0 = dax * ux + day * uy
    y0 = -dax * uy + day * ux
    x1 = dbx * ux + dby * uy
    y1 = -dbx * uy + dby * ux
    sdx = x1 - x0
    sdy = y1 - y0
    tmin = 0.0
    tmax = 1.0
    clipped = True
    for p, q in ((-sdx, x0 + hx), (sdx, hx - x0), (-sdy, y0 + hy), (sdy, hy - y0)):
        if p == 0.0:
            if q < 0.0:
                clipped = False
                break
        else:
            r = q / p
            if p < 0.0:
                if r > tmax:
                    clipped = False
                    break
                if r > tmin:
                    tmin = r
            else:
                if r < tmin:
                    clipped = False
                    break
                if r < tmax:
                    tmax = r
    if clipped:
        return 0.0
    c0x = max(0.0, abs(x0) - hx)
    c0y = max(0.0, abs(y0) - hy)
    c1x = max(0.0, abs(x1) - hx)
    c1y = max(0.0, abs(y1) - hy)
    best_sq = min(c0x * c0x + c0y * c0y, c1x * c1x + c1y * c1y)
    for cx, cy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        d2 = _pt_seg_dist2(cx, cy, x0, y0, x1, y1)
        if d2 < best_sq:
            best_sq = d2
    return math.sqrt(best_sq)


def _sector_in_cone(s: Sector2D, vx: float, vy: float) -> bool:
    return (s[3] * vy - s[4] * vx >= 0.0) and (vx * s[6] - vy * s[5] >= 0.0)


def _make_join_sector(
    vx: float, vy: float, r: float, u0x: float, u0y: float, u1x: float, u1y: float
) -> Optional[Sector2D]:
    if r <= 0.0:
        return None
    cross = u0x * u1y - u0y * u1x
    dot = u0x * u1x + u0y * u1y
    if cross > 1e-15:
        ax, ay = u0y, -u0x
        bx, by = u1y, -u1x
    elif cross < -1e-15:
        ax, ay = -u1y, u1x
        bx, by = -u0y, u0x
    elif dot >= 0.0:
        return None
    else:
        ax, ay = u0y, -u0x
        bx, by = -u0y, u0x

    minx = maxx = vx
    miny = maxy = vy
    pts = [(vx + r * ax, vy + r * ay), (vx + r * bx, vy + r * by)]
    if (ax * 0.0 - ay * 1.0 >= 0.0) and (1.0 * by - 0.0 * bx >= 0.0):
        pts.append((vx + r, vy))
    if (ax * 0.0 - ay * (-1.0) >= 0.0) and ((-1.0) * by - 0.0 * bx >= 0.0):
        pts.append((vx - r, vy))
    if (ax * 1.0 - ay * 0.0 >= 0.0) and (0.0 * by - 1.0 * bx >= 0.0):
        pts.append((vx, vy + r))
    if (ax * (-1.0) - ay * 0.0 >= 0.0) and (0.0 * by - (-1.0) * bx >= 0.0):
        pts.append((vx, vy - r))
    for px, py in pts:
        if px < minx:
            minx = px
        if px > maxx:
            maxx = px
        if py < miny:
            miny = py
        if py > maxy:
            maxy = py
    return (vx, vy, r, ax, ay, bx, by, minx, miny, maxx, maxy)


def _sector_dist_rel_point(s: Sector2D, vx: float, vy: float) -> float:
    r = s[2]
    if _sector_in_cone(s, vx, vy):
        d = math.hypot(vx, vy)
        return (d - r) if d > r else 0.0
    ax, ay, bx, by = s[3], s[4], s[5], s[6]
    ta = max(0.0, min(r, vx * ax + vy * ay))
    dax = vx - ta * ax
    day = vy - ta * ay
    da2 = dax * dax + day * day
    tb = max(0.0, min(r, vx * bx + vy * by))
    dbx = vx - tb * bx
    dby = vy - tb * by
    db2 = dbx * dbx + dby * dby
    return math.sqrt(da2 if da2 < db2 else db2)


def _sector_dist_point(s: Sector2D, px: float, py: float) -> float:
    return _sector_dist_rel_point(s, px - s[0], py - s[1])


def _clip_seg_to_sector_cone(
    s: Sector2D, arx: float, ary: float, dx: float, dy: float
) -> Optional[Tuple[float, float]]:
    t0 = 0.0
    t1 = 1.0
    for nx, ny in ((-s[4], s[3]), (s[6], -s[5])):
        f0 = nx * arx + ny * ary
        fd = nx * dx + ny * dy
        if fd == 0.0:
            if f0 < 0.0:
                return None
        else:
            t = -f0 / fd
            if fd > 0.0:
                if t > t0:
                    t0 = t
            else:
                if t < t1:
                    t1 = t
            if t0 > t1:
                return None
    return (t0, t1)


def _sector_rel_seg_cone_dist_dd(
    s: Sector2D, arx: float, ary: float, brx: float, bry: float
) -> Optional[Tuple[float, float]]:
    arx_d = (arx, 0.0)
    ary_d = (ary, 0.0)
    dx_d = _dd_two_sum(brx, -arx)
    dy_d = _dd_two_sum(bry, -ary)
    t0d = (0.0, 0.0)
    t1d = (1.0, 0.0)
    for nx, ny in ((-s[4], s[3]), (s[6], -s[5])):
        p1 = _dd_mul(nx, 0.0, arx_d[0], arx_d[1])
        p2 = _dd_mul(ny, 0.0, ary_d[0], ary_d[1])
        f0 = _dd_add(p1[0], p1[1], p2[0], p2[1])
        q1 = _dd_mul(nx, 0.0, dx_d[0], dx_d[1])
        q2 = _dd_mul(ny, 0.0, dy_d[0], dy_d[1])
        fd = _dd_add(q1[0], q1[1], q2[0], q2[1])
        if fd[0] == 0.0 and fd[1] == 0.0:
            if f0[0] < 0.0 or (f0[0] == 0.0 and f0[1] < 0.0):
                return None
        else:
            t = _dd_div(-f0[0], -f0[1], fd[0], fd[1])
            if fd[0] > 0.0 or (fd[0] == 0.0 and fd[1] > 0.0):
                if _dd_gt(t, t0d):
                    t0d = t
            else:
                if _dd_lt(t, t1d):
                    t1d = t
            if not _dd_le(t0d, t1d):
                return None
    dx2 = _dd_mul(dx_d[0], dx_d[1], dx_d[0], dx_d[1])
    dy2 = _dd_mul(dy_d[0], dy_d[1], dy_d[0], dy_d[1])
    d2 = _dd_add(dx2[0], dx2[1], dy2[0], dy2[1])
    ts = t0d
    if d2[0] > 0.0 or (d2[0] == 0.0 and d2[1] > 0.0):
        adx = _dd_mul(arx_d[0], arx_d[1], dx_d[0], dx_d[1])
        ady = _dd_mul(ary_d[0], ary_d[1], dy_d[0], dy_d[1])
        dot = _dd_add(adx[0], adx[1], ady[0], ady[1])
        ts = _dd_div(-dot[0], -dot[1], d2[0], d2[1])
        if _dd_lt(ts, t0d):
            ts = t0d
        elif _dd_gt(ts, t1d):
            ts = t1d
    tx = _dd_mul(ts[0], ts[1], dx_d[0], dx_d[1])
    ty = _dd_mul(ts[0], ts[1], dy_d[0], dy_d[1])
    qx = _dd_add(arx_d[0], arx_d[1], tx[0], tx[1])
    qy = _dd_add(ary_d[0], ary_d[1], ty[0], ty[1])
    return _dd_hypot(qx, qy)


def _sector_intersects_rel_segment(s: Sector2D, arx: float, ary: float, brx: float, bry: float) -> bool:
    dx = brx - arx
    dy = bry - ary
    r = s[2]
    scale = max(1.0, r, abs(arx), abs(ary), abs(brx), abs(bry))
    tol = 1e-9 * scale
    clipped = _clip_seg_to_sector_cone(s, arx, ary, dx, dy)
    if clipped is not None:
        t0, t1 = clipped
        d2 = dx * dx + dy * dy
        ts = max(t0, min(t1, -(arx * dx + ary * dy) / d2)) if d2 > 0.0 else t0
        qx = arx + ts * dx
        qy = ary + ts * dy
        dc = math.hypot(qx, qy)
        if dc < r - tol:
            return True
        if dc <= r + tol:
            dcd = _sector_rel_seg_cone_dist_dd(s, arx, ary, brx, bry)
            return dcd is not None and _dd_le(dcd, (r, 0.0))
        return False
    # Check grazing cone boundary in 106-bit DD
    dcd = _sector_rel_seg_cone_dist_dd(s, arx, ary, brx, bry)
    return dcd is not None and _dd_le(dcd, (r, 0.0))


def _sector_dist_rel_segment(s: Sector2D, arx: float, ary: float, brx: float, bry: float) -> float:
    dx = brx - arx
    dy = bry - ary
    r = s[2]
    scale = max(1.0, r, abs(arx), abs(ary), abs(brx), abs(bry))
    tol = 1e-9 * scale
    best = _INF
    clipped = _clip_seg_to_sector_cone(s, arx, ary, dx, dy)
    if clipped is not None:
        t0, t1 = clipped
        d2 = dx * dx + dy * dy
        ts = max(t0, min(t1, -(arx * dx + ary * dy) / d2)) if d2 > 0.0 else t0
        qx = arx + ts * dx
        qy = ary + ts * dy
        dc = math.hypot(qx, qy)
        if dc > r + tol and scale < 50.0:
            best = dc - r
        else:
            dcd = _sector_rel_seg_cone_dist_dd(s, arx, ary, brx, bry)
            if dcd is not None:
                if _dd_le(dcd, (r, 0.0)):
                    return 0.0
                best = _dd_sub(dcd[0], dcd[1], r, 0.0)[0]
    else:
        dcd = _sector_rel_seg_cone_dist_dd(s, arx, ary, brx, bry)
        if dcd is not None:
            if _dd_le(dcd, (r, 0.0)):
                return 0.0
            best = _dd_sub(dcd[0], dcd[1], r, 0.0)[0]
    d2a = _seg_seg_dist2(arx, ary, brx, bry, 0.0, 0.0, r * s[3], r * s[4])
    if d2a == 0.0:
        return 0.0
    d2b = _seg_seg_dist2(arx, ary, brx, bry, 0.0, 0.0, r * s[5], r * s[6])
    if d2b == 0.0:
        return 0.0
    dr = math.sqrt(d2a if d2a < d2b else d2b)
    return best if best < dr else dr


def _sector_dist_segment(s: Sector2D, p0x: float, p0y: float, p1x: float, p1y: float) -> float:
    scx, scy = s[0], s[1]
    return _sector_dist_rel_segment(s, p0x - scx, p0y - scy, p1x - scx, p1y - scy)


def _obb_intersects_sector(obb: OBB2D, s: Sector2D) -> bool:
    if s[9] < obb[6] or s[7] > obb[8] or s[10] < obb[7] or s[8] > obb[9]:
        return False
    d_sc = _obb_dist_point(obb, s[0], s[1])
    if d_sc > s[2]:
        return False
    if d_sc == 0.0:
        return True
    dx = obb[0] - s[0]
    dy = obb[1] - s[1]
    lx, ly = obb[2] * obb[4], obb[2] * obb[5]
    wx, wy = obb[3] * (-obb[5]), obb[3] * obb[4]
    c0x, c0y = dx + (lx + wx), dy + (ly + wy)
    c1x, c1y = dx + (-lx + wx), dy + (-ly + wy)
    c2x, c2y = dx + (-lx - wx), dy + (-ly - wy)
    c3x, c3y = dx + (lx - wx), dy + (ly - wy)
    return (
        _sector_intersects_rel_segment(s, c0x, c0y, c1x, c1y)
        or _sector_intersects_rel_segment(s, c1x, c1y, c2x, c2y)
        or _sector_intersects_rel_segment(s, c2x, c2y, c3x, c3y)
        or _sector_intersects_rel_segment(s, c3x, c3y, c0x, c0y)
    )


def _obb_dist_sector(obb: OBB2D, s: Sector2D) -> float:
    if _obb_dist_point(obb, s[0], s[1]) == 0.0:
        return 0.0
    dx = obb[0] - s[0]
    dy = obb[1] - s[1]
    lx, ly = obb[2] * obb[4], obb[2] * obb[5]
    wx, wy = obb[3] * (-obb[5]), obb[3] * obb[4]
    pts = (
        (dx + (lx + wx), dy + (ly + wy)),
        (dx + (-lx + wx), dy + (-ly + wy)),
        (dx + (-lx - wx), dy + (-ly - wy)),
        (dx + (lx - wx), dy + (ly - wy)),
    )
    best = _INF
    for i in range(4):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) & 3]
        d = _sector_dist_rel_segment(s, ax, ay, bx, by)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


def _sector_intersects_sector(a: Sector2D, b: Sector2D) -> bool:
    if a[9] < b[7] or a[7] > b[9] or a[10] < b[8] or a[8] > b[10]:
        return False
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    ar, br = a[2], b[2]
    rr = ar + br
    d = math.hypot(dx, dy)
    tol = 1e-9 * max(1.0, rr)
    if d > rr + tol:
        return False
    if d >= rr - tol:
        dx_dd = _dd_two_sum(b[0], -a[0])
        dy_dd = _dd_two_sum(b[1], -a[1])
        d_dd = _dd_hypot(dx_dd, dy_dd)
        rr_dd = _dd_two_sum(ar, br)
        if _dd_gt(d_dd, rr_dd):
            return False
    if _sector_dist_rel_point(b, -dx, -dy) == 0.0 or _sector_dist_rel_point(a, dx, dy) == 0.0:
        return True
    if (
        _sector_intersects_rel_segment(b, -dx, -dy, -dx + ar * a[3], -dy + ar * a[4])
        or _sector_intersects_rel_segment(b, -dx, -dy, -dx + ar * a[5], -dy + ar * a[6])
        or _sector_intersects_rel_segment(a, dx, dy, dx + br * b[3], dy + br * b[4])
        or _sector_intersects_rel_segment(a, dx, dy, dx + br * b[5], dy + br * b[6])
    ):
        return True
    if d > 0.0 and d >= abs(ar - br) - tol and d <= rr + tol:
        dx_dd = _dd_two_sum(b[0], -a[0])
        dy_dd = _dd_two_sum(b[1], -a[1])
        dx2 = _dd_mul(dx_dd[0], dx_dd[1], dx_dd[0], dx_dd[1])
        dy2 = _dd_mul(dy_dd[0], dy_dd[1], dy_dd[0], dy_dd[1])
        d2_dd = _dd_add(dx2[0], dx2[1], dy2[0], dy2[1])
        d_dd = _dd_sqrt(d2_dd)
        ra_dd = (ar, 0.0)
        dr_dd = _dd_abs(_dd_sub(ar, 0.0, br, 0.0))
        rr_dd = _dd_add(ar, 0.0, br, 0.0)
        if _dd_le(dr_dd, d_dd) and _dd_le(d_dd, rr_dd):
            ux = _dd_div(dx_dd[0], dx_dd[1], d_dd[0], d_dd[1])
            uy = _dd_div(dy_dd[0], dy_dd[1], d_dd[0], d_dd[1])
            ra2 = _dd_mul(ar, 0.0, ar, 0.0)
            rb2 = _dd_mul(br, 0.0, br, 0.0)
            num = _dd_add(*_dd_sub(ra2[0], ra2[1], rb2[0], rb2[1]), d2_dd[0], d2_dd[1])
            alen = _dd_div(num[0], num[1], 2.0 * d_dd[0], 2.0 * d_dd[1])
            diff_a = _dd_sub(ra_dd[0], ra_dd[1], alen[0], alen[1])
            sum_a = _dd_add(ra_dd[0], ra_dd[1], alen[0], alen[1])
            h2 = _dd_mul(diff_a[0], diff_a[1], sum_a[0], sum_a[1])
            if h2[0] < 0.0 or (h2[0] == 0.0 and h2[1] < 0.0):
                h2 = (0.0, 0.0)
            h_dd = _dd_sqrt(h2)
            mx = _dd_mul(alen[0], alen[1], ux[0], ux[1])
            my = _dd_mul(alen[0], alen[1], uy[0], uy[1])
            h_uy = _dd_mul(h_dd[0], h_dd[1], uy[0], uy[1])
            h_ux = _dd_mul(h_dd[0], h_dd[1], ux[0], ux[1])

            def _in_cone_dd(sc: Sector2D, vx: Tuple[float, float], vy: Tuple[float, float]) -> bool:
                c1a = _dd_mul(sc[3], 0.0, vy[0], vy[1])
                c1b = _dd_mul(sc[4], 0.0, vx[0], vx[1])
                c1 = _dd_sub(c1a[0], c1a[1], c1b[0], c1b[1])
                c2a = _dd_mul(vx[0], vx[1], sc[6], 0.0)
                c2b = _dd_mul(vy[0], vy[1], sc[5], 0.0)
                c2 = _dd_sub(c2a[0], c2a[1], c2b[0], c2b[1])
                return not (c1[0] < 0.0 or (c1[0] == 0.0 and c1[1] < 0.0)) and not (
                    c2[0] < 0.0 or (c2[0] == 0.0 and c2[1] < 0.0)
                )

            p1x = _dd_sub(mx[0], mx[1], h_uy[0], h_uy[1])
            p1y = _dd_add(my[0], my[1], h_ux[0], h_ux[1])
            if _in_cone_dd(a, p1x, p1y) and _in_cone_dd(
                b, _dd_sub(p1x[0], p1x[1], dx_dd[0], dx_dd[1]), _dd_sub(p1y[0], p1y[1], dy_dd[0], dy_dd[1])
            ):
                return True
            p2x = _dd_add(mx[0], mx[1], h_uy[0], h_uy[1])
            p2y = _dd_sub(my[0], my[1], h_ux[0], h_ux[1])
            if _in_cone_dd(a, p2x, p2y) and _in_cone_dd(
                b, _dd_sub(p2x[0], p2x[1], dx_dd[0], dx_dd[1]), _dd_sub(p2y[0], p2y[1], dy_dd[0], dy_dd[1])
            ):
                return True
    return False


def _sector_dist_sector(a: Sector2D, b: Sector2D) -> float:
    if _sector_intersects_sector(a, b):
        return 0.0
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    ar, br = a[2], b[2]
    best = min(
        _sector_dist_rel_segment(b, -dx, -dy, -dx + ar * a[3], -dy + ar * a[4]),
        _sector_dist_rel_segment(b, -dx, -dy, -dx + ar * a[5], -dy + ar * a[6]),
        _sector_dist_rel_segment(a, dx, dy, dx + br * b[3], dy + br * b[4]),
        _sector_dist_rel_segment(a, dx, dy, dx + br * b[5], dy + br * b[6]),
    )
    if _sector_in_cone(a, dx, dy) and _sector_in_cone(b, -dx, -dy):
        d_arc = max(0.0, math.hypot(dx, dy) - (ar + br))
        if d_arc < best:
            best = d_arc
    return best


class ExactCorridorPy:
    """Local-origin exact Euclidean corridor (segment OBBs + outer circular join sectors)."""

    __slots__ = (
        "ox",
        "oy",
        "seg_obbs",
        "join_sectors",
        "loc_minx",
        "loc_miny",
        "loc_maxx",
        "loc_maxy",
        "minx",
        "miny",
        "maxx",
        "maxy",
    )

    def __init__(
        self,
        ox: float,
        oy: float,
        pts_rel: Sequence[Tuple[float, float]],
        hw: float,
        square_caps: bool = False,
    ) -> None:
        self.ox = ox
        self.oy = oy
        self.seg_obbs: List[OBB2D] = []
        self.join_sectors: List[Sector2D] = []
        loc_minx = loc_miny = _INF
        loc_maxx = loc_maxy = -_INF

        m = len(pts_rel)
        if m >= 2 and hw >= 0.0:
            first_seg = -1
            last_seg = -1
            valid_count = 0
            for i in range(m - 1):
                dx = pts_rel[i + 1][0] - pts_rel[i][0]
                dy = pts_rel[i + 1][1] - pts_rel[i][1]
                if dx * dx + dy * dy > 0.0:
                    if first_seg < 0:
                        first_seg = i
                    last_seg = i
                    valid_count += 1

            if first_seg < 0:
                if square_caps and hw > 0.0:
                    sq = _make_obb(pts_rel[0][0], pts_rel[0][1], hw, hw, 1.0, 0.0)
                    self.seg_obbs.append(sq)
                    loc_minx, loc_miny, loc_maxx, loc_maxy = sq[6], sq[7], sq[8], sq[9]
            else:
                is_closed = (
                    valid_count >= 3
                    and pts_rel[first_seg][0] == pts_rel[last_seg + 1][0]
                    and pts_rel[first_seg][1] == pts_rel[last_seg + 1][1]
                )
                has_prev = False
                prev_ux = prev_uy = 0.0
                first_ux = first_uy = 0.0
                for i in range(first_seg, last_seg + 1):
                    ax, ay = pts_rel[i]
                    bx, by = pts_rel[i + 1]
                    dx = bx - ax
                    dy = by - ay
                    len2 = dx * dx + dy * dy
                    if len2 <= 0.0:
                        continue
                    seg_len = math.sqrt(len2)
                    inv_l = 1.0 / seg_len
                    ux = dx * inv_l
                    uy = dy * inv_l
                    ext_lo = hw if (square_caps and not is_closed and i == first_seg) else 0.0
                    ext_hi = hw if (square_caps and not is_closed and i == last_seg) else 0.0
                    cx = ax + 0.5 * (dx + (ext_hi - ext_lo) * ux)
                    cy = ay + 0.5 * (dy + (ext_hi - ext_lo) * uy)
                    hx = 0.5 * (seg_len + ext_lo + ext_hi)
                    obb = _make_obb(cx, cy, hx, hw, ux, uy)
                    self.seg_obbs.append(obb)
                    if obb[6] < loc_minx:
                        loc_minx = obb[6]
                    if obb[7] < loc_miny:
                        loc_miny = obb[7]
                    if obb[8] > loc_maxx:
                        loc_maxx = obb[8]
                    if obb[9] > loc_maxy:
                        loc_maxy = obb[9]
                    if has_prev:
                        sec = _make_join_sector(ax, ay, hw, prev_ux, prev_uy, ux, uy)
                        if sec is not None:
                            self.join_sectors.append(sec)
                            if sec[7] < loc_minx:
                                loc_minx = sec[7]
                            if sec[8] < loc_miny:
                                loc_miny = sec[8]
                            if sec[9] > loc_maxx:
                                loc_maxx = sec[9]
                            if sec[10] > loc_maxy:
                                loc_maxy = sec[10]
                    else:
                        first_ux, first_uy = ux, uy
                        has_prev = True
                    prev_ux, prev_uy = ux, uy
                if is_closed and has_prev:
                    sec = _make_join_sector(
                        pts_rel[first_seg][0], pts_rel[first_seg][1], hw, prev_ux, prev_uy, first_ux, first_uy
                    )
                    if sec is not None:
                        self.join_sectors.append(sec)
                        if sec[7] < loc_minx:
                            loc_minx = sec[7]
                        if sec[8] < loc_miny:
                            loc_miny = sec[8]
                        if sec[9] > loc_maxx:
                            loc_maxx = sec[9]
                        if sec[10] > loc_maxy:
                            loc_maxy = sec[10]

        self.loc_minx = loc_minx
        self.loc_miny = loc_miny
        self.loc_maxx = loc_maxx
        self.loc_maxy = loc_maxy
        if loc_minx <= loc_maxx:
            px = _utm_aabb_pad(ox, ox + loc_maxx)
            py = _utm_aabb_pad(oy, oy + loc_maxy)
            self.minx = loc_minx + ox - px
            self.miny = loc_miny + oy - py
            self.maxx = loc_maxx + ox + px
            self.maxy = loc_maxy + oy + py
        else:
            self.minx = self.miny = _INF
            self.maxx = self.maxy = -_INF


def _interp_xy_rel(
    prog: Sequence[float], xy: np.ndarray, p: float, ox: float, oy: float
) -> Tuple[float, float]:
    n = len(prog)
    hi = bisect.bisect_left(prog, p)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    dp = prog[hi] - prog[lo]
    ax = float(xy[lo, 0]) - ox
    ay = float(xy[lo, 1]) - oy
    if dp == 0.0:
        return (ax, ay)
    t = (p - prog[lo]) / dp
    bx = float(xy[hi, 0]) - ox
    by = float(xy[hi, 1]) - oy
    return (ax + t * (bx - ax), ay + t * (by - ay))


def build_corridor_from_pts_py(pts_xy: np.ndarray, half_w: float, square_caps: bool = False) -> ExactCorridorPy:
    m = int(pts_xy.shape[0])
    if m < 2:
        return ExactCorridorPy(0.0, 0.0, (), half_w, square_caps)
    ox = float(pts_xy[0, 0])
    oy = float(pts_xy[0, 1])
    pts_rel = [(float(pts_xy[i, 0]) - ox, float(pts_xy[i, 1]) - oy) for i in range(m)]
    return ExactCorridorPy(ox, oy, pts_rel, half_w, square_caps)


def build_corridor_from_path_tail_py(
    prog_list: Sequence[float], xy_arr: np.ndarray, progress: float, half_w: float
) -> ExactCorridorPy:
    n = len(prog_list)
    if n < 2:
        return ExactCorridorPy(0.0, 0.0, (), half_w, False)
    ox = float(xy_arr[0, 0])
    oy = float(xy_arr[0, 1])
    trim_idx = bisect.bisect_right(prog_list, progress)
    if trim_idx < n:
        sx, sy = _interp_xy_rel(prog_list, xy_arr, progress, ox, oy)
        pts_rel = [(sx, sy)]
        pts_rel.extend((float(xy_arr[i, 0]) - ox, float(xy_arr[i, 1]) - oy) for i in range(trim_idx, n))
    else:
        pts_rel = [
            (float(xy_arr[n - 2, 0]) - ox, float(xy_arr[n - 2, 1]) - oy),
            (float(xy_arr[n - 1, 0]) - ox, float(xy_arr[n - 1, 1]) - oy),
        ]
    return ExactCorridorPy(ox, oy, pts_rel, half_w, False)


def build_corridor_from_path_range_py(
    prog_list: Sequence[float], xy_arr: np.ndarray, start_p: float, end_p: float, half_w: float, square_caps: bool = True
) -> ExactCorridorPy:
    n = len(prog_list)
    if n < 2:
        return ExactCorridorPy(0.0, 0.0, (), half_w, square_caps)
    ox = float(xy_arr[0, 0])
    oy = float(xy_arr[0, 1])
    trim_front = bisect.bisect_right(prog_list, start_p)
    if trim_front >= n:
        pts_rel = [
            (float(xy_arr[n - 2, 0]) - ox, float(xy_arr[n - 2, 1]) - oy),
            (float(xy_arr[n - 1, 0]) - ox, float(xy_arr[n - 1, 1]) - oy),
        ]
        return ExactCorridorPy(ox, oy, pts_rel, half_w, square_caps)
    trim_end = bisect.bisect_left(prog_list, end_p) - 1
    if trim_end < 0:
        pts_rel = [
            (float(xy_arr[0, 0]) - ox, float(xy_arr[0, 1]) - oy),
            (float(xy_arr[1, 0]) - ox, float(xy_arr[1, 1]) - oy),
        ]
        return ExactCorridorPy(ox, oy, pts_rel, half_w, square_caps)
    sx, sy = _interp_xy_rel(prog_list, xy_arr, start_p, ox, oy)
    ex, ey = _interp_xy_rel(prog_list, xy_arr, end_p, ox, oy)
    pts_rel = [(sx, sy)]
    if trim_end + 1 > trim_front:
        pts_rel.extend((float(xy_arr[i, 0]) - ox, float(xy_arr[i, 1]) - oy) for i in range(trim_front, trim_end + 1))
    pts_rel.append((ex, ey))
    return ExactCorridorPy(ox, oy, pts_rel, half_w, square_caps)


def _corridor_intersects_obb_local(c: ExactCorridorPy, obb: OBB2D) -> bool:
    if obb[8] < c.loc_minx or obb[6] > c.loc_maxx or obb[9] < c.loc_miny or obb[7] > c.loc_maxy:
        return False
    for s in c.seg_obbs:
        if _obb_intersects_obb(s, obb):
            return True
    for sc in c.join_sectors:
        if _obb_intersects_sector(obb, sc):
            return True
    return False


def _corridor_intersects_obb(c: ExactCorridorPy, obb_global: OBB2D) -> bool:
    if obb_global[8] < c.minx or obb_global[6] > c.maxx or obb_global[9] < c.miny or obb_global[7] > c.maxy:
        return False
    return _corridor_intersects_obb_local(c, _shift_obb(obb_global, -c.ox, -c.oy))


def _corridor_dist_obb_local(c: ExactCorridorPy, obb: OBB2D, best_ub: float) -> float:
    if _aabb_dist(c.loc_minx, c.loc_miny, c.loc_maxx, c.loc_maxy, obb[6], obb[7], obb[8], obb[9]) >= best_ub:
        return best_ub
    best = best_ub
    for s in c.seg_obbs:
        if _aabb_dist(s[6], s[7], s[8], s[9], obb[6], obb[7], obb[8], obb[9]) >= best:
            continue
        d = _obb_dist_obb(s, obb)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    for sc in c.join_sectors:
        if _aabb_dist(sc[7], sc[8], sc[9], sc[10], obb[6], obb[7], obb[8], obb[9]) >= best:
            continue
        d = _obb_dist_sector(obb, sc)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


def _corridor_dist_obb(c: ExactCorridorPy, obb_global: OBB2D, best_ub: float) -> float:
    if _aabb_dist(c.minx, c.miny, c.maxx, c.maxy, obb_global[6], obb_global[7], obb_global[8], obb_global[9]) >= best_ub:
        return best_ub
    return _corridor_dist_obb_local(c, _shift_obb(obb_global, -c.ox, -c.oy), best_ub)


def _corridor_intersects_corridor(a: ExactCorridorPy, b: ExactCorridorPy) -> bool:
    if a.maxx < b.minx or a.minx > b.maxx or a.maxy < b.miny or a.miny > b.maxy:
        return False
    dx = a.ox - b.ox
    dy = a.oy - b.oy
    for sa in a.seg_obbs:
        if _corridor_intersects_obb_local(b, _shift_obb(sa, dx, dy)):
            return True
    for da_raw in a.join_sectors:
        da = _shift_sector(da_raw, dx, dy)
        if da[9] < b.loc_minx or da[7] > b.loc_maxx or da[10] < b.loc_miny or da[8] > b.loc_maxy:
            continue
        for sb in b.seg_obbs:
            if _obb_intersects_sector(sb, da):
                return True
        for db in b.join_sectors:
            if _sector_intersects_sector(da, db):
                return True
    return False


def _corridor_dist_corridor(a: ExactCorridorPy, b: ExactCorridorPy, best_ub: float) -> float:
    if _aabb_dist(a.minx, a.miny, a.maxx, a.maxy, b.minx, b.miny, b.maxx, b.maxy) >= best_ub:
        return best_ub
    dx = a.ox - b.ox
    dy = a.oy - b.oy
    best = best_ub
    for sa_raw in a.seg_obbs:
        sa = _shift_obb(sa_raw, dx, dy)
        if _aabb_dist(sa[6], sa[7], sa[8], sa[9], b.loc_minx, b.loc_miny, b.loc_maxx, b.loc_maxy) >= best:
            continue
        best = _corridor_dist_obb_local(b, sa, best)
        if best == 0.0:
            return 0.0
    for da_raw in a.join_sectors:
        da = _shift_sector(da_raw, dx, dy)
        if _aabb_dist(da[7], da[8], da[9], da[10], b.loc_minx, b.loc_miny, b.loc_maxx, b.loc_maxy) >= best:
            continue
        for sb in b.seg_obbs:
            d = _obb_dist_sector(sb, da)
            if d < best:
                best = d
                if best == 0.0:
                    return 0.0
        for db in b.join_sectors:
            d = _sector_dist_sector(da, db)
            if d < best:
                best = d
                if best == 0.0:
                    return 0.0
    return best


class ExactGeomSetPy:
    """Extracted exact vertices/rings from an arbitrary Shapely geometry (Point/LineString/Polygon/Multi)."""

    __slots__ = ("polygons", "linestrings", "points", "minx", "miny", "maxx", "maxy")

    def __init__(self, geom: Any) -> None:
        self.polygons: List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]] = []
        self.linestrings: List[List[Tuple[float, float]]] = []
        self.points: List[Tuple[float, float]] = []
        self.minx = self.miny = _INF
        self.maxx = self.maxy = -_INF
        if geom is not None and not geom.is_empty:
            self._extract(geom)

    def _expand(self, x: float, y: float) -> None:
        if x < self.minx:
            self.minx = x
        if y < self.miny:
            self.miny = y
        if x > self.maxx:
            self.maxx = x
        if y > self.maxy:
            self.maxy = y

    def _extract(self, g: Any) -> None:
        gtype = g.geom_type
        if gtype == "Point":
            x, y = float(g.x), float(g.y)
            self.points.append((x, y))
            self._expand(x, y)
        elif gtype in ("LineString", "LinearRing"):
            coords = [(float(c[0]), float(c[1])) for c in g.coords]
            if coords:
                for x, y in coords:
                    self._expand(x, y)
                self.linestrings.append(coords)
        elif gtype == "Polygon":
            ext = [(float(c[0]), float(c[1])) for c in g.exterior.coords]
            if len(ext) >= 3:
                for x, y in ext:
                    self._expand(x, y)
                holes = [
                    [(float(c[0]), float(c[1])) for c in ir.coords]
                    for ir in g.interiors
                    if len(ir.coords) >= 3
                ]
                self.polygons.append((ext, holes))
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                self._extract(sub)


def _next_ub(best_d: float) -> float:
    return math.nextafter(best_d, math.inf) if math.isfinite(best_d) else best_d


def _orient2d_sign_exact(xi: float, yi: float, xj: float, yj: float, px: float, py: float) -> int:
    """Exact sign of (xj - xi)*(py - yi) - (yj - yi)*(px - xi) via float64 filter + 106-bit DD."""
    dx = xj - xi
    dy = yj - yi
    apx = px - xi
    apy = py - yi
    a = dx * apy
    b = dy * apx
    diff = a - b
    err_bound = 1e-12 * (abs(a) + abs(b))
    if diff > err_bound:
        return 1
    if diff < -err_bound:
        return -1
    from nuplan._fast.exact_math import _dd_mul, _dd_sub, _dd_two_sum

    ddx = _dd_two_sum(xj, -xi)
    ddy = _dd_two_sum(yj, -yi)
    dapx = _dd_two_sum(px, -xi)
    dapy = _dd_two_sum(py, -yi)
    p1 = _dd_mul(ddx[0], ddx[1], dapy[0], dapy[1])
    p2 = _dd_mul(ddy[0], ddy[1], dapx[0], dapx[1])
    rh, rl = _dd_sub(p1[0], p1[1], p2[0], p2[1])
    if rh > 0.0:
        return 1
    if rh < 0.0:
        return -1
    if rl > 0.0:
        return 1
    if rl < 0.0:
        return -1
    return 0


def _point_on_segment_exact(px: float, py: float, xj: float, yj: float, xi: float, yi: float) -> bool:
    if px < (xi if xi < xj else xj) or px > (xj if xj > xi else xi):
        return False
    if py < (yi if yi < yj else yj) or py > (yj if yj > yi else yi):
        return False
    return _orient2d_sign_exact(xi, yi, xj, yj, px, py) == 0


def _point_in_ring_shifted(
    px: float, py: float, ring: Sequence[Tuple[float, float]], ox: float, oy: float, boundary_included: bool
) -> bool:
    n = len(ring)
    if n < 3:
        return False
    inside = False
    xj = ring[-1][0] - ox
    yj = ring[-1][1] - oy
    for xi_raw, yi_raw in ring:
        xi = xi_raw - ox
        yi = yi_raw - oy
        if _point_on_segment_exact(px, py, xj, yj, xi, yi):
            return boundary_included
        if (yi > py) != (yj > py):
            sgn = _orient2d_sign_exact(xi, yi, xj, yj, px, py)
            if (sgn > 0) if (yj > yi) else (sgn < 0):
                inside = not inside
        xj, yj = xi, yi
    return inside


def _point_in_polygon_shifted(
    px: float, py: float, ext: Sequence[Tuple[float, float]], holes: Sequence[Sequence[Tuple[float, float]]],
    ox: float, oy: float,
) -> bool:
    if not _point_in_ring_shifted(px, py, ext, ox, oy, True):
        return False
    for h in holes:
        if _point_in_ring_shifted(px, py, h, ox, oy, False):
            return False
    return True


def _geomset_dist_obb_shifted(
    gs: ExactGeomSetPy, obb_loc: OBB2D, ox: float, oy: float, best_ub: float
) -> float:
    best = best_ub
    for px, py in gs.points:
        d = _obb_dist_point(obb_loc, px - ox, py - oy)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    for ls in gs.linestrings:
        n = len(ls)
        if n == 1:
            d = _obb_dist_point(obb_loc, ls[0][0] - ox, ls[0][1] - oy)
            if d < best:
                best = d
        else:
            for i in range(n - 1):
                d = _obb_dist_segment(obb_loc, ls[i][0] - ox, ls[i][1] - oy, ls[i + 1][0] - ox, ls[i + 1][1] - oy)
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0
        if best == 0.0:
            return 0.0
    for ext, holes in gs.polygons:
        if _point_in_polygon_shifted(obb_loc[0], obb_loc[1], ext, holes, ox, oy):
            return 0.0
        for ring in (ext, *holes):
            n = len(ring)
            for i in range(n):
                j = (i + 1) % n
                d = _obb_dist_segment(obb_loc, ring[i][0] - ox, ring[i][1] - oy, ring[j][0] - ox, ring[j][1] - oy)
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0
    return best


def _geomset_dist_sector_shifted(
    gs: ExactGeomSetPy, sc_loc: Sector2D, ox: float, oy: float, best_ub: float
) -> float:
    if _aabb_dist(gs.minx - ox, gs.miny - oy, gs.maxx - ox, gs.maxy - oy, sc_loc[7], sc_loc[8], sc_loc[9], sc_loc[10]) >= best_ub:
        return best_ub
    best = best_ub
    for px, py in gs.points:
        d = _sector_dist_point(sc_loc, px - ox, py - oy)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    for ls in gs.linestrings:
        n = len(ls)
        if n == 1:
            d = _sector_dist_point(sc_loc, ls[0][0] - ox, ls[0][1] - oy)
            if d < best:
                best = d
        else:
            for i in range(n - 1):
                d = _sector_dist_segment(sc_loc, ls[i][0] - ox, ls[i][1] - oy, ls[i + 1][0] - ox, ls[i + 1][1] - oy)
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0
        if best == 0.0:
            return 0.0
    for ext, holes in gs.polygons:
        if _point_in_polygon_shifted(sc_loc[0], sc_loc[1], ext, holes, ox, oy):
            return 0.0
        for ring in (ext, *holes):
            n = len(ring)
            for i in range(n):
                j = (i + 1) % n
                d = _sector_dist_segment(sc_loc, ring[i][0] - ox, ring[i][1] - oy, ring[j][0] - ox, ring[j][1] - oy)
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0
    return best


def _geomset_intersects_corridor(gs: ExactGeomSetPy, c: ExactCorridorPy) -> bool:
    if gs.maxx < c.minx or gs.minx > c.maxx or gs.maxy < c.miny or gs.miny > c.maxy:
        return False
    ox, oy = c.ox, c.oy
    gminx, gminy = gs.minx - ox, gs.miny - oy
    gmaxx, gmaxy = gs.maxx - ox, gs.maxy - oy
    for s in c.seg_obbs:
        if gmaxx < s[6] or gminx > s[8] or gmaxy < s[7] or gminy > s[9]:
            continue
        if _geomset_dist_obb_shifted(gs, s, ox, oy, 1.0) == 0.0:
            return True
    for sc in c.join_sectors:
        if gmaxx < sc[7] or gminx > sc[9] or gmaxy < sc[8] or gminy > sc[10]:
            continue
        if _geomset_dist_sector_shifted(gs, sc, ox, oy, 1.0) == 0.0:
            return True
    return False


def _geomset_dist_corridor(gs: ExactGeomSetPy, c: ExactCorridorPy, best_ub: float) -> float:
    if _aabb_dist(gs.minx, gs.miny, gs.maxx, gs.maxy, c.minx, c.miny, c.maxx, c.maxy) >= best_ub:
        return best_ub
    ox, oy = c.ox, c.oy
    gminx, gminy = gs.minx - ox, gs.miny - oy
    gmaxx, gmaxy = gs.maxx - ox, gs.maxy - oy
    best = best_ub
    for s in c.seg_obbs:
        if _aabb_dist(gminx, gminy, gmaxx, gmaxy, s[6], s[7], s[8], s[9]) >= best:
            continue
        best = _geomset_dist_obb_shifted(gs, s, ox, oy, best)
        if best == 0.0:
            return 0.0
    for sc in c.join_sectors:
        if _aabb_dist(gminx, gminy, gmaxx, gmaxy, sc[7], sc[8], sc[9], sc[10]) >= best:
            continue
        best = _geomset_dist_sector_shifted(gs, sc, ox, oy, best)
        if best == 0.0:
            return 0.0
    return best


def _geomset_dist_geomset(a: ExactGeomSetPy, b: ExactGeomSetPy) -> float:
    if a.maxx == -_INF or b.maxx == -_INF:
        return _INF
    ox, oy = a.minx, a.miny
    a_segs: List[Tuple[float, float, float, float]] = []
    b_segs: List[Tuple[float, float, float, float]] = []
    a_pts = [(x - ox, y - oy) for x, y in a.points]
    b_pts = [(x - ox, y - oy) for x, y in b.points]
    for ls in a.linestrings:
        if len(ls) == 1:
            a_pts.append((ls[0][0] - ox, ls[0][1] - oy))
        else:
            for i in range(len(ls) - 1):
                a_segs.append((ls[i][0] - ox, ls[i][1] - oy, ls[i + 1][0] - ox, ls[i + 1][1] - oy))
    for ls in b.linestrings:
        if len(ls) == 1:
            b_pts.append((ls[0][0] - ox, ls[0][1] - oy))
        else:
            for i in range(len(ls) - 1):
                b_segs.append((ls[i][0] - ox, ls[i][1] - oy, ls[i + 1][0] - ox, ls[i + 1][1] - oy))
    for ext, holes in a.polygons:
        for ring in (ext, *holes):
            n = len(ring)
            for i in range(n):
                j = (i + 1) % n
                a_segs.append((ring[i][0] - ox, ring[i][1] - oy, ring[j][0] - ox, ring[j][1] - oy))
    for ext, holes in b.polygons:
        for ring in (ext, *holes):
            n = len(ring)
            for i in range(n):
                j = (i + 1) % n
                b_segs.append((ring[i][0] - ox, ring[i][1] - oy, ring[j][0] - ox, ring[j][1] - oy))

    for ext, holes in b.polygons:
        for px, py in a_pts:
            if _point_in_polygon_shifted(px, py, ext, holes, ox, oy):
                return 0.0
        for s0x, s0y, _, _ in a_segs:
            if _point_in_polygon_shifted(s0x, s0y, ext, holes, ox, oy):
                return 0.0
    for ext, holes in a.polygons:
        for px, py in b_pts:
            if _point_in_polygon_shifted(px, py, ext, holes, ox, oy):
                return 0.0
        for s0x, s0y, _, _ in b_segs:
            if _point_in_polygon_shifted(s0x, s0y, ext, holes, ox, oy):
                return 0.0

    best2 = _INF
    for ax, ay in a_pts:
        for bx, by in b_pts:
            d2 = (ax - bx) ** 2 + (ay - by) ** 2
            if d2 < best2:
                best2 = d2
        for s0x, s0y, s1x, s1y in b_segs:
            d2 = _pt_seg_dist2(ax, ay, s0x, s0y, s1x, s1y)
            if d2 < best2:
                best2 = d2
    for bx, by in b_pts:
        for s0x, s0y, s1x, s1y in a_segs:
            d2 = _pt_seg_dist2(bx, by, s0x, s0y, s1x, s1y)
            if d2 < best2:
                best2 = d2
    for a0x, a0y, a1x, a1y in a_segs:
        for b0x, b0y, b1x, b1y in b_segs:
            d2 = _seg_seg_dist2(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y)
            if d2 < best2:
                best2 = d2
                if best2 == 0.0:
                    return 0.0
    return math.sqrt(best2)


def _resolve_slot_corridor_py(fidx: Any, slot: int) -> Optional[ExactCorridorPy]:
    pts = fidx.polylines[slot]
    if pts is None:
        spec = fidx.lazy_spec[slot]
        if spec is not None and len(spec) >= 2:
            tag = spec[0]
            if tag == "exact_path_range" and len(spec) >= 10:
                corr_holder = spec[9]
                corr = corr_holder[0]
                if corr is None:
                    prog_arr, xy_arr, sp, ep, hw_s = spec[1], spec[2], spec[3], spec[4], abs(float(spec[5]))
                    prog_list = spec[8] if spec[8] is not None else prog_arr.tolist()
                    corr = build_corridor_from_path_range_py(prog_list, xy_arr, float(sp), float(ep), hw_s, False)
                    corr_holder[0] = corr
                return corr if corr.seg_obbs else None
            if tag == "exact_corridor_rel" and len(spec) >= 9:
                corr_holder = spec[8]
                corr = corr_holder[0]
                if corr is None:
                    ox, oy, pts_rel, hw_s, sq = float(spec[1]), float(spec[2]), spec[3], abs(float(spec[4])), bool(spec[5])
                    m = int(pts_rel.shape[0])
                    pts_rel_list = [(float(pts_rel[i, 0]), float(pts_rel[i, 1])) for i in range(m)]
                    corr = ExactCorridorPy(ox, oy, pts_rel_list, hw_s, sq)
                    corr_holder[0] = corr
                return corr if corr.seg_obbs else None
            if tag == "idm_agent":
                ag = spec[1]
                path = getattr(ag, "_path", None)
                if path is not None and getattr(path, "_fast_enabled", False):
                    p = float(ag._state.progress)
                    v = float(ag._state.velocity)
                    hl = abs(float(ag._fast_half_l))
                    lo = float(ag._fast_path_start)
                    hi = float(ag._fast_path_end)
                    p0 = p - hl
                    p1 = p + hl + v * float(ag._policy._headway_time)
                    sp = lo if not (p0 > lo) else (hi if p0 > hi else p0)
                    ep = lo if not (p1 > lo) else (hi if p1 > hi else p1)
                    hw_s = abs(float(fidx.entry_hw[slot]))
                    corr = build_corridor_from_path_range_py(path._progress_list, path._xy_arr, sp, ep, hw_s, False)
                    return corr if corr.seg_obbs else None
                pts, _, _, _ = ag._fast_get_projected_footprint_spec()
    if pts is None or int(pts.shape[0]) < 2:
        return None
    hw = abs(float(fidx.entry_hw[slot]))
    cache: Dict[int, Tuple[bytes, float, ExactCorridorPy]] = getattr(fidx, "_py_corr_cache", None)  # type: ignore[assignment]
    if cache is None:
        cache = {}
        fidx._py_corr_cache = cache
    key_bytes = np.ascontiguousarray(pts, dtype=np.float64).tobytes()
    entry = cache.get(slot)
    if entry is not None and entry[0] == key_bytes and entry[1] == hw:
        return entry[2]
    corr = build_corridor_from_pts_py(pts, hw, False)
    if not corr.seg_obbs:
        return None
    cache[slot] = (key_bytes, hw, corr)
    return corr


def _slot_obb(fidx: Any, slot: int) -> OBB2D:
    return _make_obb(
        float(fidx.cx[slot]),
        float(fidx.cy[slot]),
        float(fidx.hx[slot]),
        float(fidx.hy[slot]),
        float(fidx.ux[slot]),
        float(fidx.uy[slot]),
    )


def corridor_query_nearest_exact_py(
    fidx: Any, self_slot: int, q_corr: ExactCorridorPy
) -> Optional[Tuple[str, Any, float]]:
    """Pure-Python exact Euclidean flat-cap corridor nearest query (deterministic lexicographic tie-breaking)."""
    n = len(fidx.ids)
    if n <= 1 or not q_corr.seg_obbs:
        return None
    bounds = fidx.bounds
    qa_minx, qa_miny, qa_maxx, qa_maxy = q_corr.minx, q_corr.miny, q_corr.maxx, q_corr.maxy
    sx0_r, sy0_r, sx1_r, sy1_r = (
        float(bounds[self_slot, 0]),
        float(bounds[self_slot, 1]),
        float(bounds[self_slot, 2]),
        float(bounds[self_slot, 3]),
    )
    s_px = _utm_aabb_pad(sx0_r, sx1_r)
    s_py = _utm_aabb_pad(sy0_r, sy1_r)
    sx0, sy0, sx1, sy1 = sx0_r - s_px, sy0_r - s_py, sx1_r + s_px, sy1_r + s_py

    cands: List[Tuple[float, int]] = []
    for i in range(n):
        if i == self_slot:
            continue
        eb0, eb1, eb2, eb3 = float(bounds[i, 0]), float(bounds[i, 1]), float(bounds[i, 2]), float(bounds[i, 3])
        if eb2 < qa_minx or eb0 > qa_maxx or eb3 < qa_miny or eb1 > qa_maxy:
            continue
        cands.append((_aabb_dist(sx0, sy0, sx1, sy1, eb0, eb1, eb2, eb3), i))
    if not cands:
        return None

    cands.sort(key=lambda item: item[0])
    kinds = fidx.kinds
    ids = fidx.ids
    geoms = fidx.geoms

    self_kind = int(kinds[self_slot])
    self_obb: Optional[OBB2D] = None
    self_corr: Optional[ExactCorridorPy] = None
    self_gs: Optional[ExactGeomSetPy] = None
    if self_kind in (0, 1):
        self_obb = _slot_obb(fidx, self_slot)
        if self_kind == 1:
            self_corr = _resolve_slot_corridor_py(fidx, self_slot)
    else:
        sg = geoms[self_slot]
        if sg is None:
            sg = fidx.materialize_slot(self_slot)
        self_gs = ExactGeomSetPy(sg)

    best_d = _INF
    best_gid: Optional[str] = None
    for d_lb, idx in cands:
        if d_lb > best_d:
            break
        kind = int(kinds[idx])
        d = _INF
        if kind == 0:
            cobb = _slot_obb(fidx, idx)
            if self_kind == 0 and self_corr is None and self_obb is not None:
                d = _obb_dist_obb(self_obb, cobb)
                if d > best_d:
                    continue
                if not _corridor_intersects_obb(q_corr, cobb):
                    continue
            else:
                if not _corridor_intersects_obb(q_corr, cobb):
                    continue
                if self_obb is not None:
                    d = _obb_dist_obb(self_obb, cobb)
                    if d > 0.0 and self_corr is not None:
                        d = _corridor_dist_obb(self_corr, cobb, d)
                elif self_gs is not None:
                    d = _geomset_dist_obb_shifted(self_gs, cobb, 0.0, 0.0, _next_ub(best_d))
        elif kind == 1:
            cobb = _slot_obb(fidx, idx)
            cand_corr = _resolve_slot_corridor_py(fidx, idx)
            hits = _corridor_intersects_obb(q_corr, cobb) or (
                cand_corr is not None and _corridor_intersects_corridor(q_corr, cand_corr)
            )
            if not hits:
                continue
            if self_obb is not None:
                d = _obb_dist_obb(self_obb, cobb)
                if d > 0.0 and cand_corr is not None:
                    d = _corridor_dist_obb(cand_corr, self_obb, d)
                if d > 0.0 and self_corr is not None:
                    d = _corridor_dist_obb(self_corr, cobb, d)
                    if d > 0.0 and cand_corr is not None:
                        d = _corridor_dist_corridor(self_corr, cand_corr, d)
            elif self_gs is not None:
                d = _geomset_dist_obb_shifted(self_gs, cobb, 0.0, 0.0, _next_ub(best_d))
                if d > 0.0 and cand_corr is not None:
                    d = _geomset_dist_corridor(self_gs, cand_corr, d)
        else:
            cg = geoms[idx]
            if cg is None:
                cg = fidx.materialize_slot(idx)
            cand_gs = ExactGeomSetPy(cg)
            if not _geomset_intersects_corridor(cand_gs, q_corr):
                continue
            if self_obb is not None:
                d = _geomset_dist_obb_shifted(cand_gs, self_obb, 0.0, 0.0, _next_ub(best_d))
                if d > 0.0 and self_corr is not None:
                    d = _geomset_dist_corridor(cand_gs, self_corr, d)
            elif self_gs is not None:
                d = _geomset_dist_geomset(self_gs, cand_gs)

        gid = ids[idx]
        if d < best_d or (d == best_d and (best_gid is None or gid < best_gid)):
            best_d = d
            best_gid = gid

    if best_gid is None:
        return None
    return (best_gid, None, float(best_d))


def planner_corridor_query_nearest_exact_py(
    fidx: Any, q_corr: ExactCorridorPy, ego_box: Any, ego_token: Optional[str] = None
) -> Optional[Tuple[str, Any, float]]:
    """Pure-Python exact Euclidean square-cap + ego-box planner corridor query."""
    n = len(fidx.ids)
    if n <= 0:
        return None
    ec = ego_box._center
    eh = float(ec.heading)
    ego_obb = _make_obb(
        float(ec.x), float(ec.y), 0.5 * float(ego_box._length), 0.5 * float(ego_box._width), math.cos(eh), math.sin(eh)
    )
    e_px = _utm_aabb_pad(ego_obb[6], ego_obb[8])
    e_py = _utm_aabb_pad(ego_obb[7], ego_obb[9])
    ex0, ey0, ex1, ey1 = ego_obb[6] - e_px, ego_obb[7] - e_py, ego_obb[8] + e_px, ego_obb[9] + e_py
    q_minx = min(q_corr.minx, ex0)
    q_miny = min(q_corr.miny, ey0)
    q_maxx = max(q_corr.maxx, ex1)
    q_maxy = max(q_corr.maxy, ey1)

    bounds = fidx.bounds
    ids = fidx.ids
    cands: List[Tuple[float, int]] = []
    for i in range(n):
        if ego_token is not None and ids[i] == ego_token:
            continue
        eb0, eb1, eb2, eb3 = float(bounds[i, 0]), float(bounds[i, 1]), float(bounds[i, 2]), float(bounds[i, 3])
        if eb2 < q_minx or eb0 > q_maxx or eb3 < q_miny or eb1 > q_maxy:
            continue
        cands.append((_aabb_dist(ex0, ey0, ex1, ey1, eb0, eb1, eb2, eb3), i))
    if not cands:
        return None

    cands.sort(key=lambda item: item[0])
    kinds = fidx.kinds
    geoms = fidx.geoms

    best_d = _INF
    best_gid: Optional[str] = None
    for d_lb, idx in cands:
        if d_lb > best_d:
            break
        kind = int(kinds[idx])
        if kind == 0:
            cobb = _slot_obb(fidx, idx)
            d = _obb_dist_obb(ego_obb, cobb)
            if d > best_d:
                continue
            if d > 0.0 and not _corridor_intersects_obb(q_corr, cobb):
                continue
        elif kind == 1:
            cobb = _slot_obb(fidx, idx)
            cand_corr = _resolve_slot_corridor_py(fidx, idx)
            d = _obb_dist_obb(ego_obb, cobb)
            if d > 0.0 and cand_corr is not None:
                d = _corridor_dist_obb(cand_corr, ego_obb, d)
            if d > best_d:
                continue
            if d > 0.0 and not (
                _corridor_intersects_obb(q_corr, cobb)
                or (cand_corr is not None and _corridor_intersects_corridor(q_corr, cand_corr))
            ):
                continue
        else:
            cg = geoms[idx]
            if cg is None:
                cg = fidx.materialize_slot(idx)
            cand_gs = ExactGeomSetPy(cg)
            d = _geomset_dist_obb_shifted(cand_gs, ego_obb, 0.0, 0.0, _next_ub(best_d))
            if d > best_d:
                continue
            if d > 0.0 and not _geomset_intersects_corridor(cand_gs, q_corr):
                continue
        gid = ids[idx]
        if d < best_d or (d == best_d and (best_gid is None or gid < best_gid)):
            best_d = d
            best_gid = gid

    if best_gid is None:
        return None
    return (best_gid, None, float(best_d))
