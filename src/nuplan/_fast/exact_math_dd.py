"""106-bit DoubleDouble arithmetic, trig, angle reduction, and exact interpolation primitives."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import numpy.typing as npt

_TWO_PI = 2.0 * math.pi
_PI = math.pi
_EXACT_TWO_PI_0 = 6.28318530717958623e+00
_EXACT_TWO_PI_1 = 2.44929359829470641e-16
_EXACT_TWO_PI_2 = -5.98953961943667933e-33
_EXACT_TWO_PI_3 = 2.22490844172673060e-49
_EXACT_INV_TWO_PI = 1.0 / _EXACT_TWO_PI_0
_PI_DD = (_EXACT_TWO_PI_0 * 0.5, _EXACT_TWO_PI_1 * 0.5)
_NEG_PI_DD = (-_EXACT_TWO_PI_0 * 0.5, -_EXACT_TWO_PI_1 * 0.5)
# Exact 1216-bit integer floor(2^1216 / (2*pi)) for Payne-Hanek reduction up to DBL_MAX (~1.79e308)
_PH_BITS = 1216
_PH_INV_2PI_INT = int(
    "28be60db9391054a7f09d5f47d4d377036d8a5664f10e410"
    "7f9458eaf7aef1586dc91b8e909374b801924bba82746487"
    "3f877ac72c4a69cfba208d7d4baed1213a671c09ad17df90"
    "4e64758e60d4ce7d272117e2ef7e4a0ec7fe25fff7816603"
    "fbcbc462d6829b47db4d9fb3c9f2c26dd3d18fd9a797fa8b"
    "5d49eeb1faf97c5ecf41ce7de294a4ba9afed7ec47e35742"
    "1580cc11bf1edaea",
    16,
)
_PH_TWO_PI_120 = 8351785813007552717653752915327115495  # round(2*pi * 2^120)

_DD_HALF_PI = (1.5707963267948966, 6.123233995736766e-17)
_DD_INV_HALF_PI = 0.636619772367581343075535
_DD_SIN_C = (
    (-0.16666666666666666, -9.25185853854297e-18),
    (0.008333333333333333, 1.1564823173178714e-19),
    (-0.0001984126984126984, -1.7209558293420705e-22),
    (2.7557319223985893e-06, -1.858393274046472e-22),
    (-2.505210838544172e-08, 1.448814070935912e-24),
    (1.6059043836821613e-10, 1.2585294588752098e-26),
    (-7.647163731819816e-13, -7.03872877733453e-30),
    (2.8114572543455206e-15, 1.6508842730861433e-31),
    (-8.22063524662433e-18, -2.2141894119604265e-34),
    (1.9572941063391263e-20, -1.3643503830087908e-36),
    (-3.868170170630684e-23, 8.843177655482344e-40),
    (6.446950284384474e-26, -1.9330404233703465e-42),
    (-9.183689863795546e-29, -1.4303150396787322e-45),
    (1.1309962886447716e-31, 1.0498015412959506e-47),
)
_DD_COS_C = (
    (-0.5, 0.0),
    (0.041666666666666664, 2.3129646346357427e-18),
    (-0.001388888888888889, 5.300543954373577e-20),
    (2.48015873015873e-05, 2.1511947866775882e-23),
    (-2.755731922398589e-07, -2.3767714622250297e-23),
    (2.08767569878681e-09, -1.20734505911326e-25),
    (-1.1470745597729725e-11, -2.0655512752830745e-28),
    (4.779477332387385e-14, 4.399205485834081e-31),
    (-1.5619206968586225e-16, -1.1910679660273754e-32),
    (4.110317623312165e-19, 1.4412973378659527e-36),
    (-8.896791392450574e-22, 7.911402614872376e-38),
    (1.6117375710961184e-24, -3.6846573564509766e-41),
    (-2.4795962632247976e-27, 1.2953730964765229e-43),
    (3.279889237069838e-30, 1.5117542744029879e-46),
)


def _alloc_1d_f64(n: int) -> npt.NDArray[np.float64]:
    return np.empty(n, dtype=np.float64)


def _principal_value_exact_f64_dd(angle: float) -> Tuple[float, float]:
    """Exact 106-bit DoubleDouble reduction of a single finite float64 into ``[-pi_true, pi_true)``."""
    if not math.isfinite(angle):
        return (math.nan, 0.0)
    # Both -_PI and +_PI lie strictly inside (-pi_true, +pi_true) since _PI < pi_true by 1.2246e-16.
    if -_PI <= angle <= _PI:
        return (0.0 if angle == 0.0 else angle, 0.0)
    if abs(angle) >= 9007199254740992.0:  # 2^53: exact 1216-bit integer Payne-Hanek
        frac, exp = math.frexp(angle)
        m = int(math.ldexp(frac, 53))
        e = exp - 53
        prod = m * _PH_INV_2PI_INT
        b_shift = _PH_BITS - e
        frac_bits = prod & ((1 << b_shift) - 1)
        f120 = (frac_bits >> (b_shift - 120)) if b_shift >= 120 else (frac_bits << (120 - b_shift))
        if f120 >= (1 << 119):
            f120 -= 1 << 120
        val_scaled = f120 * _PH_TWO_PI_120  # scaled by 2^240
        rh = math.ldexp(val_scaled, -240)
        rem_int = val_scaled - int(math.ldexp(rh, 240))
        rl = math.ldexp(rem_int, -240)
    else:
        k = round(angle * _EXACT_INV_TWO_PI)
        p0h, p0l = _dd_two_prod(k, _EXACT_TWO_PI_0)
        p1h, p1l = _dd_two_prod(k, _EXACT_TWO_PI_1)
        p2h, p2l = _dd_two_prod(k, _EXACT_TWO_PI_2)
        # Full 106-bit DD accumulation across all 4 limbs (no 53-bit truncation when |k| <= 2^51).
        rh, rl = _dd_two_sum(angle, -p0h)
        rh, rl = _dd_sub(rh, rl, p0l, 0.0)
        rh, rl = _dd_sub(rh, rl, p1h, p1l)
        rh, rl = _dd_sub(rh, rl, p2h, p2l)
        rh, rl = _dd_sub(rh, rl, k * _EXACT_TWO_PI_3, 0.0)
    if _dd_ge((rh, rl), _PI_DD):
        rh, rl = _dd_sub(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    elif _dd_lt((rh, rl), _NEG_PI_DD):
        rh, rl = _dd_add(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    return rh, rl


def _principal_value_exact_dd(ah: float, al: float = 0.0) -> Tuple[float, float]:
    """Exact 106-bit DoubleDouble reduction of ``(ah + al)`` into ``[-pi_true, pi_true)`` for all finite pairs."""
    if not math.isfinite(ah) or not math.isfinite(al):
        return (math.nan, 0.0)
    if al == 0.0:
        return _principal_value_exact_f64_dd(ah)
    r_hi = _principal_value_exact_f64_dd(ah)
    r_lo = (al, 0.0) if abs(al) <= _PI else _principal_value_exact_f64_dd(al)
    rh, rl = _dd_add(r_hi[0], r_hi[1], r_lo[0], r_lo[1])
    if _dd_ge((rh, rl), _PI_DD):
        rh, rl = _dd_sub(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    elif _dd_lt((rh, rl), _NEG_PI_DD):
        rh, rl = _dd_add(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    if _dd_ge((rh, rl), _PI_DD):
        rh, rl = _dd_sub(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    elif _dd_lt((rh, rl), _NEG_PI_DD):
        rh, rl = _dd_add(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    return rh, rl


def _principal_value_exact_dd_f64(ah: float, al: float) -> float:
    rh, _ = _principal_value_exact_dd(ah, al)
    return 0.0 if rh == 0.0 else rh


def _principal_value_exact(angle: float) -> float:
    rh, _ = _principal_value_exact_f64_dd(angle)
    return 0.0 if rh == 0.0 else rh


def exact_principal_value(angle: float, min_: float = -_PI) -> float:
    """Exact wrap of ``angle`` into ``[min_, min_ + 2*pi)`` with <= 1e-16 error up to DBL_MAX."""
    a = float(angle)
    mn = float(min_)
    if mn == -_PI:
        return _principal_value_exact(a)
    if not math.isfinite(a) or not math.isfinite(mn):
        return math.nan
    # Reduce (a - mn) modulo exact 2*pi into [0, 2*pi), handling a - mn overflow via separate reductions.
    if math.isfinite(a - mn):
        dh, dl = _dd_two_sum(a, -mn)
        rh, rl = _principal_value_exact_dd(dh, dl)
    else:
        ra = _principal_value_exact_f64_dd(a)
        rm = _principal_value_exact_f64_dd(mn)
        dh, dl = _dd_sub(ra[0], ra[1], rm[0], rm[1])
        rh, rl = _principal_value_exact_dd(dh, dl)
    if rh < 0.0 or (rh == 0.0 and rl < 0.0):
        rh, rl = _dd_add(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    sh, sl = _dd_add(mn, 0.0, rh, rl)
    res = sh + sl
    uh, ul = _dd_add(mn, 0.0, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    if res < mn or not _dd_lt((res, 0.0), (uh, ul)):
        res = mn
    return res


def _angle_diff_exact_dd(x: float, y: float) -> Tuple[float, float]:
    """106-bit DoubleDouble shortest-arc signed angular difference (x - y) mod 2*pi_true in (-pi_true, pi_true]."""
    if not math.isfinite(x) or not math.isfinite(y):
        return math.nan, math.nan
    if math.isfinite(x - y):
        dh, dl = _dd_two_sum(x, -y)
        rh, rl = _principal_value_exact_dd(dh, dl)
    else:
        rx = _principal_value_exact_f64_dd(x)
        ry = _principal_value_exact_f64_dd(y)
        dh, dl = _dd_sub(rx[0], rx[1], ry[0], ry[1])
        rh, rl = _principal_value_exact_dd(dh, dl)
    if _dd_le((rh, rl), _NEG_PI_DD) and x > y:
        rh, rl = _dd_add(rh, rl, _EXACT_TWO_PI_0, _EXACT_TWO_PI_1)
    return rh, rl


def _angle_diff_exact(x: float, y: float) -> float:
    rh, _ = _angle_diff_exact_dd(x, y)
    return 0.0 if rh == 0.0 else rh


def _exact_interp_heading_f64(x_lo: float, x_hi: float, x: float, h_lo: float, h_hi: float) -> float:
    """Wrap-free 106-bit DoubleDouble shortest-arc heading interpolation from raw knot headings."""
    if not math.isfinite(h_lo) or not math.isfinite(h_hi) or x_hi == x_lo:
        return math.nan
    if x == x_lo:
        return _principal_value_exact(h_lo)
    if x == x_hi:
        return _principal_value_exact(h_hi)
    # Fast path for typical small-angle non-wrapping intervals: identical accuracy, minimal overhead.
    if -_PI <= h_lo <= _PI and -_PI <= h_hi <= _PI and abs(h_hi - h_lo) < _PI:
        h_raw = _exact_lerp_f64(x_lo, x_hi, x, h_lo, h_hi)
        return _principal_value_exact(h_raw)
    bh, bl = _principal_value_exact_f64_dd(h_lo)
    dhh, dhl = _angle_diff_exact_dd(h_hi, h_lo)
    if not math.isfinite(x_hi - x_lo) or not math.isfinite(x - x_lo):
        x_lo = math.ldexp(x_lo, -2)
        x_hi = math.ldexp(x_hi, -2)
        x = math.ldexp(x, -2)
    numh, numl = _dd_two_sum(x, -x_lo)
    denh, denl = _dd_two_sum(x_hi, -x_lo)
    ah, al = _dd_div(numh, numl, denh, denl)
    ph, pl = _dd_mul(ah, al, dhh, dhl)
    sh, sl = _dd_add(bh, bl, ph, pl)
    return _principal_value_exact_dd_f64(sh, sl)


def _exact_interp_heading_int_f64(t_lo: int, t_hi: int, t: int, h_lo: float, h_hi: float) -> float:
    """Wrap-free 106-bit DoubleDouble shortest-arc heading interpolation on exact int64 timestamps."""
    if not math.isfinite(h_lo) or not math.isfinite(h_hi) or t_hi == t_lo:
        return math.nan
    if t == t_lo:
        return _principal_value_exact(h_lo)
    if t == t_hi:
        return _principal_value_exact(h_hi)
    if -_PI <= h_lo <= _PI and -_PI <= h_hi <= _PI and abs(h_hi - h_lo) < _PI:
        h_raw = _exact_lerp_int_f64(t_lo, t_hi, t, h_lo, h_hi)
        return _principal_value_exact(h_raw)
    bh, bl = _principal_value_exact_f64_dd(h_lo)
    dhh, dhl = _angle_diff_exact_dd(h_hi, h_lo)
    numh, numl = _dd_from_int(t - t_lo)
    denh, denl = _dd_from_int(t_hi - t_lo)
    ah, al = _dd_div(numh, numl, denh, denl)
    ph, pl = _dd_mul(ah, al, dhh, dhl)
    sh, sl = _dd_add(bh, bl, ph, pl)
    return _principal_value_exact_dd_f64(sh, sl)


def _exact_interp_heading_dd_x(
    x_lo: Tuple[float, float],
    x_hi: Tuple[float, float],
    x: Tuple[float, float],
    h_lo: float,
    h_hi: float,
) -> float:
    """Wrap-free 106-bit DoubleDouble shortest-arc heading interpolation with DD abscissae."""
    if not math.isfinite(h_lo) or not math.isfinite(h_hi) or (x_hi[0] == x_lo[0] and x_hi[1] == x_lo[1]):
        return math.nan
    if x[0] == x_lo[0] and x[1] == x_lo[1]:
        return _principal_value_exact(h_lo)
    if x[0] == x_hi[0] and x[1] == x_hi[1]:
        return _principal_value_exact(h_hi)
    bh, bl = _principal_value_exact_f64_dd(h_lo)
    dhh, dhl = _angle_diff_exact_dd(h_hi, h_lo)
    numh, numl = _dd_sub(x[0], x[1], x_lo[0], x_lo[1])
    denh, denl = _dd_sub(x_hi[0], x_hi[1], x_lo[0], x_lo[1])
    ah, al = _dd_div(numh, numl, denh, denl)
    ph, pl = _dd_mul(ah, al, dhh, dhl)
    sh, sl = _dd_add(bh, bl, ph, pl)
    return _principal_value_exact_dd_f64(sh, sl)


def _exact_interp_heading_int_dd(t_lo: int, t_hi: int, t: int, h_lo: float, h_hi: float) -> Tuple[float, float]:
    """106-bit DoubleDouble shortest-arc heading interpolation on exact int64 timestamps."""
    if not math.isfinite(h_lo) or not math.isfinite(h_hi) or t_hi == t_lo:
        return (math.nan, 0.0)
    if t == t_lo:
        return _principal_value_exact_f64_dd(h_lo)
    if t == t_hi:
        return _principal_value_exact_f64_dd(h_hi)
    bh, bl = _principal_value_exact_f64_dd(h_lo)
    dhh, dhl = _angle_diff_exact_dd(h_hi, h_lo)
    numh, numl = _dd_from_int(t - t_lo)
    denh, denl = _dd_from_int(t_hi - t_lo)
    ah, al = _dd_div(numh, numl, denh, denl)
    ph, pl = _dd_mul(ah, al, dhh, dhl)
    sh, sl = _dd_add(bh, bl, ph, pl)
    return _principal_value_exact_dd(sh, sl)


# ---------------------------------------------------------------------------
# 1. Exact LQR Profile Fitting & Continuous-Time ZOH Lateral Controller
# ---------------------------------------------------------------------------


def _dd_two_sum(a: float, b: float) -> Tuple[float, float]:
    s = a + b
    if not math.isfinite(s):
        return s, 0.0
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _dd_two_prod(a: float, b: float) -> Tuple[float, float]:
    p = a * b
    if not math.isfinite(p):
        return p, 0.0
    aa = -a if a < 0.0 else a
    ab = -b if b < 0.0 else b
    c = 134217729.0  # 2^27 + 1 (Veltkamp-Dekker exact split)
    if aa > 1e299 or ab > 1e299 or (0.0 < aa < 1e-299) or (0.0 < ab < 1e-299):
        sa = -54 if aa > 1e299 else (54 if 0.0 < aa < 1e-299 else 0)
        sb = -54 if ab > 1e299 else (54 if 0.0 < ab < 1e-299 else 0)
        a_s = math.ldexp(a, sa) if sa else a
        b_s = math.ldexp(b, sb) if sb else b
        p_s = a_s * b_s
        ca = c * a_s
        ah = ca - (ca - a_s)
        al = a_s - ah
        cb = c * b_s
        bh = cb - (cb - b_s)
        bl = b_s - bh
        e_s = ((ah * bh - p_s) + ah * bl + al * bh) + al * bl
        return p, _safe_ldexp(e_s, -(sa + sb))
    ca = c * a
    ah = ca - (ca - a)
    al = a - ah
    cb = c * b
    bh = cb - (cb - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_from_int(v: int) -> Tuple[float, float]:
    if -9007199254740992 <= v <= 9007199254740992:
        return float(v), 0.0
    hi = float(v)
    return hi, float(v - int(hi))


def _exact_lerp_f64(p0: float, p1: float, p: float, y0: float, y1: float) -> float:
    """Fast <= 2 ULP endpoint-exact linear interpolation (Sterbenz fast-path, 106-bit DD fallback)."""
    if p == p0 or y0 == y1:
        return y0
    if p == p1:
        return y1
    ay0 = -y0 if y0 < 0.0 else y0
    ay1 = -y1 if y1 < 0.0 else y1
    if ((y0 > 0.0 and y1 > 0.0) or (y0 < 0.0 and y1 < 0.0)) and ay0 <= 2.0 * ay1 and ay1 <= 2.0 * ay0:
        dp0 = p - p0
        dp1 = p1 - p
        dx = p1 - p0
        if math.isfinite(dx) and math.isfinite(dp0) and math.isfinite(dp1):
            if dp0 <= dp1:
                return y0 + (dp0 / dx) * (y1 - y0)
            return y1 - (dp1 / dx) * (y1 - y0)
    return _exact_lerp_dd(p0, p1, p, y0, y1)[0]


def _exact_lerp_int_f64(t0: int, t1: int, t: int, y0: float, y1: float) -> float:
    """Fast <= 2 ULP endpoint-exact linear interpolation on int64 timestamps (Sterbenz fast-path, 106-bit DD fallback)."""
    if t == t0 or y0 == y1:
        return y0
    if t == t1:
        return y1
    dt = t1 - t0
    if -9007199254740992 <= dt <= 9007199254740992:
        ay0 = -y0 if y0 < 0.0 else y0
        ay1 = -y1 if y1 < 0.0 else y1
        if ((y0 > 0.0 and y1 > 0.0) or (y0 < 0.0 and y1 < 0.0)) and ay0 <= 2.0 * ay1 and ay1 <= 2.0 * ay0:
            dp0 = t - t0
            dp1 = t1 - t
            if dp0 <= dp1:
                return y0 + (float(dp0) / float(dt)) * (y1 - y0)
            return y1 - (float(dp1) / float(dt)) * (y1 - y0)
    return _exact_lerp_int_dd(t0, t1, t, y0, y1)[0]


def _exact_lerp_dd(p0: float, p1: float, p: float, y0: float, y1: float) -> Tuple[float, float]:
    """Endpoint-exact 106-bit DoubleDouble linear interpolation on ``[p0, p1]``."""
    if p == p0 or y0 == y1:
        return y0, 0.0
    if p == p1:
        return y1, 0.0
    if not math.isfinite(p1 - p0) or not math.isfinite(p1 - p) or not math.isfinite(p - p0):
        p0 = math.ldexp(p0, -2)
        p1 = math.ldexp(p1, -2)
        p = math.ldexp(p, -2)
    w0h, w0l = _dd_two_sum(p1, -p)
    w1h, w1l = _dd_two_sum(p, -p0)
    dph, dpl = _dd_two_sum(p1, -p0)
    a0h, a0l = _dd_mul(w0h, w0l, y0, 0.0)
    a1h, a1l = _dd_mul(w1h, w1l, y1, 0.0)
    nh, nl = _dd_add(a0h, a0l, a1h, a1l)
    return _dd_div(nh, nl, dph, dpl)


def _exact_lerp_dd_x(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p: Tuple[float, float],
    y0: float,
    y1: float,
) -> Tuple[float, float]:
    """Endpoint-exact 106-bit DoubleDouble linear interpolation with DD abscissae."""
    if (p[0] == p0[0] and p[1] == p0[1]) or y0 == y1:
        return y0, 0.0
    if p[0] == p1[0] and p[1] == p1[1]:
        return y1, 0.0
    w0h, w0l = _dd_sub(p1[0], p1[1], p[0], p[1])
    w1h, w1l = _dd_sub(p[0], p[1], p0[0], p0[1])
    dph, dpl = _dd_sub(p1[0], p1[1], p0[0], p0[1])
    a0h, a0l = _dd_mul(w0h, w0l, y0, 0.0)
    a1h, a1l = _dd_mul(w1h, w1l, y1, 0.0)
    nh, nl = _dd_add(a0h, a0l, a1h, a1l)
    return _dd_div(nh, nl, dph, dpl)


def _exact_lerp_int_dd(t0: int, t1: int, t: int, y0: float, y1: float) -> Tuple[float, float]:
    """Endpoint-exact 106-bit DoubleDouble linear interpolation on exact integer timestamps ``[t0, t1]``."""
    if t == t0 or y0 == y1:
        return y0, 0.0
    if t == t1:
        return y1, 0.0
    w0h, w0l = _dd_from_int(t1 - t)
    w1h, w1l = _dd_from_int(t - t0)
    dth, dtl = _dd_from_int(t1 - t0)
    a0h, a0l = _dd_mul(w0h, w0l, y0, 0.0)
    a1h, a1l = _dd_mul(w1h, w1l, y1, 0.0)
    nh, nl = _dd_add(a0h, a0l, a1h, a1l)
    return _dd_div(nh, nl, dth, dtl)


def _int64_to_dd_np(v: npt.NDArray[np.int64]) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if v.size == 0 or int(np.max(np.abs(v))) <= 9007199254740992:
        hi = v.astype(np.float64)
        return hi, np.zeros_like(hi)
    top = (v >> np.int64(21)) << np.int64(21)
    a = top.astype(np.float64)
    b = (v - top).astype(np.float64)
    s = a + b
    u = s - a
    return s, (a - (s - u)) + (b - u)


def _dd_mul_f64_np(
    ah: npt.NDArray[np.float64],
    al: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    split = 134217729.0
    p = ah * b
    ca = split * ah
    a1 = ca - (ca - ah)
    a2 = ah - a1
    cb = split * b
    b1 = cb - (cb - b)
    b2 = b - b1
    e = (((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2) + al * b
    s = p + e
    return s, e - (s - p)


def _dd_add_np(
    ah: npt.NDArray[np.float64],
    al: npt.NDArray[np.float64],
    bh: npt.NDArray[np.float64],
    bl: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    sh = ah + bh
    u = sh - ah
    sl = (ah - (sh - u)) + (bh - u)
    th = al + bl
    v = th - al
    tl = (al - (th - v)) + (bl - v)
    c1 = sh + (sl + th)
    c2 = (sl + th) - (c1 - sh)
    r1 = c1 + (c2 + tl)
    r2 = (c2 + tl) - (r1 - c1)
    return r1, r2


def _exact_lerp_int_dd_np(
    t_lo: npt.NDArray[np.int64],
    t_hi: npt.NDArray[np.int64],
    t_q: npt.NDArray[np.int64],
    y0: npt.NDArray[np.float64],
    y1: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Vectorized endpoint-exact 106-bit DoubleDouble linear interpolation on int64 timestamps."""
    w0h, w0l = _int64_to_dd_np(t_hi - t_q)
    w1h, w1l = _int64_to_dd_np(t_q - t_lo)
    dth, dtl = _int64_to_dd_np(t_hi - t_lo)
    eq0 = t_q == t_lo
    eq1 = t_q == t_hi
    if y0.ndim == 2:
        w0h, w0l = w0h[:, None], w0l[:, None]
        w1h, w1l = w1h[:, None], w1l[:, None]
        dth, dtl = dth[:, None], dtl[:, None]
        eq0, eq1 = eq0[:, None], eq1[:, None]
    p0h, p0l = _dd_mul_f64_np(w0h, w0l, y0)
    p1h, p1l = _dd_mul_f64_np(w1h, w1l, y1)
    nh, nl = _dd_add_np(p0h, p0l, p1h, p1l)
    with np.errstate(divide="ignore", invalid="ignore"):
        q1 = nh / dth
        m1h, m1l = _dd_mul_f64_np(dth, dtl, q1)
        r1h, r1l = _dd_add_np(nh, nl, -m1h, -m1l)
        q2 = r1h / dth
        m2h, m2l = _dd_mul_f64_np(dth, dtl, q2)
        r2h, _ = _dd_add_np(r1h, r1l, -m2h, -m2l)
        q3 = r2h / dth
    sh = q1 + q2
    sl = q2 - (sh - q1)
    rh = sh + (sl + q3)
    rl = (sl + q3) - (rh - sh)
    same = eq0 | (y0 == y1)
    out_hi = np.where(same, y0, np.where(eq1, y1, rh))
    out_lo = np.where(same | eq1, 0.0, rl)
    return out_hi, out_lo


def _dd_add(ah: float, al: float, bh: float, bl: float) -> Tuple[float, float]:
    sh, sl = _dd_two_sum(ah, bh)
    th, tl = _dd_two_sum(al, bl)
    c = sl + th
    vh, vl = _dd_two_sum(sh, c)
    return _dd_two_sum(vh, tl + vl)


def _dd_sub(ah: float, al: float, bh: float, bl: float) -> Tuple[float, float]:
    return _dd_add(ah, al, -bh, -bl)


def _dd_mul(ah: float, al: float, bh: float, bl: float) -> Tuple[float, float]:
    ph, pl = _dd_two_prod(ah, bh)
    return _dd_two_sum(ph, pl + (ah * bl + al * bh))


def _dd_div(ah: float, al: float, bh: float, bl: float) -> Tuple[float, float]:
    q1 = ah / bh
    if not math.isfinite(q1):
        return q1, 0.0
    ph, pl = _dd_mul(q1, 0.0, bh, bl)
    rh, rl = _dd_sub(ah, al, ph, pl)
    q2 = rh / bh
    ph2, pl2 = _dd_mul(q2, 0.0, bh, bl)
    rh2, rl2 = _dd_sub(rh, rl, ph2, pl2)
    q3 = rh2 / bh
    sh, sl = _dd_two_sum(q1, q2)
    return _dd_add(sh, sl, q3, 0.0)


def _dd_abs(v: Tuple[float, float]) -> Tuple[float, float]:
    return (-v[0], -v[1]) if (v[0] < 0.0 or (v[0] == 0.0 and v[1] < 0.0)) else v


def _dd_gt(u: Tuple[float, float], v: Tuple[float, float]) -> bool:
    return (u[0] > v[0]) or (u[0] == v[0] and u[1] > v[1])


def _dd_lt(u: Tuple[float, float], v: Tuple[float, float]) -> bool:
    return (u[0] < v[0]) or (u[0] == v[0] and u[1] < v[1])


def _dd_le(u: Tuple[float, float], v: Tuple[float, float]) -> bool:
    return (u[0] < v[0]) or (u[0] == v[0] and u[1] <= v[1])


def _dd_ge(u: Tuple[float, float], v: Tuple[float, float]) -> bool:
    return (u[0] > v[0]) or (u[0] == v[0] and u[1] >= v[1])


def _dd_sqrt(a: Tuple[float, float]) -> Tuple[float, float]:
    if a[0] <= 0.0:
        return (0.0, 0.0)
    x = math.sqrt(a[0])
    if not math.isfinite(x):
        return (x, 0.0)
    p = _dd_two_prod(x, x)
    rem = _dd_sub(a[0], a[1], p[0], p[1])
    corr = _dd_div(rem[0], rem[1], 2.0 * x, 0.0)
    return _dd_add(x, 0.0, corr[0], corr[1])


def _dd_hypot(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    if not math.isfinite(a[0]) or not math.isfinite(b[0]):
        return (math.hypot(a[0], b[0]), 0.0)
    ax = _dd_abs(a)
    by = _dd_abs(b)
    if _dd_lt(ax, by):
        ax, by = by, ax
    if by[0] == 0.0 and by[1] == 0.0:
        return ax
    exp = 0
    if ax[0] > 1e150 or ax[0] < 1e-150:
        _, exp = math.frexp(ax[0])
        ax = (math.ldexp(ax[0], -exp), math.ldexp(ax[1], -exp))
        by = (math.ldexp(by[0], -exp), math.ldexp(by[1], -exp))
    a2 = _dd_mul(ax[0], ax[1], ax[0], ax[1])
    b2 = _dd_mul(by[0], by[1], by[0], by[1])
    r = _dd_sqrt(_dd_add(a2[0], a2[1], b2[0], b2[1]))
    if exp != 0:
        rh = _safe_ldexp(r[0], exp)
        return (rh, _safe_ldexp(r[1], exp)) if math.isfinite(rh) else (rh, 0.0)
    return r


def _dd_sincos_reduced(xh: float, xl: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if not math.isfinite(xh) or not math.isfinite(xl):
        return (math.nan, math.nan), (math.nan, math.nan)
    q = int(round(xh * _DD_INV_HALF_PI))
    qph, qpl = _dd_mul(float(q), 0.0, _DD_HALF_PI[0], _DD_HALF_PI[1])
    rh, rl = _dd_sub(xh, xl, qph, qpl)
    r2h, r2l = _dd_mul(rh, rl, rh, rl)
    psh, psl = _DD_SIN_C[13]
    pch, pcl = _DD_COS_C[13]
    for i in range(12, -1, -1):
        mh, ml = _dd_mul(psh, psl, r2h, r2l)
        psh, psl = _dd_add(mh, ml, _DD_SIN_C[i][0], _DD_SIN_C[i][1])
        mh, ml = _dd_mul(pch, pcl, r2h, r2l)
        pch, pcl = _dd_add(mh, ml, _DD_COS_C[i][0], _DD_COS_C[i][1])
    r3h, r3l = _dd_mul(rh, rl, r2h, r2l)
    s_th, s_tl = _dd_mul(r3h, r3l, psh, psl)
    s_rh, s_rl = _dd_add(rh, rl, s_th, s_tl)
    c_th, c_tl = _dd_mul(r2h, r2l, pch, pcl)
    c_rh, c_rl = _dd_add(1.0, 0.0, c_th, c_tl)
    quad = q & 3
    if quad == 0:
        return (s_rh, s_rl), (c_rh, c_rl)
    if quad == 1:
        return (c_rh, c_rl), (-s_rh, -s_rl)
    if quad == 2:
        return (-s_rh, -s_rl), (-c_rh, -c_rl)
    return (-c_rh, -c_rl), (s_rh, s_rl)


def _dd_sincos(angle: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """106-bit DoubleDouble ``(sin(angle), cos(angle))`` for arbitrary finite float64 angle."""
    if not math.isfinite(angle):
        return (math.nan, math.nan), (math.nan, math.nan)
    xh, xl = _principal_value_exact_f64_dd(angle)
    return _dd_sincos_reduced(xh, xl)


def _dd_sincos_dd(ah: float, al: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """106-bit DoubleDouble ``(sin(ah+al), cos(ah+al))`` for arbitrary finite DD angle."""
    if not math.isfinite(ah) or not math.isfinite(al):
        return (math.nan, math.nan), (math.nan, math.nan)
    xh, xl = _principal_value_exact_dd(ah, al)
    return _dd_sincos_reduced(xh, xl)


def _safe_ldexp(x: float, exp: int) -> float:
    if exp == 0 or x == 0.0 or not math.isfinite(x):
        return x
    try:
        return math.ldexp(x, exp)
    except OverflowError:
        return math.copysign(math.inf, x)


def _dd_ldexp(a: Tuple[float, float], exp: int) -> Tuple[float, float]:
    if exp == 0:
        return a
    hi = _safe_ldexp(a[0], exp)
    lo = 0.0 if not math.isfinite(hi) else _safe_ldexp(a[1], exp)
    return (hi, lo)
