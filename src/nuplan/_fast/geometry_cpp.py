"""Optional C++20 extension loader and exact fast-path geometry primitives."""

from __future__ import annotations

import math
import threading
from types import ModuleType
from typing import Any, List, Optional, Tuple

import numpy as np
import shapely
from shapely.geometry import Polygon

from nuplan._fast.config import is_exact_math_mode, is_fast_cpp_enabled
from nuplan.common.actor_state.state_representation import Point2D, StateSE2

_LOAD_LOCK = threading.Lock()
_LOADED = False
_RAW_LOADED = False
_RAW_MOD: Optional[ModuleType] = None
_MOD: Optional[ModuleType] = None
_GEOS_READY: Optional[bool] = None
_SCIPY_USES_DE_BOOR: Optional[bool] = None

_HAS_SHAPELY_LIB_POLY = (
    hasattr(shapely, "lib") and hasattr(shapely.lib, "linearrings") and hasattr(shapely.lib, "polygons")
)
if _HAS_SHAPELY_LIB_POLY:
    _SHAPELY_LINEARRINGS = shapely.lib.linearrings
    _SHAPELY_POLYGONS = shapely.lib.polygons
    _EMPTY_HOLES = np.empty(0, dtype=object)
    _BOX_COORDS_TLS = threading.local()


def scipy_interp1d_uses_de_boor() -> bool:
    """Return True iff installed ``scipy.interpolate.interp1d(..., axis=0)`` uses de Boor weights."""
    global _SCIPY_USES_DE_BOOR
    val = _SCIPY_USES_DE_BOOR
    if val is None:
        import importlib.util
        import os
        import sys

        if "scipy.interpolate" not in sys.modules:
            try:
                spec = importlib.util.find_spec("scipy")
                if spec is not None and spec.origin is not None:
                    interp_py = os.path.join(os.path.dirname(spec.origin), "interpolate", "_interpolate.py")
                    with open(interp_py, "r", encoding="utf-8") as fh:
                        src = fh.read()
                    idx = src.find("def _call_linear(")
                    if idx >= 0:
                        snippet = src[idx : idx + 1200]
                        if "(x_hi - x_new)/(x_hi - x_lo)" in snippet or "de Boor" in snippet:
                            _SCIPY_USES_DE_BOOR = True
                            return True
                        if "slope * (x_new - x_lo)" in snippet:
                            _SCIPY_USES_DE_BOOR = False
                            return False
            except OSError:
                pass
        from scipy.interpolate import interp1d

        x_pts = np.array([6.0, 7.5], dtype=np.float64)
        y_2d = np.array([[6.0, math.sin(1.6) * 2.0], [7.5, math.sin(2.0) * 2.0]], dtype=np.float64)
        got = float(interp1d(x_pts, y_2d, axis=0)(7.123)[1])
        dx = 7.5 - 6.0
        de_boor = ((7.123 - 6.0) / dx) * y_2d[1, 1] + ((7.5 - 7.123) / dx) * y_2d[0, 1]
        val = got == float(de_boor)
        _SCIPY_USES_DE_BOOR = val
    return val


def get_fast_sim_cpp_raw() -> Optional[ModuleType]:
    """Return ``_fast_sim_cpp`` without eagerly importing ``scipy.interpolate`` or initializing GEOS.

    Intended for SQLite-only and pure-C++ callers that never depend on SciPy's ``interp1d`` slope mode.
    """
    if not is_fast_cpp_enabled():
        return None
    global _RAW_LOADED, _RAW_MOD
    if not _RAW_LOADED:
        with _LOAD_LOCK:
            if not _RAW_LOADED:
                try:
                    from nuplan._fast import _fast_sim_cpp as imported_mod  # type: ignore[attr-defined]

                    _RAW_MOD = imported_mod
                except ImportError:
                    _RAW_MOD = None
                _RAW_LOADED = True
    return _RAW_MOD


def get_fast_sim_cpp() -> Optional[ModuleType]:
    """Return the compiled ``_fast_sim_cpp`` extension if available and enabled, else ``None``."""
    if not is_fast_cpp_enabled():
        return None
    global _LOADED, _MOD, _GEOS_READY, _RAW_LOADED, _RAW_MOD
    if not _LOADED:
        with _LOAD_LOCK:
            if not _LOADED:
                mod: Optional[ModuleType] = None
                geos_ready = False
                try:
                    if _RAW_LOADED:
                        imported_mod = _RAW_MOD
                        if imported_mod is None:
                            raise ImportError("_fast_sim_cpp unavailable")
                    else:
                        from nuplan._fast import _fast_sim_cpp as imported_mod  # type: ignore[attr-defined]

                        _RAW_MOD = imported_mod
                        _RAW_LOADED = True

                    fn = getattr(imported_mod, "geos_bridge_available", None)
                    geos_ready = bool(fn()) if fn is not None else False
                    set_slope = getattr(imported_mod, "set_scipy_linear_slope_mode", None)
                    if set_slope is not None:
                        set_slope(not scipy_interp1d_uses_de_boor())
                    mod = imported_mod
                except ImportError:
                    mod = None
                    geos_ready = False
                _MOD = mod
                _GEOS_READY = geos_ready
                _LOADED = True
    return _MOD


def get_fast_sim_cpp_geos() -> Optional[ModuleType]:
    """Return ``_fast_sim_cpp`` iff C++ mode is enabled and the runtime GEOS C-API bridge is active."""
    mod = get_fast_sim_cpp()
    if mod is not None and _GEOS_READY:
        return mod
    return None


def fast_car_rear_axle(center: StateSE2, rear_axle_to_center: float) -> StateSE2:
    """Compute rear axle pose matching ``translate_longitudinally(center, -d)`` bit-for-bit."""
    cx = center.x
    cy = center.y
    h = center.heading
    if (
        (type(cx) is float or type(cx) is np.float64)
        and (type(cy) is float or type(cy) is np.float64)
        and (type(h) is float or type(h) is np.float64)
        and (type(rear_axle_to_center) is float or type(rear_axle_to_center) is np.float64)
    ):
        d = -float(rear_axle_to_center)
        try:
            ch = math.cos(h)
            sh = math.sin(h)
        except ValueError:
            ch = sh = float("nan")
        return StateSE2(cx + d * ch, cy + d * sh, h)
    from nuplan.common.geometry.transform import translate_longitudinally

    return translate_longitudinally(center, -rear_axle_to_center)


def fast_car_center_from_rear_axle(rear_axle_pose: StateSE2, rear_axle_to_center: float) -> StateSE2:
    """Compute vehicle center pose matching ``translate_longitudinally(rear_axle_pose, d)``."""
    rx = rear_axle_pose.x
    ry = rear_axle_pose.y
    h = rear_axle_pose.heading
    if (
        (type(rx) is float or type(rx) is np.float64)
        and (type(ry) is float or type(ry) is np.float64)
        and (type(h) is float or type(h) is np.float64)
        and (type(rear_axle_to_center) is float or type(rear_axle_to_center) is np.float64)
    ):
        try:
            ch = math.cos(h)
            sh = math.sin(h)
        except ValueError:
            ch = sh = float("nan")
        return StateSE2(
            rx + rear_axle_to_center * ch,
            ry + rear_axle_to_center * sh,
            h,
        )
    from nuplan.common.geometry.transform import translate_longitudinally

    return translate_longitudinally(rear_axle_pose, rear_axle_to_center)


_PLAIN_F64_TYPES = (float, int, np.float64)


def fast_oriented_box_corner_coords(
    center: StateSE2, width: float, length: float
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Compute (FL, RL, RR, FR) corner coordinates (exact orthogonal basis in exact mode, upstream h+pi/2 in bit_exact)."""
    cx = center.x
    cy = center.y
    h = center.heading
    if is_exact_math_mode():
        # Exact orthonormal basis: u = (cos h, sin h), v = (-sin h, cos h) (2 trig calls, zero h+pi/2 error)
        hl = float(length) / 2.0
        hw = float(width) / 2.0
        try:
            ch = math.cos(float(h))
            sh = math.sin(float(h))
        except ValueError:
            ch = sh = float("nan")
        lx = hl * ch
        ly = hl * sh
        wx = hw * (-sh)
        wy = hw * ch
        fcx = float(cx)
        fcy = float(cy)
        return (
            (fcx + (wx + lx), fcy + (wy + ly)),
            (fcx + (wx - lx), fcy + (wy - ly)),
            (fcx + (-wx - lx), fcy + (-wy - ly)),
            (fcx + (-wx + lx), fcy + (-wy + ly)),
        )
    if (
        type(cx) not in _PLAIN_F64_TYPES
        or type(cy) not in _PLAIN_F64_TYPES
        or type(h) not in _PLAIN_F64_TYPES
        or type(width) not in _PLAIN_F64_TYPES
        or type(length) not in _PLAIN_F64_TYPES
    ):
        from nuplan.common.geometry.transform import translate_longitudinally_and_laterally

        hl = length / 2.0
        hw = width / 2.0
        fl = translate_longitudinally_and_laterally(center, hl, hw).point
        rl = translate_longitudinally_and_laterally(center, -hl, hw).point
        rr = translate_longitudinally_and_laterally(center, -hl, -hw).point
        fr = translate_longitudinally_and_laterally(center, hl, -hw).point
        return ((fl.x, fl.y), (rl.x, rl.y), (rr.x, rr.y), (fr.x, fr.y))
    hl = length / 2.0
    hw = width / 2.0
    try:
        ch = math.cos(h)
        sh = math.sin(h)
        hp = h + math.pi / 2.0
        chp = math.cos(hp)
        shp = math.sin(hp)
    except ValueError:
        ch = sh = chp = shp = float("nan")
    lat_p_x = hw * chp
    lat_n_x = (-hw) * chp
    lat_p_y = hw * shp
    lat_n_y = (-hw) * shp
    lon_p_x = hl * ch
    lon_n_x = (-hl) * ch
    lon_p_y = hl * sh
    lon_n_y = (-hl) * sh
    return (
        (cx + (lat_p_x + lon_p_x), cy + (lat_p_y + lon_p_y)),
        (cx + (lat_p_x + lon_n_x), cy + (lat_p_y + lon_n_y)),
        (cx + (lat_n_x + lon_n_x), cy + (lat_n_y + lon_n_y)),
        (cx + (lat_n_x + lon_p_x), cy + (lat_n_y + lon_p_y)),
    )


def fast_oriented_box_corners(center: StateSE2, width: float, length: float) -> List[Point2D]:
    """Return the 4 corners (FL, RL, RR, FR) as ``Point2D`` instances."""
    fl, rl, rr, fr = fast_oriented_box_corner_coords(center, width, length)
    return [Point2D(fl[0], fl[1]), Point2D(rl[0], rl[1]), Point2D(rr[0], rr[1]), Point2D(fr[0], fr[1])]


def fast_oriented_box_geometry(center: StateSE2, width: float, length: float) -> Polygon:
    """Build the Shapely Polygon for an ``OrientedBox`` without intermediate Point2D allocations."""
    exact = is_exact_math_mode()
    cx = center.x
    cy = center.y
    h = center.heading
    if not exact and (
        type(cx) not in _PLAIN_F64_TYPES
        or type(cy) not in _PLAIN_F64_TYPES
        or type(h) not in _PLAIN_F64_TYPES
        or type(width) not in _PLAIN_F64_TYPES
        or type(length) not in _PLAIN_F64_TYPES
    ):
        return Polygon(fast_oriented_box_corner_coords(center, width, length))
    cpp = get_fast_sim_cpp_geos()
    if cpp is not None:
        poly = cpp.geos_box_polygon(cx, cy, h, width, length, exact)
        if poly is not None:
            return poly
        # Non-finite coordinates or GEOS rejection: delegate to Shapely Polygon for exact upstream exception.
        return Polygon(fast_oriented_box_corner_coords(center, width, length))
    if _HAS_SHAPELY_LIB_POLY:
        buf = getattr(_BOX_COORDS_TLS, "buf", None)
        if buf is None:
            buf = np.empty((4, 2), dtype=np.float64)
            _BOX_COORDS_TLS.buf = buf
        hl = length / 2.0
        hw = width / 2.0
        try:
            ch = math.cos(h)
            sh = math.sin(h)
        except ValueError:
            ch = sh = float("nan")
        if exact:
            lx = hl * ch
            ly = hl * sh
            wx = hw * (-sh)
            wy = hw * ch
            buf[0, 0] = cx + (wx + lx)
            buf[0, 1] = cy + (wy + ly)
            buf[1, 0] = cx + (wx - lx)
            buf[1, 1] = cy + (wy - ly)
            buf[2, 0] = cx + (-wx - lx)
            buf[2, 1] = cy + (-wy - ly)
            buf[3, 0] = cx + (-wx + lx)
            buf[3, 1] = cy + (-wy + ly)
        else:
            try:
                hp = h + math.pi / 2.0
                chp = math.cos(hp)
                shp = math.sin(hp)
            except ValueError:
                chp = shp = float("nan")
            lat_p_x = hw * chp
            lat_n_x = (-hw) * chp
            lat_p_y = hw * shp
            lat_n_y = (-hw) * shp
            lon_p_x = hl * ch
            lon_n_x = (-hl) * ch
            lon_p_y = hl * sh
            lon_n_y = (-hl) * sh
            buf[0, 0] = cx + (lat_p_x + lon_p_x)
            buf[0, 1] = cy + (lat_p_y + lon_p_y)
            buf[1, 0] = cx + (lat_p_x + lon_n_x)
            buf[1, 1] = cy + (lat_p_y + lon_n_y)
            buf[2, 0] = cx + (lat_n_x + lon_n_x)
            buf[2, 1] = cy + (lat_n_y + lon_n_y)
            buf[3, 0] = cx + (lat_n_x + lon_p_x)
            buf[3, 1] = cy + (lat_n_y + lon_p_y)
        return _SHAPELY_POLYGONS(_SHAPELY_LINEARRINGS(buf, 0), _EMPTY_HOLES)
    return shapely.polygons(fast_oriented_box_corner_coords(center, width, length))


def fast_collision_by_radius_check(box1: Any, box2: Any, radius_threshold: Optional[float] = None) -> bool:
    """Fast radius-based collision broadphase matching ``collision_by_radius_check`` bit-for-bit."""
    c1 = box1._center
    c2 = box2._center
    use_default = not radius_threshold
    if (
        type(c1.x) not in _PLAIN_F64_TYPES
        or type(c1.y) not in _PLAIN_F64_TYPES
        or type(c2.x) not in _PLAIN_F64_TYPES
        or type(c2.y) not in _PLAIN_F64_TYPES
        or type(box1._width) not in _PLAIN_F64_TYPES
        or type(box1._length) not in _PLAIN_F64_TYPES
        or type(box2._width) not in _PLAIN_F64_TYPES
        or type(box2._length) not in _PLAIN_F64_TYPES
        or (not use_default and type(radius_threshold) not in _PLAIN_F64_TYPES)
    ):
        thr_np = (
            (np.hypot(box1._width, box1._length) + np.hypot(box2._width, box2._length)) / 2.0
            if use_default
            else radius_threshold
        )
        return bool(np.hypot(c1.x - c2.x, c1.y - c2.y) < thr_np)
    if use_default:
        thr = (math.hypot(box1._width, box1._length) + math.hypot(box2._width, box2._length)) / 2.0
    else:
        thr = float(radius_threshold)  # type: ignore[arg-type]
    dx = c1.x - c2.x
    dy = c1.y - c2.y
    dist = math.hypot(dx, dy)
    # math.hypot and np.hypot can differ by 1 ULP; fall back to exact np.hypot only near the boundary.
    tol = 1e-12 * (thr if thr > 1.0 else 1.0)
    if abs(dist - thr) <= tol:
        if use_default:
            thr = float((np.hypot(box1._width, box1._length) + np.hypot(box2._width, box2._length)) / 2.0)
        dist = float(np.hypot(dx, dy))
    return dist < thr
