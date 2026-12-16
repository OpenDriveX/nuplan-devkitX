import bisect
import math
import threading
from functools import cached_property, lru_cache
from typing import Any, List, Optional, Tuple, cast

import numpy as np
import numpy.typing as npt
import shapely
from pandas.core.series import Series
from shapely.geometry import LineString, Point

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import (
    _dd_add,
    _dd_div,
    _dd_hypot,
    _dd_le,
    _dd_lt,
    _dd_mul,
    _dd_sub,
    _dd_two_sum,
    exact_polyline_project_point,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.abstract_map_objects import PolylineMapObject
from nuplan.common.maps.nuplan_map.utils import estimate_curvature_along_path, extract_discrete_polyline

_SHAPELY_LIB = getattr(shapely, "lib", None)
_SHAPELY_LINE_LOCATE_SCALAR = (
    getattr(_SHAPELY_LIB, "line_locate_point_scalar", None) if _SHAPELY_LIB is not None else None
)
_SHAPELY_POINTS = getattr(_SHAPELY_LIB, "points", None) if _SHAPELY_LIB is not None else None
_PT_BUF_TLS = threading.local()

_DD = Tuple[float, float]
_ExactPolylineData = Tuple[
    npt.NDArray[np.float64],  # 0: pts_xy (K, 2) contiguous float64
    float,  # 1: ox
    float,  # 2: oy
    List[float],  # 3: rx_hi
    List[float],  # 4: rx_lo
    List[float],  # 5: ry_hi
    List[float],  # 6: ry_lo
    List[float],  # 7: dx_hi
    List[float],  # 8: dx_lo
    List[float],  # 9: dy_hi
    List[float],  # 10: dy_lo
    List[float],  # 11: seg_hi
    List[float],  # 12: seg_lo
    List[float],  # 13: cum_hi
    List[float],  # 14: cum_lo
    float,  # 15: max_abs_rel
]


def _get_heading(pt1: Point, pt2: Point) -> float:
    """
    Computes the angle two points makes to the x-axis.
    :param pt1: origin point.
    :param pt2: end point.
    :return: [rad] resulting angle.
    """
    x_diff = pt2.x - pt1.x
    y_diff = pt2.y - pt1.y
    return math.atan2(y_diff, x_diff)


@lru_cache(maxsize=4096)
def _build_exact_polyline_data(polyline: LineString) -> _ExactPolylineData:
    """Build and cache immutable local-origin DoubleDouble arc-length tables for a LineString."""
    raw_coords = np.asarray(polyline.coords, dtype=np.float64)
    pts_xy = np.ascontiguousarray(raw_coords[:, :2], dtype=np.float64)
    n = int(pts_xy.shape[0])
    ox = float(pts_xy[0, 0])
    oy = float(pts_xy[0, 1])
    rx_hi: List[float] = [0.0] * n
    rx_lo: List[float] = [0.0] * n
    ry_hi: List[float] = [0.0] * n
    ry_lo: List[float] = [0.0] * n
    max_abs_rel = 0.0
    for i in range(1, n):
        xh, xl = _dd_two_sum(float(pts_xy[i, 0]), -ox)
        yh, yl = _dd_two_sum(float(pts_xy[i, 1]), -oy)
        rx_hi[i] = xh
        rx_lo[i] = xl
        ry_hi[i] = yh
        ry_lo[i] = yl
        ax = abs(xh)
        ay = abs(yh)
        if ax > max_abs_rel:
            max_abs_rel = ax
        if ay > max_abs_rel:
            max_abs_rel = ay
    dx_hi: List[float] = []
    dx_lo: List[float] = []
    dy_hi: List[float] = []
    dy_lo: List[float] = []
    seg_hi: List[float] = []
    seg_lo: List[float] = []
    cum_hi: List[float] = [0.0]
    cum_lo: List[float] = [0.0]
    ch, cl = 0.0, 0.0
    for i in range(n - 1):
        dxh, dxl = _dd_two_sum(float(pts_xy[i + 1, 0]), -float(pts_xy[i, 0]))
        dyh, dyl = _dd_two_sum(float(pts_xy[i + 1, 1]), -float(pts_xy[i, 1]))
        sh, sl = _dd_hypot((dxh, dxl), (dyh, dyl))
        dx_hi.append(dxh)
        dx_lo.append(dxl)
        dy_hi.append(dyh)
        dy_lo.append(dyl)
        seg_hi.append(sh)
        seg_lo.append(sl)
        ch, cl = _dd_add(ch, cl, sh, sl)
        cum_hi.append(ch)
        cum_lo.append(cl)
    return (
        pts_xy,
        ox,
        oy,
        rx_hi,
        rx_lo,
        ry_hi,
        ry_lo,
        dx_hi,
        dx_lo,
        dy_hi,
        dy_lo,
        seg_hi,
        seg_lo,
        cum_hi,
        cum_lo,
        max_abs_rel,
    )


def _interp_local_fast(data: _ExactPolylineData, s: float) -> Tuple[float, float]:
    """Fast local-origin float64 interpolation for moderate-extent polylines (~1e-15 accuracy)."""
    rx_hi = data[3]
    ry_hi = data[5]
    cum_hi = data[13]
    n = len(rx_hi)
    if n == 0 or s <= 0.0:
        return 0.0, 0.0
    if s >= cum_hi[-1]:
        return rx_hi[-1], ry_hi[-1]
    n_seg = n - 1
    idx = bisect.bisect_right(cum_hi, s) - 1
    if idx < 0:
        idx = 0
    elif idx >= n_seg:
        idx = n_seg - 1
    sh = data[11][idx]
    if sh <= 0.0:
        return rx_hi[idx], ry_hi[idx]
    t = (s - cum_hi[idx]) / sh
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return rx_hi[idx] + t * data[7][idx], ry_hi[idx] + t * data[9][idx]


def _interp_local_dd(data: _ExactPolylineData, s_hi: float, s_lo: float) -> Tuple[_DD, _DD]:
    """Interpolate local DoubleDouble offset (x - ox, y - oy) at exact arc length (s_hi, s_lo)."""
    _, _, _, rx_hi, rx_lo, ry_hi, ry_lo, dx_hi, dx_lo, dy_hi, dy_lo, seg_hi, seg_lo, cum_hi, cum_lo, _ = data
    n = len(rx_hi)
    if n == 0 or s_hi < 0.0 or (s_hi == 0.0 and s_lo <= 0.0):
        return (0.0, 0.0), (0.0, 0.0)
    total_dd = (cum_hi[-1], cum_lo[-1])
    if _dd_le(total_dd, (s_hi, s_lo)):
        return (rx_hi[-1], rx_lo[-1]), (ry_hi[-1], ry_lo[-1])

    n_seg = n - 1
    idx = bisect.bisect_right(cum_hi, s_hi) - 1
    if idx < 0:
        idx = 0
    elif idx >= n_seg:
        idx = n_seg - 1
    s_dd = (s_hi, s_lo)
    while idx > 0 and _dd_lt(s_dd, (cum_hi[idx], cum_lo[idx])):
        idx -= 1
    while idx < n_seg - 1 and not _dd_lt(s_dd, (cum_hi[idx + 1], cum_lo[idx + 1])):
        idx += 1

    sh = seg_hi[idx]
    if sh <= 0.0:
        return (rx_hi[idx], rx_lo[idx]), (ry_hi[idx], ry_lo[idx])

    rem_h, rem_l = _dd_sub(s_hi, s_lo, cum_hi[idx], cum_lo[idx])
    t_h, t_l = _dd_div(rem_h, rem_l, sh, seg_lo[idx])
    if t_h < 0.0 or (t_h == 0.0 and t_l < 0.0):
        t_h, t_l = 0.0, 0.0
    elif t_h > 1.0 or (t_h == 1.0 and t_l > 0.0):
        t_h, t_l = 1.0, 0.0
    ox_h, ox_l = _dd_mul(t_h, t_l, dx_hi[idx], dx_lo[idx])
    oy_h, oy_l = _dd_mul(t_h, t_l, dy_hi[idx], dy_lo[idx])
    lx = _dd_add(rx_hi[idx], rx_lo[idx], ox_h, ox_l)
    ly = _dd_add(ry_hi[idx], ry_lo[idx], oy_h, oy_l)
    return lx, ly


@lru_cache(maxsize=4096)
def _build_algo_polyline_cap(polyline: LineString) -> Any:
    """Build and cache a C++20 float64 AlgoPolylineIndex PyCapsule for a LineString."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    build_fn = getattr(cpp, "build_algo_polyline_index_c", None)
    if build_fn is None:
        return None
    coords = shapely.get_coordinates(polyline)
    pts_xy = np.ascontiguousarray(coords[:, :2], dtype=np.float64)
    return build_fn(pts_xy)


@lru_cache(maxsize=4096)
def _build_exact_polyline_cap(polyline: LineString) -> Any:
    """Build and cache a C++20 106-bit DD ExactPolylineIndex PyCapsule for a LineString."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    build_fn = getattr(cpp, "build_exact_polyline_index_c", None)
    if build_fn is None:
        return None
    coords = shapely.get_coordinates(polyline)
    pts_xy = np.ascontiguousarray(coords[:, :2], dtype=np.float64)
    return build_fn(pts_xy)


def _project_point_exact_fast(pts_xy: npt.NDArray[np.float64], px: float, py: float) -> float:
    """Fast dispatch to C++20 polyline_project_point_exact_c when pts_xy is already contiguous float64[K, 2]."""
    if math.isnan(px) or math.isnan(py):
        return math.nan
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        fn = getattr(cpp, "polyline_project_point_exact_c", None)
        if fn is not None:
            return float(fn(pts_xy, px, py))
    return exact_polyline_project_point(pts_xy, px, py)


class NuPlanPolylineMapObject(PolylineMapObject):
    """
    NuPlanMap implementation of Polyline Map Object.
    """

    def __init__(
        self,
        polyline: Series,
        distance_for_curvature_estimation: float = 2.0,
        distance_for_heading_estimation: float = 0.5,
    ):
        """
        Constructor of polyline map layer.
        :param polyline: a pandas series representing the polyline.
        :param distance_for_curvature_estimation: [m] distance of the split between 3-points curvature estimation.
        :param distance_for_heading_estimation: [m] distance between two points on the polyline to calculate
                                                    the relative heading.
        """
        super().__init__(polyline["fid"])
        self._polyline: LineString = polyline.geometry
        assert self._polyline.length > 0.0, "The length of the polyline has to be greater than 0!"

        self._distance_for_curvature_estimation = distance_for_curvature_estimation
        self._distance_for_heading_estimation = distance_for_heading_estimation
        self._exact_data: Optional[_ExactPolylineData] = None
        self._exact_cpp_cap: Any = None
        self._algo_cpp_cap: Any = None

    @classmethod
    def _from_fid_and_geom(
        cls,
        fid: str,
        polyline: LineString,
        distance_for_curvature_estimation: float = 2.0,
        distance_for_heading_estimation: float = 0.5,
        length_verified: bool = False,
    ) -> "NuPlanPolylineMapObject":
        """Fast internal constructor bypassing ``pd.Series`` extraction."""
        if not length_verified:
            assert polyline.length > 0.0, "The length of the polyline has to be greater than 0!"
        obj = cls.__new__(cls)
        obj._id = fid
        obj._polyline = polyline
        obj._distance_for_curvature_estimation = distance_for_curvature_estimation
        obj._distance_for_heading_estimation = distance_for_heading_estimation
        obj._exact_data = None
        obj._exact_cpp_cap = None
        obj._algo_cpp_cap = None
        return obj

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_exact_cpp_cap"] = None
        state["_algo_cpp_cap"] = None
        state["_exact_data"] = None
        return state

    def _ensure_algo_cpp_cap(self) -> Tuple[Any, Any]:
        cpp = get_fast_sim_cpp()
        if cpp is None:
            return None, None
        cap = getattr(self, "_algo_cpp_cap", None)
        if cap is None:
            cap = _build_algo_polyline_cap(self._polyline)
            self._algo_cpp_cap = cap
        return cpp, cap

    def _ensure_exact_cpp_cap(self) -> Tuple[Any, Any]:
        cpp = get_fast_sim_cpp()
        if cpp is None:
            return None, None
        cap = self._exact_cpp_cap
        if cap is None:
            cap = _build_exact_polyline_cap(self._polyline)
            self._exact_cpp_cap = cap
        return cpp, cap

    def _ensure_exact_data(self) -> _ExactPolylineData:
        data = self._exact_data
        if data is not None:
            return data
        data = _build_exact_polyline_data(self._polyline)
        self._exact_data = data
        return data

    @property
    def linestring(self) -> LineString:
        """Inherited from superclass."""
        return self._polyline

    @property
    def length(self) -> float:
        """Inherited from superclass."""
        if is_exact_math_mode():
            cpp, cap = self._ensure_exact_cpp_cap()
            if cap is not None:
                return float(cpp.exact_polyline_index_length_c(cap))
            data = self._ensure_exact_data()
            return float(data[13][-1])
        return float(self._polyline.length)

    @cached_property
    def discrete_path(self) -> List[StateSE2]:
        """Inherited from superclass."""
        return cast(List[StateSE2], extract_discrete_polyline(self._polyline))

    def get_nearest_arc_length_from_position(self, point: Point2D) -> float:
        """Inherited from superclass."""
        if is_exact_math_mode():
            cpp, cap = self._ensure_exact_cpp_cap()
            if cap is not None:
                return float(cpp.exact_polyline_index_project_c(cap, float(point.x), float(point.y)))
            data = self._ensure_exact_data()
            return _project_point_exact_fast(data[0], float(point.x), float(point.y))
        if is_fast_enabled():
            cpp, cap = self._ensure_algo_cpp_cap()
            if cap is not None:
                return float(cpp.algo_polyline_index_project_c(cap, float(point.x), float(point.y)))
        if _SHAPELY_LINE_LOCATE_SCALAR is not None and _SHAPELY_POINTS is not None and is_fast_enabled():
            buf = getattr(_PT_BUF_TLS, "buf", None)
            if buf is None:
                buf = np.empty(2, dtype=np.float64)
                _PT_BUF_TLS.buf = buf
            buf[0] = point.x
            buf[1] = point.y
            return float(_SHAPELY_LINE_LOCATE_SCALAR(self._polyline, _SHAPELY_POINTS(buf, 0)))
        return self._polyline.project(Point(point.x, point.y))  # type: ignore

    def get_nearest_pose_from_position(self, point: Point2D) -> StateSE2:
        """Inherited from superclass."""
        if is_exact_math_mode():
            cpp, cap = self._ensure_exact_cpp_cap()
            if cap is not None:
                gx, gy, hdg = cpp.exact_polyline_index_nearest_pose_c(
                    cap, float(point.x), float(point.y), float(self._distance_for_heading_estimation)
                )
                return StateSE2(gx, gy, hdg)
            data = self._ensure_exact_data()
            pts_xy, ox, oy = data[0], data[1], data[2]
            arc_length = _project_point_exact_fast(pts_xy, float(point.x), float(point.y))
            if not math.isfinite(arc_length):
                return StateSE2(math.nan, math.nan, math.nan)
            dh = float(self._distance_for_heading_estimation)
            total_hi = data[13][-1]
            total_lo = data[14][-1]
            if (
                max(data[15], total_hi) <= 64.0 * dh
                and dh > 0.0
                and (arc_length <= total_hi - dh or (arc_length >= total_hi and total_hi >= dh))
            ):
                lx1, ly1 = _interp_local_fast(data, arc_length)
                lx2, ly2 = _interp_local_fast(data, arc_length + dh)
                vx = lx2 - lx1
                vy = ly2 - ly1
                if vx == 0.0 and vy == 0.0:
                    lx2, ly2 = _interp_local_fast(data, (total_hi if arc_length >= total_hi else arc_length) - dh)
                    vx = lx1 - lx2
                    vy = ly1 - ly2
                if vx * vx + vy * vy >= 0.25 * dh * dh:
                    return StateSE2(ox + lx1, oy + ly1, math.atan2(vy, vx))
            if arc_length >= total_hi:
                s1h, s1l = total_hi, total_lo
                p1x = (data[3][-1], data[4][-1]) if data[3] else (0.0, 0.0)
                p1y = (data[5][-1], data[6][-1]) if data[5] else (0.0, 0.0)
            elif arc_length <= 0.0:
                s1h, s1l = 0.0, 0.0
                p1x = (0.0, 0.0)
                p1y = (0.0, 0.0)
            else:
                s1h, s1l = arc_length, 0.0
                p1x, p1y = _interp_local_dd(data, s1h, s1l)
            gx1 = _dd_add(ox, 0.0, p1x[0], p1x[1])[0]
            gy1 = _dd_add(oy, 0.0, p1y[0], p1y[1])[0]
            s2h, s2l = _dd_add(s1h, s1l, dh, 0.0)
            p2x, p2y = _interp_local_dd(data, s2h, s2l)
            vx_h, _ = _dd_sub(p2x[0], p2x[1], p1x[0], p1x[1])
            vy_h, _ = _dd_sub(p2y[0], p2y[1], p1y[0], p1y[1])
            if vx_h == 0.0 and vy_h == 0.0:
                s2h, s2l = _dd_sub(s1h, s1l, dh, 0.0)
                p2x, p2y = _interp_local_dd(data, s2h, s2l)
                vx_h, _ = _dd_sub(p1x[0], p1x[1], p2x[0], p2x[1])
                vy_h, _ = _dd_sub(p1y[0], p1y[1], p2y[0], p2y[1])
            return StateSE2(gx1, gy1, math.atan2(vy_h, vx_h))

        if is_fast_enabled():
            cpp, cap = self._ensure_algo_cpp_cap()
            if cap is not None:
                nearest_fn = getattr(cpp, "algo_polyline_index_nearest_pose_c", None)
                if nearest_fn is not None:
                    gx, gy, hdg = nearest_fn(
                        cap, float(point.x), float(point.y), float(self._distance_for_heading_estimation)
                    )
                    return StateSE2(gx, gy, hdg)

        arc_length = self.get_nearest_arc_length_from_position(point)
        state1 = self._polyline.interpolate(arc_length)
        state2 = self._polyline.interpolate(arc_length + self._distance_for_heading_estimation)

        if state1 == state2:
            # Handle the case where the queried position (state1) is at the end of the baseline path
            state2 = self._polyline.interpolate(arc_length - self._distance_for_heading_estimation)
            heading = _get_heading(state2, state1)
        else:
            heading = _get_heading(state1, state2)

        return StateSE2(state1.x, state1.y, heading)

    def get_curvature_at_arc_length(self, arc_length: float) -> float:
        """Inherited from superclass."""
        if is_exact_math_mode():
            s_val = float(arc_length)
            cpp, cap = self._ensure_exact_cpp_cap()
            if cap is not None:
                total_hi = float(cpp.exact_polyline_index_length_c(cap))
                assert 0.0 <= s_val <= total_hi
                return float(
                    cpp.exact_polyline_index_curvature_c(
                        cap, s_val, float(self._distance_for_curvature_estimation)
                    )
                )
            data = self._ensure_exact_data()
            total_hi, total_lo = data[13][-1], data[14][-1]
            assert 0.0 <= s_val <= total_hi
            d = float(self._distance_for_curvature_estimation)
            two_d = 2.0 * d
            if total_hi < two_d or (total_hi == two_d and total_lo < 0.0):
                s1 = (0.0, 0.0)
                s2 = (0.5 * total_hi, 0.5 * total_lo)
                s3 = (total_hi, total_lo)
            elif s_val - d < 0.0:
                s1 = (0.0, 0.0)
                s2 = (d, 0.0)
                s3 = (two_d, 0.0)
            elif _dd_lt((total_hi, total_lo), _dd_add(s_val, 0.0, d, 0.0)):
                s1 = _dd_sub(total_hi, total_lo, two_d, 0.0)
                s2 = _dd_sub(total_hi, total_lo, d, 0.0)
                s3 = (total_hi, total_lo)
            else:
                s1 = _dd_sub(s_val, 0.0, d, 0.0)
                s2 = (s_val, 0.0)
                s3 = _dd_add(s_val, 0.0, d, 0.0)
            p1x, p1y = _interp_local_dd(data, s1[0], s1[1])
            p2x, p2y = _interp_local_dd(data, s2[0], s2[1])
            p3x, p3y = _interp_local_dd(data, s3[0], s3[1])
            v12x = _dd_sub(p2x[0], p2x[1], p1x[0], p1x[1])
            v12y = _dd_sub(p2y[0], p2y[1], p1y[0], p1y[1])
            v23x = _dd_sub(p3x[0], p3x[1], p2x[0], p2x[1])
            v23y = _dd_sub(p3y[0], p3y[1], p2y[0], p2y[1])
            v13x = _dd_sub(p3x[0], p3x[1], p1x[0], p1x[1])
            v13y = _dd_sub(p3y[0], p3y[1], p1y[0], p1y[1])
            c1 = _dd_mul(v12x[0], v12x[1], v13y[0], v13y[1])
            c2 = _dd_mul(v12y[0], v12y[1], v13x[0], v13x[1])
            cross = _dd_sub(c1[0], c1[1], c2[0], c2[1])
            cross2 = _dd_mul(cross[0], cross[1], cross[0], cross[1])
            surface_2_hi = 4.0 * cross2[0]
            if surface_2_hi < 1e-6:
                return 0.0
            a = _dd_hypot(v12x, v12y)
            b = _dd_hypot(v23x, v23y)
            c = _dd_hypot(v13x, v13y)
            ab = _dd_mul(a[0], a[1], b[0], b[1])
            den = _dd_mul(ab[0], ab[1], c[0], c[1])
            if abs(den[0]) <= 1e-8:
                return 0.0
            curv = _dd_div(2.0 * cross[0], 2.0 * cross[1], den[0], den[1])
            return float(curv[0])

        curvature = estimate_curvature_along_path(self._polyline, arc_length, self._distance_for_curvature_estimation)

        return float(curvature)
