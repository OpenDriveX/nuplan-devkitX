"""Closed-loop metric evaluation and metric-file aggregation accelerators."""

from __future__ import annotations

import decimal
import math
import sys
import threading
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple, Type

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_exact_math_mode

if TYPE_CHECKING:
    import pandas as pd

from nuplan._fast.exact_math import exact_agent_relative_angle, exact_swept_obb_ttc_polar
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox, in_collision
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import SemanticMapLayer


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "pd":
        import pandas as pd

        globals()["pd"] = pd
        return pd
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"pd"})

_RAD_30 = float(np.deg2rad(30))
_RAD_150 = float(np.deg2rad(150))
_EMPTY_F64 = np.empty((0,), dtype=np.float64)
_EMPTY_OBJ = np.empty((0,), dtype=object)

_SAVGOL_LOCK = threading.Lock()
_SAVGOL_COEFFS_CACHE: Dict[Tuple[int, int, int, float, type], npt.NDArray[np.float64]] = {}
_SAVGOL_EXACT_CACHE: Dict[
    Tuple[int, int, int, float],
    Tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
] = {}


def _exact_savgol_operators(
    w: int,
    p: int,
    d: int,
    dt: float,
) -> Tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Compute 106-bit DoubleDouble Savitzky-Golay interior & edge operators for ANY odd or even ``w >= 2``.

    Uses discrete orthogonal Gram polynomials in 64-digit ``decimal.Decimal`` arithmetic (zero Vandermonde
    ill-conditioning) and splits every exact operator entry into a non-overlapping ``(hi, lo)`` float64 pair
    so subsequent DoubleDouble convolution achieves <= 1e-15 accuracy regardless of UTM offsets, huge linear
    ramps, wide windows, or high polynomial order.
    """
    halflen = w // 2
    with decimal.localcontext() as ctx:
        ctx.prec = 64
        D = decimal.Decimal
        half_pos = D(w - 1) / D(2)
        ts = [D(k) - half_pos for k in range(w)]
        # Monic discrete orthogonal Gram polynomials on {ts[0], ..., ts[w-1]}.
        # Because ts is strictly symmetric around 0 for BOTH odd and even w, all alpha_j == 0 identically.
        phi: List[List[decimal.Decimal]] = [[D(1)] * w]
        norms: List[decimal.Decimal] = [D(w)]
        betas: List[decimal.Decimal] = [D(0)]
        if p >= 1:
            phi1 = list(ts)
            phi.append(phi1)
            n1 = sum((v * v for v in phi1), D(0))
            norms.append(n1)
            betas.append(n1 / norms[0])
        for j in range(1, p):
            bj = betas[j]
            pj = phi[j]
            pjm1 = phi[j - 1]
            pjp1 = [ts[k] * pj[k] - bj * pjm1[k] for k in range(w)]
            phi.append(pjp1)
            njp1 = sum((v * v for v in pjp1), D(0))
            norms.append(njp1)
            betas.append(njp1 / norms[j])

        scale = D(1) / (D.from_float(dt) ** d) if d > 0 else D(1)

        def coeffs_at_dd(z: decimal.Decimal) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            deriv = [[D(0)] * (d + 1) for _ in range(p + 1)]
            deriv[0][0] = D(1)
            if p >= 1:
                deriv[1][0] = z
                if d >= 1:
                    deriv[1][1] = D(1)
            for j in range(1, p):
                bj = betas[j]
                dj = deriv[j]
                djm1 = deriv[j - 1]
                djp1 = deriv[j + 1]
                djp1[0] = z * dj[0] - bj * djm1[0]
                for r in range(1, d + 1):
                    djp1[r] = z * dj[r] + D(r) * dj[r - 1] - bj * djm1[r]
            weights = [deriv[j][d] / norms[j] for j in range(p + 1)]
            out_hi = np.empty(w, dtype=np.float64)
            out_lo = np.empty(w, dtype=np.float64)
            for k in range(w):
                acc = D(0)
                for j in range(d, p + 1):
                    acc += weights[j] * phi[j][k]
                val = acc * scale
                hi = float(val)
                lo = float(val - D.from_float(hi))
                out_hi[k] = hi
                out_lo[k] = lo
            return out_hi, out_lo

        c_hi, c_lo = coeffs_at_dd(D(0))
        el_hi = np.empty((halflen, w), dtype=np.float64)
        el_lo = np.empty((halflen, w), dtype=np.float64)
        for i in range(halflen):
            el_hi[i], el_lo[i] = coeffs_at_dd(ts[i])
        sign = -1.0 if (d & 1) else 1.0
        er_hi = np.ascontiguousarray(sign * el_hi[::-1, ::-1], dtype=np.float64)
        er_lo = np.ascontiguousarray(sign * el_lo[::-1, ::-1], dtype=np.float64)
    return (
        np.ascontiguousarray(c_hi, dtype=np.float64),
        np.ascontiguousarray(c_lo, dtype=np.float64),
        np.ascontiguousarray(el_hi, dtype=np.float64),
        np.ascontiguousarray(el_lo, dtype=np.float64),
        er_hi,
        er_lo,
    )


def _dd_dot_last_axis_np(
    x: npt.NDArray[np.float64],
    c_hi: npt.NDArray[np.float64],
    c_lo: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Vectorized 106-bit DoubleDouble dot product ``sum_k x[..., k] * (c_hi[k] + c_lo[k])``."""
    split = 134217729.0  # 2^27 + 1 (Veltkamp-Dekker exact split)
    p_hi = x * c_hi
    cx = split * x
    xh = cx - (cx - x)
    xl = x - xh
    cc = split * c_hi
    ch = cc - (cc - c_hi)
    cl = c_hi - ch
    p_lo = (((xh * ch - p_hi) + xh * cl + xl * ch) + xl * cl) + x * c_lo
    # Normalize each term via TwoSum before Knuth TwoSum accumulation
    t_hi = p_hi + p_lo
    t_lo = p_lo - (t_hi - p_hi)
    acc_hi = t_hi[..., 0].copy()
    acc_lo = t_lo[..., 0].copy()
    for k in range(1, c_hi.shape[0]):
        bh = t_hi[..., k]
        bl = t_lo[..., k]
        s = acc_hi + bh
        bb = s - acc_hi
        e = (acc_hi - (s - bb)) + (bh - bb) + (acc_lo + bl)
        acc_hi = s + e
        acc_lo = e - (acc_hi - s)
    return acc_hi + acc_lo


def _apply_exact_savgol_last_axis(
    arr: npt.NDArray[np.float64],
    w: int,
    c_hi: npt.NDArray[np.float64],
    c_lo: npt.NDArray[np.float64],
    el_hi: npt.NDArray[np.float64],
    el_lo: npt.NDArray[np.float64],
    er_hi: npt.NDArray[np.float64],
    er_lo: npt.NDArray[np.float64],
    exp_out: int = 0,
) -> npt.NDArray[np.float64]:
    """Apply cached 106-bit DoubleDouble SavGol operators along the last axis (C++20 or NumPy DD)."""
    halflen = w // 2
    is_even_w = (w & 1) == 0
    n = arr.shape[-1]

    cpp = get_fast_sim_cpp()
    apply_c = getattr(cpp, "savgol_apply_exact_c", None) if cpp is not None else None
    if apply_c is not None:
        # C++ dd_dot_f64_dd performs per-window frexp/ldexp scaling, avoiding cross-row underflow
        # when rows with extreme scales (e.g. 1e296 and 1e-305) coexist in the same 2D array.
        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        x_2d = arr_c.reshape(-1, n)
        out_2d = np.empty_like(x_2d)
        apply_c(x_2d, c_hi, c_lo, el_hi, el_lo, er_hi, er_lo, is_even_w, out_2d)
        res = out_2d.reshape(arr.shape)
        if exp_out != 0:
            return np.ldexp(res, exp_out)
        return res

    arr_c = np.ascontiguousarray(arr, dtype=np.float64)
    x_2d = arr_c.reshape(-1, n)
    out_2d = np.empty_like(x_2d)
    int_end = n - halflen
    for row_idx in range(x_2d.shape[0]):
        row = x_2d[row_idx]
        row_exp = 0
        if row.size > 0:
            abs_row = np.abs(row)
            rmax = float(np.max(abs_row))
            if not math.isfinite(rmax):
                fin = abs_row[np.isfinite(abs_row)]
                rmax = float(np.max(fin)) if fin.size > 0 else 0.0
            if rmax > 1e295 or (0.0 < rmax < 1e-295):
                _, row_exp = math.frexp(rmax)
                row = np.ldexp(row, -row_exp)
        out_row = out_2d[row_idx]
        if int_end > halflen:
            win = np.lib.stride_tricks.sliding_window_view(row, w, axis=-1)
            win_int = win[1:, :] if is_even_w else win
            out_row[halflen:int_end] = _dd_dot_last_axis_np(win_int, c_hi, c_lo)
        win_l = row[:w]
        win_r = row[-w:]
        for i in range(halflen):
            out_row[i] = _dd_dot_last_axis_np(win_l, el_hi[i], el_lo[i])
            out_row[int_end + i] = _dd_dot_last_axis_np(win_r, er_hi[i], er_lo[i])
        tot_exp = row_exp + exp_out
        if tot_exp != 0:
            out_2d[row_idx] = np.ldexp(out_row, tot_exp)
    return out_2d.reshape(arr.shape)


def fast_savgol_filter(
    x: npt.NDArray[Any],
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: Any = 1.0,
    axis: int = -1,
) -> npt.NDArray[Any]:
    """Cached-coefficient Savitzky-Golay filter (bit-exact in bit_exact mode, 106-bit DD Gram-exact in math_exact)."""
    arr = np.asarray(x)
    exact = is_exact_math_mode()
    if exact:
        if arr.dtype != np.float64:
            arr = arr.astype(np.float64)
    elif arr.dtype != np.float64 and arr.dtype != np.float32:
        arr = arr.astype(np.float64)
    if (
        isinstance(window_length, bool)
        or not isinstance(window_length, (int, np.integer))
        or isinstance(polyorder, bool)
        or not isinstance(polyorder, (int, np.integer))
        or isinstance(deriv, bool)
        or not isinstance(deriv, (int, np.integer))
        or isinstance(axis, bool)
        or not isinstance(axis, (int, np.integer))
    ):
        from scipy.signal import savgol_filter

        return savgol_filter(arr, window_length=window_length, polyorder=polyorder, deriv=deriv, delta=delta, axis=axis)
    w = int(window_length)
    p = int(polyorder)
    d = int(deriv)
    dt = float(delta)
    if w > arr.shape[axis] or p >= w or w < 1 or d < 0:
        from scipy.signal import savgol_filter

        return savgol_filter(arr, window_length=w, polyorder=p, deriv=d, delta=delta, axis=axis)

    if exact or (
        arr.dtype == np.float64
        and math.isfinite(dt)
        and dt > 0.0
        and w >= 2
        and "scipy.signal" not in sys.modules
        and get_fast_sim_cpp() is not None
    ):
        if not math.isfinite(dt) or dt <= 0.0:
            from scipy.signal import savgol_filter

            return savgol_filter(arr, window_length=w, polyorder=p, deriv=d, delta=delta, axis=axis)
        if d > p:
            return np.zeros(arr.shape, dtype=np.float64)
        if w == 1:
            return arr.copy()
        if d > 0:
            m_dt, exp_dt = math.frexp(dt)
            exp_out = -d * exp_dt
        else:
            m_dt = 1.0
            exp_out = 0
        exact_key = (w, p, d, m_dt)
        ops = _SAVGOL_EXACT_CACHE.get(exact_key)
        if ops is None:
            ops = _exact_savgol_operators(w, p, d, m_dt)
            with _SAVGOL_LOCK:
                if len(_SAVGOL_EXACT_CACHE) > 256:
                    _SAVGOL_EXACT_CACHE.clear()
                _SAVGOL_EXACT_CACHE[exact_key] = ops
        c_hi, c_lo, el_hi, el_lo, er_hi, er_lo = ops
        norm_axis = axis % arr.ndim
        if norm_axis == arr.ndim - 1:
            return _apply_exact_savgol_last_axis(arr, w, c_hi, c_lo, el_hi, el_lo, er_hi, er_lo, exp_out=exp_out)
        work = np.moveaxis(arr, norm_axis, -1)
        out = _apply_exact_savgol_last_axis(work, w, c_hi, c_lo, el_hi, el_lo, er_hi, er_lo, exp_out=exp_out)
        return np.moveaxis(out, -1, norm_axis)

    if w % 2 == 0:
        from scipy.signal import savgol_filter

        return savgol_filter(arr, window_length=w, polyorder=p, deriv=d, delta=delta, axis=axis)

    from scipy.ndimage import convolve1d
    from scipy.signal import savgol_coeffs
    from scipy.signal._savitzky_golay import _fit_edges_polyfit

    coeff_key = (w, p, d, dt, type(delta))
    coeffs = _SAVGOL_COEFFS_CACHE.get(coeff_key)
    if coeffs is None:
        c = savgol_coeffs(w, p, deriv=d, delta=delta)
        with _SAVGOL_LOCK:
            if len(_SAVGOL_COEFFS_CACHE) > 256:
                _SAVGOL_COEFFS_CACHE.clear()
            _SAVGOL_COEFFS_CACHE[coeff_key] = c
        coeffs = c

    y = convolve1d(arr, coeffs, axis=axis, mode="constant")
    # Preserve exact delta type (e.g. np.float64 vs Python float) for NEP-50 bit-exactness on float32 arrays.
    _fit_edges_polyfit(arr, w, p, d, delta, axis, y)
    return y


def fast_find_new_collisions(
    ego_state: EgoState,
    observation: Any,
    collided_track_ids: Set[str],
    ego_delta_v_fn: Callable[[EgoState, Any], float],
    get_collision_type_fn: Callable[[EgoState, Any], Any],
    collision_data_cls: Type[Any],
) -> Tuple[Set[str], Dict[str, Any]]:
    """Broadphase-prefiltered collision detection (C++ exact batch SAT in exact mode, bit-exact in bit_exact mode)."""
    collisions_id_data: Dict[str, Any] = {}
    ego_box = ego_state.car_footprint.oriented_box
    ec = ego_box._center
    ex = ec.x
    ey = ec.y
    cpp = get_fast_sim_cpp()
    find_c = (
        getattr(cpp, "find_new_collisions_exact_c" if is_exact_math_mode() else "find_new_collisions_algo_c", None)
        if cpp is not None
        else None
    )
    if find_c is not None:
        objs = observation.tracked_objects.tracked_objects
        hits = find_c(ex, ey, ec.heading, ego_box._width, ego_box._length, collided_track_ids, objs)
        for tok, tracked_object in hits:
            if tok in collided_track_ids:
                continue
            collided_track_ids.add(tok)
            collision_delta_v = ego_delta_v_fn(ego_state, tracked_object)
            collision_type = get_collision_type_fn(ego_state, tracked_object)
            collisions_id_data[tok] = collision_data_cls(
                collision_delta_v, collision_type, tracked_object.tracked_object_type
            )
        return collided_track_ids, collisions_id_data
    ego_r = 0.5 * math.hypot(ego_box._width, ego_box._length)
    for tracked_object in observation.tracked_objects:
        tok = tracked_object._metadata.track_token
        if tok in collided_track_ids:
            continue
        tbox = tracked_object._box
        tc = tbox._center
        ddx = ex - tc.x
        ddy = ey - tc.y
        r_bound = ego_r + 0.5 * (abs(tbox._width) + abs(tbox._length)) + 1e-9
        if math.isfinite(r_bound) and (
            abs(ddx) > r_bound or abs(ddy) > r_bound or (r_bound < 1e150 and ddx * ddx + ddy * ddy > r_bound * r_bound)
        ):
            continue
        if in_collision(ego_box, tbox):
            collided_track_ids.add(tok)
            collision_delta_v = ego_delta_v_fn(ego_state, tracked_object)
            collision_type = get_collision_type_fn(ego_state, tracked_object)
            collisions_id_data[tok] = collision_data_cls(
                collision_delta_v, collision_type, tracked_object.tracked_object_type
            )
    return collided_track_ids, collisions_id_data


def fast_extract_tracks_info_excluding_collided_tracks(
    ego_states: List[EgoState],
    ego_timestamps: npt.NDArray[np.int64],
    observations: List[Any],
    collision_time_dict: Dict[int, List[str]],
    timestamps_in_common_or_connected_route_objs: List[int],
    map_api: AbstractMap,
    active_timestamps_mask: Optional[List[bool]] = None,
) -> Tuple[List[npt.NDArray[np.float64]], List[npt.NDArray[np.float64]], List[npt.NDArray[Any]]]:
    """Fast scalar-math track filtering for TTC matching ``extract_tracks_info_excluding_collided_tracks``."""
    collided_track_ids: Set[str] = set()
    history_tracks_poses: List[npt.NDArray[np.float64]] = []
    history_tracks_speed: List[npt.NDArray[np.float64]] = []
    history_tracks_boxes: List[npt.NDArray[Any]] = []

    common_or_connected_ts_set = set(timestamps_in_common_or_connected_route_objs)
    sqrt = math.sqrt
    cos = math.cos
    sin = math.sin
    rad30 = _RAD_30
    rad150 = _RAD_150
    exact = is_exact_math_mode()
    av_buf = np.empty(2, dtype=np.float64)
    ev_buf = np.empty(2, dtype=np.float64)

    for idx, (ego_state, timestamp, observation) in enumerate(zip(ego_states, ego_timestamps, observations)):
        new_collided = collision_time_dict.get(timestamp)
        if new_collided:
            collided_track_ids.update(new_collided)
        if active_timestamps_mask is not None and not active_timestamps_mask[idx]:
            history_tracks_poses.append(_EMPTY_F64)
            history_tracks_speed.append(_EMPTY_F64)
            history_tracks_boxes.append(_EMPTY_OBJ)
            continue

        ego_not_in_common = timestamp not in common_or_connected_ts_set
        ego_rear_axle = ego_state.rear_axle
        ex = ego_rear_axle.x
        ey = ego_rear_axle.y
        eh = ego_rear_axle.heading
        if math.isfinite(eh):
            ch = cos(eh)
            sh = sin(eh)
        else:
            ch = math.nan
            sh = math.nan
        ego_in_intersection: Optional[bool] = None

        poses_list: List[Tuple[float, float, float]] = []
        vel_x_list: List[float] = []
        vel_y_list: List[float] = []
        vel_objs: List[Any] = []
        boxes_list: List[OrientedBox] = []
        has_agent = False
        all_f64_vel = True
        _f64_vel_types = (float, int, np.float64)

        for tracked_object in observation.tracked_objects:
            tok = tracked_object._metadata.track_token
            if tok in collided_track_ids:
                continue
            tbox = tracked_object._box
            oc = tbox._center
            dx = oc.x - ex
            dy = oc.y - ey
            if exact:
                if dx == 0.0 and dy == 0.0:
                    ahead = False
                    not_behind = True
                else:
                    ang = exact_agent_relative_angle(float(ex), float(ey), float(eh), float(oc.x), float(oc.y))
                    ahead = ang < rad30
                    not_behind = not (ang > rad150)
            else:
                norm = sqrt(dx * dx + dy * dy)
                if norm == 0.0:
                    ahead = False
                    not_behind = True
                else:
                    dot = ch * (dx / norm) + sh * (dy / norm)
                    if 0.86603 < dot < 0.999999999999:
                        ahead = True
                        not_behind = True
                    elif -0.86602 < dot < 0.86602:
                        ahead = False
                        not_behind = True
                    elif -0.999999999999 < dot < -0.86603:
                        ahead = False
                        not_behind = False
                    else:
                        # Borderline near +/-1.0 or +/-cos(30 deg): match upstream NumPy/BLAS arithmetic bit-for-bit.
                        av_buf[0] = dx
                        av_buf[1] = dy
                        ev_buf[0] = np.cos(eh)
                        ev_buf[1] = np.sin(eh)
                        ang = float(np.arccos(np.dot(ev_buf, av_buf / np.linalg.norm(av_buf))))
                        ahead = ang < rad30
                        not_behind = not (ang > rad150)

            if ahead:
                keep = True
            elif ego_not_in_common:
                keep = not_behind
            else:
                if ego_in_intersection is None:
                    ego_in_intersection = map_api.is_in_layer(ego_rear_axle, layer=SemanticMapLayer.INTERSECTION)
                keep = ego_in_intersection and not_behind

            if keep:
                poses_list.append((oc.x, oc.y, oc.heading))
                if isinstance(tracked_object, Agent):
                    has_agent = True
                    vel = tracked_object._velocity
                    vx = vel.x
                    vy = vel.y
                    if not exact and (type(vx) not in _f64_vel_types or type(vy) not in _f64_vel_types):
                        all_f64_vel = False
                    vel_x_list.append(vx)
                    vel_y_list.append(vy)
                    vel_objs.append(vel)
                else:
                    vel_x_list.append(0.0)
                    vel_y_list.append(0.0)
                    vel_objs.append(None)
                boxes_list.append(tbox)

        n_kept = len(boxes_list)
        if n_kept:
            history_tracks_poses.append(np.asarray(poses_list, dtype=np.float64))
            if has_agent:
                if all_f64_vel:
                    history_tracks_speed.append(
                        np.hypot(np.asarray(vel_x_list, dtype=np.float64), np.asarray(vel_y_list, dtype=np.float64))
                    )
                else:
                    history_tracks_speed.append(
                        np.array([v.magnitude() if v is not None else 0 for v in vel_objs])
                    )
            else:
                history_tracks_speed.append(np.zeros(n_kept, dtype=np.int64))
            b_arr = np.empty(n_kept, dtype=object)
            b_arr[:] = boxes_list
            history_tracks_boxes.append(b_arr)
        else:
            history_tracks_poses.append(_EMPTY_F64)
            history_tracks_speed.append(_EMPTY_F64)
            history_tracks_boxes.append(_EMPTY_OBJ)

    return history_tracks_poses, history_tracks_speed, history_tracks_boxes


def fast_get_relevant_tracks(
    ego_box: OrientedBox,
    ego_pose: npt.NDArray[np.float64],
    ego_dx: float,
    ego_dy: float,
    tracks_boxes: npt.NDArray[Any],
    tracks_poses: npt.NDArray[np.float64],
    tracks_dxy: npt.NDArray[np.float64],
    time_step_size: float,
    time_horizon: float,
) -> npt.NDArray[np.int64]:
    """Broadphase-prefiltered elongated-box intersection for TTC track selection."""
    steps = time_horizon / time_step_size
    half_steps = steps / 2.0
    hypot = math.hypot
    ego_cx = half_steps * ego_dx + float(ego_pose[0])
    ego_cy = half_steps * ego_dy + float(ego_pose[1])
    ego_h = float(ego_pose[2])
    # Exact upstream associativity and np.hypot for ego elongated box length.
    ego_el_len = float(
        ego_box._length + np.hypot(ego_dx * time_horizon / time_step_size, ego_dy * time_horizon / time_step_size)
    )
    ego_r = 0.5 * hypot(ego_box._width, ego_el_len)

    px_list = tracks_poses[:, 0].tolist()
    py_list = tracks_poses[:, 1].tolist()
    ph_list = tracks_poses[:, 2].tolist()
    dx_list = tracks_dxy[:, 0].tolist()
    dy_list = tracks_dxy[:, 1].tolist()

    ego_elongated_box: Optional[OrientedBox] = None
    relevant_indices: List[int] = []
    for idx, track_box in enumerate(tracks_boxes):
        dxi = dx_list[idx]
        dyi = dy_list[idx]
        tx_c = half_steps * dxi + px_list[idx]
        ty_c = half_steps * dyi + py_list[idx]
        t_el_len_est = float(abs(track_box._length) + hypot(dxi * steps, dyi * steps))
        r_bound = ego_r + 0.5 * (abs(track_box._width) + t_el_len_est) + 1e-6
        ddx = ego_cx - tx_c
        ddy = ego_cy - ty_c
        if math.isfinite(r_bound):
            if r_bound < 1e150 and abs(ddx) < 1e150 and abs(ddy) < 1e150:
                if ddx * ddx + ddy * ddy >= r_bound * r_bound:
                    continue
            elif hypot(ddx, ddy) >= r_bound:
                continue
        # Only tracks passing broadphase construct exact elongated boxes with upstream arithmetic.
        t_el_len = float(
            track_box._length + np.hypot(dxi * time_horizon / time_step_size, dyi * time_horizon / time_step_size)
        )
        if ego_elongated_box is None:
            ego_elongated_box = OrientedBox(
                StateSE2(ego_cx, ego_cy, ego_h),
                ego_el_len,
                ego_box._width,
                ego_box._height,
            )
        track_elongated_box = OrientedBox(
            StateSE2(tx_c, ty_c, ph_list[idx]),
            t_el_len,
            track_box._width,
            track_box._height,
        )
        if in_collision(ego_elongated_box, track_elongated_box):
            relevant_indices.append(idx)
    return np.asarray(relevant_indices, dtype=np.int64)


def fast_compute_ttc_projection(
    displacement_info: Any,
    tracks_poses: npt.NDArray[np.float64],
    tracks_boxes: npt.NDArray[Any],
    relevant_tracks_mask: npt.NDArray[np.int64],
    time_step_size: float,
    time_horizon: float,
) -> Optional[float]:
    """Broadphase-prefiltered TTC forward projection loop."""
    ego_box = displacement_info.ego_box
    ego_x = float(displacement_info.ego_pose[0])
    ego_y = float(displacement_info.ego_pose[1])
    ego_h = float(displacement_info.ego_pose[2])
    ego_dx = float(displacement_info.ego_dx)
    ego_dy = float(displacement_info.ego_dy)
    ego_r0 = 0.5 * math.hypot(ego_box._width, ego_box._length)

    rel_boxes = [tracks_boxes[int(i)] for i in relevant_tracks_mask]
    rel_poses = tracks_poses[relevant_tracks_mask].copy()
    rel_dxy = displacement_info.tracks_dxy[relevant_tracks_mask]
    rel_r_bounds = [ego_r0 + 0.5 * (abs(b._width) + abs(b._length)) + 1e-9 for b in rel_boxes]
    hypot = math.hypot

    for time_to_collision in np.arange(time_step_size, time_horizon, time_step_size):
        ego_x += ego_dx
        ego_y += ego_dy
        rel_poses[:, :2] += rel_dxy
        projected_ego_box: Optional[OrientedBox] = None
        for j, track_box in enumerate(rel_boxes):
            tx = float(rel_poses[j, 0])
            ty = float(rel_poses[j, 1])
            ddx = ego_x - tx
            ddy = ego_y - ty
            rb = rel_r_bounds[j]
            if math.isfinite(rb):
                if rb < 1e150 and abs(ddx) < 1e150 and abs(ddy) < 1e150:
                    if ddx * ddx + ddy * ddy >= rb * rb:
                        continue
                elif hypot(ddx, ddy) >= rb:
                    continue
            if projected_ego_box is None:
                projected_ego_box = OrientedBox.from_new_pose(ego_box, StateSE2(ego_x, ego_y, ego_h))
            projected_track_box = OrientedBox.from_new_pose(
                track_box, StateSE2(tx, ty, float(rel_poses[j, 2]))
            )
            if in_collision(projected_ego_box, projected_track_box):
                return float(time_to_collision)
    return None


def fast_compute_ttc_exact(
    ego_states: List[EgoState],
    ego_timestamps: npt.NDArray[np.int64],
    ego_velocities: npt.NDArray[np.float64],
    observations: List[Any],
    all_collisions: List[Any],
    timestamps_at_fault_collisions: List[int],
    timestamps_in_common_or_connected_route_objs: List[int],
    map_api: AbstractMap,
    time_horizon: float,
    stopped_speed_threshold: float,
) -> npt.NDArray[np.float64]:
    """Continuous-time analytical swept-OBB SAT TTC across the full history (<= 1e-14 s error)."""
    n_frames = len(ego_states)
    out = np.full(n_frames, np.inf, dtype=np.float64)
    at_fault_set = set(timestamps_at_fault_collisions)
    common_set = set(timestamps_in_common_or_connected_route_objs)
    collision_time_dict = {
        collision.timestamp: list(collision.collisions_id_data.keys()) for collision in all_collisions
    }
    collided_track_ids: Set[str] = set()

    cpp = get_fast_sim_cpp()
    frame_c = getattr(cpp, "compute_ttc_frame_exact_c", None) if cpp is not None else None
    rad30 = _RAD_30
    rad150 = _RAD_150

    for idx, (ego_state, ts, ego_spd, obs) in enumerate(
        zip(ego_states, ego_timestamps, ego_velocities, observations)
    ):
        ts_int = int(ts)
        new_col = collision_time_dict.get(ts_int)
        if new_col:
            collided_track_ids.update(new_col)
        if ts_int in at_fault_set:
            out[idx] = 0.0
            continue
        spd_f = float(ego_spd)
        if spd_f <= stopped_speed_threshold:
            continue

        ego_ra = ego_state.rear_axle
        include_lateral = (ts_int not in common_set) or map_api.is_in_layer(
            ego_ra, layer=SemanticMapLayer.INTERSECTION
        )
        ego_box = ego_state.car_footprint.oriented_box
        ec = ego_box._center
        objs = obs.tracked_objects.tracked_objects

        if frame_c is not None:
            ttc = frame_c(
                float(ego_ra.x),
                float(ego_ra.y),
                float(ego_ra.heading),
                float(ec.x),
                float(ec.y),
                float(ec.heading),
                float(ego_box._length),
                float(ego_box._width),
                spd_f,
                1 if include_lateral else 0,
                float(time_horizon),
                collided_track_ids,
                objs,
                Agent,
            )
            if ttc is not None:
                out[idx] = float(ttc)
            continue

        # Pure-Python <= 1e-14 analytical swept-OBB SAT fallback (106-bit DD polar velocities)
        ex, ey, eh = float(ec.x), float(ec.y), float(ec.heading)
        ego_l, ego_w = float(ego_box._length), float(ego_box._width)
        ra_x, ra_y, ra_h = float(ego_ra.x), float(ego_ra.y), float(ego_ra.heading)
        best = math.inf
        for obj in objs:
            if obj._metadata.track_token in collided_track_ids:
                continue
            tbox = obj._box
            tc = tbox._center
            ang = exact_agent_relative_angle(ra_x, ra_y, ra_h, float(tc.x), float(tc.y))
            if math.isnan(ang):
                keep = include_lateral
            elif ang < rad30:
                keep = True
            else:
                keep = include_lateral and not (ang > rad150)
            if not keep:
                continue
            tspd = float(obj.velocity.magnitude()) if isinstance(obj, Agent) else 0.0
            th = float(tc.heading)
            h_lim = time_horizon if best == math.inf else min(time_horizon, best)
            ttc_val = exact_swept_obb_ttc_polar(
                ex, ey, eh, ego_l, ego_w, spd_f,
                float(tc.x), float(tc.y), th, float(tbox._length), float(tbox._width), tspd,
                h_lim,
            )
            if ttc_val is not None and ttc_val < best:
                best = ttc_val
                if best == 0.0:
                    break
        if best < math.inf:
            out[idx] = best

    return out


def fast_compute_ttc_algo(
    ego_states: List[EgoState],
    ego_timestamps: npt.NDArray[np.int64],
    ego_velocities: npt.NDArray[np.float64],
    observations: List[Any],
    all_collisions: List[Any],
    timestamps_at_fault_collisions: List[int],
    timestamps_in_common_or_connected_route_objs: List[int],
    map_api: AbstractMap,
    time_step_size: float,
    time_horizon: float,
    stopped_speed_threshold: float,
) -> Optional[npt.NDArray[np.float64]]:
    """C++20 algo_exact discrete-step TTC matching upstream ``np.arange`` + elongated-box SAT."""
    cpp = get_fast_sim_cpp()
    frame_c = getattr(cpp, "compute_ttc_frame_algo_c", None) if cpp is not None else None
    if frame_c is None:
        return None
    n_frames = len(ego_states)
    out = np.full(n_frames, np.inf, dtype=np.float64)
    steps = np.ascontiguousarray(np.arange(time_step_size, time_horizon, time_step_size), dtype=np.float64)
    at_fault_set = set(timestamps_at_fault_collisions)
    common_set = set(timestamps_in_common_or_connected_route_objs)
    collision_time_dict = {
        collision.timestamp: list(collision.collisions_id_data.keys()) for collision in all_collisions
    }
    collided_track_ids: Set[str] = set()

    # Pre-batch INTERSECTION containment for all ego rear-axle poses in one C++ call!
    inter_mask: Optional[npt.NDArray[np.uint8]] = None
    batch_in_fn = getattr(map_api, "_batch_is_in_layer_xy", None)
    supports_batch = getattr(map_api, "_supports_batch_layer_xy", None)
    if (
        batch_in_fn is not None
        and n_frames > 0
        and (supports_batch is None or supports_batch(SemanticMapLayer.INTERSECTION))
    ):
        ixs = np.empty(n_frames, dtype=np.float64)
        iys = np.empty(n_frames, dtype=np.float64)
        for i_f, st in enumerate(ego_states):
            ra_f = st.rear_axle
            ixs[i_f] = float(ra_f.x)
            iys[i_f] = float(ra_f.y)
        inter_mask = batch_in_fn(ixs, iys, SemanticMapLayer.INTERSECTION)

    for idx, (ego_state, ts, ego_spd, obs) in enumerate(
        zip(ego_states, ego_timestamps, ego_velocities, observations)
    ):
        ts_int = int(ts)
        new_col = collision_time_dict.get(ts_int)
        if new_col:
            collided_track_ids.update(new_col)
        if ts_int in at_fault_set:
            out[idx] = 0.0
            continue
        spd_f = float(ego_spd)
        if spd_f <= stopped_speed_threshold or steps.shape[0] == 0:
            continue
        ego_ra = ego_state.rear_axle
        if ts_int not in common_set:
            include_lateral = True
        elif inter_mask is not None:
            include_lateral = bool(inter_mask[idx])
        else:
            include_lateral = map_api.is_in_layer(ego_ra, layer=SemanticMapLayer.INTERSECTION)
        ego_box = ego_state.car_footprint.oriented_box
        ec = ego_box._center
        objs = obs.tracked_objects.tracked_objects
        ttc = frame_c(
            float(ego_ra.x),
            float(ego_ra.y),
            float(ego_ra.heading),
            float(ec.x),
            float(ec.y),
            float(ec.heading),
            float(ego_box._length),
            float(ego_box._width),
            spd_f,
            1 if include_lateral else 0,
            float(time_step_size),
            float(time_horizon),
            steps,
            collided_track_ids,
            objs,
            Agent,
        )
        if ttc is not None:
            out[idx] = float(ttc)
    return out


_CONCAT_DTYPE_CACHE: Dict[Tuple[Tuple[type, ...], bool], Any] = {}
_METRIC_SCALAR_TYPES = (int, float, str, bool, np.generic, type(None))
_SIMPLE_FLOAT_TYPES = (float, np.float64)
_SIMPLE_BOOL_TYPES = (bool, np.bool_)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


class _BigIntMarker:
    """Sentinel type key for arbitrary-precision Python ints outside signed int64."""


def _sample_type_key(val: Any) -> type:
    tv = type(val)
    if tv is int and (val < _INT64_MIN or val > _INT64_MAX):
        return _BigIntMarker
    return tv


def _resolve_concat_column_dtype(type_samples: Dict[type, Any], has_missing: bool) -> Any:
    """Resolve the exact pandas dtype produced by ``pd.concat`` of 1-row DataFrames for these value types."""
    key_types = tuple(sorted(type_samples.keys(), key=lambda t: (t.__module__, t.__qualname__)))
    cache_key = (key_types, has_missing)
    cached = _CONCAT_DTYPE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    pd = _get_lazy_attr("pd")

    probe_dfs: List[pd.DataFrame] = []
    if has_missing:
        probe_dfs.append(pd.DataFrame({"_k": [0]}))
    for t in key_types:
        probe_dfs.append(pd.DataFrame({"_k": [0], "_c": [type_samples[t]]}))
    dtype = pd.concat(probe_dfs, ignore_index=True)["_c"].dtype
    _CONCAT_DTYPE_CACHE[cache_key] = dtype
    return dtype


_SIMPLE_FLOAT_SET = frozenset({float, np.float64})
_SIMPLE_INT_SET = frozenset({int, np.int64})
_SIMPLE_BOOL_SET = frozenset({bool, np.bool_})
_SIMPLE_FLOAT_INT_SET = frozenset({float, np.float64, int, np.int64})
_SIMPLE_FLOAT_NONE_SET = frozenset({float, np.float64, type(None)})
_SIMPLE_STR_NONE_SET = frozenset({str, type(None)})
_SIMPLE_LIST_NONE_SET = frozenset({list, type(None)})
_SIMPLE_NONE_SET = frozenset({type(None)})
_PANDAS_PA_STR_TYPE: Any = None


def _get_pandas_pyarrow_str_type(pa_mod: Any) -> Any:
    """Return the exact Arrow string type ``pd.DataFrame.to_parquet`` emits on the active pandas version."""
    global _PANDAS_PA_STR_TYPE
    if _PANDAS_PA_STR_TYPE is None:
        pd_mod = sys.modules.get("pandas")
        if pd_mod is not None:
            try:
                _PANDAS_PA_STR_TYPE = pa_mod.Table.from_pandas(pd_mod.DataFrame({"_s": ["a"]})).schema.field("_s").type
                return _PANDAS_PA_STR_TYPE
            except Exception:
                pass
        try:
            import importlib.metadata

            major = int(importlib.metadata.version("pandas").split(".", 1)[0])
            _PANDAS_PA_STR_TYPE = pa_mod.large_string() if major >= 3 else pa_mod.string()
        except Exception:
            _PANDAS_PA_STR_TYPE = pa_mod.string()
    return _PANDAS_PA_STR_TYPE


class _ColumnarMetricBuffer:
    """Zero-flush columnar accumulator for 1-row metric records."""

    __slots__ = ("n_rows", "cols", "type_samples", "has_missing", "_col_specs", "_keys_view")

    def __init__(self) -> None:
        self.n_rows: int = 0
        self.cols: Dict[str, List[Any]] = {}
        self.type_samples: Dict[str, Dict[type, Any]] = {}
        self.has_missing: Set[str] = set()
        self._col_specs: List[Tuple[str, List[Any], Dict[type, Any]]] = []
        self._keys_view: Any = self.cols.keys()

    def _rebuild_col_specs(self) -> None:
        cols = self.cols
        type_samples = self.type_samples
        self._col_specs = [(k, cols[k], type_samples[k]) for k in cols]

    def try_append_fast(self, dataframe: Dict[str, Any]) -> bool:
        """Single-pass fast path for steady-state 1-row records with unchanged column schema."""
        if self.n_rows == 0 or dataframe.keys() != self._keys_view:
            return False

        specs = self._col_specs
        int_min = _INT64_MIN
        int_max = _INT64_MAX
        big_marker = _BigIntMarker
        has_list = False
        appended = 0
        new_ts: Optional[List[Tuple[Dict[type, Any], type]]] = None

        for k, col_list, ts in specs:
            v = dataframe[k]
            tv = type(v)
            if tv is list:
                if len(v) != 1:
                    break
                has_list = True
                v = v[0]
                tv = type(v)
            elif (
                tv is not str
                and tv is not float
                and tv is not int
                and tv is not bool
                and v is not None
                and not isinstance(v, np.generic)
            ):
                break
            if tv is int and (v < int_min or v > int_max):
                tv = big_marker
            col_list.append(v)
            appended += 1
            if tv not in ts:
                ts[tv] = v
                if new_ts is None:
                    new_ts = [(ts, tv)]
                else:
                    new_ts.append((ts, tv))
        else:
            if has_list:
                self.n_rows += 1
                return True

        # Roll back partial append cleanly so fallback path sees untouched buffer state.
        for idx in range(appended):
            specs[idx][1].pop()
        if new_ts is not None:
            for ts_dict, tkey in new_ts:
                ts_dict.pop(tkey, None)
        return False

    def append_row(self, dataframe: Dict[str, Any]) -> None:
        n = self.n_rows
        cols = self.cols
        type_samples = self.type_samples
        has_missing = self.has_missing
        if n == 0:
            for k, v in dataframe.items():
                val = v[0] if type(v) is list else v
                cols[k] = [val]
                type_samples[k] = {_sample_type_key(val): val}
            self._rebuild_col_specs()
            self.n_rows = 1
            return

        if dataframe.keys() == self._keys_view:
            int_min = _INT64_MIN
            int_max = _INT64_MAX
            big_marker = _BigIntMarker
            for k, col_list, ts in self._col_specs:
                v = dataframe[k]
                val = v[0] if type(v) is list else v
                col_list.append(val)
                tv = type(val)
                if tv is int and (val < int_min or val > int_max):
                    tv = big_marker
                if tv not in ts:
                    ts[tv] = val
            self.n_rows = n + 1
            return

        # General path: schema evolution (missing or newly added columns)
        seen_keys: Set[str] = set()
        added_col = False
        for k, v in dataframe.items():
            seen_keys.add(k)
            val = v[0] if type(v) is list else v
            col_list = cols.get(k)
            if col_list is None:
                col_list = [math.nan] * n
                col_list.append(val)
                cols[k] = col_list
                type_samples[k] = {_sample_type_key(val): val}
                has_missing.add(k)
                added_col = True
            else:
                col_list.append(val)
                tv = _sample_type_key(val)
                ts = type_samples[k]
                if tv not in ts:
                    ts[tv] = val
        if len(seen_keys) < len(cols):
            for k, col_list in cols.items():
                if k not in seen_keys:
                    col_list.append(math.nan)
                    has_missing.add(k)
        if added_col:
            self._rebuild_col_specs()
        self.n_rows = n + 1

    def to_pyarrow_table(self) -> Optional[Any]:
        """Build a PyArrow Table directly from columnar buffers when dtypes match ``df.to_parquet`` exactly.

        Returns ``None`` on missing-column or heterogeneous-type edge cases so callers fall back
        transparently to ``to_dataframe().to_parquet(...)``.
        """
        if self.n_rows == 0 or self.has_missing:
            return None
        try:
            import pyarrow as pa
        except ImportError:
            return None

        cpp = get_fast_sim_cpp()
        pack_list_c = getattr(cpp, "pack_numeric_list_col_c", None) if cpp is not None else None
        names: List[str] = []
        arrays: List[Any] = []
        n = self.n_rows

        str_pa_type = _get_pandas_pyarrow_str_type(pa)
        for k, vals in self.cols.items():
            tkeys = self.type_samples[k].keys()
            if tkeys <= _SIMPLE_NONE_SET:
                arr = pa.nulls(n, type=pa.null())
            elif tkeys <= _SIMPLE_STR_NONE_SET:
                # pandas pd.concat of 1-row DataFrames with mixed str + None produces object dtype
                # which PyArrow serializes as pa.string(), whereas pure str uses str_pa_type.
                arr = pa.array(vals, type=pa.string() if type(None) in tkeys else str_pa_type)
            elif tkeys <= _SIMPLE_INT_SET:
                arr = pa.array(np.asarray(vals, dtype=np.int64), type=pa.int64())
            elif tkeys <= _SIMPLE_BOOL_SET:
                arr = pa.array(np.asarray(vals, dtype=bool), type=pa.bool_())
            elif tkeys <= _SIMPLE_FLOAT_SET or tkeys <= _SIMPLE_FLOAT_NONE_SET or tkeys <= _SIMPLE_FLOAT_INT_SET:
                arr = pa.array(np.asarray(vals, dtype=np.float64), type=pa.float64(), from_pandas=True)
                if type(None) in tkeys and arr.null_count == n:
                    # pd.concat of 1-row DataFrames with only None and NaN produces object dtype,
                    # which PyArrow serializes as pa.null() rather than pa.float64().
                    arr = pa.nulls(n, type=pa.null())
            elif tkeys <= _SIMPLE_LIST_NONE_SET:
                packed = pack_list_c(vals) if pack_list_c is not None else None
                if packed is None:
                    # Fall back to pandas DataFrame -> to_parquet so NaN-containing lists,
                    # >2^53 int+float precision checks, empty-only lists, and non-numeric lists
                    # match upstream pandas/pyarrow schema, null_count, and exceptions identically.
                    return None
                offsets, flat_vals, null_mask = packed
                val_pa = pa.array(flat_vals)
                off_pa = pa.array(offsets, type=pa.int32())
                mask_pa = pa.array(null_mask, type=pa.bool_()) if null_mask is not None else None
                arr = pa.ListArray.from_arrays(off_pa, val_pa, mask=mask_pa)
            else:
                return None
            names.append(k)
            arrays.append(arr)

        return pa.Table.from_arrays(arrays, names=names)

    def to_dataframe(self) -> pd.DataFrame:
        pd = _get_lazy_attr("pd")

        n = self.n_rows
        series_map: Dict[str, Any] = {}
        has_missing = self.has_missing
        for k, vals in self.cols.items():
            samples = self.type_samples[k]
            missing = k in has_missing
            if not missing and len(samples) == 1:
                only_t = next(iter(samples.keys()))
                if only_t in _SIMPLE_FLOAT_TYPES:
                    series_map[k] = np.asarray(vals, dtype=np.float64)
                elif only_t in _SIMPLE_BOOL_TYPES:
                    series_map[k] = np.asarray(vals, dtype=bool)
                elif only_t is type(None):
                    arr = np.empty(n, dtype=object)
                    arr[:] = vals
                    series_map[k] = pd.Series(arr, dtype=object)
                elif only_t is list:
                    arr = np.empty(n, dtype=object)
                    arr[:] = vals
                    series_map[k] = pd.Series(arr, dtype=object)
                else:
                    series_map[k] = pd.Series(vals)
                continue

            # Mixed types or missing-column NaNs: match upstream pd.concat dtype exactly
            target_dtype = _resolve_concat_column_dtype(samples, missing)

            if target_dtype == np.dtype(object) or _BigIntMarker in samples:
                arr = np.empty(n, dtype=object)
                arr[:] = vals
                series_map[k] = pd.Series(arr, dtype=object)
            elif target_dtype == np.dtype("int64") and int in samples:
                series_map[k] = np.asarray(vals, dtype=np.int64)
            elif target_dtype == np.dtype("float64"):
                series_map[k] = np.asarray(vals, dtype=np.float64)
            else:
                series_map[k] = pd.Series(vals, dtype=target_dtype)

        return pd.DataFrame(series_map)


class MetricFileFastAggregator:
    """Zero-flush columnar metric-file aggregator matching upstream ``pd.concat`` schemas & dtypes."""

    __slots__ = ("metrics", "_buffers")

    def __init__(self) -> None:
        self.metrics: Dict[str, List[pd.DataFrame]] = defaultdict(list)
        self._buffers: Dict[str, _ColumnarMetricBuffer] = {}

    def _flush_buffer(self, metric_name: str) -> None:
        buf = self._buffers.pop(metric_name, None)
        if buf is not None and buf.n_rows > 0:
            self.metrics[metric_name].append(buf.to_dataframe())

    def add_records(self, records: List[Dict[str, Any]]) -> None:
        scalar_types = _METRIC_SCALAR_TYPES
        buffers = self._buffers
        for dataframe in records:
            metric_name = dataframe["metric_statistics_name"]
            buf = buffers.get(metric_name)
            if buf is not None and buf.try_append_fast(dataframe):
                continue

            has_list = False
            can_fast = True
            for v in dataframe.values():
                if type(v) is list:
                    if len(v) != 1:
                        can_fast = False
                        break
                    has_list = True
                elif not isinstance(v, scalar_types):
                    can_fast = False
                    break
            if can_fast and has_list:
                if buf is None:
                    buf = _ColumnarMetricBuffer()
                    buffers[metric_name] = buf
                buf.append_row(dataframe)
            else:
                pd = _get_lazy_attr("pd")

                self._flush_buffer(metric_name)
                self.metrics[metric_name].append(pd.DataFrame(dataframe))

    def finalize(self) -> Dict[str, pd.DataFrame]:
        pd = _get_lazy_attr("pd")

        for metric_name in list(self._buffers.keys()):
            self._flush_buffer(metric_name)
        return {
            name: (dfs[0] if len(dfs) == 1 else pd.concat(dfs, ignore_index=True))
            for name, dfs in self.metrics.items()
        }

    def prepare_parquet_payloads(self) -> List[Tuple[str, Any, bool]]:
        """Build write-ready payloads ``(metric_name, pa_table_or_df, is_pyarrow_table)``.

        Clean buffers without prior flushes convert directly to PyArrow Tables on the calling
        thread (avoiding GIL contention across writer threads); any edge-case or multi-frame
        metric falls back to pandas DataFrame.
        """
        payloads: List[Tuple[str, Any, bool]] = []
        seen: Set[str] = set()
        for metric_name in list(self._buffers.keys()):
            seen.add(metric_name)
            buf = self._buffers.pop(metric_name)
            prior = self.metrics.get(metric_name)
            if not prior and buf.n_rows > 0:
                pa_tbl = buf.to_pyarrow_table()
                if pa_tbl is not None:
                    payloads.append((metric_name, pa_tbl, True))
                    continue
            if buf.n_rows > 0:
                self.metrics[metric_name].append(buf.to_dataframe())
            pd = _get_lazy_attr("pd")

            dfs = self.metrics[metric_name]
            df = dfs[0] if len(dfs) == 1 else pd.concat(dfs, ignore_index=True)
            payloads.append((metric_name, df, False))

        if self.metrics:
            pd = _get_lazy_attr("pd")

            for metric_name, dfs in self.metrics.items():
                if metric_name not in seen and dfs:
                    df = dfs[0] if len(dfs) == 1 else pd.concat(dfs, ignore_index=True)
                    payloads.append((metric_name, df, False))
        return payloads
