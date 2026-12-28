"""Fast exact de Boor interpolation and lazy EgoState materialization for paths and trajectories."""

from __future__ import annotations

import bisect
import math
from typing import Any, List, Optional, Tuple, Type

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import (
    _dd_sub,
    _exact_interp_heading_f64,
    _exact_interp_heading_int_dd,
    _exact_interp_heading_int_f64,
    _exact_lerp_f64,
    _exact_lerp_int_dd,
    _exact_lerp_int_dd_np,
    _exact_lerp_int_f64,
    _principal_value_exact_dd,
    _principal_value_exact_f64_dd,
    exact_lateral_error_dd,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, scipy_interp1d_uses_de_boor
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
from nuplan.common.geometry.compute import principal_value

_TWO_PI = 2.0 * math.pi
_CF_NEW = CarFootprint.__new__
_DCS_NEW = DynamicCarState.__new__
_EGO_NEW = EgoState.__new__
_VEC_NEW = StateVector2D.__new__


def _alloc_1d_f64(k: int) -> npt.NDArray[np.float64]:
    return np.empty(k, dtype=np.float64)


def _alloc_k2_f64(k: int) -> npt.NDArray[np.float64]:
    return np.empty((k, 2), dtype=np.float64)


# ---------------------------------------------------------------------------
# InterpolatedPath & path/utils.py exact de Boor acceleration
# ---------------------------------------------------------------------------


def init_fast_path_arrays(
    path: List[ProgressStateSE2],
) -> Tuple[
    List[float],
    List[float],
    List[float],
    List[float],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    List[float],
    npt.NDArray[np.float64],
]:
    """Build exact linear/heading lists and contiguous float64 arrays for fast path interpolation."""
    n = len(path)
    progress_list: List[float] = [float(point.progress) for point in path]
    x_list: List[float] = [float(point.x) for point in path]
    y_list: List[float] = [float(point.y) for point in path]
    h_raw_arr: npt.NDArray[np.float64] = np.fromiter((point.heading for point in path), dtype=np.float64, count=n)
    h_raw_list: List[float] = h_raw_arr.tolist()
    h_unwrapped_arr: npt.NDArray[np.float64] = np.ascontiguousarray(
        np.unwrap(h_raw_arr),
        dtype=np.float64,
    )
    unwrapped_heading_list: List[float] = h_unwrapped_arr.tolist()
    progress_arr: npt.NDArray[np.float64] = np.asarray(progress_list, dtype=np.float64)
    xy_arr: npt.NDArray[np.float64] = np.empty((n, 2), dtype=np.float64)
    xy_arr[:, 0] = x_list
    xy_arr[:, 1] = y_list
    return (
        progress_list,
        x_list,
        y_list,
        unwrapped_heading_list,
        progress_arr,
        xy_arr,
        h_unwrapped_arr,
        h_raw_list,
        h_raw_arr,
    )


def _interp_pose_core(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    unwrapped_heading_list: List[float],
    progress: float,
    raw_heading_list: Optional[List[float]],
    exact: bool,
) -> Tuple[float, float, float, float]:
    hi = bisect.bisect_left(progress_list, progress)
    n = len(progress_list)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    x_lo = progress_list[lo]
    x_hi = progress_list[hi]
    dx = x_hi - x_lo
    if dx == 0.0:
        raise AssertionError("angle is not finite")
    if exact:
        x_val = _exact_lerp_f64(x_lo, x_hi, progress, x_list[lo], x_list[hi])
        y_val = _exact_lerp_f64(x_lo, x_hi, progress, y_list[lo], y_list[hi])
        h_src = raw_heading_list if raw_heading_list is not None else unwrapped_heading_list
        hv = _exact_interp_heading_f64(x_lo, x_hi, progress, h_src[lo], h_src[hi])
        assert math.isfinite(hv), "angle is not finite"
        return float(progress), x_val, y_val, hv
    if scipy_interp1d_uses_de_boor():
        w_hi = (progress - x_lo) / dx
        w_lo = (x_hi - progress) / dx
        p_val = w_hi * x_hi + w_lo * x_lo
        x_val = w_hi * x_list[hi] + w_lo * x_list[lo]
        y_val = w_hi * y_list[hi] + w_lo * y_list[lo]
        h_raw = w_hi * unwrapped_heading_list[hi] + w_lo * unwrapped_heading_list[lo]
    else:
        dp = progress - x_lo
        p_val = ((x_hi - x_lo) / dx) * dp + x_lo
        x_val = ((x_list[hi] - x_list[lo]) / dx) * dp + x_list[lo]
        y_val = ((y_list[hi] - y_list[lo]) / dx) * dp + y_list[lo]
        h_raw = ((unwrapped_heading_list[hi] - unwrapped_heading_list[lo]) / dx) * dp + unwrapped_heading_list[lo]
    assert math.isfinite(h_raw), "angle is not finite"
    return p_val, x_val, y_val, (h_raw + math.pi) % _TWO_PI - math.pi


def fast_path_interp_pose(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    unwrapped_heading_list: List[float],
    progress_arr: npt.NDArray[np.float64],
    xy_arr: npt.NDArray[np.float64],
    h_unwrapped_arr: npt.NDArray[np.float64],
    progress: float,
    raw_heading_list: Optional[List[float]] = None,
) -> Tuple[float, float, float]:
    """Exact local-origin (math_exact) or de Boor (bit_exact) ``(x, y, heading)`` interpolation."""
    exact = is_exact_math_mode()
    if not exact:
        cpp = get_fast_sim_cpp()
        if cpp is not None:
            interp_c = getattr(cpp, "path_interp_pose_c", None)
            if interp_c is not None:
                _, xv, yv, hv = interp_c(progress_arr, xy_arr, h_unwrapped_arr, progress)
                return xv, yv, hv
    _, xv, yv, hv = _interp_pose_core(
        progress_list, x_list, y_list, unwrapped_heading_list, progress, raw_heading_list, exact
    )
    return xv, yv, hv


def fast_path_interp_scalar(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    unwrapped_heading_list: List[float],
    progress: float,
    raw_heading_list: Optional[List[float]] = None,
) -> ProgressStateSE2:
    """Local-origin exact (math_exact) or de Boor (bit_exact) linear + unwrapped angular interpolation."""
    p_val, x_val, y_val, h_val = _interp_pose_core(
        progress_list, x_list, y_list, unwrapped_heading_list, progress, raw_heading_list, is_exact_math_mode()
    )
    return ProgressStateSE2(progress=p_val, x=x_val, y=y_val, heading=h_val)


def fast_path_interp_xy(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    progress: float,
) -> Tuple[float, float]:
    """Local-origin exact (math_exact) or de Boor (bit_exact) ``(x, y)`` interpolation."""
    hi = bisect.bisect_left(progress_list, progress)
    n = len(progress_list)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    x_lo = progress_list[lo]
    x_hi = progress_list[hi]
    dx = x_hi - x_lo
    if dx == 0.0:
        return (math.nan, math.nan)
    if is_exact_math_mode():
        return (
            _exact_lerp_f64(x_lo, x_hi, progress, x_list[lo], x_list[hi]),
            _exact_lerp_f64(x_lo, x_hi, progress, y_list[lo], y_list[hi]),
        )
    if scipy_interp1d_uses_de_boor():
        w_hi = (progress - x_lo) / dx
        w_lo = (x_hi - progress) / dx
        return (
            w_hi * x_list[hi] + w_lo * x_list[lo],
            w_hi * y_list[hi] + w_lo * y_list[lo],
        )
    dp = progress - x_lo
    return (
        ((x_list[hi] - x_list[lo]) / dx) * dp + x_list[lo],
        ((y_list[hi] - y_list[lo]) / dx) * dp + y_list[lo],
    )


def fast_path_trim_xy(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    xy_arr: npt.NDArray[np.float64],
    start: float,
    end: float,
    progress_arr: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]:
    """Return exact trimmed ``(K, 2)`` float64 coordinates matching ``trim_path(path, start, end)``."""
    n = len(progress_list)
    assert start <= end, f"Start progress has to be less than the end progress {start} <= {end}"
    assert progress_list[0] <= start, f"Start progress exceeds path! {progress_list[0]} <= {start}"
    assert end <= progress_list[-1], f"End progress exceeds path! {end} <= {progress_list[-1]}"

    if progress_arr is not None:
        cpp = get_fast_sim_cpp()
        if cpp is not None:
            trim_c = getattr(cpp, "path_trim_xy_c", None)
            if trim_c is not None:
                return trim_c(progress_arr, xy_arr, start, end, _alloc_k2_f64, is_exact_math_mode())

    trim_front_index = bisect.bisect_right(progress_list, start)
    if trim_front_index >= n:
        return xy_arr[-2:]
    trim_end_index = bisect.bisect_left(progress_list, end) - 1
    if trim_end_index < 0:
        return xy_arr[:2]

    sx, sy = fast_path_interp_xy(progress_list, x_list, y_list, start)
    ex, ey = fast_path_interp_xy(progress_list, x_list, y_list, end)
    mid_count = max(0, trim_end_index + 1 - trim_front_index)
    out = np.empty((mid_count + 2, 2), dtype=np.float64)
    out[0, 0] = sx
    out[0, 1] = sy
    if mid_count > 0:
        out[1 : 1 + mid_count] = xy_arr[trim_front_index : trim_end_index + 1]
    out[-1, 0] = ex
    out[-1, 1] = ey
    return out


def fast_path_trim_up_to_xy(
    progress_list: List[float],
    x_list: List[float],
    y_list: List[float],
    xy_arr: npt.NDArray[np.float64],
    progress: float,
    progress_arr: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]:
    """Return exact trimmed ``(K, 2)`` float64 coordinates matching ``trim_path_up_to_progress``."""
    n = len(progress_list)
    assert progress_list[0] <= progress <= progress_list[-1], (
        f"Progress exceeds path! {progress_list[0]} <= {progress} <= {progress_list[-1]}"
    )

    if progress_arr is not None:
        cpp = get_fast_sim_cpp()
        if cpp is not None:
            trim_c = getattr(cpp, "path_trim_up_to_xy_c", None)
            if trim_c is not None:
                return trim_c(progress_arr, xy_arr, progress, _alloc_k2_f64, is_exact_math_mode())

    trim_index = bisect.bisect_right(progress_list, progress)
    if trim_index < n:
        sx, sy = fast_path_interp_xy(progress_list, x_list, y_list, progress)
        tail_count = n - trim_index
        out = np.empty((tail_count + 1, 2), dtype=np.float64)
        out[0, 0] = sx
        out[0, 1] = sy
        out[1:] = xy_arr[trim_index:]
        return out
    return xy_arr[-2:]


def fast_trim_path_up_to_progress(path: Any, progress: float) -> List[ProgressStateSE2]:
    """Bisect-accelerated ``trim_path_up_to_progress`` for paths with ``_progress_list``."""
    xl = path._progress_list
    trim_index = bisect.bisect_right(xl, progress)
    cut_state = path.get_state_at_progress(progress)
    sampled = getattr(path, "_path_cache", None)
    if sampled is not None:
        if trim_index < len(xl):
            return [cut_state] + sampled[trim_index:]  # type: ignore[return-value]
        return sampled[-2:]  # type: ignore[return-value]
    x_list = getattr(path, "_x_list", None)
    y_list = getattr(path, "_y_list", None)
    h_list = getattr(path, "_h_raw_list", None)
    if x_list is None or y_list is None or h_list is None:
        sampled = path.get_sampled_path()
        if trim_index < len(xl):
            return [cut_state] + sampled[trim_index:]  # type: ignore[return-value]
        return sampled[-2:]  # type: ignore[return-value]
    if trim_index < len(xl):
        return [cut_state] + [
            ProgressStateSE2(progress=p, x=x, y=y, heading=h)
            for p, x, y, h in zip(xl[trim_index:], x_list[trim_index:], y_list[trim_index:], h_list[trim_index:])
        ]
    return [
        ProgressStateSE2(progress=p, x=x, y=y, heading=h)
        for p, x, y, h in zip(xl[-2:], x_list[-2:], y_list[-2:], h_list[-2:])
    ]


def fast_trim_path(path: Any, start: float, end: float) -> List[ProgressStateSE2]:
    """Bisect-accelerated ``trim_path`` for paths with ``_progress_list``."""
    xl = path._progress_list
    trim_front_index = bisect.bisect_right(xl, start)
    sampled = getattr(path, "_path_cache", None)
    if sampled is not None:
        if trim_front_index >= len(xl):
            path.get_state_at_progresses([start, end])
            return sampled[-2:]  # type: ignore[return-value]
        trim_end_index = bisect.bisect_left(xl, end) - 1
        if trim_end_index < 0:
            path.get_state_at_progresses([start, end])
            return sampled[:2]  # type: ignore[return-value]
        start_state, end_state = path.get_state_at_progresses([start, end])
        return [start_state] + sampled[trim_front_index : trim_end_index + 1] + [end_state]  # type: ignore[return-value]
    x_list = getattr(path, "_x_list", None)
    y_list = getattr(path, "_y_list", None)
    h_list = getattr(path, "_h_raw_list", None)
    if x_list is None or y_list is None or h_list is None:
        sampled = path.get_sampled_path()
        if trim_front_index >= len(xl):
            path.get_state_at_progresses([start, end])
            return sampled[-2:]  # type: ignore[return-value]
        trim_end_index = bisect.bisect_left(xl, end) - 1
        if trim_end_index < 0:
            path.get_state_at_progresses([start, end])
            return sampled[:2]  # type: ignore[return-value]
        start_state, end_state = path.get_state_at_progresses([start, end])
        return [start_state] + sampled[trim_front_index : trim_end_index + 1] + [end_state]  # type: ignore[return-value]
    if trim_front_index >= len(xl):
        path.get_state_at_progresses([start, end])
        return [
            ProgressStateSE2(progress=p, x=x, y=y, heading=h)
            for p, x, y, h in zip(xl[-2:], x_list[-2:], y_list[-2:], h_list[-2:])
        ]
    trim_end_index = bisect.bisect_left(xl, end) - 1
    if trim_end_index < 0:
        path.get_state_at_progresses([start, end])
        return [
            ProgressStateSE2(progress=p, x=x, y=y, heading=h)
            for p, x, y, h in zip(xl[:2], x_list[:2], y_list[:2], h_list[:2])
        ]
    start_state, end_state = path.get_state_at_progresses([start, end])
    hi = trim_end_index + 1
    return (
        [start_state]
        + [
            ProgressStateSE2(progress=p, x=x, y=y, heading=h)
            for p, x, y, h in zip(
                xl[trim_front_index:hi],
                x_list[trim_front_index:hi],
                y_list[trim_front_index:hi],
                h_list[trim_front_index:hi],
            )
        ]
        + [end_state]
    )


# ---------------------------------------------------------------------------
# InterpolatedTrajectory exact de Boor acceleration + lazy EgoState materialization
# ---------------------------------------------------------------------------


def init_fast_ego_trajectory(traj_obj: Any, trajectory: List[EgoState], validate_cls: Optional[Type[Any]] = None) -> None:
    """Populate fast EgoState interpolation arrays on an ``InterpolatedTrajectory`` instance."""
    n = len(trajectory)
    times_us = np.empty(n, dtype=np.int64)
    linear = np.empty((n, 8), dtype=np.float64)
    headings = np.empty(n, dtype=np.float64)
    exact_mode = is_exact_math_mode()
    cpp = get_fast_sim_cpp()
    init_c = getattr(cpp, "init_fast_ego_trajectory_c", None) if cpp is not None else None
    if init_c is not None:
        times_list, needs_unwrap = init_c(
            trajectory, times_us, linear, headings, 1 if exact_mode else 0, validate_cls
        )
        traj_obj._fast_times_us = times_us
        traj_obj._fast_times_f64 = linear[:, 0]
        traj_obj._fast_times_list = times_list
        traj_obj._fast_linear = linear
        traj_obj._fast_heading_raw = headings
        if needs_unwrap:
            unwrap_c = getattr(cpp, "unwrap_1d_f64_c", None)
            traj_obj._fast_heading_unwrapped = unwrap_c(headings) if unwrap_c is not None else np.unwrap(headings)
        else:
            traj_obj._fast_heading_unwrapped = headings
        traj_obj._fixed_state = [trajectory[0].car_footprint.vehicle_parameters]
        traj_obj._start_time = trajectory[0].time_point
        traj_obj._end_time = trajectory[-1].time_point
        traj_obj._lazy_ego_args = None
        traj_obj._function_interp_linear = None
        traj_obj._angular_interpolator = None
        traj_obj._fast_init_exact = exact_mode
        return
    if validate_cls is not None:
        assert all(isinstance(point, validate_cls) for point in trajectory)
    for idx, pt in enumerate(trajectory):
        t_us = int(pt._time_point.time_us)
        ra = pt.car_footprint.rear_axle
        dyn = pt._dynamic_car_state
        rv = dyn.rear_axle_velocity_2d
        ra_acc = dyn.rear_axle_acceleration_2d
        times_us[idx] = t_us
        linear[idx, 0] = float(t_us)
        linear[idx, 1] = ra.x
        linear[idx, 2] = ra.y
        linear[idx, 3] = rv.x
        linear[idx, 4] = rv.y
        linear[idx, 5] = ra_acc.x
        linear[idx, 6] = ra_acc.y
        linear[idx, 7] = pt._tire_steering_angle
        headings[idx] = ra.heading
    traj_obj._fast_times_us = times_us
    traj_obj._fast_times_f64 = linear[:, 0]
    traj_obj._fast_times_list = times_us.tolist()
    traj_obj._fast_linear = linear
    traj_obj._fast_heading_raw = headings
    traj_obj._fast_heading_unwrapped = np.unwrap(headings)
    traj_obj._fixed_state = [trajectory[0].car_footprint.vehicle_parameters]
    traj_obj._start_time = trajectory[0].time_point
    traj_obj._end_time = trajectory[-1].time_point
    traj_obj._lazy_ego_args = None
    traj_obj._function_interp_linear = None
    traj_obj._angular_interpolator = None
    traj_obj._fast_init_exact = is_exact_math_mode()


def _sync_traj_mode(traj_obj: Any) -> None:
    """Re-sync cached rear-axle coordinates if math_mode switched since trajectory construction."""
    cur_exact = is_exact_math_mode()
    if getattr(traj_obj, "_fast_init_exact", None) == cur_exact:
        return
    traj = getattr(traj_obj, "_trajectory", None)
    if traj is not None:
        init_fast_ego_trajectory(traj_obj, traj)
        return
    lazy_args = getattr(traj_obj, "_lazy_ego_args", None)
    if lazy_args is not None:
        if lazy_args[0] == "rollout":
            _, first_ego, _times_list, linear, headings, centers, vp, _ang_states, _int_zero = lazy_args
            orig_xy = getattr(traj_obj, "_fast_rollout_orig_xy", None)
            if orig_xy is None:
                orig_xy = linear[:, 1:3].copy()
                traj_obj._fast_rollout_orig_xy = orig_xy
                traj_obj._fast_rollout_orig_exact = traj_obj._fast_init_exact
            orig_exact = traj_obj._fast_rollout_orig_exact
            r = float(vp.rear_axle_to_center)
            if first_ego is not None:
                ra0 = first_ego.car_footprint.rear_axle
                linear[0, 1] = ra0.x
                linear[0, 2] = ra0.y
            start_k = 1 if first_ego is not None else 0
            if cur_exact == orig_exact:
                linear[start_k:, 1:3] = orig_xy[start_k:]
            elif not cur_exact:
                fh = headings[start_k:]
                linear[start_k:, 1] = centers[start_k:, 0] + (-r) * np.cos(fh)
                linear[start_k:, 2] = centers[start_k:, 1] + (-r) * np.sin(fh)
            else:
                linear[start_k:, 1:3] = orig_xy[start_k:]
        else:
            current_ego, _future_times_us, future_poses_xyh, _future_vel_body, _future_acc_body = lazy_args
            ra0 = current_ego.car_footprint.rear_axle
            linear = traj_obj._fast_linear
            linear[0, 1] = ra0.x
            linear[0, 2] = ra0.y
            if cur_exact:
                linear[1:, 1] = future_poses_xyh[:, 0]
                linear[1:, 2] = future_poses_xyh[:, 1]
            else:
                r = float(current_ego.car_footprint.vehicle_parameters.rear_axle_to_center)
                fh = future_poses_xyh[:, 2]
                ch = np.cos(fh)
                sh = np.sin(fh)
                linear[1:, 1] = (future_poses_xyh[:, 0] + r * ch) + (-r) * ch
                linear[1:, 2] = (future_poses_xyh[:, 1] + r * sh) + (-r) * sh
    traj_obj._fast_init_exact = cur_exact


def build_trajectory_from_ego_arrays(
    cls: Type[Any],
    current_ego: EgoState,
    future_times_us: npt.NDArray[np.int64],
    future_poses_xyh: npt.NDArray[np.float64],
    future_vel_body: npt.NDArray[np.float64],
    future_acc_body: npt.NDArray[np.float64],
) -> Any:
    """Fast-path constructor avoiding eager EgoState allocation for planned waypoints.

    Preserves exact ``EgoState.build_from_rear_axle -> rear_axle`` float64 roundtrip semantics.
    """
    n_fut = int(future_poses_xyh.shape[0])
    assert n_fut >= 1, "Need at least 1 future pose!"
    vp = current_ego.car_footprint.vehicle_parameters
    r = float(vp.rear_axle_to_center)
    exact = is_exact_math_mode()

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw

    cpp = get_fast_sim_cpp_raw() if is_fast_enabled() else None
    build_c = getattr(cpp, "build_trajectory_from_ego_arrays_c", None) if cpp is not None else None
    if (
        build_c is not None
        and isinstance(future_times_us, np.ndarray)
        and isinstance(future_poses_xyh, np.ndarray)
        and isinstance(future_vel_body, np.ndarray)
        and isinstance(future_acc_body, np.ndarray)
        and future_times_us.ndim == 1
        and future_poses_xyh.ndim == 2
        and future_vel_body.ndim == 2
        and future_acc_body.ndim == 2
        and future_times_us.dtype == np.int64
        and future_poses_xyh.dtype == np.float64
        and future_vel_body.dtype == np.float64
        and future_acc_body.dtype == np.float64
        and future_times_us.flags.c_contiguous
        and future_poses_xyh.flags.c_contiguous
        and future_vel_body.flags.c_contiguous
        and future_acc_body.flags.c_contiguous
    ):
        c_res = build_c(current_ego, future_times_us, future_poses_xyh, future_vel_body, future_acc_body, r, exact)
        if c_res is not None:
            times_us, times_list, linear, headings, headings_unwrapped = c_res
            obj = cls.__new__(cls)
            obj._trajectory_class = EgoState
            obj._trajectory = None
            obj._fast_ego_enabled = True
            obj._fast_times_us = times_us
            obj._fast_times_f64 = linear[:, 0]
            obj._fast_times_list = times_list
            obj._fast_linear = linear
            obj._fast_heading_raw = headings
            obj._fast_heading_unwrapped = headings_unwrapped
            obj._fixed_state = [vp]
            obj._start_time = current_ego.time_point
            obj._end_time = TimePoint(times_list[-1])
            obj._lazy_ego_args = (
                current_ego,
                future_times_us,
                future_poses_xyh,
                future_vel_body,
                future_acc_body,
            )
            obj._function_interp_linear = None
            obj._angular_interpolator = None
            obj._fast_init_exact = exact
            return obj

    n = n_fut + 1

    times_us = np.empty(n, dtype=np.int64)
    times_us[0] = int(current_ego._time_point.time_us)
    times_us[1:] = future_times_us

    linear = np.empty((n, 8), dtype=np.float64)
    headings = np.empty(n, dtype=np.float64)

    ra0 = current_ego.car_footprint.rear_axle
    dyn0 = current_ego._dynamic_car_state
    rv0 = dyn0.rear_axle_velocity_2d
    acc0 = dyn0.rear_axle_acceleration_2d
    linear[0, 0] = float(times_us[0])
    linear[0, 1] = ra0.x
    linear[0, 2] = ra0.y
    linear[0, 3] = rv0.x
    linear[0, 4] = rv0.y
    linear[0, 5] = acc0.x
    linear[0, 6] = acc0.y
    linear[0, 7] = current_ego._tire_steering_angle
    headings[0] = ra0.heading

    fh = future_poses_xyh[:, 2]
    linear[1:, 0] = future_times_us.astype(np.float64)
    if exact:
        linear[1:, 1] = future_poses_xyh[:, 0]
        linear[1:, 2] = future_poses_xyh[:, 1]
    else:
        ch = np.cos(fh)
        sh = np.sin(fh)
        # Match EgoState.build_from_rear_axle -> CarFootprint.rear_axle roundtrip bit-for-bit
        linear[1:, 1] = (future_poses_xyh[:, 0] + r * ch) + (-r) * ch
        linear[1:, 2] = (future_poses_xyh[:, 1] + r * sh) + (-r) * sh
    linear[1:, 3:5] = future_vel_body
    linear[1:, 5:7] = future_acc_body
    linear[1:, 7] = 0.0
    headings[1:] = fh

    obj = cls.__new__(cls)
    obj._trajectory_class = EgoState
    obj._trajectory = None
    obj._fast_ego_enabled = True
    obj._fast_times_us = times_us
    obj._fast_times_f64 = linear[:, 0]
    obj._fast_times_list = times_us.tolist()
    obj._fast_linear = linear
    obj._fast_heading_raw = headings
    obj._fast_heading_unwrapped = np.unwrap(headings)
    obj._fixed_state = [vp]
    obj._start_time = current_ego.time_point
    obj._end_time = TimePoint(int(times_us[-1]))
    obj._lazy_ego_args = (
        current_ego,
        future_times_us,
        future_poses_xyh,
        future_vel_body,
        future_acc_body,
    )
    obj._function_interp_linear = None
    obj._angular_interpolator = None
    obj._fast_init_exact = exact
    return obj


def build_ml_trajectory_fast(
    cls: Type[Any],
    predicted_poses: Any,
    ego_history: Any,
    future_horizon: float,
    step_interval: float,
) -> Optional[Any]:
    """Fused C++20 MLPlanner post-transform + lazy InterpolatedTrajectory constructor."""
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw

    cpp = get_fast_sim_cpp_raw()
    fn = getattr(cpp, "build_ml_trajectory_arrays_c", None) if cpp is not None else None
    if fn is None:
        return None
    current_ego = ego_history[-1]
    vp = current_ego.car_footprint.vehicle_parameters
    exact = is_exact_math_mode()
    c_res = fn(
        predicted_poses,
        ego_history,
        float(future_horizon),
        float(step_interval),
        float(vp.rear_axle_to_center),
        exact,
    )
    if c_res is None:
        return None
    times_us, times_list, linear, headings, headings_unwrapped, abs_poses = c_res

    obj = cls.__new__(cls)
    obj._trajectory_class = EgoState
    obj._trajectory = None
    obj._fast_ego_enabled = True
    obj._fast_times_us = times_us
    obj._fast_times_f64 = linear[:, 0]
    obj._fast_times_list = times_list
    obj._fast_linear = linear
    obj._fast_heading_raw = headings
    obj._fast_heading_unwrapped = headings_unwrapped
    obj._fixed_state = [vp]
    obj._start_time = current_ego._time_point
    obj._end_time = TimePoint(times_list[-1])
    obj._lazy_ego_args = (
        current_ego,
        times_us[1:],
        abs_poses,
        linear[1:, 3:5],
        linear[1:, 5:7],
    )
    obj._function_interp_linear = None
    obj._angular_interpolator = None
    obj._fast_init_exact = exact
    return obj


def build_lazy_rollout_trajectory(
    cls: Type[Any],
    first_ego: Optional[EgoState],
    times_us: npt.NDArray[np.int64],
    times_list: List[int],
    linear: npt.NDArray[np.float64],
    headings: npt.NDArray[np.float64],
    centers: npt.NDArray[np.float64],
    needs_unwrap: bool,
    vehicle_parameters: Any,
    start_time: TimePoint,
    ang_states: Optional[npt.NDArray[np.float64]] = None,
    int_zero_acc_y: bool = False,
) -> Any:
    """Build a lazy ``InterpolatedTrajectory`` directly from C++ rollout arrays (zero future EgoStates)."""
    obj = cls.__new__(cls)
    obj._trajectory_class = EgoState
    obj._trajectory = None
    obj._fast_ego_enabled = True
    obj._fast_times_us = times_us
    obj._fast_times_f64 = linear[:, 0]
    obj._fast_times_list = times_list
    obj._fast_linear = linear
    obj._fast_heading_raw = headings
    obj._fast_heading_unwrapped = np.unwrap(headings) if needs_unwrap else headings
    obj._fixed_state = [vehicle_parameters]
    obj._start_time = start_time
    obj._end_time = TimePoint(int(times_list[-1]))
    obj._lazy_ego_args = (
        "rollout",
        first_ego,
        times_list,
        linear,
        headings,
        centers,
        vehicle_parameters,
        ang_states,
        int_zero_acc_y,
    )
    obj._function_interp_linear = None
    obj._angular_interpolator = None
    obj._fast_init_exact = is_exact_math_mode()
    return obj


def ensure_lazy_ego_trajectory(traj_obj: Any) -> List[Any]:
    """Materialize ``_trajectory`` on demand when constructed lazily."""
    if traj_obj._trajectory is None and traj_obj._lazy_ego_args is not None:
        args = traj_obj._lazy_ego_args
        if args[0] == "rollout":
            _, first_ego, times_list, linear, headings, centers, vp, ang_states, int_zero_acc_y = args
            n = len(times_list)
            r = float(vp.rear_axle_to_center)
            w = vp.width
            length = vp.length
            height = vp.height
            states: List[Any] = []
            start_k = 0
            if first_ego is not None:
                states.append(first_ego)
                start_k = 1
            orig_xy = getattr(traj_obj, "_fast_rollout_orig_xy", linear[:, 1:3])
            orig_exact = getattr(
                traj_obj, "_fast_rollout_orig_exact", getattr(traj_obj, "_fast_init_exact", is_exact_math_mode())
            )
            prev_av = (
                float(first_ego._dynamic_car_state._angular_velocity)
                if (int_zero_acc_y and ang_states is None and first_ego is not None)
                else 0.0
            )
            cpp = get_fast_sim_cpp()
            mat_c = getattr(cpp, "materialize_lazy_rollout_c", None) if cpp is not None else None
            if mat_c is not None:
                traj_obj._trajectory = mat_c(
                    first_ego,
                    times_list,
                    linear,
                    headings,
                    centers,
                    np.ascontiguousarray(orig_xy),
                    1 if orig_exact else 0,
                    vp,
                    ang_states,
                    1 if int_zero_acc_y else 0,
                    prev_av,
                    (EgoState, CarFootprint, DynamicCarState, StateSE2, StateVector2D, TimePoint),
                )
                return traj_obj._trajectory
            wb_lazy = float(vp.wheel_base) if (int_zero_acc_y and ang_states is None) else 1.0
            for k in range(start_k, n):
                h = float(headings[k])
                cf = _CF_NEW(CarFootprint)
                cf._center = StateSE2(float(centers[k, 0]), float(centers[k, 1]), h)
                cf._width = w
                cf._length = length
                cf._height = height
                cf._vehicle_parameters = vp
                ra_pose = StateSE2(float(orig_xy[k, 0]), float(orig_xy[k, 1]), h)
                if orig_exact:
                    cf.__dict__["_exact_rear_axle"] = ra_pose
                else:
                    cf.__dict__["rear_axle"] = ra_pose

                v_vec = _VEC_NEW(StateVector2D)
                v_vec._x = float(linear[k, 3])
                v_vec._y = float(linear[k, 4])
                v_vec._array = None
                a_vec = _VEC_NEW(StateVector2D)
                a_vec._x = float(linear[k, 5])
                ay_val = float(linear[k, 6])
                a_vec._y = 0 if (int_zero_acc_y and ay_val == 0.0 and math.copysign(1.0, ay_val) > 0.0) else ay_val
                a_vec._array = None

                ndyn = _DCS_NEW(DynamicCarState)
                ndyn._rear_axle_to_center_dist = r
                if ang_states is not None:
                    ndyn._angular_velocity = float(ang_states[k, 0])
                    ndyn._angular_acceleration = float(ang_states[k, 1])
                    ndyn._tire_steering_rate = float(ang_states[k, 2])
                elif int_zero_acc_y:
                    av_k = float(linear[k, 3]) * 0.0 / wb_lazy
                    dt_k = (times_list[k] - times_list[k - 1]) * 1e-6 if k > 0 else 1.0
                    ndyn._angular_velocity = av_k
                    ndyn._angular_acceleration = (av_k - prev_av) / dt_k if dt_k != 0.0 else 0.0
                    ndyn._tire_steering_rate = 0.0
                    prev_av = av_k
                else:
                    ndyn._angular_velocity = 0.0
                    ndyn._angular_acceleration = 0.0
                    ndyn._tire_steering_rate = 0.0
                ndyn._rear_axle_velocity_2d = v_vec
                ndyn._rear_axle_acceleration_2d = a_vec

                ego = _EGO_NEW(EgoState)
                ego._car_footprint = cf
                ego._dynamic_car_state = ndyn
                ego._tire_steering_angle = float(linear[k, 7])
                ego._is_in_auto_mode = True
                ego._time_point = TimePoint(times_list[k])
                states.append(ego)
            traj_obj._trajectory = states
            return traj_obj._trajectory

        current_ego, future_times_us, future_poses_xyh, future_vel_body, future_acc_body = args
        vp = current_ego.car_footprint.vehicle_parameters
        states = [current_ego]
        for k in range(int(future_poses_xyh.shape[0])):
            states.append(
                EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(
                        float(future_poses_xyh[k, 0]),
                        float(future_poses_xyh[k, 1]),
                        float(future_poses_xyh[k, 2]),
                    ),
                    rear_axle_velocity_2d=StateVector2D(
                        float(future_vel_body[k, 0]), float(future_vel_body[k, 1])
                    ),
                    rear_axle_acceleration_2d=StateVector2D(
                        float(future_acc_body[k, 0]), float(future_acc_body[k, 1])
                    ),
                    tire_steering_angle=0.0,
                    time_point=TimePoint(int(future_times_us[k])),
                    vehicle_parameters=vp,
                    is_in_auto_mode=True,
                )
            )
        traj_obj._trajectory = states
    return traj_obj._trajectory


def fast_traj_interp_linear_and_heading_batch(
    traj_obj: Any, times_us: npt.NDArray[np.int64]
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Batch trajectory interpolation (local-origin exact in exact mode, de Boor in bit_exact mode)."""
    _sync_traj_mode(traj_obj)
    if is_exact_math_mode():
        t_us = traj_obj._fast_times_us
        idx = np.searchsorted(t_us, times_us).clip(1, len(t_us) - 1)
        lo = idx - 1
        hi = idx
        t_lo = t_us[lo]
        t_hi = t_us[hi]
        lin_lo = traj_obj._fast_linear[lo]
        lin_hi = traj_obj._fast_linear[hi]
        lin, _ = _exact_lerp_int_dd_np(t_lo, t_hi, times_us, lin_lo, lin_hi)
        h_src = getattr(traj_obj, "_fast_heading_raw", traj_obj._fast_heading_unwrapped)
        h_lo = h_src[lo]
        h_hi = h_src[hi]
        ang = np.fromiter(
            (
                _exact_interp_heading_int_f64(int(tl), int(th), int(tq), float(h0), float(h1))
                for tl, th, tq, h0, h1 in zip(t_lo, t_hi, times_us, h_lo, h_hi)
            ),
            dtype=np.float64,
            count=len(times_us),
        )
        return lin, ang  # type: ignore[return-value]
    t_us = traj_obj._fast_times_us
    x = traj_obj._fast_times_f64
    x_new = times_us.astype(np.float64)
    idx = np.searchsorted(t_us, x_new).clip(1, len(t_us) - 1)
    lo = idx - 1
    hi = idx
    x_lo = x[lo]
    x_hi = x[hi]
    dx = (t_us[hi] - t_us[lo]).astype(np.float64)
    if scipy_interp1d_uses_de_boor():
        with np.errstate(divide="ignore", invalid="ignore"):
            w_hi = (x_new - x_lo) / dx
            w_lo = (x_hi - x_new) / dx
        lin = w_hi[:, None] * traj_obj._fast_linear[hi] + w_lo[:, None] * traj_obj._fast_linear[lo]
        ang_raw = w_hi * traj_obj._fast_heading_unwrapped[hi] + w_lo * traj_obj._fast_heading_unwrapped[lo]
    else:
        lin_lo = traj_obj._fast_linear[lo]
        lin_hi = traj_obj._fast_linear[hi]
        h_lo = traj_obj._fast_heading_unwrapped[lo]
        h_hi = traj_obj._fast_heading_unwrapped[hi]
        dx_col = dx[:, None]
        dp_col = (x_new - x_lo)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            lin = ((lin_hi - lin_lo) / dx_col) * dp_col + lin_lo
            ang_raw = ((h_hi - h_lo) / dx) * (x_new - x_lo) + h_lo
    ang = principal_value(ang_raw)
    return lin, ang  # type: ignore[return-value]


def fast_traj_rear_axle_pose_error_at_time_us(
    traj_obj: Any, time_us: int, ego_x: float, ego_y: float
) -> Tuple[float, float, float]:
    """Cancellation-free ``(ego_x - ref_x, ego_y - ref_y, ref_heading)`` at ``time_us`` for ``math_exact``."""
    _sync_traj_mode(traj_obj)
    xl = traj_obj._fast_times_list
    assert xl[0] <= time_us <= xl[-1], (
        f"Interpolation time {time_us} not in trajectory time window! {xl[0]} <= {time_us} <= {xl[-1]}"
    )
    hi = bisect.bisect_left(xl, time_us)
    n = len(xl)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    t_lo = xl[lo]
    t_hi = xl[hi]
    lin = traj_obj._fast_linear
    rxh, rxl = _exact_lerp_int_dd(t_lo, t_hi, time_us, float(lin[lo, 1]), float(lin[hi, 1]))
    ryh, ryl = _exact_lerp_int_dd(t_lo, t_hi, time_us, float(lin[lo, 2]), float(lin[hi, 2]))
    x_err = _dd_sub(ego_x, 0.0, rxh, rxl)[0]
    y_err = _dd_sub(ego_y, 0.0, ryh, ryl)[0]
    h_src = getattr(traj_obj, "_fast_heading_raw", traj_obj._fast_heading_unwrapped)
    h = _exact_interp_heading_int_f64(t_lo, t_hi, time_us, float(h_src[lo]), float(h_src[hi]))
    assert math.isfinite(h), "angle is not finite"
    return x_err, y_err, h


def fast_traj_lateral_and_heading_error_at_time_us(
    traj_obj: Any, time_us: int, ego_x: float, ego_y: float, ego_h: float
) -> Tuple[float, float]:
    """Full 106-bit DD ``(lateral_error, heading_error)`` at ``time_us`` for ``math_exact`` LQR."""
    _sync_traj_mode(traj_obj)
    xl = traj_obj._fast_times_list
    assert xl[0] <= time_us <= xl[-1], (
        f"Interpolation time {time_us} not in trajectory time window! {xl[0]} <= {time_us} <= {xl[-1]}"
    )
    hi = bisect.bisect_left(xl, time_us)
    n = len(xl)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    t_lo = xl[lo]
    t_hi = xl[hi]
    lin = traj_obj._fast_linear
    rxh, rxl = _exact_lerp_int_dd(t_lo, t_hi, time_us, float(lin[lo, 1]), float(lin[hi, 1]))
    ryh, ryl = _exact_lerp_int_dd(t_lo, t_hi, time_us, float(lin[lo, 2]), float(lin[hi, 2]))
    x_err_dd = _dd_sub(ego_x, 0.0, rxh, rxl)
    y_err_dd = _dd_sub(ego_y, 0.0, ryh, ryl)
    h_src = getattr(traj_obj, "_fast_heading_raw", traj_obj._fast_heading_unwrapped)
    ref_h_dd = _exact_interp_heading_int_dd(t_lo, t_hi, time_us, float(h_src[lo]), float(h_src[hi]))
    assert math.isfinite(ref_h_dd[0]), "angle is not finite"
    lat_err = exact_lateral_error_dd(x_err_dd, y_err_dd, ref_h_dd)
    eh_dd = _principal_value_exact_f64_dd(ego_h)
    hdg_err = _principal_value_exact_dd(*_dd_sub(eh_dd[0], eh_dd[1], ref_h_dd[0], ref_h_dd[1]))[0]
    return lat_err, hdg_err


def fast_traj_rear_axle_pose_at_time_us(traj_obj: Any, time_us: int) -> Tuple[float, float, float]:
    """Rear-axle ``(x, y, heading)`` at ``time_us`` (local-origin exact or bit-exact roundtrip)."""
    _sync_traj_mode(traj_obj)
    xl = traj_obj._fast_times_list
    assert xl[0] <= time_us <= xl[-1], (
        f"Interpolation time {time_us} not in trajectory time window! {xl[0]} <= {time_us} <= {xl[-1]}"
    )
    n = len(xl)
    lin = traj_obj._fast_linear
    if is_exact_math_mode():
        hi = bisect.bisect_left(xl, time_us)
        if hi < 1:
            hi = 1
        elif hi >= n:
            hi = n - 1
        lo = hi - 1
        t_lo = xl[lo]
        t_hi = xl[hi]
        dt_int = t_hi - t_lo
        if dt_int == 0:
            raise AssertionError("angle is not finite")
        rx = _exact_lerp_int_f64(t_lo, t_hi, time_us, float(lin[lo, 1]), float(lin[hi, 1]))
        ry = _exact_lerp_int_f64(t_lo, t_hi, time_us, float(lin[lo, 2]), float(lin[hi, 2]))
        h_src = getattr(traj_obj, "_fast_heading_raw", traj_obj._fast_heading_unwrapped)
        h = _exact_interp_heading_int_f64(t_lo, t_hi, time_us, float(h_src[lo]), float(h_src[hi]))
        assert math.isfinite(h), "angle is not finite"
        return rx, ry, h
    t_f = float(time_us)
    hi = int(np.searchsorted(traj_obj._fast_times_us, t_f)) if abs(time_us) > 9007199254740992 else bisect.bisect_left(xl, time_us)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    dt_int = xl[hi] - xl[lo]
    if dt_int == 0:
        raise AssertionError("angle is not finite")
    x_lo = float(xl[lo])
    x_hi = float(xl[hi])
    dx = float(dt_int)
    if scipy_interp1d_uses_de_boor():
        w_hi = (t_f - x_lo) / dx
        w_lo = (x_hi - t_f) / dx
        rx = w_hi * float(lin[hi, 1]) + w_lo * float(lin[lo, 1])
        ry = w_hi * float(lin[hi, 2]) + w_lo * float(lin[lo, 2])
        h_raw = w_hi * float(traj_obj._fast_heading_unwrapped[hi]) + w_lo * float(traj_obj._fast_heading_unwrapped[lo])
    else:
        dp = t_f - x_lo
        rx0 = float(lin[lo, 1])
        ry0 = float(lin[lo, 2])
        h0 = float(traj_obj._fast_heading_unwrapped[lo])
        rx = ((float(lin[hi, 1]) - rx0) / dx) * dp + rx0
        ry = ((float(lin[hi, 2]) - ry0) / dx) * dp + ry0
        h_raw = ((float(traj_obj._fast_heading_unwrapped[hi]) - h0) / dx) * dp + h0
    assert math.isfinite(h_raw), "angle is not finite"
    h = (h_raw + math.pi) % _TWO_PI - math.pi
    r = float(traj_obj._fixed_state[0].rear_axle_to_center)
    ch = math.cos(h)
    sh = math.sin(h)
    rx_rt = (rx + r * ch) + (-r) * ch
    ry_rt = (ry + r * sh) + (-r) * sh
    return rx_rt, ry_rt, h


def fast_traj_rear_axle_poses_at_times_us(
    traj_obj: Any, times_us: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """``(N, 3)`` rear-axle poses (local-origin exact in exact mode, bit-exact roundtrip in bit_exact mode)."""
    assert int(traj_obj._fast_times_us[0]) <= int(times_us.min())
    assert int(times_us.max()) <= int(traj_obj._fast_times_us[-1])
    lin, ang = fast_traj_interp_linear_and_heading_batch(traj_obj, times_us)
    out = np.empty((len(times_us), 3), dtype=np.float64)
    if is_exact_math_mode():
        out[:, 0] = lin[:, 1]
        out[:, 1] = lin[:, 2]
        out[:, 2] = ang
        return out
    r = float(traj_obj._fixed_state[0].rear_axle_to_center)
    ch = np.cos(ang)
    sh = np.sin(ang)
    out[:, 0] = (lin[:, 1] + r * ch) + (-r) * ch
    out[:, 1] = (lin[:, 2] + r * sh) + (-r) * sh
    out[:, 2] = ang
    return out


def fast_traj_state_at_time(traj_obj: Any, time_point: TimePoint) -> EgoState:
    """Scalar ``EgoState`` interpolation (local-origin exact or de Boor bit-exact)."""
    _sync_traj_mode(traj_obj)
    t_us = int(time_point.time_us)
    xl = traj_obj._fast_times_list
    n = len(xl)
    if is_exact_math_mode():
        hi = bisect.bisect_left(xl, t_us)
        if hi < 1:
            hi = 1
        elif hi >= n:
            hi = n - 1
        lo = hi - 1
        t_lo = xl[lo]
        t_hi = xl[hi]
        dt_int = t_hi - t_lo
        if dt_int == 0:
            raise AssertionError("angle is not finite")
        lin_lo = traj_obj._fast_linear[lo]
        lin_hi = traj_obj._fast_linear[hi]
        lin_row = [
            _exact_lerp_int_f64(t_lo, t_hi, t_us, float(lin_lo[c]), float(lin_hi[c]))
            for c in range(1, 8)
        ]
        h_src = getattr(traj_obj, "_fast_heading_raw", traj_obj._fast_heading_unwrapped)
        h = _exact_interp_heading_int_f64(t_lo, t_hi, t_us, float(h_src[lo]), float(h_src[hi]))
        assert math.isfinite(h), "angle is not finite"
        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(lin_row[0], lin_row[1], h),
            rear_axle_velocity_2d=StateVector2D(lin_row[2], lin_row[3]),
            rear_axle_acceleration_2d=StateVector2D(lin_row[4], lin_row[5]),
            tire_steering_angle=lin_row[6],
            time_point=TimePoint(t_us),
            vehicle_parameters=traj_obj._fixed_state[0],
        )
    t_f = float(t_us)
    hi = int(np.searchsorted(traj_obj._fast_times_us, t_f)) if abs(t_us) > 9007199254740992 else bisect.bisect_left(xl, t_us)
    if hi < 1:
        hi = 1
    elif hi >= n:
        hi = n - 1
    lo = hi - 1
    dt_int = xl[hi] - xl[lo]
    if dt_int == 0:
        raise AssertionError("angle is not finite")
    x_lo = float(xl[lo])
    x_hi = float(xl[hi])
    dx = float(dt_int)
    if scipy_interp1d_uses_de_boor():
        w_hi = (t_f - x_lo) / dx
        w_lo = (x_hi - t_f) / dx
        lin_row = w_hi * traj_obj._fast_linear[hi] + w_lo * traj_obj._fast_linear[lo]
        h_raw = w_hi * float(traj_obj._fast_heading_unwrapped[hi]) + w_lo * float(traj_obj._fast_heading_unwrapped[lo])
    else:
        dp = t_f - x_lo
        lin_lo = traj_obj._fast_linear[lo]
        h0 = float(traj_obj._fast_heading_unwrapped[lo])
        lin_row = ((traj_obj._fast_linear[hi] - lin_lo) / dx) * dp + lin_lo
        h_raw = ((float(traj_obj._fast_heading_unwrapped[hi]) - h0) / dx) * dp + h0
    assert math.isfinite(h_raw), "angle is not finite"
    h = (h_raw + math.pi) % _TWO_PI - math.pi
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(float(lin_row[1]), float(lin_row[2]), h),
        rear_axle_velocity_2d=StateVector2D(float(lin_row[3]), float(lin_row[4])),
        rear_axle_acceleration_2d=StateVector2D(float(lin_row[5]), float(lin_row[6])),
        tire_steering_angle=float(lin_row[7]),
        time_point=TimePoint(int(lin_row[0])),
        vehicle_parameters=traj_obj._fixed_state[0],
    )


def fast_traj_states_at_times(traj_obj: Any, time_points: List[TimePoint]) -> List[EgoState]:
    """Exact local-origin (math_exact) or de Boor (bit_exact) batched ``EgoState`` interpolation."""
    times_arr = np.asarray([t.time_us for t in time_points], dtype=np.int64)
    lin, ang = fast_traj_interp_linear_and_heading_batch(traj_obj, times_arr)
    vp = traj_obj._fixed_state[0]
    exact = is_exact_math_mode()
    return [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(float(lin[i, 1]), float(lin[i, 2]), float(ang[i])),
            rear_axle_velocity_2d=StateVector2D(float(lin[i, 3]), float(lin[i, 4])),
            rear_axle_acceleration_2d=StateVector2D(float(lin[i, 5]), float(lin[i, 6])),
            tire_steering_angle=float(lin[i, 7]),
            time_point=TimePoint(int(times_arr[i])) if exact else TimePoint(int(lin[i, 0])),
            vehicle_parameters=vp,
        )
        for i in range(len(time_points))
    ]
