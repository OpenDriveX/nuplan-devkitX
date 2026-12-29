"""Vectorized LQR tracker profile fitting with exact ``np.linalg.pinv`` parity."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_exact_math_mode
from nuplan._fast.exact_math import (
    _angle_diff_exact,
    _dd_add,
    _dd_from_int,
    _dd_gt,
    _dd_lt,
    _dd_mul,
    _dd_sub,
    _dd_two_prod,
    _dd_two_sum,
    _exact_interp_heading_dd_x,
    _exact_lerp_dd_x,
    exact_fit_curv_rate,
    exact_fit_vel_accel,
    exact_lateral_error_dd,
    exact_lateral_lqr,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.trajectory import _sync_traj_mode, fast_traj_lateral_and_heading_error_at_time_us
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
from nuplan.database.utils.measure import angle_diff

try:
    from numpy.linalg import _umath_linalg as _UMATH_LINALG  # type: ignore[attr-defined]

    _SVD_S = getattr(_UMATH_LINALG, "svd_s", None)
except Exception:
    _SVD_S = None

_LQR_TLS = threading.local()
_PINV_CACHE_CAP = 64


def _fast_pinv_square_f64(mat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Exact bit-identical equivalent of ``np.linalg.pinv(mat)`` for non-empty square float64 matrices.

    Uses a bounded thread-local byte-exact LRU cache (C++ zero-alloc hash+memcmp when available,
    OrderedDict fallback in pure Python) so repeated identical Gram matrices skip LAPACK SVD.
    """
    n = mat.shape[0]
    use_cache = n > 0 and n <= 256 and mat.dtype == np.float64 and mat.flags.c_contiguous
    cpp = get_fast_sim_cpp() if use_cache else None
    cache_get = getattr(cpp, "lqr_pinv_cache_get_c", None) if cpp is not None else None
    cache_put = getattr(cpp, "lqr_pinv_cache_put_c", None) if cpp is not None else None

    if use_cache and cache_get is not None and cache_put is not None:
        cap = getattr(_LQR_TLS, "pinv_cap", None)
        vals = getattr(_LQR_TLS, "pinv_vals", None)
        if cap is None or vals is None:
            cap = cpp.lqr_pinv_cache_create_c()
            vals = [None] * _PINV_CACHE_CAP
            _LQR_TLS.pinv_cap = cap
            _LQR_TLS.pinv_vals = vals
        hit = cache_get(cap, mat, vals)
        if hit is not None:
            return hit
        if not np.isfinite(mat).all():
            return np.linalg.pinv(mat)
        if _SVD_S is not None:
            u, s, vt = _SVD_S(mat)
            if not np.isfinite(s).all():
                return np.linalg.pinv(mat)
            cutoff = 1e-15 * s[0]
            large = s > cutoff
            np.divide(1.0, s, where=large, out=s)
            s[~large] = 0.0
            res = np.matmul(vt.T, np.multiply(s[:, None], u.T))
        else:
            res = np.linalg.pinv(mat)
        res.setflags(write=False)
        cache_put(cap, mat, res, vals)
        return res

    py_cache = None
    key = None
    if use_cache:
        py_cache = getattr(_LQR_TLS, "pinv_py_cache", None)
        if py_cache is None:
            py_cache = OrderedDict()
            _LQR_TLS.pinv_py_cache = py_cache
        key = (n, mat.tobytes())
        hit = py_cache.get(key)
        if hit is not None:
            py_cache.move_to_end(key)
            return hit

    if not np.isfinite(mat).all():
        return np.linalg.pinv(mat)

    if _SVD_S is not None and n > 0:
        u, s, vt = _SVD_S(mat)
        if not np.isfinite(s).all():
            return np.linalg.pinv(mat)
        cutoff = 1e-15 * s[0]
        large = s > cutoff
        np.divide(1.0, s, where=large, out=s)
        s[~large] = 0.0
        res = np.matmul(vt.T, np.multiply(s[:, None], u.T))
    else:
        res = np.linalg.pinv(mat)

    if py_cache is not None and key is not None:
        res.setflags(write=False)
        py_cache[key] = res
        if len(py_cache) > _PINV_CACHE_CAP:
            py_cache.popitem(last=False)
    return res


def _f64_sign_key(val: float) -> Tuple[float, bool]:
    """Cache key distinguishing ``+0.0`` from ``-0.0``."""
    return (val, math.copysign(1.0, val) < 0.0)


@lru_cache(maxsize=32)
def _cached_tril_mask(num_displacements: int) -> npt.NDArray[np.bool_]:
    return np.tril(np.ones((num_displacements, num_displacements - 1), dtype=np.bool_), k=-1)


@lru_cache(maxsize=32)
def _cached_tri_mask(num_displacements: int) -> npt.NDArray[np.float64]:
    return np.tri(num_displacements, dtype=np.float64)


@lru_cache(maxsize=32)
def _cached_jerk_reg(num_displacements: int, jerk_penalty: float, jp_neg: bool) -> npt.NDArray[np.float64]:
    del jp_neg
    m = num_displacements - 2
    banded_matrix: npt.NDArray[np.float64] = -1.0 * np.eye(m + 1, dtype=np.float64)[:-1, :]
    for ind in range(len(banded_matrix)):
        banded_matrix[ind, ind + 1] = 1.0
    reg_mat: npt.NDArray[np.float64] = np.block([np.zeros((len(banded_matrix), 1)), banded_matrix])
    return jerk_penalty * reg_mat.T @ reg_mat


@lru_cache(maxsize=32)
def _cached_curvature_q(
    num_displacements: int,
    curvature_rate_penalty: float,
    crp_neg: bool,
    initial_curvature_penalty: float,
    icp_neg: bool,
) -> npt.NDArray[np.float64]:
    del crp_neg, icp_neg
    q_mat: npt.NDArray[np.float64] = curvature_rate_penalty * np.eye(num_displacements, dtype=np.float64)
    q_mat[0, 0] = initial_curvature_penalty
    return q_mat


def fit_initial_velocity_and_acceleration_fast(
    xy_displacements: npt.NDArray[np.float64],
    heading_profile: npt.NDArray[np.float64],
    discretization_time: float,
    jerk_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64]]:
    """Vectorized A-matrix construction + cached projection/pinv preserving exact ``pinv`` arithmetic."""
    num_displacements = len(heading_profile)
    y = xy_displacements.reshape(-1) if xy_displacements.flags.c_contiguous else xy_displacements.flatten()
    dt = discretization_time
    jp = float(jerk_penalty)
    jp_neg = math.copysign(1.0, jp) < 0.0
    use_proj_cache = (
        num_displacements > 0
        and num_displacements <= 256
        and heading_profile.dtype == np.float64
        and isinstance(dt, (float, int, np.float64))
    )
    proj_key = None
    if use_proj_cache:
        proj_key = (num_displacements, _f64_sign_key(float(dt)), (jp, jp_neg), heading_profile.tobytes())
        if getattr(_LQR_TLS, "vel_proj_key", None) == proj_key:
            x = _LQR_TLS.vel_proj_mat @ y
            return x[0], x[1:]

    a_mat: npt.NDArray[np.float64] | None = getattr(_LQR_TLS, "vel_a", None)
    if a_mat is None or a_mat.shape != (2 * num_displacements, num_displacements):
        a_mat = np.zeros((2 * num_displacements, num_displacements), dtype=np.float64)
        _LQR_TLS.vel_a = a_mat
    ch = np.cos(heading_profile)
    sh = np.sin(heading_profile)
    dt2 = dt**2 if num_displacements > 1 else 0.0
    cpp = get_fast_sim_cpp()
    fill_c = getattr(cpp, "fill_lqr_vel_a_c", None) if cpp is not None else None
    if (
        fill_c is not None
        and ch.dtype == np.float64
        and sh.dtype == np.float64
        and ch.flags.c_contiguous
        and sh.flags.c_contiguous
        and isinstance(dt, (float, int, np.float64))
    ):
        fill_c(ch, sh, dt, dt2, a_mat)
    else:
        a_mat[0::2, 0] = ch * dt
        a_mat[1::2, 0] = sh * dt
        if num_displacements > 1:
            tril = _cached_tril_mask(num_displacements)
            a_mat[0::2, 1:] = np.where(tril, (ch * dt2)[:, None], 0.0)
            a_mat[1::2, 1:] = np.where(tril, (sh * dt2)[:, None], 0.0)
    reg = _cached_jerk_reg(num_displacements, jp, jp_neg)
    proj = _fast_pinv_square_f64(a_mat.T @ a_mat + reg) @ a_mat.T
    if use_proj_cache:
        _LQR_TLS.vel_proj_key = proj_key
        _LQR_TLS.vel_proj_mat = proj
    x = proj @ y
    return x[0], x[1:]


def fit_initial_curvature_and_curvature_rate_fast(
    heading_displacements: npt.NDArray[np.float64],
    velocity_profile: npt.NDArray[np.float64],
    discretization_time: float,
    curvature_rate_penalty: float,
    initial_curvature_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64]]:
    """Vectorized curvature fitting + cached projection/pinv preserving exact ``pinv`` arithmetic."""
    y = heading_displacements
    n = len(y)
    dt = discretization_time
    crp = float(curvature_rate_penalty)
    icp = float(initial_curvature_penalty)
    crp_neg = math.copysign(1.0, crp) < 0.0
    icp_neg = math.copysign(1.0, icp) < 0.0
    use_proj_cache = (
        n > 0
        and n <= 256
        and velocity_profile.dtype == np.float64
        and isinstance(dt, (float, int, np.float64))
    )
    proj_key = None
    if use_proj_cache:
        proj_key = (n, _f64_sign_key(float(dt)), (crp, crp_neg), (icp, icp_neg), velocity_profile.tobytes())
        if getattr(_LQR_TLS, "curv_proj_key", None) == proj_key:
            x = _LQR_TLS.curv_proj_mat @ y
            return x[0], x[1:]

    a_mat: npt.NDArray[np.float64] | None = getattr(_LQR_TLS, "curv_a", None)
    if a_mat is None or a_mat.shape != (n, n):
        a_mat = np.zeros((n, n), dtype=np.float64)
        _LQR_TLS.curv_a = a_mat
    cpp = get_fast_sim_cpp()
    fill_c = getattr(cpp, "fill_lqr_curv_a_c", None) if cpp is not None else None
    if (
        fill_c is not None
        and velocity_profile.dtype == np.float64
        and velocity_profile.flags.c_contiguous
        and isinstance(dt, (float, int, np.float64))
    ):
        fill_c(velocity_profile, dt, dt**2 if n > 1 else 0.0, a_mat)
    else:
        np.copyto(a_mat, _cached_tri_mask(n))
        a_mat[:, 0] = velocity_profile * dt
        if n > 1:
            a_mat[1:, 1:] *= (velocity_profile[1:] * dt**2)[:, None]
    q_mat = _cached_curvature_q(n, crp, crp_neg, icp, icp_neg)
    proj = _fast_pinv_square_f64(a_mat.T @ a_mat + q_mat) @ a_mat.T
    if use_proj_cache:
        _LQR_TLS.curv_proj_key = proj_key
        _LQR_TLS.curv_proj_mat = proj
    x = proj @ y
    return x[0], x[1:]


def generate_profile_fast(
    initial_condition: float,
    derivatives: npt.NDArray[np.float64],
    discretization_time: float,
) -> npt.NDArray[np.float64]:
    """Fast / math_exact cumulative profile integration for ``tracker_utils``."""
    if is_exact_math_mode():
        n = derivatives.shape[0]
        dt_f = float(discretization_time)
        x0_f = float(initial_condition)
        deriv_f = np.asarray(derivatives, dtype=np.float64)
        profile = np.empty(n + 1, dtype=np.float64)
        profile[0] = x0_f
        # Neumaier compensated cumulative sum in float64 for <= 1e-15 accuracy even on float32/long arrays
        acc = 0.0
        comp = 0.0
        for i in range(n):
            term = float(deriv_f[i]) * dt_f
            t = acc + term
            if abs(acc) >= abs(term):
                comp += (acc - t) + term
            else:
                comp += (term - t) + acc
            acc = t
            profile[i + 1] = x0_f + (acc + comp)
        return profile
    scaled = derivatives * discretization_time
    if scaled.ndim == 1 and scaled.dtype == np.float64 and type(initial_condition) in (float, int):
        profile = np.empty(scaled.shape[0] + 1, dtype=np.float64)
        profile[0] = 0.0
        np.cumsum(scaled, out=profile[1:])
        profile += initial_condition
        return profile
    return initial_condition + np.insert(np.cumsum(scaled), 0, 0.0)  # type: ignore[return-value]


def get_xy_heading_displacements_exact(
    poses: npt.NDArray[np.float64],
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute exact pose displacements using 106-bit ``_angle_diff_exact``."""
    xy_displacements = np.diff(poses[:, :2].astype(np.float64, copy=False), axis=0)
    headings = poses[:, 2]
    heading_displacements = np.array(
        [_angle_diff_exact(float(headings[i + 1]), float(headings[i])) for i in range(len(headings) - 1)],
        dtype=np.float64,
    )
    return xy_displacements, heading_displacements


def _can_use_banded_profile_solver(
    discretization_time: float,
    penalties: Tuple[float, ...],
    arrays: Tuple[npt.NDArray[np.float64], ...],
) -> bool:
    """Return True when the O(M) banded C++20 solver is valid (always in ``math_exact``; finite-guarded in ``algo_exact``)."""
    if is_exact_math_mode():
        return True
    if not (math.isfinite(discretization_time) and discretization_time < 1e75):
        return False
    for pen in penalties:
        if not (math.isfinite(pen) and pen < 1e150):
            return False
    return all(bool(np.isfinite(arr).all()) for arr in arrays)


def fit_vel_accel_dispatch(
    xy_displacements: npt.NDArray[np.float64],
    heading_profile: npt.NDArray[np.float64],
    discretization_time: float,
    jerk_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64]]:
    """Dispatch velocity/acceleration fit to O(M) banded solver or cached pinv fallback."""
    if _can_use_banded_profile_solver(discretization_time, (jerk_penalty,), (xy_displacements, heading_profile)):
        v0, acc, _vel = exact_fit_vel_accel(xy_displacements, heading_profile, discretization_time, jerk_penalty)
        return v0, acc
    return fit_initial_velocity_and_acceleration_fast(
        xy_displacements, heading_profile, discretization_time, jerk_penalty
    )


def fit_curv_rate_dispatch(
    heading_displacements: npt.NDArray[np.float64],
    velocity_profile: npt.NDArray[np.float64],
    discretization_time: float,
    curvature_rate_penalty: float,
    initial_curvature_penalty: float,
) -> Tuple[float, npt.NDArray[np.float64]]:
    """Dispatch curvature/curvature-rate fit to O(M) tridiagonal solver or cached pinv fallback."""
    if _can_use_banded_profile_solver(
        discretization_time,
        (curvature_rate_penalty, initial_curvature_penalty),
        (heading_displacements, velocity_profile),
    ):
        k0, dk, _curv = exact_fit_curv_rate(
            heading_displacements,
            velocity_profile,
            discretization_time,
            curvature_rate_penalty,
            initial_curvature_penalty,
        )
        return k0, dk
    return fit_initial_curvature_and_curvature_rate_fast(
        heading_displacements,
        velocity_profile,
        discretization_time,
        curvature_rate_penalty,
        initial_curvature_penalty,
    )


def try_fit_profiles_from_poses_fast(
    xy_displacements: npt.NDArray[np.float64],
    heading_displacements: npt.NDArray[np.float64],
    heading_profile: npt.NDArray[np.float64],
    discretization_time: float,
    jerk_penalty: float,
    curvature_rate_penalty: float,
    initial_curvature_penalty: float,
) -> Optional[
    Tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]
]:
    """Joint O(M) velocity & curvature profile estimation when finite-scale guards hold."""
    if not _can_use_banded_profile_solver(
        discretization_time,
        (jerk_penalty, curvature_rate_penalty),
        (xy_displacements, heading_profile),
    ):
        return None
    _v0, acceleration_profile, velocity_profile = exact_fit_vel_accel(
        xy_displacements=xy_displacements,
        heading_profile=heading_profile,
        discretization_time=discretization_time,
        jerk_penalty=jerk_penalty,
    )
    _k0, curvature_rate_profile, curvature_profile = exact_fit_curv_rate(
        heading_displacements=heading_displacements,
        velocity_profile=velocity_profile,
        discretization_time=discretization_time,
        curvature_rate_penalty=curvature_rate_penalty,
        initial_curvature_penalty=initial_curvature_penalty,
    )
    return velocity_profile, acceleration_profile, curvature_profile, curvature_rate_profile


def compute_steering_angle_feedback_exact(
    x_reference: float,
    y_reference: float,
    heading_reference: float,
    x_current: float,
    y_current: float,
    heading_current: float,
    lookahead_distance: float,
    k_lateral_error: float,
) -> float:
    """106-bit DD lateral & heading error steering feedback for ``math_exact`` mode."""
    x_err_dd = _dd_two_sum(float(x_current), -float(x_reference))
    y_err_dd = _dd_two_sum(float(y_current), -float(y_reference))
    heading_error = _angle_diff_exact(float(heading_current), float(heading_reference))
    lateral_error = exact_lateral_error_dd(x_err_dd, y_err_dd, (float(heading_reference), 0.0))
    return float(-k_lateral_error * (lateral_error + lookahead_distance * heading_error))


def exact_resample_reference_trajectory_poses(
    trajectory: Any,
    discretization_time: float,
    *,
    anchor_origin: bool = False,
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]:
    """Continuous Double-Double trajectory resampling at ``i * dt`` shared by ``tracker_utils`` and ``LQRTracker``.

    When ``anchor_origin=True``, returns timestamps anchored at ``0.0`` and positions shifted by
    ``(x0, y0)`` in Double-Double arithmetic to eliminate UTM and Unix-epoch float64 cancellation.
    """
    dt = float(discretization_time)
    if getattr(trajectory, "_fast_ego_enabled", False):
        _sync_traj_mode(trajectory)
        t_us = trajectory._fast_times_us
        lin = trajectory._fast_linear
        h_raw = getattr(trajectory, "_fast_heading_raw", trajectory._fast_heading_unwrapped)
        k_len = len(t_us)
        start_us = int(t_us[0])
        end_us = int(t_us[-1])
        span_us = end_us - start_us
        step_us_dd = _dd_two_prod(dt, 1e6)
        span_us_dd = _dd_from_int(span_us)
        n_samp = int(math.floor(float(span_us) / step_us_dd[0] + 1e-12)) + 1
        while n_samp > 1 and _dd_gt(
            _dd_mul(float(n_samp - 1), 0.0, step_us_dd[0], step_us_dd[1]),
            _dd_add(span_us_dd[0], span_us_dd[1], 1e-9, 0.0),
        ):
            n_samp -= 1
        x0 = float(lin[0, 1]) if anchor_origin else 0.0
        y0 = float(lin[0, 2]) if anchor_origin else 0.0
        poses = np.empty((n_samp, 3), dtype=np.float64)
        cur_lo = 0
        for i in range(n_samp):
            q_rel_dd = _dd_mul(float(i), 0.0, step_us_dd[0], step_us_dd[1])
            if _dd_gt(q_rel_dd, span_us_dd):
                q_rel_dd = span_us_dd
            while cur_lo + 2 < k_len and _dd_lt(_dd_from_int(int(t_us[cur_lo + 1]) - start_us), q_rel_dd):
                cur_lo += 1
            hi = cur_lo + 1
            t_lo_rel = _dd_from_int(int(t_us[cur_lo]) - start_us)
            t_hi_rel = _dd_from_int(int(t_us[hi]) - start_us)
            px_dd = _exact_lerp_dd_x(t_lo_rel, t_hi_rel, q_rel_dd, float(lin[cur_lo, 1]), float(lin[hi, 1]))
            py_dd = _exact_lerp_dd_x(t_lo_rel, t_hi_rel, q_rel_dd, float(lin[cur_lo, 2]), float(lin[hi, 2]))
            if anchor_origin:
                poses[i, 0] = _dd_sub(px_dd[0], px_dd[1], x0, 0.0)[0]
                poses[i, 1] = _dd_sub(py_dd[0], py_dd[1], y0, 0.0)[0]
            else:
                poses[i, 0] = px_dd[0]
                poses[i, 1] = py_dd[0]
            poses[i, 2] = _exact_interp_heading_dd_x(
                t_lo_rel, t_hi_rel, q_rel_dd, float(h_raw[cur_lo]), float(h_raw[hi])
            )
        times_s = (
            np.arange(n_samp, dtype=np.float64) * dt
            if anchor_origin
            else start_us * 1e-6 + np.arange(n_samp, dtype=np.float64) * dt
        )
        return times_s, poses, start_us

    start_us = int(trajectory.start_time.time_us)
    end_us = int(trajectory.end_time.time_us)
    span_us = end_us - start_us
    step_us_dd = _dd_two_prod(dt, 1e6)
    span_us_dd = _dd_from_int(span_us)
    n_samp = int(math.floor(float(span_us) / step_us_dd[0] + 1e-12)) + 1
    while n_samp > 1 and _dd_gt(
        _dd_mul(float(n_samp - 1), 0.0, step_us_dd[0], step_us_dd[1]),
        _dd_add(span_us_dd[0], span_us_dd[1], 1e-9, 0.0),
    ):
        n_samp -= 1
    q_rels: List[Tuple[float, float]] = []
    sample_specs: List[Tuple[int, int]] = []
    needed_rel_set = set()
    for i in range(n_samp):
        q_rel_dd = _dd_mul(float(i), 0.0, step_us_dd[0], step_us_dd[1])
        if _dd_gt(q_rel_dd, span_us_dd):
            q_rel_dd = span_us_dd
        q_rels.append(q_rel_dd)
        k_near = int(round(q_rel_dd[0]))
        if 0 <= k_near <= span_us and abs(q_rel_dd[0] - float(k_near)) <= 1e-9:
            sample_specs.append((k_near, k_near))
            needed_rel_set.add(k_near)
        else:
            t_fl = max(0, min(span_us, int(math.floor(q_rel_dd[0]))))
            t_cl = min(span_us, t_fl + 1)
            sample_specs.append((t_fl, t_cl))
            needed_rel_set.add(t_fl)
            needed_rel_set.add(t_cl)
    needed_sorted = sorted(needed_rel_set)
    queried_states = trajectory.get_state_at_times([TimePoint(start_us + k) for k in needed_sorted])
    pose_map: Dict[int, Tuple[float, float, float]] = {
        k: (float(st.rear_axle.x), float(st.rear_axle.y), float(st.rear_axle.heading))
        for k, st in zip(needed_sorted, queried_states)
    }
    x0, y0, _ = pose_map[0] if anchor_origin else (0.0, 0.0, 0.0)
    poses = np.empty((n_samp, 3), dtype=np.float64)
    for i, (t_fl, t_cl) in enumerate(sample_specs):
        if t_fl == t_cl:
            px, py, ph = pose_map[t_fl]
            if anchor_origin:
                poses[i, 0] = _dd_two_sum(px, -x0)[0]
                poses[i, 1] = _dd_two_sum(py, -y0)[0]
            else:
                poses[i, 0] = px
                poses[i, 1] = py
            poses[i, 2] = ph
        else:
            x_fl, y_fl, h_fl = pose_map[t_fl]
            x_cl, y_cl, h_cl = pose_map[t_cl]
            t_fl_dd = _dd_from_int(t_fl)
            t_cl_dd = _dd_from_int(t_cl)
            q_rel_dd = q_rels[i]
            px_dd = _exact_lerp_dd_x(t_fl_dd, t_cl_dd, q_rel_dd, x_fl, x_cl)
            py_dd = _exact_lerp_dd_x(t_fl_dd, t_cl_dd, q_rel_dd, y_fl, y_cl)
            if anchor_origin:
                poses[i, 0] = _dd_sub(px_dd[0], px_dd[1], x0, 0.0)[0]
                poses[i, 1] = _dd_sub(py_dd[0], py_dd[1], y0, 0.0)[0]
            else:
                poses[i, 0] = px_dd[0]
                poses[i, 1] = py_dd[0]
            poses[i, 2] = _exact_interp_heading_dd_x(t_fl_dd, t_cl_dd, q_rel_dd, h_fl, h_cl)
    times_s = (
        np.arange(n_samp, dtype=np.float64) * dt
        if anchor_origin
        else start_us * 1e-6 + np.arange(n_samp, dtype=np.float64) * dt
    )
    return times_s, poses, start_us


def _is_diagonal_3x3(q_lat: npt.NDArray[np.float64]) -> bool:
    return (
        q_lat[0, 1] == 0.0
        and q_lat[0, 2] == 0.0
        and q_lat[1, 0] == 0.0
        and q_lat[1, 2] == 0.0
        and q_lat[2, 0] == 0.0
        and q_lat[2, 1] == 0.0
    )


def try_fast_lqr_track_step(
    tracker: Any,
    tracker_cls: type,
    current_iteration: Any,
    initial_state: Any,
    trajectory: Any,
    initial_curvature_penalty: float,
) -> Optional[DynamicCarState]:
    """Fused C++20 ``LQRTracker.track_trajectory`` step for both ``algo_exact`` and ``math_exact``."""
    if not getattr(trajectory, "_fast_ego_enabled", False):
        ensure_fast = getattr(trajectory, "_ensure_fast_ego_arrays", None)
        if ensure_fast is not None:
            ensure_fast()
    if not (
        getattr(trajectory, "_fast_ego_enabled", False)
        and type(tracker) is tracker_cls
        and _is_diagonal_3x3(tracker._q_lateral)
    ):
        return None
    cpp = get_fast_sim_cpp()
    exact_mode = is_exact_math_mode()
    track_c = (
        getattr(cpp, "lqr_track_step_exact_c" if exact_mode else "lqr_track_step_algo_c", None)
        if cpp is not None
        else None
    )
    if track_c is None:
        return None
    _sync_traj_mode(trajectory)
    ra = initial_state.rear_axle
    dyn = initial_state._dynamic_car_state
    hdg_arr = (
        getattr(trajectory, "_fast_heading_raw", trajectory._fast_heading_unwrapped)
        if exact_mode
        else trajectory._fast_heading_unwrapped
    )
    accel_cmd, steering_rate_cmd = track_c(
        int(current_iteration.time_point.time_us),
        float(ra.x),
        float(ra.y),
        float(ra.heading),
        float(dyn._rear_axle_velocity_2d._x),
        float(initial_state._tire_steering_angle),
        trajectory._fast_times_us,
        trajectory._fast_linear,
        hdg_arr,
        float(tracker._discretization_time),
        int(tracker._tracking_horizon),
        float(tracker._wheel_base),
        float(tracker._q_longitudinal[0, 0]),
        float(tracker._r_longitudinal[0, 0]),
        float(tracker._q_lateral[0, 0]),
        float(tracker._q_lateral[1, 1]),
        float(tracker._q_lateral[2, 2]),
        float(tracker._r_lateral[0, 0]),
        float(tracker._jerk_penalty),
        float(tracker._curvature_rate_penalty),
        float(initial_curvature_penalty),
        float(tracker._stopping_proportional_gain),
        float(tracker._stopping_velocity),
    )
    a_vec = object.__new__(StateVector2D)
    a_vec._x = float(accel_cmd)
    a_vec._y = 0
    a_vec._array = None
    ndyn = object.__new__(DynamicCarState)
    ndyn._rear_axle_to_center_dist = float(initial_state._car_footprint._vehicle_parameters.rear_axle_to_center)
    ndyn._angular_velocity = 0.0
    ndyn._angular_acceleration = 0.0
    ndyn._rear_axle_velocity_2d = dyn._rear_axle_velocity_2d
    ndyn._rear_axle_acceleration_2d = a_vec
    ndyn._tire_steering_rate = float(steering_rate_cmd)
    return ndyn


def compute_lqr_initial_lateral_and_heading_error_fast(
    current_iteration: Any,
    initial_state: Any,
    trajectory: Any,
) -> Optional[Tuple[float, float]]:
    """Fast / math_exact initial tracking error projection for ``LQRTracker``."""
    exact_mode = is_exact_math_mode()
    if getattr(trajectory, "_fast_ego_enabled", False):
        if exact_mode:
            return fast_traj_lateral_and_heading_error_at_time_us(
                trajectory,
                current_iteration.time_point.time_us,
                float(initial_state.rear_axle.x),
                float(initial_state.rear_axle.y),
                float(initial_state.rear_axle.heading),
            )
        ref_x, ref_y, heading_reference = trajectory._fast_get_rear_axle_pose_at_time_us(
            current_iteration.time_point.time_us
        )
        x_error = initial_state.rear_axle.x - ref_x
        y_error = initial_state.rear_axle.y - ref_y
        lateral_error = -x_error * np.sin(heading_reference) + y_error * np.cos(heading_reference)
        heading_error = angle_diff(initial_state.rear_axle.heading, heading_reference, 2 * np.pi)
        return float(lateral_error), float(heading_error)
    if exact_mode:
        initial_trajectory_state = trajectory.get_state_at_time(current_iteration.time_point)
        x_err_dd = _dd_two_sum(float(initial_state.rear_axle.x), -float(initial_trajectory_state.rear_axle.x))
        y_err_dd = _dd_two_sum(float(initial_state.rear_axle.y), -float(initial_trajectory_state.rear_axle.y))
        ref_h = float(initial_trajectory_state.rear_axle.heading)
        lateral_error = exact_lateral_error_dd(x_err_dd, y_err_dd, (ref_h, 0.0))
        heading_error = _angle_diff_exact(float(initial_state.rear_axle.heading), ref_h)
        return float(lateral_error), float(heading_error)
    return None


def solve_longitudinal_lqr_fast(
    tracking_horizon: int,
    discretization_time: float,
    q_longitudinal: npt.NDArray[np.float64],
    r_longitudinal: npt.NDArray[np.float64],
    initial_velocity: float,
    reference_velocity: float,
) -> float:
    """Closed-form 1D scalar longitudinal LQR solution."""
    b_lon = float(tracking_horizon * discretization_time)
    q_lon = float(q_longitudinal[0, 0])
    r_lon = float(r_longitudinal[0, 0])
    return float(-(b_lon * q_lon * (float(initial_velocity) - float(reference_velocity))) / (b_lon * b_lon * q_lon + r_lon))


def try_solve_lateral_lqr_fast(
    lateral_error: float,
    heading_error: float,
    steering_angle: float,
    velocity_profile: npt.NDArray[np.float64],
    curvature_profile: npt.NDArray[np.float64],
    discretization_time: float,
    wheel_base: float,
    q_lateral: npt.NDArray[np.float64],
    r_lateral: npt.NDArray[np.float64],
) -> Optional[float]:
    """Fast / math_exact lateral LQR solver dispatch for ``LQRTracker._lateral_lqr_controller``."""
    if is_exact_math_mode():
        return exact_lateral_lqr(
            lateral_error,
            heading_error,
            steering_angle,
            velocity_profile,
            curvature_profile,
            float(discretization_time),
            float(wheel_base),
            q_lateral,
            r_lateral,
        )
    cpp = get_fast_sim_cpp()
    algo_c = getattr(cpp, "lqr_lateral_algo_c", None) if cpp is not None else None
    if algo_c is None:
        return None
    v_arr = np.ascontiguousarray(velocity_profile, dtype=np.float64)
    c_arr = np.ascontiguousarray(curvature_profile, dtype=np.float64)
    r_lat = float(r_lateral[0, 0])
    if _is_diagonal_3x3(q_lateral):
        return float(
            algo_c(
                lateral_error,
                heading_error,
                steering_angle,
                v_arr,
                c_arr,
                float(discretization_time),
                float(wheel_base),
                float(q_lateral[0, 0]),
                float(q_lateral[1, 1]),
                float(q_lateral[2, 2]),
                r_lat,
            )
        )
    return float(
        algo_c(
            lateral_error,
            heading_error,
            steering_angle,
            v_arr,
            c_arr,
            float(discretization_time),
            float(wheel_base),
            np.ascontiguousarray(q_lateral, dtype=np.float64),
            r_lat,
        )
    )
