import math
from typing import Any, Deque, List, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_fast_enabled
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.metrics.utils.state_extractors import approximate_derivatives


def _get_interp1d() -> Any:
    module_globals = globals()
    if "interp1d" in module_globals:
        return module_globals["interp1d"]
    return __getattr__("interp1d")


def __getattr__(name: str) -> Any:
    if name == "interp1d":
        from scipy.interpolate import interp1d

        globals()["interp1d"] = interp1d
        return interp1d
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"interp1d"})


def _fast_interp1d_axis0_extrap(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    x_new: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Vectorized NumPy linear interpolation along axis 0 with linear extrapolation."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    xq = np.asarray(x_new, dtype=np.float64)
    idx = np.searchsorted(x_arr, xq, side="right") - 1
    idx = np.clip(idx, 0, len(x_arr) - 2)
    x0 = x_arr[idx]
    x1 = x_arr[idx + 1]
    t = ((xq - x0) / (x1 - x0))[:, None]
    return y_arr[idx] + t * (y_arr[idx + 1] - y_arr[idx])


def _se2_vel_acc_to_ego_state(
    state: StateSE2,
    velocity: npt.NDArray[np.float32],
    acceleration: npt.NDArray[np.float32],
    timestamp: float,
    vehicle: VehicleParameters,
) -> EgoState:
    """
    Convert StateSE2, velocity and acceleration to EgoState given a timestamp.

    :param state: input SE2 state
    :param velocity: [m/s] longitudinal velocity, lateral velocity
    :param acceleration: [m/s^2] longitudinal acceleration, lateral acceleration
    :param timestamp: [s] timestamp of state
    :return: output agent state
    """
    return EgoState.build_from_rear_axle(
        rear_axle_pose=state,
        rear_axle_velocity_2d=StateVector2D(*velocity),
        rear_axle_acceleration_2d=StateVector2D(*acceleration),
        tire_steering_angle=0.0,
        time_point=TimePoint(int(timestamp * 1e6)),
        vehicle_parameters=vehicle,
        is_in_auto_mode=True,
    )


def _get_fixed_timesteps(state: EgoState, future_horizon: float, step_interval: float) -> List[float]:
    """
    Get a fixed array of timesteps starting from a state's time.

    :param state: input state
    :param future_horizon: [s] future time horizon
    :param step_interval: [s] interval between steps in the array
    :return: constructed timestep list
    """
    timesteps = np.arange(0.0, future_horizon, step_interval) + step_interval
    timesteps += state.time_point.time_s

    return list(timesteps.tolist())


def _project_from_global_to_ego_centric_ds(
    ego_poses: npt.NDArray[np.float32], values: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """
    Project value from the global xy frame to the ego centric ds frame.

    :param ego_poses: [x, y, heading] with size [planned steps, 3].
    :param values: values in global frame with size [planned steps, 2]
    :return: values projected onto the new frame with size [planned steps, 2]
    """
    headings = ego_poses[:, -1:]

    values_lon = values[:, :1] * np.cos(headings) + values[:, 1:2] * np.sin(headings)
    values_lat = values[:, :1] * np.sin(headings) - values[:, 1:2] * np.cos(headings)
    values = np.concatenate((values_lon, values_lat), axis=1)
    return values


def _get_velocity_and_acceleration(
    ego_poses: List[StateSE2], ego_history: Deque[EgoState], timesteps: List[float]
) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """
    Given the past, current and planned ego poses, estimate the velocity and acceleration by taking the derivatives.

    :param ego_poses: a list of the planned ego poses
    :param ego_history: the ego history that includes the current
    :param timesteps: [s] timesteps of the planned ego poses
    :return: the approximated velocity and acceleration in ego centric frame
    """
    ego_history_len = len(ego_history)
    current_ego_state = ego_history[-1]

    # Past and current
    timesteps_past_current = [state.time_point.time_s for state in ego_history]
    ego_poses_past_current: npt.NDArray[np.float32] = np.stack(
        [np.array(state.rear_axle.serialize()) for state in ego_history]
    )

    # Planned
    dt = current_ego_state.time_point.time_s - ego_history[-2].time_point.time_s
    timesteps_current_planned: npt.NDArray[np.float32] = np.array([current_ego_state.time_point.time_s] + timesteps)
    ego_poses_current_planned: npt.NDArray[np.float32] = np.stack(
        [current_ego_state.rear_axle.serialize()] + [pose.serialize() for pose in ego_poses]
    )

    # Interpolation to have equal space for derivatives
    timesteps_current_planned_interp = np.arange(
        start=current_ego_state.time_point.time_s, stop=timesteps[-1] + 1e-6, step=dt
    )
    if is_fast_enabled():
        ego_poses_current_planned_interp = _fast_interp1d_axis0_extrap(
            timesteps_current_planned, ego_poses_current_planned, timesteps_current_planned_interp
        )
    else:
        ego_poses_interpolate = _get_interp1d()(
            timesteps_current_planned, ego_poses_current_planned, axis=0, fill_value='extrapolate'
        )
        ego_poses_current_planned_interp = ego_poses_interpolate(timesteps_current_planned_interp)

    # Combine past current and planned
    timesteps_past_current_planned = [*timesteps_past_current, *timesteps_current_planned_interp[1:]]
    ego_poses_past_current_planned: npt.NDArray[np.float32] = np.concatenate(
        [ego_poses_past_current, ego_poses_current_planned_interp[1:]], axis=0
    )

    # Take derivatives
    ego_velocity_past_current_planned = approximate_derivatives(
        ego_poses_past_current_planned[:, :2], timesteps_past_current_planned, axis=0
    )
    ego_acceleration_past_current_planned = approximate_derivatives(
        ego_poses_past_current_planned[:, :2], timesteps_past_current_planned, axis=0, deriv_order=2
    )

    # Only take the planned for output
    ego_velocity_planned_xy = ego_velocity_past_current_planned[ego_history_len:]
    ego_acceleration_planned_xy = ego_acceleration_past_current_planned[ego_history_len:]

    # Projection
    ego_velocity_planned_ds = _project_from_global_to_ego_centric_ds(
        ego_poses_current_planned_interp[1:], ego_velocity_planned_xy
    )
    ego_acceleration_planned_ds = _project_from_global_to_ego_centric_ds(
        ego_poses_current_planned_interp[1:], ego_acceleration_planned_xy
    )

    # Interpolate back
    if is_fast_enabled():
        ts_src = np.asarray(timesteps_past_current_planned[ego_history_len:], dtype=np.float64)
        ts_dst = np.asarray(timesteps, dtype=np.float64)
        ego_velocity_planned_ds = _fast_interp1d_axis0_extrap(ts_src, ego_velocity_planned_ds, ts_dst)
        ego_acceleration_planned_ds = _fast_interp1d_axis0_extrap(ts_src, ego_acceleration_planned_ds, ts_dst)
    else:
        _interp1d = _get_interp1d()
        ego_velocity_interp_back = _interp1d(
            timesteps_past_current_planned[ego_history_len:], ego_velocity_planned_ds, axis=0, fill_value='extrapolate'
        )
        ego_acceleration_interp_back = _interp1d(
            timesteps_past_current_planned[ego_history_len:],
            ego_acceleration_planned_ds,
            axis=0,
            fill_value='extrapolate',
        )

        ego_velocity_planned_ds = ego_velocity_interp_back(timesteps)
        ego_acceleration_planned_ds = ego_acceleration_interp_back(timesteps)

    return ego_velocity_planned_ds, ego_acceleration_planned_ds


def _get_absolute_agent_states_from_numpy_poses(
    poses: npt.NDArray[np.float32], ego_history: Deque[EgoState], timesteps: List[float]
) -> List[EgoState]:
    """
    Converts an array of relative numpy poses to a list of absolute EgoState objects.

    :param poses: input relative poses
    :param ego_history: the history of the ego state, including the current
    :param timesteps: timestamps corresponding to each state
    :return: list of agent states
    """
    ego_state = ego_history[-1]
    relative_states = [StateSE2.deserialize(pose) for pose in poses]
    absolute_states = relative_to_absolute_poses(ego_state.rear_axle, relative_states)
    velocities, accelerations = _get_velocity_and_acceleration(absolute_states, ego_history, timesteps)
    agent_states = [
        _se2_vel_acc_to_ego_state(state, velocity, acceleration, timestep, ego_state.car_footprint.vehicle_parameters)
        for state, velocity, acceleration, timestep in zip(absolute_states, velocities, accelerations, timesteps)
    ]

    return agent_states


def _transform_predictions_to_arrays_fast(
    predicted_poses: npt.NDArray[np.float32],
    ego_history: Deque[EgoState],
    future_horizon: float,
    step_interval: float,
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Vectorized relative-to-absolute + velocity/acceleration estimation without eager EgoState churn."""
    ego_state = ego_history[-1]
    rel = np.ascontiguousarray(predicted_poses, dtype=np.float64)
    hist_len = len(ego_history)
    ts_past = np.empty(hist_len, dtype=np.float64)
    poses_past = np.empty((hist_len, 3), dtype=np.float64)
    for i, s in enumerate(ego_history):
        ts_past[i] = s.time_point.time_s
        ra = s.rear_axle
        poses_past[i, 0] = ra.x
        poses_past[i, 1] = ra.y
        poses_past[i, 2] = ra.heading

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw

    cpp = get_fast_sim_cpp_raw()
    if cpp is not None and hasattr(cpp, "transform_predictions_to_arrays_c") and rel.ndim == 2 and rel.shape[1] >= 3:
        c_res = cpp.transform_predictions_to_arrays_c(
            rel, ts_past, poses_past, float(future_horizon), float(step_interval)
        )
        if c_res is not None:
            return c_res

    timesteps_s = np.arange(0.0, future_horizon, step_interval, dtype=np.float64) + step_interval
    timesteps_s += ego_state.time_point.time_s

    ra0 = ego_state.rear_axle
    x0, y0, h0 = float(ra0.x), float(ra0.y), float(ra0.heading)
    c0, s0 = math.cos(h0), math.sin(h0)
    abs_poses = np.empty((rel.shape[0], 3), dtype=np.float64)
    abs_poses[:, 0] = x0 + c0 * rel[:, 0] - s0 * rel[:, 1]
    abs_poses[:, 1] = y0 + s0 * rel[:, 0] + c0 * rel[:, 1]
    h_raw = h0 + rel[:, 2]
    abs_poses[:, 2] = (h_raw + math.pi) % (2.0 * math.pi) - math.pi

    dt = float(ts_past[-1] - ts_past[-2])
    ts_cp = np.empty(1 + len(timesteps_s), dtype=np.float64)
    ts_cp[0] = ts_past[-1]
    ts_cp[1:] = timesteps_s
    poses_cp = np.empty((1 + len(timesteps_s), 3), dtype=np.float64)
    poses_cp[0] = (x0, y0, h0)
    poses_cp[1:] = abs_poses

    ts_cp_interp = np.arange(start=ts_past[-1], stop=timesteps_s[-1] + 1e-6, step=dt, dtype=np.float64)
    poses_cp_interp = _fast_interp1d_axis0_extrap(ts_cp, poses_cp, ts_cp_interp)

    ts_all = np.concatenate((ts_past, ts_cp_interp[1:]))
    poses_all_xy = np.concatenate((poses_past[:, :2], poses_cp_interp[1:, :2]), axis=0)

    n_all = len(ts_all)
    dts = np.diff(ts_all)
    if n_all >= 5 and hist_len >= 2 and bool(np.all(dts > 0.0)):
        # Analytical window_length=5, polyorder=2 Savitzky-Golay deriv=1 and deriv=2 (exact to ~1e-14 vs SciPy).
        dt_mean = float(dts.mean())
        inv_10dt = 0.1 / dt_mean
        inv_7dt2 = 1.0 / (7.0 * dt_mean * dt_mean)
        # Interior points i in [hist_len, n_all - 3] (all have 2 neighbors on both sides since hist_len >= 2)
        m_out = n_all - hist_len
        vel_xy = np.empty((m_out, 2), dtype=np.float64)
        acc_xy = np.empty((m_out, 2), dtype=np.float64)
        n_int = max(0, m_out - 2)
        if n_int > 0:
            p0 = poses_all_xy[hist_len - 2 : hist_len - 2 + n_int]
            p1 = poses_all_xy[hist_len - 1 : hist_len - 1 + n_int]
            p2 = poses_all_xy[hist_len : hist_len + n_int]
            p3 = poses_all_xy[hist_len + 1 : hist_len + 1 + n_int]
            p4 = poses_all_xy[hist_len + 2 : hist_len + 2 + n_int]
            vel_xy[:n_int] = (-2.0 * p0 - p1 + p3 + 2.0 * p4) * inv_10dt
            acc_xy[:n_int] = (2.0 * p0 - p1 - 2.0 * p2 - p3 + 2.0 * p4) * inv_7dt2
        # Right edge points (n_all - 2 and n_all - 1) from degree-2 poly fit on last 5 points
        q0, q1, q2, q3, q4 = poses_all_xy[n_all - 5 : n_all]
        c1 = (-2.0 * q0 - q1 + q3 + 2.0 * q4) * 0.1
        c2 = (2.0 * q0 - q1 - 2.0 * q2 - q3 + 2.0 * q4) / 14.0
        inv_dt = 1.0 / dt_mean
        d2_edge = (2.0 * c2) * (inv_dt * inv_dt)
        if m_out >= 2:
            vel_xy[-2] = (c1 + 2.0 * c2) * inv_dt
            acc_xy[-2] = d2_edge
        if m_out >= 1:
            vel_xy[-1] = (c1 + 4.0 * c2) * inv_dt
            acc_xy[-1] = d2_edge
    else:
        vel_xy = approximate_derivatives(poses_all_xy, ts_all, axis=0)[hist_len:]
        acc_xy = approximate_derivatives(poses_all_xy, ts_all, axis=0, deriv_order=2)[hist_len:]

    h_interp = poses_cp_interp[1:, 2]
    ch = np.cos(h_interp)
    sh = np.sin(h_interp)
    vel_ds = np.column_stack((vel_xy[:, 0] * ch + vel_xy[:, 1] * sh, vel_xy[:, 0] * sh - vel_xy[:, 1] * ch))
    acc_ds = np.column_stack((acc_xy[:, 0] * ch + acc_xy[:, 1] * sh, acc_xy[:, 0] * sh - acc_xy[:, 1] * ch))

    ts_src = ts_all[hist_len:]
    vel_out = _fast_interp1d_axis0_extrap(ts_src, vel_ds, timesteps_s)
    acc_out = _fast_interp1d_axis0_extrap(ts_src, acc_ds, timesteps_s)
    future_times_us = (timesteps_s * 1e6).astype(np.int64)
    return future_times_us, abs_poses, vel_out, acc_out


def transform_predictions_to_states(
    predicted_poses: npt.NDArray[np.float32],
    ego_history: Deque[EgoState],
    future_horizon: float,
    step_interval: float,
    include_ego_state: bool = True,
) -> List[EgoState]:
    """
    Transform an array of pose predictions to a list of EgoState.

    :param predicted_poses: input relative poses
    :param ego_history: the history of the ego state, including the current
    :param future_horizon: [s] future time horizon
    :param step_interval: [s] interval between steps in the array
    :param include_ego_state: whether to include the current ego state as the initial state
    :return: transformed absolute states
    """
    ego_state = ego_history[-1]
    timesteps = _get_fixed_timesteps(ego_state, future_horizon, step_interval)
    states = _get_absolute_agent_states_from_numpy_poses(predicted_poses, ego_history, timesteps)

    if include_ego_state:
        states.insert(0, ego_state)

    return states
