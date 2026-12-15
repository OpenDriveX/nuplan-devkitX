"""Backwards-compatible facade re-exporting trajectory, LQR, and occupancy accelerators."""

from __future__ import annotations

from nuplan._fast.lqr import (
    _cached_curvature_q,
    _cached_jerk_reg,
    _cached_tril_mask,
    fit_initial_curvature_and_curvature_rate_fast,
    fit_initial_velocity_and_acceleration_fast,
)
from nuplan._fast.occupancy import (
    FastOccupancyIndex,
    fast_agent_relative_angle,
    fast_flat_buffer_linestring,
    fast_get_nearest_entry_to,
    fast_path_to_linestring,
    fast_propagate_idm_corridor_step,
    fast_union_pair,
)
from nuplan._fast.trajectory import (
    build_trajectory_from_ego_arrays,
    ensure_lazy_ego_trajectory,
    fast_path_interp_scalar,
    fast_path_interp_xy,
    fast_path_trim_up_to_xy,
    fast_path_trim_xy,
    fast_traj_interp_linear_and_heading_batch,
    fast_traj_rear_axle_pose_at_time_us,
    fast_traj_rear_axle_poses_at_times_us,
    fast_traj_state_at_time,
    fast_traj_states_at_times,
    fast_trim_path,
    fast_trim_path_up_to_progress,
    init_fast_ego_trajectory,
    init_fast_path_arrays,
)

__all__ = [
    "FastOccupancyIndex",
    "build_trajectory_from_ego_arrays",
    "ensure_lazy_ego_trajectory",
    "fast_agent_relative_angle",
    "fast_flat_buffer_linestring",
    "fast_get_nearest_entry_to",
    "fast_path_interp_scalar",
    "fast_path_interp_xy",
    "fast_path_to_linestring",
    "fast_path_trim_up_to_xy",
    "fast_path_trim_xy",
    "fast_propagate_idm_corridor_step",
    "fast_traj_interp_linear_and_heading_batch",
    "fast_traj_rear_axle_pose_at_time_us",
    "fast_traj_rear_axle_poses_at_times_us",
    "fast_traj_state_at_time",
    "fast_traj_states_at_times",
    "fast_trim_path",
    "fast_trim_path_up_to_progress",
    "fast_union_pair",
    "fit_initial_curvature_and_curvature_rate_fast",
    "fit_initial_velocity_and_acceleration_fast",
    "init_fast_ego_trajectory",
    "init_fast_path_arrays",
    "_cached_curvature_q",
    "_cached_jerk_reg",
    "_cached_tril_mask",
]
