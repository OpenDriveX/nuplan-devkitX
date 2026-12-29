from __future__ import annotations

from typing import Any, List, Tuple, Type

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.trajectory import (
    build_trajectory_from_ego_arrays,
    ensure_lazy_ego_trajectory,
    fast_traj_rear_axle_pose_at_time_us,
    fast_traj_rear_axle_pose_error_at_time_us,
    fast_traj_rear_axle_poses_at_times_us,
    fast_traj_state_at_time,
    fast_traj_states_at_times,
    init_fast_ego_trajectory,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.geometry.compute import AngularInterpolator
from nuplan.common.utils.interpolatable_state import InterpolatableState
from nuplan.common.utils.split_state import SplitState
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory

_LAZY_ATTRS = ("sp_interp",)


def _get_sp_interp() -> Any:
    module_globals = globals()
    if "sp_interp" in module_globals:
        return module_globals["sp_interp"]
    return __getattr__("sp_interp")


def __getattr__(name: str) -> Any:
    if name == "sp_interp":
        import scipy.interpolate as sp_interp

        globals()["sp_interp"] = sp_interp
        return sp_interp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LAZY_ATTRS))


class InterpolatedTrajectory(AbstractTrajectory):
    """Class representing a trajectory that can be interpolated from a list of points."""

    def __init__(self, trajectory: List[InterpolatableState]):
        """
        :param trajectory: List of states creating a trajectory.
            The trajectory has to have at least 2 elements, otherwise it is considered invalid and the class will raise.
        """
        assert trajectory, "Trajectory can't be empty!"
        assert isinstance(trajectory[0], InterpolatableState)
        self._trajectory_class = trajectory[0].__class__
        if len(trajectory) <= 1:
            assert all(isinstance(point, self._trajectory_class) for point in trajectory)
            raise ValueError(f"There is not enough states in trajectory: {len(trajectory)}!")

        self._trajectory = trajectory
        self._fast_ego_enabled = is_fast_enabled() and self._trajectory_class is EgoState

        if self._fast_ego_enabled:
            init_fast_ego_trajectory(self, trajectory, validate_cls=EgoState)  # type: ignore[arg-type]
            return

        assert all(isinstance(point, self._trajectory_class) for point in trajectory)

        # Time points for interpolation axis
        time_series = [point.time_us for point in trajectory]

        # Split in linear states and angular states
        linear_states = []
        angular_states = []
        for point in trajectory:
            split_state = point.to_split_state()
            linear_states.append(split_state.linear_states)
            angular_states.append(split_state.angular_states)

        self._fixed_state = trajectory[0].to_split_state().fixed_states
        self._start_time = trajectory[0].time_point
        self._end_time = trajectory[-1].time_point
        self._lazy_ego_args = None

        linear_states = np.array(linear_states, dtype='float64')  # type: ignore
        angular_states = np.array(angular_states, dtype='float64')  # type: ignore
        self._function_interp_linear = _get_sp_interp().interp1d(time_series, linear_states, axis=0)
        self._angular_interpolator = AngularInterpolator(time_series, angular_states)

    @classmethod
    def from_ego_arrays(
        cls,
        current_ego: EgoState,
        future_times_us: npt.NDArray[np.int64],
        future_poses_xyh: npt.NDArray[np.float64],
        future_vel_body: npt.NDArray[np.float64],
        future_acc_body: npt.NDArray[np.float64],
    ) -> InterpolatedTrajectory:
        """Fast-path constructor avoiding eager EgoState allocation for planned waypoints."""
        return build_trajectory_from_ego_arrays(
            cls, current_ego, future_times_us, future_poses_xyh, future_vel_body, future_acc_body
        )

    def _ensure_fast_ego_arrays(self) -> bool:
        if self._fast_ego_enabled:
            return True
        if self._trajectory_class is EgoState and self._trajectory is not None:
            saved_lin = self._function_interp_linear
            saved_ang = self._angular_interpolator
            init_fast_ego_trajectory(self, self._trajectory)  # type: ignore[arg-type]
            self._function_interp_linear = saved_lin
            self._angular_interpolator = saved_ang
            self._fast_ego_enabled = True
            return True
        return False

    def _fast_get_rear_axle_pose_at_time_us(self, time_us: int) -> Tuple[float, float, float]:
        self._ensure_fast_ego_arrays()
        return fast_traj_rear_axle_pose_at_time_us(self, time_us)

    def _fast_get_rear_axle_pose_error_at_time_us(
        self, time_us: int, ego_x: float, ego_y: float
    ) -> Tuple[float, float, float]:
        self._ensure_fast_ego_arrays()
        return fast_traj_rear_axle_pose_error_at_time_us(self, time_us, ego_x, ego_y)

    def _fast_get_rear_axle_poses_at_times_us(self, times_us: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        self._ensure_fast_ego_arrays()
        return fast_traj_rear_axle_poses_at_times_us(self, times_us)

    def __reduce__(self) -> Tuple[Type[InterpolatedTrajectory], Tuple[Any, ...]]:
        """
        Helper for pickling.
        """
        return self.__class__, (ensure_lazy_ego_trajectory(self),)

    @property
    def start_time(self) -> TimePoint:
        """Inherited, see superclass."""
        return self._start_time

    @property
    def end_time(self) -> TimePoint:
        """Inherited, see superclass."""
        return self._end_time

    def _ensure_slow_interpolators(self) -> None:
        if self._function_interp_linear is None or self._angular_interpolator is None:
            trajectory = ensure_lazy_ego_trajectory(self)
            time_series = [point.time_us for point in trajectory]
            linear_states = []
            angular_states = []
            for point in trajectory:
                split_state = point.to_split_state()
                linear_states.append(split_state.linear_states)
                angular_states.append(split_state.angular_states)
            self._fixed_state = trajectory[0].to_split_state().fixed_states
            self._function_interp_linear = _get_sp_interp().interp1d(
                time_series, np.array(linear_states, dtype='float64'), axis=0
            )
            self._angular_interpolator = AngularInterpolator(time_series, np.array(angular_states, dtype='float64'))

    def get_state_at_time(self, time_point: TimePoint) -> InterpolatableState:
        """Inherited, see superclass."""
        start_time = self.start_time
        end_time = self.end_time

        assert start_time <= time_point <= end_time, (
            f"Interpolation time {time_point=} not in trajectory time window! \n"
            f"{start_time.time_us=} <= {time_point.time_us=} <= {end_time.time_us=}"
        )

        if is_fast_enabled() and self._ensure_fast_ego_arrays():
            return fast_traj_state_at_time(self, time_point)

        self._ensure_slow_interpolators()
        linear_states = list(self._function_interp_linear(time_point.time_us))
        angular_states = list(self._angular_interpolator.interpolate(time_point.time_us))

        return self._trajectory_class.from_split_state(SplitState(linear_states, angular_states, self._fixed_state))

    def get_state_at_times(self, time_points: List[TimePoint]) -> List[InterpolatableState]:
        """Inherited, see superclass."""
        start_time = self.start_time
        end_time = self.end_time

        assert start_time <= min(time_points), (
            f"Interpolation time not in trajectory time window! The following is not satisfied:"
            f"Trajectory start time: ({start_time.time_s}) <= Earliest interpolation time ({min(time_points).time_s}) "
            f"{max(time_points).time_s} <= {end_time.time_s} "
        )

        assert max(time_points) <= end_time, (
            f"Interpolation time not in trajectory time window! The following is not satisfied:"
            f"Trajectory end time: ({end_time.time_s}) >= Latest interpolation time ({max(time_points).time_s}) "
        )

        if is_fast_enabled() and self._ensure_fast_ego_arrays():
            return fast_traj_states_at_times(self, time_points)  # type: ignore[return-value]

        self._ensure_slow_interpolators()
        interpolation_times = [t.time_us for t in time_points]
        linear_states = list(self._function_interp_linear(interpolation_times))
        angular_states = list(self._angular_interpolator.interpolate(interpolation_times))

        return [
            self._trajectory_class.from_split_state(SplitState(lin_state, ang_state, self._fixed_state))
            for lin_state, ang_state in zip(linear_states, angular_states)
        ]

    def get_sampled_trajectory(self) -> List[InterpolatableState]:
        """Inherited, see superclass."""
        return ensure_lazy_ego_trajectory(self)
