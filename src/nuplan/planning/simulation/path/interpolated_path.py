from typing import Any, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.trajectory import (
    fast_path_interp_pose,
    fast_path_interp_scalar,
    fast_path_trim_up_to_xy,
    fast_path_trim_xy,
    init_fast_path_arrays,
)
from nuplan.common.actor_state.state_representation import ProgressStateSE2
from nuplan.common.geometry.compute import AngularInterpolator
from nuplan.planning.simulation.path.path import AbstractPath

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


class InterpolatedPath(AbstractPath):
    """A path that is interpolated from a list of points."""

    def __init__(self, path: List[ProgressStateSE2]):
        """
        Constructor of InterpolatedPath.

        :param path: List of states creating a path.
            The path has to have at least 2 elements, otherwise it is considered invalid and the class will raise.
        """
        assert len(path) > 1, "Path has to has more than 1 element!"
        self._path_cache: Optional[List[ProgressStateSE2]] = path
        self._fast_enabled = is_fast_enabled()

        if self._fast_enabled:
            (
                self._progress_list,
                self._x_list,
                self._y_list,
                self._unwrapped_heading_list,
                self._progress_arr,
                self._xy_arr,
                self._h_unwrapped_arr,
                self._h_raw_list,
                self._h_raw_arr,
            ) = init_fast_path_arrays(path)
            self._start_progress = float(path[0].progress)
            self._end_progress = float(path[-1].progress)
            self._function_interp_linear = None
            self._angular_interpolator = None
            return

        # Re-arrange to arrays for interpolation
        progress = [point.progress for point in self._path]

        linear_states = []
        angular_states = []
        for point in path:
            linear_states.append([point.progress, point.x, point.y])
            angular_states.append([point.heading])

        linear_states = np.array(linear_states, dtype='float64')  # type: ignore
        angular_states = np.array(angular_states, dtype='float64')  # type: ignore
        self._function_interp_linear = _get_sp_interp().interp1d(progress, linear_states, axis=0)
        self._angular_interpolator = AngularInterpolator(progress, angular_states)

    @property
    def _path(self) -> List[ProgressStateSE2]:
        cache = self.__dict__.get("_path_cache")
        if cache is None:
            legacy = self.__dict__.get("_path")
            if legacy is not None:
                self._path_cache = legacy
                return legacy  # type: ignore[no-any-return]
            cache = [
                ProgressStateSE2(progress=p, x=x, y=y, heading=h)
                for p, x, y, h in zip(self._progress_list, self._x_list, self._y_list, self._h_raw_list)
            ]
            self._path_cache = cache
        return cache  # type: ignore[no-any-return]

    @_path.setter
    def _path(self, value: Optional[List[ProgressStateSE2]]) -> None:
        self._path_cache = value

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("_fast_pre_segs_cap", None)
        state.pop("_fast_exact_poly_cap", None)
        state.pop("_fast_algo_poly_cap", None)
        return state

    def _ensure_fast_arrays(self) -> None:
        if not self._fast_enabled:
            (
                self._progress_list,
                self._x_list,
                self._y_list,
                self._unwrapped_heading_list,
                self._progress_arr,
                self._xy_arr,
                self._h_unwrapped_arr,
                self._h_raw_list,
                self._h_raw_arr,
            ) = init_fast_path_arrays(self._path)
            self._start_progress = float(self._path[0].progress)
            self._end_progress = float(self._path[-1].progress)
            self._fast_enabled = True

    def _get_xy_arr(self) -> npt.NDArray[np.float64]:
        self._ensure_fast_arrays()
        if self._xy_arr is None:
            arr = np.empty((len(self._x_list), 2), dtype=np.float64)
            arr[:, 0] = self._x_list
            arr[:, 1] = self._y_list
            self._xy_arr = arr
        return self._xy_arr

    def _fast_trim_xy(self, start: float, end: float) -> npt.NDArray[np.float64]:
        self._ensure_fast_arrays()
        return fast_path_trim_xy(
            self._progress_list, self._x_list, self._y_list, self._get_xy_arr(), start, end, self._progress_arr
        )

    def _fast_trim_up_to_xy(self, progress: float) -> npt.NDArray[np.float64]:
        self._ensure_fast_arrays()
        return fast_path_trim_up_to_xy(
            self._progress_list, self._x_list, self._y_list, self._get_xy_arr(), progress, self._progress_arr
        )

    def _fast_interp_pose(self, progress: float) -> Tuple[float, float, float]:
        self._ensure_fast_arrays()
        return fast_path_interp_pose(
            self._progress_list,
            self._x_list,
            self._y_list,
            self._unwrapped_heading_list,
            self._progress_arr,
            self._get_xy_arr(),
            self._h_unwrapped_arr,
            progress,
            getattr(self, "_h_raw_list", None),
        )

    def get_start_progress(self) -> float:
        """Inherited, see superclass."""
        if self._fast_enabled:
            return float(self._start_progress)
        return self._path[0].progress  # type: ignore

    def get_end_progress(self) -> float:
        """Inherited, see superclass."""
        if self._fast_enabled:
            return float(self._end_progress)
        return self._path[-1].progress  # type: ignore

    def _ensure_slow_interpolators(self) -> None:
        if self._function_interp_linear is None or self._angular_interpolator is None:
            progress = [point.progress for point in self._path]
            linear_states = np.array([[point.progress, point.x, point.y] for point in self._path], dtype='float64')
            angular_states = np.array([[point.heading] for point in self._path], dtype='float64')
            self._function_interp_linear = _get_sp_interp().interp1d(progress, linear_states, axis=0)
            self._angular_interpolator = AngularInterpolator(progress, angular_states)

    def get_state_at_progress(self, progress: float) -> ProgressStateSE2:
        """Inherited, see superclass."""
        self._assert_progress(progress)

        if is_fast_enabled():
            self._ensure_fast_arrays()
            return fast_path_interp_scalar(
                self._progress_list,
                self._x_list,
                self._y_list,
                self._unwrapped_heading_list,
                progress,
                getattr(self, "_h_raw_list", None),
            )

        self._ensure_slow_interpolators()
        linear_states = list(self._function_interp_linear(progress))
        angular_states = list(self._angular_interpolator.interpolate(progress))

        return ProgressStateSE2.deserialize(linear_states + angular_states)

    def get_state_at_progresses(self, progresses: List[float]) -> List[ProgressStateSE2]:
        """Inherited, see superclass."""
        self._assert_progress(min(progresses))
        self._assert_progress(max(progresses))

        if is_fast_enabled():
            self._ensure_fast_arrays()
            h_raw_list = getattr(self, "_h_raw_list", None)
            return [
                fast_path_interp_scalar(
                    self._progress_list, self._x_list, self._y_list, self._unwrapped_heading_list, p, h_raw_list
                )
                for p in progresses
            ]

        self._ensure_slow_interpolators()
        linear_states_batch = self._function_interp_linear(progresses)
        angular_states_batch = self._angular_interpolator.interpolate(progresses)

        return [
            ProgressStateSE2.deserialize(list(linear_states) + list(angular_states))
            for linear_states, angular_states in zip(linear_states_batch, angular_states_batch)
        ]

    def get_sampled_path(self) -> List[ProgressStateSE2]:
        """Inherited, see superclass."""
        return self._path

    def _assert_progress(self, progress: float) -> None:
        """Check if queried progress is within bounds"""
        start_progress = self.get_start_progress()
        end_progress = self.get_end_progress()
        assert start_progress <= progress <= end_progress, (
            f"Progress exceeds path! " f"{start_progress} <= {progress} <= {end_progress}"
        )
