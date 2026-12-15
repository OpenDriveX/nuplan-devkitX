import math
from typing import List, Type

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import exact_kinematic_bicycle_step
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.trajectory import build_lazy_rollout_trajectory
from nuplan.common.actor_state.ego_state import DynamicCarState, EgoState
from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

_TWO_PI = 2 * np.pi
_NEG_PI = -np.pi


class SimplePlanner(AbstractPlanner):
    """
    Planner going straight.
    """

    def __init__(
        self,
        horizon_seconds: float,
        sampling_time: float,
        acceleration: npt.NDArray[np.float32],
        max_velocity: float = 5.0,
        steering_angle: float = 0.0,
    ):
        """
        Constructor for SimplePlanner.
        :param horizon_seconds: [s] time horizon being run.
        :param sampling_time: [s] sampling timestep.
        :param acceleration: [m/s^2] constant ego acceleration, till limited by max_velocity.
        :param max_velocity: [m/s] ego max velocity.
        :param steering_angle: [rad] ego steering angle.
        """
        self.horizon_seconds = TimePoint(int(horizon_seconds * 1e6))
        self.sampling_time = TimePoint(int(sampling_time * 1e6))
        self.acceleration = StateVector2D(acceleration[0], acceleration[1])
        self.max_velocity = max_velocity
        self.steering_angle = steering_angle
        self.vehicle = get_pacifica_parameters()
        self.motion_model = KinematicBicycleModel(self.vehicle)

    def initialize(self, initialization: List[PlannerInitialization]) -> None:
        """Inherited, see superclass."""
        pass

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks  # type: ignore

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Implement a trajectory that goes straight.
        Inherited, see superclass.
        """
        # Extract current state
        history = current_input.history
        ego_state, _ = history.current_state
        state = EgoState(
            car_footprint=ego_state.car_footprint,
            dynamic_car_state=DynamicCarState.build_from_rear_axle(
                ego_state.car_footprint.rear_axle_to_center_dist,
                ego_state.dynamic_car_state.rear_axle_velocity_2d,
                self.acceleration,
            ),
            tire_steering_angle=self.steering_angle,
            is_in_auto_mode=True,
            time_point=ego_state.time_point,
        )
        trajectory: List[EgoState] = [state]
        n_steps = int(self.horizon_seconds.time_us / self.sampling_time.time_us)
        fast = is_fast_enabled()
        if fast:
            if is_exact_math_mode() and n_steps >= 1 and type(self.motion_model) is KinematicBicycleModel:
                cpp = get_fast_sim_cpp()
                rollout_exact = getattr(cpp, "simple_planner_rollout_exact_c", None) if cpp is not None else None
                if rollout_exact is not None:
                    ra = state.rear_axle
                    rv0 = state._dynamic_car_state._rear_axle_velocity_2d
                    acc0 = self.acceleration
                    h = float(ra.heading)
                    if math.isfinite(h):
                        n_tot = n_steps + 1
                        times_us = np.empty(n_tot, dtype=np.int64)
                        linear = np.empty((n_tot, 8), dtype=np.float64)
                        headings = np.empty(n_tot, dtype=np.float64)
                        centers = np.empty((n_tot, 2), dtype=np.float64)
                        ang_states = np.empty((n_tot, 3), dtype=np.float64) if self.steering_angle != 0.0 else None
                        mm = self.motion_model
                        times_list = rollout_exact(
                            n_steps,
                            int(state._time_point.time_us),
                            int(self.sampling_time.time_us),
                            float(self.sampling_time.time_s),
                            float(ra.x),
                            float(ra.y),
                            h,
                            float(rv0._x),
                            float(rv0._y),
                            float(acc0._x),
                            float(acc0._y),
                            float(self.steering_angle),
                            float(self.max_velocity),
                            float(mm._vehicle.wheel_base),
                            float(mm._max_steering_angle),
                            float(mm._accel_time_constant),
                            float(mm._steering_angle_time_constant),
                            float(mm._vehicle.rear_axle_to_center),
                            times_us,
                            linear,
                            headings,
                            centers,
                            ang_states,
                        )
                        needs_unwrap = bool(np.any(np.abs(np.diff(headings)) >= math.pi))
                        return build_lazy_rollout_trajectory(
                            InterpolatedTrajectory,
                            state,
                            times_us,
                            times_list,
                            linear,
                            headings,
                            centers,
                            needs_unwrap,
                            mm._vehicle,
                            state._time_point,
                            ang_states=ang_states,
                        )
                # Pure-Python exact fallback: accumulate local (cum_dx, cum_dy) to eliminate UTM ULP drift
                ra = state.rear_axle
                rv0 = state._dynamic_car_state._rear_axle_velocity_2d
                acc0 = self.acceleration
                h0 = float(ra.heading)
                if math.isfinite(h0):
                    n_tot = n_steps + 1
                    times_us = np.empty(n_tot, dtype=np.int64)
                    linear = np.empty((n_tot, 8), dtype=np.float64)
                    headings = np.empty(n_tot, dtype=np.float64)
                    centers = np.empty((n_tot, 2), dtype=np.float64)
                    ang_states = np.empty((n_tot, 3), dtype=np.float64) if self.steering_angle != 0.0 else None
                    mm = self.motion_model
                    wb = float(mm._vehicle.wheel_base)
                    max_sa = float(mm._max_steering_angle)
                    tau_a = float(mm._accel_time_constant)
                    tau_s = float(mm._steering_angle_time_constant)
                    r = float(mm._vehicle.rear_axle_to_center)
                    dt_s = float(self.sampling_time.time_s)
                    dt_us = int(self.sampling_time.time_us)
                    cur_ts = int(state._time_point.time_us)
                    rx0, ry0 = float(ra.x), float(ra.y)
                    cum_dx, cum_dy = 0.0, 0.0
                    cur_h = h0
                    cur_vx, cur_vy = float(rv0._x), float(rv0._y)
                    cur_ax, cur_ay = float(acc0._x), float(acc0._y)
                    cur_sa, cur_sr = float(self.steering_angle), 0.0
                    times_list_py: List[int] = [cur_ts]
                    times_us[0] = cur_ts
                    linear[0] = (float(cur_ts), rx0, ry0, cur_vx, cur_vy, cur_ax, cur_ay, cur_sa)
                    headings[0] = cur_h
                    centers[0] = (rx0 + r * math.cos(cur_h), ry0 + r * math.sin(cur_h))
                    if ang_states is not None:
                        ang_states[0] = (0.0, 0.0, 0.0)
                    for step in range(1, n_tot):
                        spd = abs(cur_vx) if cur_vy == 0.0 else math.hypot(cur_vx, cur_vy)
                        if spd > self.max_velocity:
                            cur_ax = self.max_velocity - spd
                            cur_ay = 0.0
                            cur_sr = 0.0
                        dx, dy, cur_h, cur_vx, cur_ax, cur_sa, cur_sr, cur_av, cur_aa = exact_kinematic_bicycle_step(
                            cur_h, cur_vx, cur_ax, cur_sa, cur_ax, cur_sr, dt_s, wb, max_sa, tau_a, tau_s
                        )
                        cum_dx += dx
                        cum_dy += dy
                        cur_vy = 0.0
                        cur_ay = 0.0
                        cur_ts += dt_us
                        times_us[step] = cur_ts
                        times_list_py.append(cur_ts)
                        cur_rx = rx0 + cum_dx
                        cur_ry = ry0 + cum_dy
                        linear[step] = (float(cur_ts), cur_rx, cur_ry, cur_vx, 0.0, cur_ax, 0.0, cur_sa)
                        headings[step] = cur_h
                        centers[step] = (cur_rx + r * math.cos(cur_h), cur_ry + r * math.sin(cur_h))
                        if ang_states is not None:
                            ang_states[step] = (cur_av, cur_aa, cur_sr)
                    needs_unwrap = bool(np.any(np.abs(np.diff(headings)) >= math.pi))
                    return build_lazy_rollout_trajectory(
                        InterpolatedTrajectory,
                        state,
                        times_us,
                        times_list_py,
                        linear,
                        headings,
                        centers,
                        needs_unwrap,
                        mm._vehicle,
                        state._time_point,
                        ang_states=ang_states,
                    )
            elif (
                self.steering_angle == 0.0
                and math.copysign(1.0, float(self.steering_angle)) > 0.0
                and n_steps >= 1
                and type(self.motion_model) is KinematicBicycleModel
            ):
                cpp = get_fast_sim_cpp()
                rollout_c = getattr(cpp, "simple_planner_rollout_c", None) if cpp is not None else None
                if rollout_c is not None:
                    ra = state.rear_axle
                    rv0 = state._dynamic_car_state._rear_axle_velocity_2d
                    acc0 = self.acceleration
                    _f64_types = (float, int, np.float64)
                    mm = self.motion_model
                    dt_s = float(self.sampling_time.time_s)
                    if (
                        type(ra.x) in _f64_types
                        and type(ra.y) in _f64_types
                        and type(ra.heading) in _f64_types
                        and type(rv0._x) in _f64_types
                        and type(rv0._y) in _f64_types
                        and type(acc0._x) in _f64_types
                        and type(acc0._y) in _f64_types
                        and type(self.max_velocity) in _f64_types
                        and math.isfinite(mm._max_steering_angle)
                        and math.isfinite(mm._accel_time_constant)
                        and math.isfinite(mm._steering_angle_time_constant)
                        and mm._accel_time_constant != -dt_s
                        and mm._steering_angle_time_constant != -dt_s
                        and mm._vehicle.wheel_base != 0.0
                        and math.isfinite(mm._vehicle.wheel_base)
                        and math.isfinite(mm._vehicle.rear_axle_to_center)
                    ):
                        h = float(ra.heading)
                        if (
                            math.isfinite(h)
                            and ((h - _NEG_PI) % _TWO_PI + _NEG_PI) == h
                            and math.isfinite(rv0._x)
                            and math.isfinite(rv0._y)
                            and math.isfinite(acc0._x)
                            and math.isfinite(acc0._y)
                            and math.isfinite(self.max_velocity)
                        ):
                            spd0 = abs(float(rv0._x)) if rv0._y == 0.0 else float(rv0.magnitude())
                            n_tot = n_steps + 1
                            times_us = np.empty(n_tot, dtype=np.int64)
                            linear = np.empty((n_tot, 8), dtype=np.float64)
                            headings = np.empty(n_tot, dtype=np.float64)
                            centers = np.empty((n_tot, 2), dtype=np.float64)
                            times_list = rollout_c(
                                n_steps,
                                int(state._time_point.time_us),
                                int(self.sampling_time.time_us),
                                float(self.sampling_time.time_s),
                                float(ra.x),
                                float(ra.y),
                                h,
                                float(rv0._x),
                                float(rv0._y),
                                spd0,
                                float(acc0._x),
                                float(acc0._y),
                                float(self.max_velocity),
                                float(self.motion_model._accel_time_constant),
                                float(self.motion_model._vehicle.rear_axle_to_center),
                                float(np.cos(h)),
                                float(np.sin(h)),
                                math.cos(h),
                                math.sin(h),
                                times_us,
                                linear,
                                headings,
                                centers,
                            )
                            return build_lazy_rollout_trajectory(
                                InterpolatedTrajectory,
                                state,
                                times_us,
                                times_list,
                                linear,
                                headings,
                                centers,
                                False,
                                self.motion_model._vehicle,
                                state._time_point,
                                int_zero_acc_y=True,
                            )
            max_vel = self.max_velocity
            dt = self.sampling_time
            propagate = self.motion_model.propagate_state
            vec_new = StateVector2D.__new__
            dcs_new = DynamicCarState.__new__
            ego_new = EgoState.__new__
            append = trajectory.append
            for _ in range(n_steps):
                dyn = state._dynamic_car_state
                rv = dyn._rear_axle_velocity_2d
                spd = abs(float(rv._x)) if rv._y == 0.0 else float(rv.magnitude())
                if spd > max_vel:
                    a_vec = vec_new(StateVector2D)
                    a_vec._x = max_vel - spd
                    a_vec._y = 0
                    a_vec._array = None
                    ndyn = dcs_new(DynamicCarState)
                    ndyn._rear_axle_to_center_dist = dyn._rear_axle_to_center_dist
                    ndyn._angular_velocity = dyn._angular_velocity
                    ndyn._angular_acceleration = dyn._angular_acceleration
                    ndyn._rear_axle_velocity_2d = rv
                    ndyn._rear_axle_acceleration_2d = a_vec
                    ndyn._tire_steering_rate = 0.0
                    nstate = ego_new(EgoState)
                    nstate._car_footprint = state._car_footprint
                    nstate._dynamic_car_state = ndyn
                    nstate._tire_steering_angle = state._tire_steering_angle
                    nstate._is_in_auto_mode = True
                    nstate._time_point = state._time_point
                    state = nstate
                    dyn = ndyn
                state = propagate(state, dyn, dt)
                append(state)
            return InterpolatedTrajectory(trajectory)

        for _ in range(n_steps):
            if state.dynamic_car_state.speed > self.max_velocity:
                accel = self.max_velocity - state.dynamic_car_state.speed
                state = EgoState.build_from_rear_axle(
                    rear_axle_pose=state.rear_axle,
                    rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_velocity_2d,
                    rear_axle_acceleration_2d=StateVector2D(accel, 0),
                    tire_steering_angle=state.tire_steering_angle,
                    time_point=state.time_point,
                    vehicle_parameters=state.car_footprint.vehicle_parameters,
                    is_in_auto_mode=True,
                    angular_vel=state.dynamic_car_state.angular_velocity,
                    angular_accel=state.dynamic_car_state.angular_acceleration,
                )

            state = self.motion_model.propagate_state(state, state.dynamic_car_state, self.sampling_time)
            trajectory.append(state)

        return InterpolatedTrajectory(trajectory)
