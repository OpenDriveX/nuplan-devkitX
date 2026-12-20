import math

import numpy as np

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import exact_kinematic_bicycle_step
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState, EgoStateDot
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.geometry.compute import principal_value
from nuplan.planning.simulation.controller.motion_model.abstract_motion_model import AbstractMotionModel
from nuplan.planning.simulation.controller.utils import forward_integrate

_TWO_PI = 2 * np.pi
_NEG_PI = -np.pi
_CF_NEW = CarFootprint.__new__
_DCS_NEW = DynamicCarState.__new__
_EGO_NEW = EgoState.__new__
_VEC_NEW = StateVector2D.__new__
_EGO_CLS_TUPLE = (EgoState, CarFootprint, DynamicCarState, StateSE2, StateVector2D, TimePoint)


class KinematicBicycleModel(AbstractMotionModel):
    """
    A class describing the kinematic motion model where the rear axle is the point of reference.
    """

    def __init__(
        self,
        vehicle: VehicleParameters,
        max_steering_angle: float = np.pi / 3,
        accel_time_constant: float = 0.2,
        steering_angle_time_constant: float = 0.05,
    ):
        """
        Construct KinematicBicycleModel.

        :param vehicle: Vehicle parameters.
        :param max_steering_angle: [rad] Maximum absolute value steering angle allowed by model.
        :param accel_time_constant: low pass filter time constant for acceleration in s
        :param steering_angle_time_constant: low pass filter time constant for steering angle in s
        """
        self._vehicle = vehicle
        self._max_steering_angle = max_steering_angle
        self._accel_time_constant = accel_time_constant
        self._steering_angle_time_constant = steering_angle_time_constant
        self._fast_trig_h: float = math.nan
        self._fast_trig_sign: float = 1.0
        self._fast_np_ch: float = 1.0
        self._fast_np_sh: float = 0.0
        self._fast_m_ch: float = 1.0
        self._fast_m_sh: float = 0.0

    def get_state_dot(self, state: EgoState) -> EgoStateDot:
        """Inherited, see super class."""
        longitudinal_speed = state.dynamic_car_state.rear_axle_velocity_2d.x
        x_dot = longitudinal_speed * np.cos(state.rear_axle.heading)
        y_dot = longitudinal_speed * np.sin(state.rear_axle.heading)
        yaw_dot = longitudinal_speed * np.tan(state.tire_steering_angle) / self._vehicle.wheel_base

        return EgoStateDot.build_from_rear_axle(
            rear_axle_pose=StateSE2(x=x_dot, y=y_dot, heading=yaw_dot),
            rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_acceleration_2d,
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=state.dynamic_car_state.tire_steering_rate,
            time_point=state.time_point,
            is_in_auto_mode=True,
            vehicle_parameters=self._vehicle,
        )

    def _update_commands(
        self, state: EgoState, ideal_dynamic_state: DynamicCarState, sampling_time: TimePoint
    ) -> EgoState:
        """
        This function applies some first order control delay/a low pass filter to acceleration/steering.

        :param state: Ego state
        :param ideal_dynamic_state: The desired dynamic state for propagation
        :param sampling_time: The time duration to propagate for
        :return: propagating_state including updated dynamic_state
        """
        dt_control = sampling_time.time_s
        accel = state.dynamic_car_state.rear_axle_acceleration_2d.x
        steering_angle = state.tire_steering_angle

        ideal_accel_x = ideal_dynamic_state.rear_axle_acceleration_2d.x
        ideal_steering_angle = dt_control * ideal_dynamic_state.tire_steering_rate + steering_angle

        updated_accel_x = dt_control / (dt_control + self._accel_time_constant) * (ideal_accel_x - accel) + accel
        updated_steering_angle = (
            dt_control / (dt_control + self._steering_angle_time_constant) * (ideal_steering_angle - steering_angle)
            + steering_angle
        )
        updated_steering_rate = (updated_steering_angle - steering_angle) / dt_control

        dynamic_state = DynamicCarState.build_from_rear_axle(
            rear_axle_to_center_dist=state.car_footprint.rear_axle_to_center_dist,
            rear_axle_velocity_2d=state.dynamic_car_state.rear_axle_velocity_2d,
            rear_axle_acceleration_2d=StateVector2D(updated_accel_x, 0),
            tire_steering_rate=updated_steering_rate,
        )
        propagating_state = EgoState(
            car_footprint=state.car_footprint,
            dynamic_car_state=dynamic_state,
            tire_steering_angle=state.tire_steering_angle,
            is_in_auto_mode=True,
            time_point=state.time_point,
        )
        return propagating_state

    def propagate_state(
        self, state: EgoState, ideal_dynamic_state: DynamicCarState, sampling_time: TimePoint
    ) -> EgoState:
        """Inherited, see super class."""
        if (
            is_fast_enabled()
            and type(self) is KinematicBicycleModel
            and "_update_commands" not in self.__dict__
            and "get_state_dot" not in self.__dict__
        ):
            if is_exact_math_mode():
                dt = float(sampling_time.time_s)
                dyn = state._dynamic_car_state
                ra = state.rear_axle
                vp = self._vehicle
                r = float(vp.rear_axle_to_center)
                dx, dy, next_h, next_vx, next_ax, nsa, nsr, next_ang_v, ang_a = exact_kinematic_bicycle_step(
                    float(ra.heading),
                    float(dyn._rear_axle_velocity_2d._x),
                    float(dyn._rear_axle_acceleration_2d._x),
                    float(state._tire_steering_angle),
                    float(ideal_dynamic_state._rear_axle_acceleration_2d._x),
                    float(ideal_dynamic_state._tire_steering_rate),
                    dt,
                    float(vp.wheel_base),
                    float(self._max_steering_angle),
                    float(self._accel_time_constant),
                    float(self._steering_angle_time_constant),
                )
                assert math.isfinite(next_h), "angle is not finite"
                next_x = float(ra.x) + dx
                next_y = float(ra.y) + dy
                ch = math.cos(next_h)
                sh = math.sin(next_h)
                cf = _CF_NEW(CarFootprint)
                cf._center = StateSE2(next_x + r * ch, next_y + r * sh, next_h)
                cf._width = vp.width
                cf._length = vp.length
                cf._height = vp.height
                cf._vehicle_parameters = vp
                # Store exact rear_axle under private key so math_exact <-> bit_exact switches never leak.
                cf.__dict__["_exact_rear_axle"] = StateSE2(next_x, next_y, next_h)

                v_vec = _VEC_NEW(StateVector2D)
                v_vec._x = next_vx
                v_vec._y = 0.0
                v_vec._array = None
                a_vec = _VEC_NEW(StateVector2D)
                a_vec._x = next_ax
                a_vec._y = 0.0
                a_vec._array = None

                ndyn = _DCS_NEW(DynamicCarState)
                ndyn._rear_axle_to_center_dist = r
                ndyn._angular_velocity = next_ang_v
                ndyn._angular_acceleration = ang_a
                ndyn._rear_axle_velocity_2d = v_vec
                ndyn._rear_axle_acceleration_2d = a_vec
                ndyn._tire_steering_rate = nsr

                ego = _EGO_NEW(EgoState)
                ego._car_footprint = cf
                ego._dynamic_car_state = ndyn
                ego._tire_steering_angle = nsa
                ego._is_in_auto_mode = True
                ego._time_point = TimePoint(state._time_point.time_us + sampling_time.time_us)
                return ego

            dt = sampling_time.time_s
            dyn = state._dynamic_car_state
            ra = state.rear_axle
            vx = dyn._rear_axle_velocity_2d._x
            accel = dyn._rear_axle_acceleration_2d._x
            sa = state._tire_steering_angle
            ideal_ax = ideal_dynamic_state._rear_axle_acceleration_2d._x
            ideal_sr = ideal_dynamic_state._tire_steering_rate
            vp = self._vehicle
            wb = vp.wheel_base
            if (
                dt > 0.0
                and wb != 0.0
                and (dt + self._accel_time_constant) != 0.0
                and (dt + self._steering_angle_time_constant) != 0.0
                and (type(vx) is float or type(vx) is np.float64)
                and (type(accel) is float or type(accel) is np.float64)
                and (type(ideal_ax) is float or type(ideal_ax) is np.float64)
                and (type(ideal_sr) is float or type(ideal_sr) is np.float64)
                and (type(sa) is float or type(sa) is np.float64)
                and (type(ra.x) is float or type(ra.x) is np.float64)
                and (type(ra.y) is float or type(ra.y) is np.float64)
                and (type(ra.heading) is float or type(ra.heading) is np.float64)
                and (type(dyn._angular_velocity) is float or type(dyn._angular_velocity) is np.float64)
            ):
                cpp = get_fast_sim_cpp()
                prop_c = getattr(cpp, "kinematic_bicycle_propagate_algo_c", None) if cpp is not None else None
                if prop_c is not None:
                    return prop_c(
                        float(dt),
                        int(state._time_point.time_us + sampling_time.time_us),
                        float(ra.x),
                        float(ra.y),
                        float(ra.heading),
                        float(vx),
                        float(accel),
                        float(sa),
                        float(dyn._angular_velocity),
                        float(ideal_ax),
                        float(ideal_sr),
                        float(self._accel_time_constant),
                        float(self._steering_angle_time_constant),
                        float(self._max_steering_angle),
                        float(wb),
                        float(vp.rear_axle_to_center),
                        vp,
                        _EGO_CLS_TUPLE,
                    )
            ideal_sa = dt * ideal_sr + sa

            upd_ax = dt / (dt + self._accel_time_constant) * (ideal_ax - accel) + accel
            upd_sa = dt / (dt + self._steering_angle_time_constant) * (ideal_sa - sa) + sa
            upd_sr = (upd_sa - sa) / dt

            h = ra.heading
            if (type(h) is float or type(h) is np.float64) and math.isfinite(h):
                h_sign = 1.0 if h != 0.0 else math.copysign(1.0, h)
                if h == self._fast_trig_h and h_sign == self._fast_trig_sign:
                    np_ch = self._fast_np_ch
                    np_sh = self._fast_np_sh
                else:
                    np_ch = np.cos(h)
                    np_sh = np.sin(h)
                    self._fast_trig_h = h
                    self._fast_trig_sign = h_sign
                    self._fast_np_ch = np_ch
                    self._fast_np_sh = np_sh
                    self._fast_m_ch = math.cos(h)
                    self._fast_m_sh = math.sin(h)
            else:
                np_ch = np.cos(h)
                np_sh = np.sin(h)
            x_dot = vx * np_ch
            y_dot = vx * np_sh
            vp = self._vehicle
            wb = vp.wheel_base
            tan_sa = (
                sa
                if (
                    sa == 0.0
                    and wb != 0.0
                    and (type(sa) is float or type(sa) is np.float64)
                    and (type(vx) is float or type(vx) is np.float64)
                )
                else np.tan(sa)
            )
            yaw_dot = vx * tan_sa / wb

            # Reproduce exact EgoStateDot.build_from_rear_axle -> state_dot.rear_axle
            # longitudinal (+r / -r) roundtrip rounding for strict bit-exactness.
            r = float(vp.rear_axle_to_center)
            if (
                yaw_dot == 0.0
                and (type(yaw_dot) is float or type(yaw_dot) is np.float64)
                and (type(x_dot) is float or type(x_dot) is np.float64)
                and (type(y_dot) is float or type(y_dot) is np.float64)
            ):
                x_dot = (x_dot + r) + (-r)
                y_dot = (y_dot + 0.0) + (-0.0)
            else:
                yd_c = np.cos(yaw_dot)
                yd_s = np.sin(yaw_dot)
                x_dot = (x_dot + r * yd_c) + (-r) * yd_c
                y_dot = (y_dot + r * yd_s) + (-r) * yd_s

            next_x = float(ra.x + x_dot * dt)
            next_y = float(ra.y + y_dot * dt)
            nh_raw = float(h + yaw_dot * dt)
            assert math.isfinite(nh_raw), "angle is not finite"
            next_h = (nh_raw - _NEG_PI) % _TWO_PI + _NEG_PI

            next_vx = float(vx + upd_ax * dt)
            nsa = float(sa + upd_sr * dt)
            max_sa = self._max_steering_angle
            if math.isnan(max_sa):
                nsa = max_sa
            else:
                if nsa < -max_sa:
                    nsa = -max_sa
                if nsa > max_sa:
                    nsa = max_sa
            tan_nsa = nsa if (nsa == 0.0 and wb != 0.0) else np.tan(nsa)
            next_ang_v = next_vx * tan_nsa / wb
            ang_a = (next_ang_v - dyn._angular_velocity) / dt

            if (type(next_h) is float or type(next_h) is np.float64) and math.isfinite(next_h):
                nh_sign = 1.0 if next_h != 0.0 else math.copysign(1.0, next_h)
                if next_h == self._fast_trig_h and nh_sign == self._fast_trig_sign:
                    ch = self._fast_m_ch
                    sh = self._fast_m_sh
                else:
                    ch = math.cos(next_h)
                    sh = math.sin(next_h)
            else:
                ch = np.cos(next_h)
                sh = np.sin(next_h)
            cx = next_x + r * ch
            cy = next_y + r * sh
            cf = _CF_NEW(CarFootprint)
            cf._center = StateSE2(cx, cy, next_h)
            cf._width = vp.width
            cf._length = vp.length
            cf._height = vp.height
            cf._vehicle_parameters = vp
            neg_r = -float(r)
            cf.__dict__["rear_axle"] = StateSE2(cx + neg_r * ch, cy + neg_r * sh, next_h)
            cf.__dict__["_exact_rear_axle"] = StateSE2(next_x, next_y, next_h)

            v_vec = _VEC_NEW(StateVector2D)
            v_vec._x = next_vx
            v_vec._y = 0.0
            v_vec._array = None
            a_vec = _VEC_NEW(StateVector2D)
            a_vec._x = upd_ax
            a_vec._y = 0
            a_vec._array = None

            ndyn = _DCS_NEW(DynamicCarState)
            ndyn._rear_axle_to_center_dist = float(r)
            ndyn._angular_velocity = next_ang_v
            ndyn._angular_acceleration = ang_a
            ndyn._rear_axle_velocity_2d = v_vec
            ndyn._rear_axle_acceleration_2d = a_vec
            ndyn._tire_steering_rate = upd_sr

            ego = _EGO_NEW(EgoState)
            ego._car_footprint = cf
            ego._dynamic_car_state = ndyn
            ego._tire_steering_angle = float(nsa)
            ego._is_in_auto_mode = True
            ego._time_point = TimePoint(state._time_point.time_us + sampling_time.time_us)
            return ego

        propagating_state = self._update_commands(state, ideal_dynamic_state, sampling_time)

        # Compute state derivatives
        state_dot = self.get_state_dot(propagating_state)

        # Integrate position and heading
        next_x = forward_integrate(propagating_state.rear_axle.x, state_dot.rear_axle.x, sampling_time)
        next_y = forward_integrate(propagating_state.rear_axle.y, state_dot.rear_axle.y, sampling_time)
        next_heading = forward_integrate(
            propagating_state.rear_axle.heading, state_dot.rear_axle.heading, sampling_time
        )
        # Wrap angle between [-pi, pi]
        next_heading = principal_value(next_heading)

        # Compute rear axle velocity in car frame
        next_point_velocity_x = forward_integrate(
            propagating_state.dynamic_car_state.rear_axle_velocity_2d.x,
            state_dot.dynamic_car_state.rear_axle_velocity_2d.x,
            sampling_time,
        )
        next_point_velocity_y = 0.0  # Lateral velocity is always zero in kinematic bicycle model

        # Integrate steering angle and clip to bounds
        next_point_tire_steering_angle = np.clip(
            forward_integrate(propagating_state.tire_steering_angle, state_dot.tire_steering_angle, sampling_time),
            -self._max_steering_angle,
            self._max_steering_angle,
        )

        # Compute angular velocity
        next_point_angular_velocity = (
            next_point_velocity_x * np.tan(next_point_tire_steering_angle) / self._vehicle.wheel_base
        )

        rear_axle_accel = [
            state_dot.dynamic_car_state.rear_axle_velocity_2d.x,
            state_dot.dynamic_car_state.rear_axle_velocity_2d.y,
        ]
        angular_accel = (next_point_angular_velocity - state.dynamic_car_state.angular_velocity) / sampling_time.time_s

        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(next_x, next_y, next_heading),
            rear_axle_velocity_2d=StateVector2D(next_point_velocity_x, next_point_velocity_y),
            rear_axle_acceleration_2d=StateVector2D(rear_axle_accel[0], rear_axle_accel[1]),
            tire_steering_angle=float(next_point_tire_steering_angle),
            time_point=propagating_state.time_point + sampling_time,
            vehicle_parameters=self._vehicle,
            is_in_auto_mode=True,
            angular_vel=next_point_angular_velocity,
            angular_accel=angular_accel,
            tire_steering_rate=state_dot.tire_steering_angle,
        )
